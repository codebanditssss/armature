import asyncio
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

from pydantic import ValidationError
import pytest

from armature import extraction
from armature.anchored_extraction import (
    ANCHORED_EXTRACT_PROMPT, AnchoredBatch, AnchoredFinding, AnchoredQualifier, AnchoredRole,
    ground_anchored_finding, prepare_anchored_input,
)
from armature.citation_packets import render_payload
from armature.contracts import Finding, FindingBatch, NamedRole, Occurrence, Qualifier, ground_finding
from armature.data import SourceDocument
from armature.extraction import ClinicalExtractor, EXTRACT_PROMPT
from armature.provider import ModelAccessError, tokens
from armature.retrieval import chunks


SENTENCE = "Álpha versus Béta decreased score at week 2."


def anchored(source_id):
    return AnchoredFinding(
        intervention=AnchoredRole(name="Álpha", source_id=source_id),
        comparator=AnchoredRole(name="Béta", source_id=source_id),
        outcome=AnchoredRole(name="score", source_id=source_id),
        reported_direction="significantly decreased", source_id=source_id,
        qualifiers=[AnchoredQualifier(kind="timepoint", value="week 2", source_id=source_id)],
    )


def expected_finding(ordinal=0, quote=SENTENCE):
    return Finding(
        intervention=NamedRole(name="Álpha", source=Occurrence(quote=quote, occurrence=ordinal)),
        comparator=NamedRole(name="Béta", source=Occurrence(quote=quote, occurrence=ordinal)),
        outcome=NamedRole(name="score", source=Occurrence(quote=quote, occurrence=ordinal)),
        reported_direction="significantly decreased", source=Occurrence(quote=quote, occurrence=ordinal),
        qualifiers=[Qualifier(
            kind="timepoint", value="week 2", source=Occurrence(quote=quote, occurrence=ordinal),
        )],
    )


class AnchoredProvider:
    def __init__(self, response, config=None):
        self.config = {"extraction_citations": "source_ids", **(config or {})}
        self.response = response
        self.calls = []

    def json(self, model, system, user, schema, stage, **kwargs):
        call = {
            "model": model, "system": system, "user": user, "payload": json.loads(user),
            "schema": schema, "stage": stage, "kwargs": kwargs,
            "usage": {"prompt_tokens": 100, "completion_tokens": 25}, "cost_usd": 0.5,
        }
        self.calls.append(call)
        return self.response(call, len(self.calls) - 1)


def answer_with_reported_sentence(call, _):
    source_id = next(row["id"] for row in call["payload"]["sources"] if SENTENCE in row["text"])
    return AnchoredBatch(findings=[anchored(source_id)])


def run(provider, text):
    extractor = ClinicalExtractor(provider, "fixture-model", "trial")
    facts = asyncio.run(extractor.extract(SimpleNamespace(text=text)))
    return extractor, facts


def test_whole_source_payload_is_canonical_source_only_and_preserves_every_character():
    text = " \t" + SENTENCE + "\r\n\r\nExtra engineering source.\t\n"
    provider = AnchoredProvider(lambda *_: AnchoredBatch(findings=[]), {
        "query": "FORBIDDEN_QUERY", "gold": "FORBIDDEN_GOLD", "prior_answer": "FORBIDDEN_PRIOR",
    })
    extractor, _ = run(provider, text)
    assert len(provider.calls) == 1 and extractor.completed
    call = provider.calls[0]
    assert set(call["payload"]) == {"docid", "sources"}
    assert call["payload"]["docid"] == "trial"
    assert "".join(row["text"] for row in call["payload"]["sources"]) == text
    assert call["user"] == render_payload(call["payload"])
    assert all(value not in call["user"] for value in ("FORBIDDEN_QUERY", "FORBIDDEN_GOLD", "FORBIDDEN_PRIOR"))
    assert call["schema"] is AnchoredBatch and call["system"] == ANCHORED_EXTRACT_PROMPT
    assert call["stage"] == "extraction" and call["model"] == "fixture-model"
    assert call["kwargs"] == {"output_tokens": 4096}
    assert "not proof of clinical entailment" in extractor.pop_warnings()[0].message
    assert "do NOT prove clinical entailment" in ANCHORED_EXTRACT_PROMPT


def test_partial_chunk_never_exposes_outside_text_and_uses_full_source_coordinates():
    text = "SECRET BEFORE\nPartial αβ sentence.\n\nNext γδ sentence.\nSECRET AFTER"
    doc = SourceDocument.from_text("trial", text)
    start, end = text.index("Partial") + 2, text.index("SECRET AFTER") - 1
    payload, catalog = prepare_anchored_input(doc, start, end)
    assert "".join(row["text"] for row in payload["sources"]) == text[start:end]
    assert "SECRET" not in render_payload(payload)
    assert all(start <= row["start"] < row["end"] <= end for row in catalog.values())
    assert all(text[row["start"]:row["end"]] == row["quote"] for row in catalog.values())
    assert all(set(row) == {"id", "text"} for row in payload["sources"])


def test_repeated_unicode_sentences_map_all_fields_to_correct_global_occurrences():
    text = SENTENCE + "\r\n" + SENTENCE
    provider = AnchoredProvider(answer_with_reported_sentence, {"extraction_chunk_tokens": tokens(SENTENCE)})
    extractor, facts = run(provider, text)
    assert len(provider.calls) == len(extractor.records) == 2
    assert facts.entities and facts.relations
    for ordinal, record in enumerate(extractor.records):
        assert record == ground_finding(text, "trial", expected_finding(ordinal))
        assert record["source_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert record["citation"]["start"] == ordinal * (len(SENTENCE) + 2)
        for role in ("intervention", "comparator", "outcome"):
            assert record[role]["source"]["occurrence"] == ordinal
        assert record["qualifiers"][0]["source"]["occurrence"] == ordinal
    assert extractor.records[0]["id"] != extractor.records[1]["id"]
    assert [warning.code for warning in extractor.pop_warnings()] == [
        "chunked_extraction", "source_id_extraction",
    ]


def test_partial_overlapping_quotes_get_deterministic_overlapping_full_source_ordinal():
    text = "🙂 banana banana"
    doc = SourceDocument.from_text("trial", text)
    start = text.rfind("banana") + 3
    _, catalog = prepare_anchored_input(doc, start, start + 3)
    source_id = next(iter(catalog))
    record = ground_anchored_finding(doc, catalog, anchored(source_id))
    assert record == ground_finding(text, "trial", expected_finding(3, "ana"))
    assert record["citation"]["start"] == start
    assert record["intervention"]["source"]["occurrence"] == 3


@pytest.mark.parametrize("field", [
    "intervention", "comparator", "outcome", "finding", "qualifier",
])
def test_unknown_source_id_in_any_field_fails_hard_without_matching_guess(field):
    doc = SourceDocument.from_text("trial", SENTENCE)
    _, catalog = prepare_anchored_input(doc, 0, len(doc.text))
    item = anchored(next(iter(catalog))).model_dump()
    if field == "finding":
        item["source_id"] = "invented"
    elif field == "qualifier":
        item["qualifiers"][0]["source_id"] = "invented"
    else:
        item[field]["source_id"] = "invented"
    with pytest.raises(ValueError, match="unknown source ID"):
        ground_anchored_finding(doc, catalog, AnchoredFinding.model_validate(item))


def test_id_known_in_other_chunk_cannot_be_used_outside_supplied_context():
    text = SENTENCE + "\nOther source sentence."
    doc = SourceDocument.from_text("trial", text)
    _, full_catalog = prepare_anchored_input(doc, 0, len(text))
    outside = next(key for key, value in full_catalog.items() if value["quote"] == "Other source sentence.")
    _, chunk_catalog = prepare_anchored_input(doc, 0, len(SENTENCE))
    assert outside not in chunk_catalog
    with pytest.raises(ValueError, match="unknown source ID"):
        ground_anchored_finding(doc, chunk_catalog, anchored(outside))


@pytest.mark.parametrize("changes", [
    {"docid": "other"}, {"quote": "fuzzy unsupported quote"}, {"start": 1},
    {"end": 999}, {"start": True}, {"quote": " "},
])
def test_invalid_catalog_cannot_generate_source_coordinates(changes):
    doc = SourceDocument.from_text("trial", SENTENCE)
    _, catalog = prepare_anchored_input(doc, 0, len(doc.text))
    source_id = next(iter(catalog))
    invalid = deepcopy(catalog)
    invalid[source_id].update(changes)
    with pytest.raises(ValueError):
        ground_anchored_finding(doc, invalid, anchored(source_id))


def test_same_id_can_support_all_fields_without_changing_contract_identity():
    doc = SourceDocument.from_text("trial", SENTENCE)
    payload, catalog = prepare_anchored_input(doc, 0, len(doc.text))
    source_id = payload["sources"][0]["id"]
    item = anchored(source_id)
    original = item.model_dump()
    record = ground_anchored_finding(doc, catalog, item)
    assert record == ground_finding(doc.text, doc.docid, expected_finding())
    assert item.model_dump() == original
    assert "alignment_warnings" not in record


def test_display_padding_does_not_become_canonical_citation_text():
    text = " \t" + SENTENCE + "\r\n "
    doc = SourceDocument.from_text("trial", text)
    payload, catalog = prepare_anchored_input(doc, 0, len(text))
    source = payload["sources"][0]
    assert source["text"] == text
    record = ground_anchored_finding(doc, catalog, anchored(source["id"]))
    assert record["citation"]["quote"] == SENTENCE
    assert record["citation"]["start"] == 2
    assert record == ground_finding(text, "trial", expected_finding())


def test_chunk_source_payloads_cover_exact_provided_ranges_and_deduplicate_after_all_calls():
    lines = [
        "Engineering introduction has several filler words providing source scope.",
        SENTENCE,
        "Engineering conclusion has several filler words providing source scope.",
    ]
    text = "\n".join(lines)
    limit = max(tokens("\n".join(lines[:2])), tokens("\n".join(lines[1:])))
    doc = SourceDocument.from_text("trial", text)
    partitions = chunks("trial", doc, limit, 1)
    provider = AnchoredProvider(answer_with_reported_sentence, {
        "extraction_chunk_tokens": limit, "extraction_output_tokens": 1024,
    })
    extractor, _ = run(provider, text)
    assert len(provider.calls) == len(partitions) == 2
    assert extractor.records == [ground_finding(text, "trial", expected_finding())]
    ids = []
    for call, part in zip(provider.calls, partitions, strict=True):
        assert set(call["payload"]) == {"docid", "sources"}
        assert "".join(row["text"] for row in call["payload"]["sources"]) == part["text"]
        assert call["kwargs"] == {"output_tokens": 1024}
        ids.append(next(row["id"] for row in call["payload"]["sources"] if SENTENCE in row["text"]))
    assert ids[0] == ids[1]
    assert sum(call["usage"]["prompt_tokens"] for call in provider.calls) == 200
    assert sum(call["usage"]["completion_tokens"] for call in provider.calls) == 50
    assert sum(call["cost_usd"] for call in provider.calls) == 1.0


@pytest.mark.parametrize("failure", ["unknown_id", "transport"])
def test_any_anchored_chunk_failure_discards_all_records_without_extra_passes(failure):
    def respond(call, index):
        if index == 1:
            if failure == "transport":
                call.update(usage=None, cost_usd=None)
                raise ModelAccessError("mock transport failure")
            return AnchoredBatch(findings=[anchored("invented")])
        return answer_with_reported_sentence(call, index)

    provider = AnchoredProvider(respond, {"extraction_chunk_tokens": tokens(SENTENCE)})
    extractor = ClinicalExtractor(provider, "fixture-model", "trial")
    with pytest.raises(ValueError if failure == "unknown_id" else ModelAccessError):
        asyncio.run(extractor.extract(SimpleNamespace(text="\n".join([SENTENCE] * 3))))
    assert len(provider.calls) == 2
    assert extractor.records == [] and not extractor.completed and extractor.pop_warnings() == []
    assert extractor.seconds >= 0


def test_anchored_elapsed_seconds_include_every_sequential_call(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(extraction.time, "perf_counter", lambda: clock[0])

    def respond(call, index):
        clock[0] += 3.0
        return answer_with_reported_sentence(call, index)

    provider = AnchoredProvider(respond, {"extraction_chunk_tokens": tokens(SENTENCE)})
    extractor, _ = run(provider, SENTENCE + "\n" + SENTENCE)
    assert len(provider.calls) == 2 and extractor.seconds == 6.0


@pytest.mark.parametrize("explicit_quotes", [False, True])
def test_legacy_default_or_explicit_quotes_keep_old_schema_payload_and_mock_signature(explicit_quotes):
    class LegacyProvider:
        def __init__(self):
            self.calls = []
            self.config = {"extraction_citations": "quotes"} if explicit_quotes else {}

        def json(self, model, system, user, schema, stage):
            self.calls.append((system, json.loads(user), schema, stage))
            return FindingBatch(findings=[expected_finding()])

    provider = LegacyProvider()
    extractor, _ = run(provider, SENTENCE)
    assert provider.calls == [(
        EXTRACT_PROMPT, {"docid": "trial", "article": SENTENCE}, FindingBatch, "extraction",
    )]
    assert extractor.records == [ground_finding(SENTENCE, "trial", expected_finding())]
    assert extractor.pop_warnings() == []


def test_whitespace_only_source_is_preserved_without_a_citable_id():
    text = " \t\r\n"
    provider = AnchoredProvider(lambda *_: AnchoredBatch(findings=[]))
    extractor, _ = run(provider, text)
    assert provider.calls[0]["payload"]["sources"] == [{"id": None, "text": text}]
    assert extractor.completed and extractor.records == []


@pytest.mark.parametrize("changes", [
    {"source_id": None}, {"source_id": 3}, {"reported_direction": "benefit"},
    {"intervention": {"name": "Álpha", "source_id": "s_1", "quote": SENTENCE}},
    {"qualifiers": [{"kind": "invented", "value": "x", "source_id": "s_1"}]},
])
def test_anchored_schema_is_strict_and_does_not_accept_quote_copy_fields(changes):
    with pytest.raises(ValidationError):
        AnchoredFinding.model_validate({**anchored("s_1").model_dump(), **changes})


def test_unknown_mode_is_rejected_before_model_request():
    provider = AnchoredProvider(lambda *_: AnchoredBatch(findings=[]), {"extraction_citations": "guess"})
    extractor = ClinicalExtractor(provider, "fixture-model", "trial")
    with pytest.raises(ValueError, match="extraction_citations"):
        asyncio.run(extractor.extract(SimpleNamespace(text=SENTENCE)))
    assert not provider.calls and not extractor.completed and extractor.records == []
