import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from armature import extraction
from armature.contracts import Finding, FindingBatch, NamedRole, Occurrence, Qualifier, ground_finding
from armature.data import SourceDocument
from armature.extraction import CHUNK_EXTRACT_PROMPT, ClinicalExtractor, EXTRACT_PROMPT
from armature.provider import BudgetExhausted, ModelAccessError, tokens
from armature.retrieval import chunks


SENTENCE = "Álpha versus Béta decreased score at week 2."


def finding(ordinal=0):
    return Finding(
        intervention=NamedRole(name="Álpha", source=Occurrence(quote="Álpha", occurrence=ordinal)),
        comparator=NamedRole(name="Béta", source=Occurrence(quote="Béta", occurrence=ordinal)),
        outcome=NamedRole(name="score", source=Occurrence(quote="score", occurrence=ordinal)),
        reported_direction="significantly decreased",
        source=Occurrence(quote=SENTENCE, occurrence=ordinal),
        qualifiers=[Qualifier(
            kind="timepoint", value="week 2", source=Occurrence(quote="week 2", occurrence=ordinal),
        )],
    )


class ScriptedProvider:
    def __init__(self, responses, config=None, on_call=None):
        self.config = {"extraction_chunk_tokens": tokens(SENTENCE), **(config or {})}
        self.responses = list(responses)
        self.calls = []
        self.on_call = on_call

    def json(self, model, system, user, schema, stage, **kwargs):
        call = {
            "model": model, "system": system, "payload": json.loads(user),
            "schema": schema, "stage": stage, "kwargs": kwargs,
            "usage": {"prompt_tokens": 100, "completion_tokens": 25}, "cost_usd": 0.5,
        }
        self.calls.append(call)
        if self.on_call:
            self.on_call(call)
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            call.update(usage=None, cost_usd=None)
            raise result
        return result


def batch(*items):
    return FindingBatch(findings=list(items))


def run(provider, text):
    extractor = ClinicalExtractor(provider, "model-fixture", "trial")
    facts = asyncio.run(extractor.extract(SimpleNamespace(text=text)))
    return extractor, facts


def parts(text, limit, overlap=1):
    return chunks("trial", SourceDocument.from_text("trial", text), limit, overlap)


def test_repeated_unicode_chunk_quotes_translate_every_source_to_global_ordinals():
    text = SENTENCE + "\r\n" + SENTENCE
    original = finding()
    provider = ScriptedProvider([batch(original), batch(original)])
    extractor, facts = run(provider, text)
    assert len(provider.calls) == len(extractor.records) == 2
    assert extractor.completed and facts.entities and facts.relations
    for index, record in enumerate(extractor.records):
        expected = ground_finding(text, "trial", finding(index))
        assert record == expected
        assert record["source_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert record["source"]["occurrence"] == index
        for role in ("intervention", "comparator", "outcome"):
            assert record[role]["source"]["occurrence"] == index
            citation = record[role]["citation"]
            assert text[citation["start"]:citation["end"]] == citation["quote"]
        assert record["qualifiers"][0]["source"]["occurrence"] == index
    assert extractor.records[1]["citation"]["start"] == len(SENTENCE) + 2
    assert extractor.records[0]["id"] != extractor.records[1]["id"]
    assert original == finding()


def test_global_ordinals_count_overlapping_quote_matches_not_nonoverlapping_counts():
    sentence = "banana marker."
    text = "🧪\n" + sentence + "\n" + sentence
    item = Finding(
        intervention=NamedRole(name="ana", source=Occurrence(quote="ana", occurrence=1)),
        comparator=NamedRole(name="marker", source=Occurrence(quote="marker")),
        outcome=NamedRole(name="banana", source=Occurrence(quote="banana")),
        reported_direction="not established", source=Occurrence(quote=sentence),
    )
    limit = tokens(sentence)
    partitions = parts(text, limit)
    responses = [batch(item) if sentence in part["text"] else batch() for part in partitions]
    extractor, _ = run(ScriptedProvider(responses, {"extraction_chunk_tokens": limit}), text)
    assert len(extractor.records) == 2
    for record in extractor.records:
        source_start = record["citation"]["start"]
        expected_occurrence = 1 if source_start == text.index(sentence) else 3
        assert record["intervention"]["source"]["occurrence"] == expected_occurrence
        assert record["intervention"]["citation"]["start"] == source_start + 3


@pytest.mark.parametrize("overlap", [1, 2])
def test_chunk_payloads_are_source_only_and_all_calls_use_explicit_output_budget(overlap):
    text = "\n".join(f"Engineering source sentence {index} has no labeled gold response." for index in range(6))
    limit = tokens("\n".join(text.splitlines()[:3]))
    partitions = parts(text, limit, overlap)
    provider = ScriptedProvider([batch() for _ in partitions], {
        "extraction_chunk_tokens": limit, "extraction_overlap_sentences": overlap,
        "extraction_output_tokens": 2048,
        "query": "FORBIDDEN_QUERY", "gold": "FORBIDDEN_GOLD", "prior_answer": "FORBIDDEN_PRIOR",
    })
    extractor, _ = run(provider, text)
    assert len(provider.calls) == len(partitions) > 1
    for call, part in zip(provider.calls, partitions, strict=True):
        assert call["payload"] == {"docid": "trial", "article": part["text"]}
        assert text[part["start"]:part["end"]] == call["payload"]["article"]
        assert all(value not in json.dumps(call["payload"])
                   for value in ("FORBIDDEN_QUERY", "FORBIDDEN_GOLD", "FORBIDDEN_PRIOR"))
        assert call["system"] == CHUNK_EXTRACT_PROMPT
        assert call["model"] == "model-fixture" and call["schema"] is FindingBatch
        assert call["stage"] == "extraction" and call["kwargs"] == {"output_tokens": 2048}
        assert tokens(part["text"]) <= limit
    warnings = extractor.pop_warnings()
    assert len(warnings) == 1 and warnings[0].code == "chunked_extraction"
    assert str(len(partitions)) in warnings[0].message
    assert "miss comparisons or qualifiers spanning chunks" in warnings[0].message


def overlap_fixture():
    lines = [
        "Engineering introduction has several filler words providing source scope.",
        SENTENCE,
        "Engineering conclusion has several filler words providing source scope.",
    ]
    text = "\n".join(lines)
    limit = max(tokens("\n".join(lines[:2])), tokens("\n".join(lines[1:])))
    assert tokens(text) > limit
    partitions = parts(text, limit)
    assert len(partitions) == 2 and all(SENTENCE in part["text"] for part in partitions)
    return text, limit


def test_overlap_deduplicates_only_identical_full_source_record_ids():
    text, limit = overlap_fixture()
    provider = ScriptedProvider([batch(finding()), batch(finding())], {"extraction_chunk_tokens": limit})
    extractor, _ = run(provider, text)
    assert len(provider.calls) == 2
    assert extractor.records == [ground_finding(text, "trial", finding())]


def test_unique_local_ordinal_warnings_survive_global_ambiguity_without_affecting_identity():
    text = SENTENCE + "\n" + SENTENCE
    provider = ScriptedProvider([batch(finding(99)), batch(finding(99))])
    extractor, _ = run(provider, text)
    assert len(extractor.records) == 2
    for index, record in enumerate(extractor.records):
        expected = ground_finding(text, "trial", finding(index))
        assert {key: value for key, value in record.items() if key != "alignment_warnings"} == expected
        assert len(record["alignment_warnings"]) == 5
        for warning in record["alignment_warnings"]:
            assert warning["scope"] == "chunk" and warning["supplied_occurrence"] == 99
            assert warning["resolved_occurrence"] == 0 and warning["full_source_occurrence"] == index
            assert warning["chunk_start"] == record["citation"]["start"]
    warnings = extractor.pop_warnings()
    assert [warning.code for warning in warnings] == [
        "unique_quote_ordinal_normalized", "chunked_extraction",
    ]
    assert "10 supplied ordinals" in warnings[0].message


def test_overlap_dedup_retains_distinct_chunk_alignment_warnings():
    text, limit = overlap_fixture()
    provider = ScriptedProvider([batch(finding(99)), batch(finding(99))], {"extraction_chunk_tokens": limit})
    extractor, _ = run(provider, text)
    record = extractor.records[0]
    assert record["id"] == ground_finding(text, "trial", finding())["id"]
    assert len(record["alignment_warnings"]) == 10
    assert len({warning["chunk_start"] for warning in record["alignment_warnings"]}) == 2


@pytest.mark.parametrize("has_config", [False, True])
def test_feature_off_preserves_single_whole_article_call_and_existing_mock_signature(has_config):
    class WholeProvider:
        def __init__(self):
            self.calls = []
            if has_config:
                self.config = {"extraction_chunk_tokens": 0, "extraction_output_tokens": -1}

        def json(self, model, system, user, schema, stage):
            self.calls.append((model, system, json.loads(user), schema, stage))
            return batch(finding())

    provider = WholeProvider()
    extractor, _ = run(provider, SENTENCE)
    assert provider.calls == [(
        "model-fixture", EXTRACT_PROMPT, {"docid": "trial", "article": SENTENCE},
        FindingBatch, "extraction",
    )]
    assert extractor.records == [ground_finding(SENTENCE, "trial", finding())]
    assert extractor.pop_warnings() == []


def test_default_chunk_output_budget_and_full_call_costs_are_not_amortized(monkeypatch):
    text = "\n".join([SENTENCE] * 3)
    clock = [100.0]

    def advance(_):
        clock[0] += 2.5

    monkeypatch.setattr(extraction.time, "perf_counter", lambda: clock[0])
    provider = ScriptedProvider([batch(finding()) for _ in range(3)], on_call=advance)
    extractor, _ = run(provider, text)
    assert len(provider.calls) == 3
    assert all(call["kwargs"] == {"output_tokens": 4096} for call in provider.calls)
    assert sum(call["usage"]["prompt_tokens"] for call in provider.calls) == 300
    assert sum(call["usage"]["completion_tokens"] for call in provider.calls) == 75
    assert sum(call["cost_usd"] for call in provider.calls) == 1.5
    assert extractor.seconds == 7.5


@pytest.mark.parametrize("error", [
    ModelAccessError("fixture upstream failure"),
    BudgetExhausted("fixture request cap"),
])
def test_any_chunk_request_failure_propagates_without_partial_success(error):
    text = "\n".join([SENTENCE] * 3)
    provider = ScriptedProvider([batch(finding()), error, batch(finding())])
    extractor = ClinicalExtractor(provider, "model-fixture", "trial")
    with pytest.raises(type(error), match=str(error)):
        asyncio.run(extractor.extract(SimpleNamespace(text=text)))
    assert not extractor.completed and extractor.records == []
    assert len(provider.calls) == 2 and len(provider.responses) == 1
    assert provider.calls[-1]["usage"] is None and provider.calls[-1]["cost_usd"] is None
    assert extractor.seconds >= 0 and extractor.pop_warnings() == []


def test_chunk_grounding_failure_has_no_fuzzy_or_partial_success_fallback():
    text = "\n".join([SENTENCE] * 3)
    invalid = finding()
    invalid.source.quote = SENTENCE.replace("decreased", "increased")
    provider = ScriptedProvider([batch(finding()), batch(invalid), batch(finding())])
    extractor = ClinicalExtractor(provider, "model-fixture", "trial")
    with pytest.raises(ValueError, match="absent"):
        asyncio.run(extractor.extract(SimpleNamespace(text=text)))
    assert not extractor.completed and extractor.records == []
    assert len(provider.calls) == 2 and len(provider.responses) == 1


def test_ambiguous_local_invalid_ordinal_is_not_repaired_using_full_source():
    text = SENTENCE + "\n" + SENTENCE
    provider = ScriptedProvider([batch(finding(99))], {"extraction_chunk_tokens": tokens(text)})
    extractor = ClinicalExtractor(provider, "model-fixture", "trial")
    with pytest.raises(ValueError, match="absent"):
        asyncio.run(extractor.extract(SimpleNamespace(text=text)))
    assert len(provider.calls) == 1 and not extractor.completed and extractor.records == []


def test_reusing_extractor_after_failure_does_not_publish_stale_successful_records():
    provider = ScriptedProvider([batch(finding()), ModelAccessError("fixture failure")])
    extractor = ClinicalExtractor(provider, "model-fixture", "trial")
    asyncio.run(extractor.extract(SimpleNamespace(text=SENTENCE)))
    assert extractor.completed and extractor.records
    with pytest.raises(ModelAccessError):
        asyncio.run(extractor.extract(SimpleNamespace(text=SENTENCE)))
    assert extractor.records == [] and not extractor.completed and extractor.pop_warnings() == []


@pytest.mark.parametrize("changes", [
    {"extraction_chunk_tokens": -1}, {"extraction_chunk_tokens": True},
    {"extraction_chunk_tokens": 1.5}, {"extraction_overlap_sentences": 0},
    {"extraction_overlap_sentences": 3}, {"extraction_overlap_sentences": True},
    {"extraction_output_tokens": 0}, {"extraction_output_tokens": 1.5},
])
def test_invalid_chunk_settings_fail_before_any_model_request(changes):
    provider = ScriptedProvider([], changes)
    extractor = ClinicalExtractor(provider, "model-fixture", "trial")
    with pytest.raises(ValueError):
        asyncio.run(extractor.extract(SimpleNamespace(text=SENTENCE)))
    assert not provider.calls and not extractor.completed and extractor.records == []
