from copy import deepcopy
from dataclasses import replace
import json

from pydantic import ValidationError
import pytest

from armature import citation_packets
from armature.citation_packets import (
    SourceAnswer, payload_tokens, prepare_packets, render_payload, resolve_answer,
)
from armature.contracts import (
    Answer, Finding, NamedRole, Occurrence, ground_finding, validate_citation,
)
from armature.data import SourceDocument
from armature.provider import tokens


TEXT = " \tAlpha versus Béťa.\r\n\r\n  Score decreased α.\nRepeated quote.\nRepeated quote. \t\n"


def document(text=TEXT, docid="trial"):
    return SourceDocument.from_text(docid, text)


def packet(doc, start=0, end=None):
    end = len(doc.text) if end is None else end
    return dict(docid=doc.docid, start=start, end=end, quote=doc.text[start:end])


def join_refs(record, catalog):
    return "".join(catalog[source_id]["quote"] for source_id in record["source_refs"])


def source_map(payload):
    return {row["id"]: row["text"] for row in payload["sources"]}


def assert_no_source_coordinates(value):
    if isinstance(value, dict):
        assert not {"start", "end", "quote", "occurrence"} & value.keys()
        for child in value.values():
            assert_no_source_coordinates(child)
    elif isinstance(value, list):
        for child in value:
            assert_no_source_coordinates(child)


def test_full_article_keeps_every_character_including_separators():
    doc = document()
    payload, catalog = prepare_packets([packet(doc)], {doc.docid: doc})
    assert join_refs(payload["records"][0], catalog) == TEXT
    assert "".join(row["text"] for row in payload["sources"]) == TEXT
    assert any(citation["quote"].isspace() for citation in catalog.values())
    assert all(set(row) == {"id", "text"} for row in payload["sources"])
    assert all(validate_citation(TEXT, resolve_answer(SourceAnswer(
        classification="abstain", source_ids=[source_id], rationale="fixture",
    ), catalog).citations[0]) for source_id in catalog)
    spans = list(catalog.values())
    assert spans[0]["start"] == 0 and spans[-1]["end"] == len(TEXT)
    assert all(left["end"] == right["start"] for left, right in zip(spans, spans[1:]))
    assert_no_source_coordinates(payload)


@pytest.mark.parametrize("text", [" \t\r\n\n ", "\n", "αβ🙂", "  Unicode e\u0301.\nNext.\t"])
def test_full_document_whitespace_only_or_unicode_is_lossless(text):
    doc = document(text)
    payload, catalog = prepare_packets([packet(doc)], {doc.docid: doc})
    assert join_refs(payload["records"][0], catalog) == text
    assert "".join(row["text"] for row in payload["sources"]) == text


def test_official_sentence_spans_not_punctuation_define_segmentation():
    doc = replace(document("One. Two.\nThree."), sentence_char_spans=((0, 4), (5, 9), (10, 16)))
    payload, catalog = prepare_packets([packet(doc)], {doc.docid: doc})
    assert [row["text"] for row in payload["sources"]] == ["One.", " ", "Two.", "\n", "Three."]
    assert join_refs(payload["records"][0], catalog) == doc.text


def test_partial_ranges_never_expand_to_whole_sentences_or_hidden_documents():
    doc = document("SECRET BEFORE. Visible αβ\n  Visible γδ. SECRET AFTER.")
    hidden = document("ENTIRELY HIDDEN DOCUMENT", "hidden")
    start = doc.text.index("Visible")
    end = doc.text.index("γδ") + 1
    supplied = packet(doc, start + 2, end)
    original = deepcopy(supplied)
    payload, catalog = prepare_packets([supplied], {doc.docid: doc, hidden.docid: hidden})
    assert supplied == original
    assert join_refs(payload["records"][0], catalog) == supplied["quote"]
    rendered = render_payload(payload)
    assert "SECRET" not in rendered and "ENTIRELY HIDDEN" not in rendered
    assert all(start + 2 <= row["start"] < row["end"] <= end for row in catalog.values())
    assert all(row["docid"] == doc.docid for row in catalog.values())


def test_disjoint_ranges_do_not_fill_the_gap_between_them():
    doc = document("First visible.\nHIDDEN MIDDLE.\nLast visible.")
    left_end, right_start = doc.sentence_char_spans[0][1], doc.sentence_char_spans[2][0]
    packets = [packet(doc, 0, left_end), packet(doc, right_start)]
    payload, catalog = prepare_packets(packets, {doc.docid: doc})
    assert "HIDDEN" not in render_payload(payload)
    assert [join_refs(row, catalog) for row in payload["records"]] == [p["quote"] for p in packets]
    assert all(row["end"] <= left_end or row["start"] >= right_start for row in catalog.values())


def test_repeated_quotes_have_distinct_ids_and_exact_occurrence_offsets():
    doc = document("Same quote.\nSame quote.")
    first, second = doc.sentence_char_spans
    payload, catalog = prepare_packets([
        packet(doc, *first), packet(doc, *second),
    ], {doc.docid: doc})
    first_id, second_id = [record["source_refs"][0] for record in payload["records"]]
    assert first_id != second_id
    assert catalog[first_id]["quote"] == catalog[second_id]["quote"]
    answer = resolve_answer(SourceAnswer(
        classification="no significant difference", source_ids=[second_id], rationale="fixture",
    ), catalog)
    assert answer.citations[0].start == second[0]
    assert answer.citations[0].end == second[1]


def test_duplicate_ranges_deduplicate_sources_but_preserve_packet_order():
    doc = document()
    first, second = doc.sentence_char_spans[:2]
    a, b = packet(doc, *first), packet(doc, *second)
    payload, catalog = prepare_packets([b, a, a], {doc.docid: doc})
    assert len(catalog) == len(payload["sources"]) == 2
    assert payload["records"][1] == payload["records"][2]
    assert [join_refs(row, catalog) for row in payload["records"]] == [b["quote"], a["quote"], a["quote"]]
    assert [row["start"] for row in catalog.values()] == sorted(row["start"] for row in catalog.values())


def test_nested_grounded_ledger_preserves_roles_without_duplicate_provenance_quotes():
    text = "Alpha versus Beta decreased score.\nAnother comparison."
    doc = document(text)
    finding = Finding(
        intervention=NamedRole(name="Alpha", source=Occurrence(quote="Alpha")),
        comparator=NamedRole(name="Beta", source=Occurrence(quote="Beta")),
        outcome=NamedRole(name="score", source=Occurrence(quote="score")),
        reported_direction="significantly decreased",
        source=Occurrence(quote="Alpha versus Beta decreased score."),
    )
    record = ground_finding(text, doc.docid, finding)
    record["warning"] = "Extracted draft, not adjudicated."
    original = deepcopy(record)
    payload, catalog = prepare_packets([record], {doc.docid: doc})
    transformed = payload["records"][0]
    assert record == original
    assert transformed["id"] == record["id"]
    assert transformed["reported_direction"] == "significantly decreased"
    assert transformed["warning"] == record["warning"]
    assert "source" not in transformed
    for name in ("intervention", "comparator", "outcome"):
        assert transformed[name]["name"] == record[name]["name"]
        assert "source" not in transformed[name]
        assert join_refs(transformed[name]["citation"], catalog) == record[name]["source"]["quote"]
    assert join_refs(transformed["citation"], catalog) == record["source"]["quote"]
    assert "Another comparison." not in render_payload(payload)
    assert_no_source_coordinates(payload)


def test_finding_citation_and_nested_lists_preserve_record_structure():
    doc = document()
    first, second = doc.sentence_char_spans[:2]
    context = {
        "finding_id": "finding-fixture", "finding_citation": packet(doc, *first),
        "qualifiers": [{"kind": "analysis", "citation": packet(doc, *second)}],
        "metadata": {"flag": True, "optional": None, "score": 0.5},
    }
    payload, catalog = prepare_packets([context], {doc.docid: doc})
    result = payload["records"][0]
    assert result["finding_id"] == "finding-fixture"
    assert result["metadata"] == context["metadata"]
    assert result["qualifiers"][0]["kind"] == "analysis"
    assert join_refs(result["finding_citation"], catalog) == doc.text[slice(*first)]
    assert join_refs(result["qualifiers"][0]["citation"], catalog) == doc.text[slice(*second)]
    assert_no_source_coordinates(payload)


def test_same_full_sentence_has_identical_id_across_full_dense_and_nested_ledger():
    doc = document()
    start, end = doc.sentence_char_spans[1]
    sentence = packet(doc, start, end)
    payloads = [
        prepare_packets(context, {doc.docid: doc})
        for context in (
            [packet(doc)],
            [sentence],
            [{"finding_citation": sentence, "role": {"citation": packet(doc, start, start + 5)}}],
        )
    ]
    ids = [
        next(source_id for source_id, citation in catalog.items() if citation == sentence)
        for _, catalog in payloads
    ]
    assert len(set(ids)) == 1
    assert all(source_map(payload)[ids[0]] == sentence["quote"] for payload, _ in payloads)


def test_overlapping_ranges_keep_each_exact_range_and_only_deduplicate_identical_spans():
    doc = document()
    start, end = doc.sentence_char_spans[0]
    full, part = packet(doc, start, end), packet(doc, start + 2, end - 2)
    payload, catalog = prepare_packets([full, part, full], {doc.docid: doc})
    assert [join_refs(row, catalog) for row in payload["records"]] == [
        full["quote"], part["quote"], full["quote"],
    ]
    assert len(catalog) == 2


def test_catalog_and_source_order_stable_across_input_order_and_documents():
    a, b = document("Same.", "a"), document("Same.", "b")
    left, left_catalog = prepare_packets([packet(b), packet(a)], {"b": b, "a": a})
    right, right_catalog = prepare_packets([packet(a), packet(b)], {"a": a, "b": b})
    assert left["sources"] == right["sources"]
    assert list(left_catalog.items()) == list(right_catalog.items())
    assert len(left_catalog) == 2
    assert [row["docid"] for row in left_catalog.values()] == ["a", "b"]


def test_empty_context_is_allowed_and_resolves_abstention():
    payload, catalog = prepare_packets([], {})
    assert payload == {"sources": [], "records": []} and catalog == {}
    answer = resolve_answer(SourceAnswer(classification="abstain", source_ids=[], rationale="No context"), catalog)
    assert isinstance(answer, Answer) and not answer.citations


@pytest.mark.parametrize("changes", [
    {"docid": "unknown"}, {"docid": 1}, {"start": True}, {"end": 1.0},
    {"start": -1}, {"end": 9999}, {"start": 5, "end": 2},
    {"end": 0}, {"quote": "not the exact source"}, {"quote": None},
])
def test_invalid_source_ranges_rejected(changes):
    doc = document()
    invalid = packet(doc)
    invalid.update(changes)
    with pytest.raises(ValueError):
        prepare_packets([invalid], {doc.docid: doc})


@pytest.mark.parametrize("context", [
    {"docid": "trial", "start": 0, "quote": "Alpha"},
    {"citation": {"quote": "Alpha"}},
    {"citation": {"start": 0, "end": 1}},
    {"name": "No grounding"},
    {"source_refs": ["fabricated"]},
])
def test_incomplete_or_ungrounded_contexts_rejected(context):
    doc = document()
    with pytest.raises(ValueError):
        prepare_packets([context], {doc.docid: doc})


@pytest.mark.parametrize("source", [
    {"quote": "not the citation"}, {"quote": "Alpha", "occurrence": -1},
    {"quote": "Alpha", "occurrence": True}, {"quote": "Alpha", "extra": "unvalidated"},
])
def test_invalid_occurrence_metadata_cannot_bypass_grounding(source):
    doc = document("Alpha")
    with pytest.raises(ValueError):
        prepare_packets([{"citation": packet(doc), "source": source}], {doc.docid: doc})


@pytest.mark.parametrize("spans", [
    ((-1, 3),), ((0, 1000),), ((0, 0),), ((0, 5), (4, 8)),
    ((True, 5),), ((0, 2.5),), ((5, 8), (0, 3)), ((0,),), None,
])
def test_invalid_official_sentence_spans_rejected(spans):
    doc = replace(document(), sentence_char_spans=spans)
    with pytest.raises(ValueError, match="sentence spans"):
        prepare_packets([packet(doc)], {doc.docid: doc})


def test_document_identity_mismatch_rejected():
    doc = document()
    with pytest.raises(ValueError, match="invalid document"):
        prepare_packets([packet(doc)], {doc.docid: replace(doc, docid="other")})


@pytest.mark.parametrize("label", [
    "significantly increased", "significantly decreased", "no significant difference", "abstain",
])
def test_resolve_answer_returns_exact_citations_in_selected_order(label):
    doc = document()
    _, catalog = prepare_packets([packet(doc)], {doc.docid: doc})
    selected = list(catalog)[-2:]
    selected.reverse()
    original = deepcopy(catalog)
    answer = resolve_answer(SourceAnswer(
        classification=label, source_ids=selected, rationale="Evidence-only explanation",
    ), catalog)
    assert answer.classification == label and answer.rationale == "Evidence-only explanation"
    assert [citation.model_dump() for citation in answer.citations] == [catalog[key] for key in selected]
    assert all(validate_citation(doc.text, citation) for citation in answer.citations)
    assert catalog == original


def test_unknown_duplicate_and_empty_nonabstaining_source_ids_rejected():
    doc = document()
    _, catalog = prepare_packets([packet(doc)], {doc.docid: doc})
    source_id = next(iter(catalog))
    for ids, match in [
        (["unknown"], "unknown"), ([source_id, source_id], "Duplicate"), ([], "requires"),
    ]:
        with pytest.raises(ValueError, match=match):
            resolve_answer(SourceAnswer(
                classification="significantly decreased", source_ids=ids, rationale="fixture",
            ), catalog)
    with pytest.raises(ValueError, match="unknown"):
        resolve_answer(SourceAnswer(classification="abstain", source_ids=["unknown"], rationale="fixture"), catalog)


@pytest.mark.parametrize("changes", [
    {"classification": "decreased"}, {"source_ids": "s_123"}, {"source_ids": [1]},
    {"source_ids": ("s_123",)}, {"rationale": 1}, {"citations": []},
])
def test_source_answer_is_strict_and_forbids_unknown_fields(changes):
    with pytest.raises(ValidationError):
        SourceAnswer.model_validate({
            "classification": "abstain", "source_ids": [], "rationale": "fixture", **changes,
        })


def test_render_and_token_helper_count_actual_unicode_payload_including_query_and_records():
    doc = document()
    payload, _ = prepare_packets([packet(doc)], {doc.docid: doc})
    with_query = {"query": "α | β | score", **payload}
    rendered = render_payload(with_query)
    assert "Béťa" in rendered and "\\u" not in rendered
    assert json.loads(rendered) == with_query
    assert payload_tokens(with_query) == tokens(rendered)
    assert payload_tokens(with_query) > tokens(TEXT)


def test_compact_full_article_preserves_text_order_and_removes_redundant_raw_records():
    doc = document()
    original = packet(doc)
    payload, catalog = prepare_packets([original], {doc.docid: doc}, compact=True)
    assert "".join(row["text"] for row in payload["sources"]) == TEXT
    assert payload["records"] == []
    assert all(set(row) == {"id", "text"} for row in payload["sources"])
    assert all(not citation["quote"].isspace() for citation in catalog.values())
    assert len(payload["sources"]) == len(catalog) == len(doc.sentence_char_spans)
    assert all(row["id"] in catalog and not row["text"].isspace() for row in payload["sources"])
    assert all(catalog[row["id"]]["quote"] in row["text"] for row in payload["sources"])
    assert packet(doc) == original
    assert_no_source_coordinates(payload)


def test_compact_nested_records_only_reference_citable_source_units():
    doc = document()
    context = {"finding_id": "fixture", "finding_citation": packet(doc)}
    payload, catalog = prepare_packets([context], {doc.docid: doc}, compact=True)
    record = payload["records"][0]
    assert record["finding_id"] == "fixture"
    assert record["finding_citation"]["source_refs"] == list(catalog)
    assert all(row["id"] is None or row["id"] in catalog for row in payload["sources"])
    answer = resolve_answer(SourceAnswer(
        classification="significantly decreased",
        source_ids=record["finding_citation"]["source_refs"], rationale="Synthetic fixture",
    ), catalog)
    assert all(validate_citation(TEXT, citation) and not citation.quote.isspace()
               for citation in answer.citations)


def test_compact_whitespace_only_article_has_no_citable_ids_but_loses_no_characters():
    doc = document(" \t\n\r\n")
    payload, catalog = prepare_packets([packet(doc)], {doc.docid: doc}, compact=True)
    assert payload == {"sources": [{"id": None, "text": doc.text}], "records": []}
    assert catalog == {}
    with pytest.raises(ValidationError):
        SourceAnswer(classification="abstain", source_ids=[None], rationale="fixture")
    with pytest.raises(ValueError, match="requires"):
        resolve_answer(SourceAnswer(
            classification="significantly decreased", source_ids=[], rationale="fixture",
        ), catalog)


def test_compact_partial_ranges_and_unidentified_whitespace_never_leak_outside_context():
    doc = document("SECRET FIRST\nVisible α.\n\nVisible β.\nSECRET LAST")
    start, end = doc.text.index("Visible"), doc.text.index("SECRET LAST")
    supplied = packet(doc, start + 2, end - 1)
    payload, catalog = prepare_packets([supplied], {doc.docid: doc}, compact=True)
    assert "".join(row["text"] for row in payload["sources"]) == supplied["quote"]
    assert "SECRET" not in render_payload(payload)
    assert all(start + 2 <= row["start"] < row["end"] <= end - 1 for row in catalog.values())


def test_compact_source_only_packets_omit_refs_but_structured_metadata_is_preserved():
    doc = document("Sentence one.\nSentence two.")
    first, second = doc.sentence_char_spans
    raw = packet(doc, *first)
    structured = {"rank": 1, **packet(doc, *second)}
    payload, catalog = prepare_packets([raw, structured], {doc.docid: doc}, compact=True)
    assert len(payload["records"]) == 1
    assert payload["records"][0]["rank"] == 1
    assert join_refs(payload["records"][0], catalog) == structured["quote"]
    assert len(catalog) == 2


def test_compact_ids_are_short_stable_across_arms_and_collision_checked(monkeypatch):
    doc = document()
    start, end = doc.sentence_char_spans[1]
    sentence = packet(doc, start, end)
    full, full_catalog = prepare_packets([packet(doc)], {doc.docid: doc}, compact=True)
    dense, dense_catalog = prepare_packets([sentence], {doc.docid: doc}, compact=True)
    ledger, ledger_catalog = prepare_packets(
        [{"finding_citation": sentence}], {doc.docid: doc}, compact=True,
    )
    expected = next(key for key, value in full_catalog.items() if value == sentence)
    assert len(expected) == 14 and expected.startswith("s_")
    assert expected in dense_catalog and expected in ledger_catalog
    assert full_catalog[expected] == dense_catalog[expected] == ledger_catalog[expected] == sentence
    assert all(sentence["quote"] in source_map(payload)[expected] for payload in (full, dense, ledger))
    monkeypatch.setattr(citation_packets, "digest", lambda _: "0" * 64)
    with pytest.raises(ValueError, match="collision"):
        prepare_packets([packet(doc)], {doc.docid: doc}, compact=True)


def test_compact_payload_reduces_fixture_serialization_without_omitting_source_text():
    doc = document("".join(f"Sentence {index} reports a synthetic comparison.\n" for index in range(100)))
    normal, _ = prepare_packets([packet(doc)], {doc.docid: doc})
    compact, _ = prepare_packets([packet(doc)], {doc.docid: doc}, compact=True)
    assert "".join(row["text"] for row in compact["sources"]) == doc.text
    assert payload_tokens(compact) < payload_tokens(normal)
    assert prepare_packets([packet(doc)], {doc.docid: doc}, compact=False) == prepare_packets(
        [packet(doc)], {doc.docid: doc},
    )


def test_compact_display_padding_is_not_part_of_the_canonical_citation():
    doc = document(" \tFirst sentence.\r\n\r\n Second sentence.\n  ")
    payload, catalog = prepare_packets([packet(doc)], {doc.docid: doc}, compact=True)
    first, second = payload["sources"]
    assert first["text"] == " \tFirst sentence.\r\n\r\n "
    assert second["text"] == "Second sentence.\n  "
    assert catalog[first["id"]]["quote"] == "First sentence."
    assert catalog[second["id"]]["quote"] == "Second sentence."
    answer = resolve_answer(SourceAnswer(
        classification="abstain", source_ids=[first["id"]], rationale="fixture",
    ), catalog)
    assert answer.citations[0].model_dump() == catalog[first["id"]]
    assert answer.citations[0].quote != first["text"]


def test_compact_display_does_not_move_whitespace_across_document_boundaries():
    a, b = document("First. \n", "a"), document(" \tSecond.", "b")
    payload, catalog = prepare_packets([packet(b), packet(a)], {"a": a, "b": b}, compact=True)
    assert [row["text"] for row in payload["sources"]] == [a.text, b.text]
    assert [catalog[row["id"]]["docid"] for row in payload["sources"]] == ["a", "b"]
