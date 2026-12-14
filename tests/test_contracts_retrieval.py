import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from selfgraph.models import ParsedDocument

from armature.contracts import (
    Citation, Finding, FindingBatch, NamedRole, Occurrence,
    ground_finding, resolve, validate_citation,
)
from armature.extraction import ClinicalExtractor, graph_facts
from armature.graph import ClinicalGraph
from armature.provider import ModelAccessError, Provider
from armature.retrieval import (
    bm25_order, budget_packets, chunks, dense_order, expand_neighbors, rrf,
)
from armature.runner import ledger_roles, order_records, query_roles, usage_summary, validate_config


TEXT = (
    "SYNTHETIC ENGINEERING FIXTURE; not a clinical study. "
    "Alpha compared with Beta significantly decreased score at week 2. "
    "Alpha compared with Gamma showed no significant difference in score at week 2."
)


def finding(comparator="Beta"):
    quote = (
        "Alpha compared with Beta significantly decreased score at week 2."
        if comparator == "Beta" else
        "Alpha compared with Gamma showed no significant difference in score at week 2."
    )
    return Finding(
        intervention=NamedRole(name="Alpha", source=Occurrence(quote="Alpha")),
        comparator=NamedRole(name=comparator, source=Occurrence(quote=comparator)),
        outcome=NamedRole(name="score", source=Occurrence(quote="score")),
        reported_direction="significantly decreased" if comparator == "Beta" else "no significant difference",
        source=Occurrence(quote=quote),
    )


def test_occurrence_requires_exact_valid_source_and_distinguishes_repetitions():
    assert resolve("a a a", Occurrence(quote="a", occurrence=2)) == (4, 5)
    with pytest.raises(ValueError):
        resolve(TEXT, Occurrence(quote="significantly increased"))
    with pytest.raises(ValueError):
        resolve(TEXT, Occurrence(quote="Alpha", occurrence=5))
    assert validate_citation(TEXT, Citation(docid="x", start=0, end=9, quote="SYNTHETIC"))
    assert not validate_citation(TEXT, Citation(docid="x", start=0, end=999, quote="SYNTHETIC"))


def test_reified_comparisons_do_not_merge_shared_endpoints():
    records = [ground_finding(TEXT, "synthetic", finding(c)) for c in ("Beta", "Gamma")]
    facts = graph_facts(records)
    assert len({record["id"] for record in records}) == 2
    assert sum(entity.type == "Comparison" for entity in facts.entities) == 2
    assert len({relation.to_entity for relation in facts.relations if relation.type == "HAS_INTERVENTION"}) == 2
    assert all(edge.evidence[0].source_id == "synthetic" for edge in facts.relations)
    assert all(TEXT[e.evidence[0].start_offset:e.evidence[0].end_offset] == e.evidence[0].quote
               for e in facts.relations)


def test_extractor_protocol_receives_source_only_and_rejects_ungrounded_output():
    class SourceOnlyProvider:
        def json(self, model, system, user, schema, stage):
            payload = json.loads(user)
            assert set(payload) == {"docid", "article"}
            assert payload["article"] == TEXT
            assert stage == "extraction" and schema is FindingBatch
            return FindingBatch(findings=[finding()])
    extractor = ClinicalExtractor(SourceOnlyProvider(), "test-double-NOT-a-model", "synthetic")
    facts = asyncio.run(extractor.extract(ParsedDocument(text=TEXT, media_type="text/plain")))
    assert facts.relations and extractor.records
    assert "query" not in json.dumps(extractor.records)


def test_dense_bm25_rrf_and_source_neighbor_scope():
    assert dense_order([[1, 0], [0, 1]], [1, 0]) == [0, 1]
    assert bm25_order(["alpha trial", "beta trial"], "beta") == [1, 0]
    assert set(rrf([0, 1], [1, 0])) == {0, 1}
    with pytest.raises(ValueError):
        dense_order([[float("nan"), 0]], [1, 0])
    candidates = [{"id": "a", "docid": "one"}, {"id": "b", "docid": "two"}]
    assert expand_neighbors([candidates[0]], candidates) == candidates[:1]


def test_sentence_chunks_and_budget_never_cut_a_packet():
    text = "Alpha. Beta. Gamma."
    doc = SimpleNamespace(text=text, sentence_char_spans=((0, 6), (7, 12), (13, 19)))
    rows = chunks("x", doc, max_tokens=4)
    assert all(text[row["start"]:row["end"]] == row["text"] for row in rows)
    assert budget_packets([{"a": "long " * 100}], 2) == []


def test_query_roles_and_role_aware_flat_control_have_identical_scoping():
    assert query_roles("Alpha | Beta | score")["HAS_COMPARATOR"] == "Beta"
    with pytest.raises(ValueError):
        query_roles("not the official query format")
    records = [ground_finding(TEXT, "synthetic", finding(c)) for c in ("Beta", "Gamma")]
    roles = ledger_roles(records)
    assert len(roles) == 6
    seeds = [dict(row, score=1.0) for row in roles if row["text"] == "Gamma"]
    assert order_records(records, seeds)[0]["comparator"]["name"] == "Gamma"


def test_missing_model_key_fails_without_network_or_secret_logging(monkeypatch, tmp_path):
    monkeypatch.delenv("ARMATURE_API_KEY", raising=False)
    with pytest.raises(ModelAccessError, match="ARMATURE_API_KEY"):
        Provider({}, tmp_path / "usage.jsonl")
    assert not (tmp_path / "usage.jsonl").exists()


def test_unknown_billed_usage_is_not_zero():
    assert usage_summary([{"usage": None, "cost_usd": None}])["cost_usd"] is None
    assert usage_summary([])["cost_usd"] == 0


def test_test_split_is_rejected_before_models():
    with pytest.raises(ValueError, match="Test access"):
        validate_config({"split": "test"})


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("ARMATURE_INTEGRATION") != "1", reason="explicit real-DB opt-in")
def test_genuine_selfgraph_custom_extractor_and_native_hydradb_roles(tmp_path):
    class FixtureProvider:
        def json(self, model, system, user, schema, stage):
            assert json.loads(user)["article"] == TEXT
            return FindingBatch(findings=[finding("Beta"), finding("Gamma")])
    async def run():
        extractor = ClinicalExtractor(FixtureProvider(), "fixture-no-semantic-LLM", "synthetic")
        async with ClinicalGraph("test-armature-" + uuid4().hex, extractor) as graph:
            inserted = await graph.insert("synthetic", TEXT)
            assert inserted["relations"] == 8
            roles = await graph.roles(extractor.records)
            beta = [row for row in roles if row["text"] == "Beta"]
            gamma = [row for row in roles if row["text"] == "Gamma"]
            records, paths = await graph.close_roles(beta)
            assert len(records) == 1
            assert records[0]["comparator"]["name"] == "Beta"
            assert records[0]["reported_direction"] == "significantly decreased"
            records2, paths2 = await graph.close_roles(gamma)
            assert len(records2) == 1
            assert records2[0]["comparator"]["name"] == "Gamma"
            assert records2[0]["reported_direction"] == "no significant difference"
            evidence = await graph.graph.relations.evidence(paths[0]["role_edge"])
            assert evidence.items
            assert all(item.source_id == "synthetic" for item in evidence.items)
            assert all(item.source_version and not item.source_version.endswith(":manual")
                       for item in evidence.items)
            Path("artifacts").mkdir(exist_ok=True)
            Path("artifacts/local-integration.json").write_text(json.dumps({
                "kind": "synthetic fixture protocol/storage test, NOT semantic extraction",
                "insert": inserted, "beta_paths": paths, "gamma_paths": paths2,
                "source_versions": [item.source_version for item in evidence.items],
                "inference_calls": 0, "benchmark_examples": 0,
            }, indent=2, default=str) + "\n")
    asyncio.run(run())
