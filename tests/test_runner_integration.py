import asyncio
import json
import os
from pathlib import Path

import pytest

from armature.contracts import Answer, Citation, FindingBatch
from armature.retrieval import RerankResult
from armature import runner
from test_contracts_retrieval import TEXT, finding
from armature.extraction import ClinicalExtractor
from armature.graph import ClinicalGraph
from uuid import uuid4


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("ARMATURE_INTEGRATION") != "1", reason="explicit real-DB opt-in")
def test_fresh_runner_and_score_replay_use_all_controls_without_semantic_claim(monkeypatch, tmp_path):
    from armature import data
    dataset = tmp_path / "evidence_inference"
    (dataset / "docs").mkdir(parents=True)
    (dataset / "docs" / "synthetic").write_text(TEXT)
    source = data.SourceDocument.from_text("synthetic", TEXT)
    quoted = finding().source.quote
    lo, hi = TEXT.index(quoted), TEXT.index(quoted) + len(quoted)
    tlo, thi = source.char_to_token_span(lo, hi)
    row = dict(
        annotation_id="synthetic-not-benchmark", query="Alpha | Beta | score",
        docids=["synthetic"], classification="significantly decreased",
        evidences=[[dict(docid="synthetic", start_token=tlo, end_token=thi,
                         start_sentence=0, end_sentence=1, text=quoted)]],
    )
    (dataset / "val.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(data, "ensure_dataset", lambda cache: dataset)
    providers = []
    class FixtureProvider:
        def __init__(self, config, log):
            self.config, self.log, self.calls = config, log, []
            self.extract_calls = 0
            providers.append(self)
        def event(self, stage):
            event = dict(stage=stage, usage={"prompt_tokens": 1, "completion_tokens": 1},
                         cost_usd=0.0, status="synthetic-test-double", seconds=0.0)
            self.calls.append(event)
            runner.append_json(self.log, event)
        def json(self, model, system, user, schema, stage, **kwargs):
            self.event(stage)
            payload = json.loads(user)
            if stage == "extraction":
                self.extract_calls += 1
                assert set(payload) == {"docid", "article"}
                assert schema is FindingBatch
                return FindingBatch(findings=[finding("Beta"), finding("Gamma")])
            if stage == "reranking":
                assert schema is RerankResult
                return RerankResult(ordered_ids=[item["id"] for item in payload["candidates"]])
            assert stage == "answer" and schema is Answer
            assert system == runner.ANSWER_PROMPT
            assert kwargs["output_tokens"] == 1200
            assert "classification" not in payload
            return Answer(
                classification="significantly decreased", rationale="Synthetic test only.",
                citations=[Citation(docid="synthetic", start=lo, end=hi, quote=quoted)],
            )
        def embed(self, texts, stage):
            self.event(stage)
            return [[float(term in text.casefold()) for term in ("alpha", "beta", "gamma", "score")]
                    for text in texts]
    monkeypatch.setattr(runner, "Provider", FixtureProvider)
    config = json.loads(Path("configs/pilot.json").read_text())
    config.update(
        limit=1, answer_model="fixture-chat", extraction_model="fixture-chat",
        rerank_model="fixture-chat", embedding_model="fixture-embedding",
        model_revision_evidence="Not a model: explicit offline orchestration fixture",
        pricing_evidence="No billed inference: explicit offline test double",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    pilot = tmp_path / "pilot.json"
    for name in ("first", "second"):
        out = tmp_path / name
        asyncio.run(runner.evaluate(config_path, dataset, pilot, out))
        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        assert {row["arm"] for row in rows} == runner.ARMS
        assert len(rows) == len(runner.ARMS)
        assert all(row["status"] == "ok" for row in rows), rows
        assert providers[-1].extract_calls == 1
        before = len(providers[-1].calls)
        summary = runner.score_run(dataset, pilot, out)
        assert summary["denominator"] == 1
        assert len(providers[-1].calls) == before
        original = (dataset / "val.jsonl").read_text()
        for field, value in (
            ("classification", "significantly increased"),
            ("query", "Alpha | Gamma | score"),
            ("evidences", []),
        ):
            changed = {**row, field: value}
            (dataset / "val.jsonl").write_text(json.dumps(changed) + "\n")
            with pytest.raises(ValueError, match="Frozen query/gold split bytes changed"):
                runner.score_run(dataset, pilot, out)
            (dataset / "val.jsonl").write_text(original)
    first_extraction = json.loads((tmp_path / "first/extraction.jsonl").read_text())
    second_extraction = json.loads((tmp_path / "second/extraction.jsonl").read_text())
    assert first_extraction["namespace"] != second_extraction["namespace"]
    predictions = tmp_path / "first/predictions.jsonl"
    predictions.write_text(predictions.read_text() + "\n")
    with pytest.raises(ValueError, match="Frozen inference artifacts changed"):
        runner.score_run(dataset, pilot, tmp_path / "first")


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("ARMATURE_INTEGRATION") != "1", reason="explicit real-DB opt-in")
def test_unicode_role_embedding_inputs_are_byte_identical_for_graph_and_flat():
    class FixtureProvider:
        def json(self, *args):
            item = finding()
            item.intervention.name = "  Cafe\u0301  "
            item.comparator.name = " Beta "
            return FindingBatch(findings=[item])
    async def run():
        extractor = ClinicalExtractor(FixtureProvider(), "fixture", "synthetic")
        async with ClinicalGraph("unicode-fixture-" + uuid4().hex, extractor) as graph:
            await graph.insert("synthetic", TEXT)
            actual = await graph.roles(extractor.records)
            expected = runner.ledger_roles(extractor.records)
            assert actual == expected
            assert [row["text"].encode() for row in actual] == [row["text"].encode() for row in expected]
    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("ARMATURE_INTEGRATION") != "1", reason="explicit real-DB opt-in")
def test_persisted_graph_and_flat_record_render_identical_final_model_bytes():
    from armature.data import SourceDocument
    from armature.citation_packets import prepare_packets, render_payload
    from armature.retrieval import render_record
    class FixtureProvider:
        def json(self, *args):
            return FindingBatch(findings=[finding()])
    async def run():
        extractor = ClinicalExtractor(FixtureProvider(), "fixture", "synthetic")
        async with ClinicalGraph("byte-parity-fixture-" + uuid4().hex, extractor) as graph:
            await graph.insert("synthetic", TEXT)
            seeds = [role for role in await graph.roles(extractor.records) if role["kind"] == "HAS_COMPARATOR"]
            persisted, _ = await graph.close_roles(seeds)
            documents = {"synthetic": SourceDocument.from_text("synthetic", TEXT)}
            flat, flat_catalog = prepare_packets([render_record(extractor.records[0])], documents, compact=True)
            native, native_catalog = prepare_packets([render_record(persisted[0])], documents, compact=True)
            assert flat_catalog == native_catalog
            assert render_payload(flat).encode() == render_payload(native).encode()
    asyncio.run(run())
