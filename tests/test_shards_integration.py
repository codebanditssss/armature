import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import pytest

from armature import data, local, runner
from armature.anchored_extraction import AnchoredBatch, AnchoredFinding, AnchoredRole
from armature.citation_packets import SourceAnswer
from armature.execution_shards import merge_shards
from armature.retrieval import RerankResult


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("ARMATURE_INTEGRATION") != "1",
        reason="explicit real-HydraDB opt-in; model responses remain synthetic",
    ),
]


def test_genuine_graph_local_shards_merge_and_replay_all_controls(monkeypatch, tmp_path):
    dataset = tmp_path / "evidence_inference"
    (dataset / "docs").mkdir(parents=True)
    rows = []
    for index, comparator in enumerate(("Beta", "Gamma")):
        docid = f"shard-synthetic-source-{index}"
        text = (
            f"SYNTHETIC ENGINEERING FIXTURE {index}; not a clinical study.\n"
            "Alpha compared with Beta significantly decreased score at week 2.\n"
            "Alpha compared with Gamma showed no significant difference in score at week 2.\n"
        )
        (dataset / "docs" / docid).write_text(text)
        document = data.SourceDocument.from_text(docid, text)
        sentence = 1 if comparator == "Beta" else 2
        start, end = document.sentence_token_spans[sentence]
        rows.append(dict(
            annotation_id=f"shard-synthetic-case-{index}",
            query=f"Alpha | {comparator} | score", docids=[docid],
            classification="significantly decreased" if comparator == "Beta" else "no significant difference",
            evidences=[[dict(
                docid=docid, start_token=start, end_token=end,
                start_sentence=sentence, end_sentence=sentence + 1,
                text=document.quote(start, end),
            )]],
        ))
    (dataset / "val.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(data, "ensure_dataset", lambda _: dataset)
    providers = []

    class SyntheticLocalProvider:
        def __init__(self, config, log):
            self.config, self.log, self.calls = config, log, []
            self.extractions, self.answer_hashes = [], []
            providers.append(self)

        def event(self, model, stage):
            event = dict(
                model=model, stage=stage, request_number=len(self.calls) + 1,
                origin="local", backend="synthetic-test-double",
                usage={"prompt_tokens": 1, "completion_tokens": 1},
                cost_usd=None, external_api_cost_usd=0.0,
                status="ok", seconds=0.0,
            )
            self.calls.append(event)
            runner.append_json(self.log, event)
            return event

        def json(self, model, system, user, schema, stage, **kwargs):
            payload = json.loads(user)
            event = self.event(model, stage)
            if stage == "extraction":
                assert schema is AnchoredBatch
                assert system == runner.ANCHORED_EXTRACT_PROMPT
                assert set(payload) == {"docid", "sources"}
                self.extractions.append(payload["docid"])
                findings = []
                for comparator in ("Beta", "Gamma"):
                    source_id = next(
                        source["id"] for source in payload["sources"]
                        if source["id"] and f"Alpha compared with {comparator}" in source["text"]
                    )
                    findings.append(AnchoredFinding(
                        intervention=AnchoredRole(name="Alpha", source_id=source_id),
                        comparator=AnchoredRole(name=comparator, source_id=source_id),
                        outcome=AnchoredRole(name="score", source_id=source_id),
                        reported_direction=(
                            "significantly decreased" if comparator == "Beta" else "no significant difference"
                        ),
                        source_id=source_id,
                    ))
                result = AnchoredBatch(findings=findings)
            elif stage == "reranking":
                assert schema is RerankResult
                result = RerankResult(ordered_ids=[candidate["id"] for candidate in payload["candidates"]])
            else:
                assert stage == "answer" and schema is SourceAnswer
                assert system == runner.SOURCE_ANSWER_PROMPT
                assert "classification" not in payload
                self.answer_hashes.append(hashlib.sha256(user.encode()).hexdigest())
                comparator = payload["query"].split(" | ")[1]
                source_id = next(
                    source["id"] for source in payload["sources"]
                    if source["id"] and f"Alpha compared with {comparator}" in source["text"]
                )
                result = SourceAnswer(
                    classification=(
                        "significantly decreased" if comparator == "Beta" else "no significant difference"
                    ),
                    source_ids=[source_id], rationale="Synthetic orchestration fixture, not model inference.",
                )
            runner.append_json(self.log.with_name("responses.jsonl"), {
                "stage": stage, "model": model, "request_number": event["request_number"],
                "origin": "local", "finish_reason": "stop", "content": result.model_dump_json(),
            })
            return result

        def embed(self, texts, stage):
            vectors = []
            for text in texts:
                self.event(self.config["embedding_model"], stage)
                vectors.append([float(term in text.casefold()) for term in ("alpha", "beta", "gamma", "score")])
            return vectors

    monkeypatch.setattr(local, "LocalProvider", SyntheticLocalProvider)
    pins = tmp_path / "synthetic-model-pins.json"
    pins.write_text(json.dumps({"kind": "offline model doubles; genuine graph/database integration"}))
    config = json.loads(Path("configs/pilot.json").read_text())
    config.update(
        provider="local", limit=2,
        arms=["dense", "hybrid", "full", "flat", "flat_roles", "graph"],
        answer_model="synthetic-chat", extraction_model="synthetic-chat",
        rerank_model="synthetic-chat", embedding_model="synthetic-embedding",
        model_revision_evidence="Explicit synthetic doubles; no semantic model is contacted",
        pricing_evidence="Local test doubles; zero external API spend; not a benchmark",
        local_model_pins=str(pins), max_spend_usd=0,
        citation_style="source_ids", classification_metric="label_and_grounded",
        require_role_control_byte_parity=True,
        extraction_citations="source_ids", extraction_chunk_tokens=1500,
        extraction_overlap_sentences=1, extraction_output_tokens=4096,
    )
    config_path, pilot = tmp_path / "config.json", tmp_path / "pilot.json"
    config_path.write_text(json.dumps(config))
    shards, namespaces = [], []
    for index in range(2):
        output = tmp_path / f"shard-{index}"
        asyncio.run(runner.evaluate(
            config_path, dataset, pilot, output, shard_index=index, shard_count=2,
        ))
        shards.append(output)
        assert not (output / "summary.json").exists()
        with pytest.raises(ValueError, match="cannot produce comparative scores"):
            runner.score_run(dataset, pilot, output)
        assert not (output / "summary.json").exists()
        extraction = [json.loads(line) for line in (output / "extraction.jsonl").read_text().splitlines()]
        assert len(extraction) == 1 and extraction[0]["question_blind"] is True
        assert len(extraction[0]["records"]) == 2
        assert extraction[0]["insert"]["relations"] == 8
        namespaces.append(extraction[0]["namespace"])
        catalogs = [json.loads(line) for line in (output / "citation-catalogs.jsonl").read_text().splitlines()]
        hashes = {row["arm"]: row["model_payload_sha256"] for row in catalogs}
        assert set(hashes) == runner.ARMS
        assert hashes["graph"] == hashes["flat_roles"]
        assert [row["model_payload_sha256"] for row in catalogs] == providers[-1].answer_hashes
        contexts = [json.loads(line) for line in (output / "contexts.jsonl").read_text().splitlines()]
        assert next(row["paths"] for row in contexts if row["arm"] == "graph")
        assert len(providers[-1].extractions) == 1
    assert len(namespaces) == len(set(namespaces)) == 2
    assert len(providers) == 2
    original_call_counts = [len(provider.calls) for provider in providers]
    merged = tmp_path / "merged"
    summary = merge_shards(dataset, pilot, shards, merged)
    assert summary["denominator"] == 2
    predictions = [json.loads(line) for line in (merged / "predictions.jsonl").read_text().splitlines()]
    assert len(predictions) == 12
    assert Counter((row["annotation_id"], row["arm"]) for row in predictions) == Counter(
        (case["annotation_id"], arm) for case in rows for arm in config["arms"]
    )
    assert all(row["status"] == "ok" for row in predictions), predictions
    for metrics in summary["arms"].values():
        assert metrics["classification"]["accuracy"] == 1
        assert metrics["grounded_classification"]["accuracy"] == 1
    assert summary["observed_run_usage"]["requests"] == sum(original_call_counts)
    assert summary["observed_run_usage"]["external_api_cost_usd"] == 0
    assert runner.score_run(dataset, pilot, merged) == summary
    assert [len(provider.calls) for provider in providers] == original_call_counts
    assert len(providers) == 2
    assert all(not (output / "summary.json").exists() for output in shards)
