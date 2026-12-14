import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from armature import data, runner
from armature.citation_packets import SourceAnswer
from armature.citation_packets import render_payload
from armature.scoring import validate_citation


def test_label_task_does_not_conflate_citation_failure_with_label_failure():
    rows = [{
        "annotation_id": "x", "status": "failure", "classification": None,
        "model_output": {"classification": "no significant difference"},
        "citations": [{"source_context_valid": False}],
    }]
    converted = runner.label_task_predictions(rows)
    assert converted[0]["status"] == "ok"
    assert converted[0]["classification"] == "no significant difference"
    assert converted[0]["citations"][0]["source_context_valid"] is False
    assert rows[0]["status"] == "failure"


def test_rendering_canonicalizes_graph_persistence_key_order():
    flat = {"sources": [{"id": "s_x", "text": "x"}], "records": [{"role": {"name": "Alpha", "citation": 1}}]}
    graph = json.loads(json.dumps(flat, sort_keys=True))
    assert flat == graph
    assert render_payload(flat).encode() == render_payload(graph).encode()


def test_rejected_source_ids_remain_counted_as_invalid_submissions():
    output = SourceAnswer(
        classification="significantly increased",
        source_ids=["s_missing", "s_missing"], rationale="Synthetic.",
    )
    submissions = runner.source_submissions(output, {})
    assert len(submissions) == 2
    assert [validate_citation(c, {})["reason"] for c in submissions] == [
        "unknown_source_id", "duplicate_source_id",
    ]


def test_full_source_packet_keeps_all_characters_and_matches_rendered_ceiling():
    text = "  Café increases score.\n\nNo effect in subgroup β.\n"
    document = data.SourceDocument.from_text("x", text)
    case = SimpleNamespace(query="Café | control | score", documents={"x": document})
    contexts = [dict(docid="x", start=0, end=len(text), quote=text)]
    payload, catalog = runner.answer_payload(case, contexts)
    assert "".join(source["text"] for source in payload["sources"]) == text
    assert all(value["quote"].strip() for value in catalog.values())
    ceiling = runner.payload_tokens(payload)
    config = {"citation_style": "source_ids", "context_tokens": ceiling}
    actual, _, _, _ = asyncio.run(runner.context_for("full", case, None, config, None, None))
    assert actual == contexts
    with pytest.raises(ValueError, match="never truncates"):
        asyncio.run(runner.context_for("full", case, None, {**config, "context_tokens": ceiling - 1}, None, None))


@pytest.mark.parametrize("unknown_id", [False, True])
def test_fresh_source_id_runner_and_replay_share_exact_citation_mapping(monkeypatch, tmp_path, unknown_id):
    dataset = tmp_path / "evidence_inference"
    (dataset / "docs").mkdir(parents=True)
    text = "Alpha compared with Beta significantly decreased score."
    (dataset / "docs/x").write_text(text)
    doc = data.SourceDocument.from_text("x", text)
    row = dict(
        annotation_id="source-id-fixture", query="Alpha | Beta | score",
        docids=["x"], classification="significantly decreased",
        evidences=[[dict(docid="x", start_token=0, end_token=len(doc.tokens),
                         start_sentence=0, end_sentence=1, text=text)]],
    )
    (dataset / "val.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(data, "ensure_dataset", lambda _: dataset)
    class FixtureProvider:
        def __init__(self, config, log):
            self.calls = []
        def json(self, model, system, user, schema, stage, **kwargs):
            assert schema is SourceAnswer and system == runner.SOURCE_ANSWER_PROMPT
            payload = json.loads(user)
            assert "classification" not in payload
            self.calls.append({"usage": {"prompt_tokens": 1}, "cost_usd": 0.0})
            return SourceAnswer(
                classification="significantly decreased",
                source_ids=["s_unknown" if unknown_id else payload["sources"][0]["id"]], rationale="Synthetic fixture only.",
            )
    monkeypatch.setattr(runner, "Provider", FixtureProvider)
    config = json.loads(Path("configs/pilot.json").read_text())
    config.update(
        arms=["full"], limit=1, citation_style="source_ids",
        classification_metric="label_and_grounded", answer_model="fixture",
        extraction_model="fixture", rerank_model="fixture", embedding_model="fixture",
        model_revision_evidence="fixture", pricing_evidence="fixture",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    out, pilot = tmp_path / "run", tmp_path / "pilot.json"
    asyncio.run(runner.evaluate(config_path, dataset, pilot, out))
    summary = runner.score_run(dataset, pilot, out)
    assert summary["arms"]["full"]["classification"]["accuracy"] == 1
    assert summary["arms"]["full"]["grounded_classification"]["accuracy"] == (0 if unknown_id else 1)
    prediction = json.loads((out / "predictions.jsonl").read_text())
    assert prediction["timing"]["answer_seconds"] is not None
    if unknown_id:
        assert summary["arms"]["full"]["citations"]["invalid_reasons"] == {"unknown_source_id": 1}
        assert summary["arms"]["full"]["citations"]["submitted"] == 1
    else:
        assert prediction["citations"][0]["quote"] == text
        assert prediction["citations"][0]["start"] == 0
