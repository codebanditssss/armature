import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys

import pytest

from armature import data, local, runner
from armature.citation_packets import SourceAnswer
from armature.execution_shards import (
    PROVENANCE, RAW_FILES, execution_shard, merge_shards,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Execution shard tests must not contact a network or model")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(data, "ensure_dataset", forbidden)
    monkeypatch.setattr(local, "request_with_deadline", forbidden)


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    dataset = tmp_path / "evidence_inference"
    (dataset / "docs").mkdir(parents=True)
    entries = []
    for index in range(12):
        text = f"Alpha {index} compared with Beta significantly decreased score."
        docid = f"doc-{index}"
        (dataset / "docs" / docid).write_text(text)
        doc = data.SourceDocument.from_text(docid, text)
        entries.append(dict(
            annotation_id=f"case-{index}", query=f"Alpha {index} | Beta | score",
            docids=[docid], classification="significantly decreased",
            evidences=[[dict(docid=docid, start_token=0, end_token=len(doc.tokens),
                             start_sentence=0, end_sentence=1, text=text)]],
        ))
    (dataset / "val.jsonl").write_text("".join(json.dumps(row) + "\n" for row in entries))
    monkeypatch.setattr(data, "ensure_dataset", lambda _: dataset)
    providers, payloads = [], []

    class FixtureProvider:
        def __init__(self, config, log):
            self.calls, self.log = [], log
            providers.append(self)

        def json(self, model, system, user, schema, stage, **kwargs):
            assert schema is SourceAnswer
            assert system == runner.SOURCE_ANSWER_PROMPT
            payload = json.loads(user)
            assert "classification" not in payload
            payloads.append((model, system, user, schema.model_json_schema(), kwargs))
            event = dict(
                stage=stage, model=model, request_number=len(self.calls) + 1,
                usage={"prompt_tokens": 7, "completion_tokens": 3},
                cost_usd=None, external_api_cost_usd=0.0, origin="local",
                status="ok", seconds=0.25,
            )
            self.calls.append(event)
            runner.append_json(self.log, event)
            answer = SourceAnswer(
                classification="significantly decreased",
                source_ids=[payload["sources"][0]["id"]], rationale="Offline orchestration fixture.",
            )
            runner.append_json(self.log.with_name("responses.jsonl"), {
                "stage": stage, "model": model, "request_number": event["request_number"],
                "origin": "local", "finish_reason": "stop", "content": answer.model_dump_json(),
            })
            return answer

    async def fixture_context(arm, case, provider, config, graph, records):
        contexts = [
            dict(docid=docid, start=0, end=len(doc.text), quote=doc.text)
            for docid, doc in case.documents.items()
        ]
        return contexts, [], 0.125, 0.125

    monkeypatch.setattr(local, "LocalProvider", FixtureProvider)
    monkeypatch.setattr(runner, "context_for", fixture_context)
    pins = tmp_path / "model-pins.json"
    pins.write_text(json.dumps({"fixture": "pinned-offline-model-sha256"}))
    config = json.loads(Path("configs/pilot.json").read_text())
    config.update(
        provider="local", limit=12, arms=["full", "dense"],
        citation_style="source_ids", classification_metric="label_and_grounded",
        answer_model="fixture", extraction_model="fixture", rerank_model="fixture",
        embedding_model="fixture", model_revision_evidence="offline fixture",
        pricing_evidence="offline local fixture", local_model_pins=str(pins),
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    pilot = tmp_path / "pilot.json"

    def evaluate(name, index=None, count=None):
        config_path.write_text(json.dumps(config))
        output = tmp_path / name
        asyncio.run(runner.evaluate(
            config_path, dataset, pilot, output, shard_index=index, shard_count=count,
        ))
        return output

    return dict(
        dataset=dataset, config=config, config_path=config_path, pilot=pilot,
        evaluate=evaluate, providers=providers, payloads=payloads, root=tmp_path,
    )


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def reseal(directory):
    path = directory / "frozen-files.json"
    seal = read(path)
    path.write_text(json.dumps({
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in seal
    }))


def change_manifest(directory, change):
    path = directory / "manifest.json"
    value = read(path)
    change(value)
    path.write_text(json.dumps(value))
    reseal(directory)


@pytest.fixture
def shards(experiment):
    return [experiment["evaluate"](f"shard-{index}", index, 3) for index in range(3)]


def test_shards_freeze_whole_pilot_before_modulo_selection_and_never_score(experiment, shards):
    pilot = read(experiment["pilot"])
    assert len(pilot["annotation_ids"]) == 12
    selected = []
    for index, directory in enumerate(shards):
        manifest = read(directory / "manifest.json")
        ids = pilot["annotation_ids"][index::3]
        assert manifest["pilot"] == pilot
        assert manifest["config"] == experiment["config"]
        assert manifest["execution_shard"]["selected_annotation_ids"] == ids
        assert set(manifest["source_hashes"]) == set(ids)
        assert {row["annotation_id"] for row in jsonl(directory / "predictions.jsonl")} == set(ids)
        assert read(directory / "actual-run-usage.json")["requests"] == 8
        seal = read(directory / "frozen-files.json")
        assert "actual-run-usage.json" in seal
        assert not (directory / "summary.json").exists()
        with pytest.raises(ValueError, match="cannot produce comparative scores"):
            runner.score_run(experiment["dataset"], experiment["pilot"], directory)
        selected.extend(ids)
    assert Counter(selected) == Counter(pilot["annotation_ids"])


def test_merge_full_union_scores_full_denominator_and_replays_without_source_shard_dirs(
    experiment, shards,
):
    output = experiment["root"] / "merged"
    calls_before = len(experiment["payloads"])
    summary = merge_shards(experiment["dataset"], experiment["pilot"], list(reversed(shards)), output)
    assert summary["denominator"] == 12
    assert summary["arms"]["full"]["classification"]["accuracy"] == 1
    assert summary["arms"]["dense"]["classification"]["accuracy"] == 1
    assert summary["observed_run_usage"]["requests"] == 24
    assert summary["observed_run_usage"]["tokens"] == {"prompt_tokens": 168, "completion_tokens": 72}
    assert summary["observed_run_usage"]["external_api_cost_usd"] == 0
    assert read(output / "actual-run-usage.json")["requests"] == 24
    assert len(experiment["payloads"]) == calls_before
    manifest = read(output / "manifest.json")
    assert manifest["config"] == experiment["config"]
    assert manifest["pilot"] == read(experiment["pilot"])
    assert len(manifest["source_hashes"]) == 12
    assert [shard["index"] for shard in manifest["execution_shards"]] == [0, 1, 2]
    assert len(read(output / PROVENANCE)["shards"]) == 3
    for name in RAW_FILES:
        present = [directory / name for directory in shards if (directory / name).exists()]
        if present:
            assert (output / name).read_bytes() == b"".join(path.read_bytes() for path in present)
    for directory in shards:
        shutil.rmtree(directory)
    assert runner.score_run(experiment["dataset"], experiment["pilot"], output) == summary
    assert len(experiment["payloads"]) == calls_before


def test_default_unsharded_execution_still_scores_and_uses_identical_inputs(experiment, shards):
    sharded_inputs = Counter(json.dumps(value, sort_keys=True) for value in experiment["payloads"])
    experiment["payloads"].clear()
    output = experiment["evaluate"]("unsharded")
    manifest = read(output / "manifest.json")
    assert "execution_shard" not in manifest
    assert manifest["mode"] == "fresh"
    assert len(manifest["source_hashes"]) == 12
    assert read(output / "summary.json")["denominator"] == 12
    assert Counter(json.dumps(value, sort_keys=True) for value in experiment["payloads"]) == sharded_inputs


@pytest.mark.parametrize("provider", ["gmi", "openai", None])
def test_hosted_sharding_rejected_before_dataset_or_provider_access(monkeypatch, tmp_path, provider):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"split": "val", "provider": provider}))
    with pytest.raises(ValueError, match="local-only"):
        asyncio.run(runner.evaluate(path, tmp_path / "dataset", None, tmp_path / "out",
                                    shard_index=0, shard_count=2))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("index,count", [
    (None, 2), (0, None), (-1, 2), (2, 2), (0, 0), (0, 13), (True, 2),
])
def test_invalid_shard_arguments_cannot_change_pilot_selection(experiment, index, count):
    pilot = data.freeze_pilot(experiment["dataset"], experiment["pilot"])
    original = experiment["pilot"].read_bytes()
    with pytest.raises(ValueError, match="shard index/count"):
        execution_shard(experiment["config"], pilot, index, count)
    assert experiment["pilot"].read_bytes() == original


@pytest.mark.parametrize("selection", [[0, 1], [0, 1, 1], [0, 0, 1, 2]])
def test_missing_or_duplicate_shards_fail_before_output_creation(experiment, shards, selection):
    output = experiment["root"] / "rejected"
    with pytest.raises(ValueError, match="Missing|Duplicate"):
        merge_shards(experiment["dataset"], experiment["pilot"], [shards[i] for i in selection], output)
    assert not output.exists()


@pytest.mark.parametrize("name", [
    "manifest.json", "predictions.jsonl", "contexts.jsonl", "usage.jsonl",
    "responses.jsonl", "citation-catalogs.jsonl", "actual-run-usage.json",
])
def test_tampered_frozen_artifact_is_rejected(experiment, shards, name):
    path = shards[0] / name
    path.write_bytes(path.read_bytes() + b"\n")
    output = experiment["root"] / "tampered"
    with pytest.raises(ValueError, match="Frozen shard artifacts"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, output)
    assert not output.exists()


@pytest.mark.parametrize("field", [
    "config", "pilot", "code_hashes", "prompt_hashes", "schema_hashes", "packages",
    "local_model_pins", "cpu_threads", "ram_bytes", "platform", "python", "pinned_stack",
])
def test_different_inference_identity_is_rejected_even_with_valid_file_seal(
    experiment, shards, field,
):
    def change(value):
        if field == "config":
            value[field]["answer_output_tokens"] += 1
            value["config_sha256"] = runner.digest(value[field])
        elif field == "pilot":
            value[field]["selection"] = "not the original selection"
            value["pilot_sha256"] = runner.digest(value[field])
        else:
            value[field] = {"changed": True}
    change_manifest(shards[0], change)
    with pytest.raises(ValueError, match="identities differ"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


@pytest.mark.parametrize("extra", ["incomplete.json", "blocked.json", "summary.json", "unknown.json"])
def test_incomplete_blocked_scored_or_unknown_shard_artifacts_are_rejected(experiment, shards, extra):
    (shards[0] / extra).write_text("{}")
    with pytest.raises(ValueError, match="Incomplete/blocked"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown_case", "unknown_arm"])
def test_exact_case_by_arm_coverage_is_required(experiment, shards, mutation):
    path = shards[0] / "predictions.jsonl"
    predictions = jsonl(path)
    if mutation == "missing":
        predictions.pop()
    elif mutation == "duplicate":
        predictions.append(deepcopy(predictions[0]))
    elif mutation == "unknown_case":
        predictions[0]["annotation_id"] = "not-in-pilot"
    else:
        predictions[0]["arm"] = "unknown"
    path.write_text("".join(json.dumps(row) + "\n" for row in predictions))
    reseal(shards[0])
    with pytest.raises(ValueError, match="prediction coverage"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


def test_declared_shard_selection_cannot_overlap_or_skip_frozen_ids(experiment, shards):
    change_manifest(shards[0], lambda value: value["execution_shard"]["selected_annotation_ids"].reverse())
    with pytest.raises(ValueError, match="selection"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


def test_changed_source_bytes_rejected_without_downloading(experiment, shards):
    path = experiment["dataset"] / "docs/doc-0"
    path.write_text(path.read_text() + " Changed.")
    with pytest.raises(ValueError, match="source bytes changed"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


def test_changed_split_or_external_pilot_rejected(experiment, shards):
    pilot = read(experiment["pilot"])
    pilot["selection"] = "changed"
    experiment["pilot"].write_text(json.dumps(pilot))
    with pytest.raises(ValueError, match="Pilot manifest changed"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


def test_changed_actual_usage_rejected_even_after_reseal(experiment, shards):
    path = shards[0] / "actual-run-usage.json"
    value = read(path)
    value["requests"] += 1
    path.write_text(json.dumps(value))
    reseal(shards[0])
    with pytest.raises(ValueError, match="actual usage differs"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


def test_removed_seal_entry_cannot_hide_raw_log_changes(experiment, shards):
    path = shards[0] / "frozen-files.json"
    value = read(path)
    value.pop("usage.jsonl")
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="required seals"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, experiment["root"] / "rejected")


def test_merge_never_overwrites_existing_output(experiment, shards):
    output = experiment["root"] / "existing"
    output.mkdir()
    (output / "keep").write_text("untouched")
    with pytest.raises(ValueError, match="must not already exist"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, output)
    assert (output / "keep").read_text() == "untouched"


def test_merged_raw_and_original_provenance_are_both_checked_during_score_replay(experiment, shards):
    output = experiment["root"] / "merged"
    merge_shards(experiment["dataset"], experiment["pilot"], shards, output)
    path = output / PROVENANCE
    proof = read(path)
    proof["shards"][0]["raw_ranges"]["predictions.jsonl"]["start"] = 1
    path.write_text(json.dumps(proof))
    reseal(output)
    with pytest.raises(ValueError, match="ranges overlap"):
        runner.score_run(experiment["dataset"], experiment["pilot"], output)


def test_every_sharded_case_still_gets_an_independent_cold_source_graph(experiment, monkeypatch):
    opened, closed = [], []

    class Extractor:
        def __init__(self, *args):
            self.records, self.seconds, self.completed = [], 0.125, True

    class Graph:
        def __init__(self, namespace, extractor):
            self.namespace = namespace
        async def __aenter__(self):
            opened.append(self.namespace)
            return self
        async def __aexit__(self, *args):
            closed.append(self.namespace)
        async def insert(self, docid, text):
            return {"docid": docid}

    monkeypatch.setattr(runner, "ClinicalExtractor", Extractor)
    monkeypatch.setattr(runner, "ClinicalGraph", Graph)
    experiment["config"]["arms"] = ["flat", "flat_roles", "graph"]
    experiment["config"]["require_role_control_byte_parity"] = True
    for index in range(3):
        experiment["evaluate"](f"cold-{index}", index, 3)
    assert len(opened) == len(set(opened)) == 12
    assert opened == closed


def test_merge_cli_dispatches_without_inference(experiment, shards, monkeypatch):
    output = experiment["root"] / "cli-merged"
    monkeypatch.setattr(sys, "argv", [
        "runner", "merge", "--dataset", str(experiment["dataset"]),
        "--pilot", str(experiment["pilot"]), "--output", str(output),
        "--shards", *(str(path) for path in shards),
    ])
    calls = len(experiment["payloads"])
    runner.main()
    assert read(output / "summary.json")["denominator"] == 12
    assert len(experiment["payloads"]) == calls


def test_eval_cli_records_selection_without_partial_scores(experiment, monkeypatch):
    output = experiment["root"] / "cli-shard"
    monkeypatch.setattr(sys, "argv", [
        "runner", "eval", "--config", str(experiment["config_path"]),
        "--dataset", str(experiment["dataset"]), "--pilot", str(experiment["pilot"]),
        "--output", str(output), "--shard-index", "1", "--shard-count", "3",
    ])
    runner.main()
    manifest = read(output / "manifest.json")
    assert manifest["execution_shard"]["index"] == 1
    assert manifest["execution_shard"]["selected_annotation_ids"] == read(experiment["pilot"])["annotation_ids"][1::3]
    assert not (output / "summary.json").exists()


def test_changed_query_gold_split_bytes_reject_merge(experiment, shards):
    path = experiment["dataset"] / "val.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    output = experiment["root"] / "changed-split"
    with pytest.raises(ValueError, match="Frozen query/gold split bytes changed"):
        merge_shards(experiment["dataset"], experiment["pilot"], shards, output)
    assert not output.exists()
