import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

from armature.contracts import digest
from armature.data import ensure_dataset, freeze_pilot, load_split
from armature.local import LocalProvider
from armature.runner import context_for, source_hash, usage_summary, write_json


async def calibrate(config_path, output):
    config = json.loads(Path(config_path).read_text())
    if config.get("provider") != "local" or config.get("split") != "train":
        raise ValueError("Reranker calibration permits only local inference on frozen train cases")
    dataset = ensure_dataset("data")
    pilot = freeze_pilot(dataset, "artifacts/pilot-train.json", limit=config["limit"], split="train")
    cases = load_split(dataset, "train", annotation_ids=pilot["annotation_ids"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "mode": "fresh local train-only hybrid retrieval calibration; no answer/evidence scoring",
        "config": config, "config_sha256": digest(config), "pilot": pilot,
        "source_hashes": {case.annotation_id: source_hash(case.documents) for case in cases},
        "code_hashes": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path("armature").glob("*.py")
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "local_model_pins": json.loads(Path(config["local_model_pins"]).read_text()),
        "concurrency": 1,
    })
    provider = LocalProvider(config, output / "usage.jsonl")
    results = []
    for case in cases:
        start = time.perf_counter()
        row = {"annotation_id": case.annotation_id, "status": "failure"}
        try:
            contexts, _, build, retrieval = await context_for(
                "hybrid", case, provider, config, None, None,
            )
            row.update(
                status="ok", source_packets=len(contexts),
                selected_context_sha256=digest(contexts),
                build_seconds=build, retrieval_seconds=retrieval,
            )
        except Exception as exc:
            row["error"] = type(exc).__name__
        row["seconds"] = time.perf_counter() - start
        results.append(row)
        write_json(output / "progress.json", {"results": results})
    summary = {
        "mode": "retrieval-contract calibration only; no label/evidence performance claim",
        "results": results, "usage": usage_summary(provider.calls),
        "no_gold_passed_to_models": True, "fresh_per_case_indexes": True,
    }
    write_json(output / "calibration.json", summary)
    print(json.dumps(summary, indent=2))
    return all(row["status"] == "ok" for row in results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/local-train-calibration.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(calibrate(args.config, args.output)) else 1)


if __name__ == "__main__":
    main()
