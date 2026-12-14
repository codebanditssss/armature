from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .contracts import digest


RAW_FILES = (
    "extraction.jsonl", "contexts.jsonl", "predictions.jsonl", "usage.jsonl",
    "responses.jsonl", "citation-catalogs.jsonl",
)
METADATA_FILES = ("manifest.json", "actual-run-usage.json")
SEAL = "frozen-files.json"
PROVENANCE = "shard-provenance.json"
REQUIRED_IDENTITY = {
    "config", "config_sha256", "pilot", "pilot_sha256", "pinned_stack",
    "platform", "python", "concurrency", "cpu_threads", "ram_bytes",
    "model_cache_state", "local_model_pins", "prompt_hashes", "schema_hashes",
    "code_hashes", "packages", "gmi_catalog_sha256", "note",
}
VARIABLE_FIELDS = {
    "mode", "created_at", "source_hashes", "execution_shard", "execution_shards",
}
USAGE_NOTE = (
    "Actual attempts and reported usage, without duplicated common-stage allocations. "
    "Hosted monetary values are catalog-rate estimates, not verified invoices; local compute is unknown. "
    "Per-arm comparisons charge full common preprocessing independently."
)


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def execution_shard(config, pilot, index=None, count=None):
    if index is None and count is None:
        return None
    if config.get("provider") != "local":
        raise ValueError("Execution sharding is local-only; hosted budget resets are forbidden")
    ids = pilot["annotation_ids"]
    if (
        type(index) is not int or type(count) is not int
        or not 1 <= count <= len(ids) or not 0 <= index < count
        or len(ids) != len(set(ids)) or not ids
    ):
        raise ValueError("Provide a valid shard index/count pair without empty shards")
    return {
        "index": index, "count": count,
        "selection": "original frozen pilot index modulo shard count",
        "selected_annotation_ids": ids[index::count],
    }


def actual_usage(events):
    from .runner import usage_summary
    return {**usage_summary(events), "note": USAGE_NOTE}


def seal_shard(output, events):
    output = Path(output)
    usage = output / "usage.jsonl"
    if not usage.exists():
        usage.write_bytes(b"")
    if rows({"usage.jsonl": usage.read_bytes()}, "usage.jsonl") != events:
        raise ValueError("Shard usage log differs from actual request events")
    (output / "actual-run-usage.json").write_bytes(encoded(actual_usage(events)))
    names = [name for name in (*METADATA_FILES, *RAW_FILES) if (output / name).exists()]
    (output / SEAL).write_bytes(encoded({name: sha((output / name).read_bytes()) for name in names}))


def rows(bundle, name):
    content = bundle.get(name, b"")
    if content and not content.endswith(b"\n"):
        raise ValueError("Raw shard JSONL must end with a newline")
    try:
        values = [json.loads(line) for line in content.splitlines()]
    except (ValueError, UnicodeError):
        raise ValueError("Invalid raw shard JSONL") from None
    if any(not isinstance(value, dict) for value in values):
        raise ValueError("Raw shard JSONL records must be objects")
    return values


def read_bundle(directory):
    directory = Path(directory)
    files = {}
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Shard artifacts must be ordinary files")
        files[path.name] = path.read_bytes()
    return files


def checked_seal(bundle, *, merged=False):
    allowed = {*METADATA_FILES, *RAW_FILES, SEAL}
    if merged:
        allowed |= {PROVENANCE, "summary.json"}
    if set(bundle) - allowed:
        raise ValueError("Incomplete/blocked shard or unknown extra artifact")
    try:
        seal = json.loads(bundle[SEAL])
        required = {*METADATA_FILES, "predictions.jsonl", "usage.jsonl"}
        if merged:
            required.add(PROVENANCE)
        expected = set(bundle) - {SEAL, "summary.json"}
        if not isinstance(seal, dict) or set(seal) != expected or not required <= set(seal):
            raise ValueError
        if any(sha(bundle[name]) != value for name, value in seal.items()):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Frozen shard artifacts changed or required seals are missing") from None
    return seal


def inference_identity(manifest):
    if not REQUIRED_IDENTITY <= manifest.keys():
        raise ValueError("Missing inference identity fields")
    if (
        digest(manifest["config"]) != manifest["config_sha256"]
        or digest(manifest["pilot"]) != manifest["pilot_sha256"]
    ):
        raise ValueError("Inference config/pilot identity is inconsistent")
    return {key: value for key, value in manifest.items() if key not in VARIABLE_FIELDS}


def validate_shards(bundles, dataset_dir, pilot_path=None):
    from .data import load_split, sha256_file
    from .runner import source_hash, validate_config
    if not bundles:
        raise ValueError("A complete set of execution shards is required")
    manifests, seals, indices, sources = [], [], set(), {}
    identity = None
    for bundle in bundles:
        seals.append(checked_seal(bundle))
        manifest = json.loads(bundle["manifest.json"])
        current = inference_identity(manifest)
        if identity is not None and current != identity:
            raise ValueError("Shard inference identities differ")
        identity = current
        config, pilot = manifest["config"], manifest["pilot"]
        validate_config(config)
        metadata = manifest.get("execution_shard")
        if not isinstance(metadata, dict) or manifest.get("mode") != "fresh":
            raise ValueError("Only fresh local execution shards can be merged")
        expected = execution_shard(config, pilot, metadata.get("index"), metadata.get("count"))
        if expected is None or metadata != expected or metadata["index"] in indices:
            raise ValueError("Duplicate or inconsistent execution shard selection")
        indices.add(metadata["index"])
        selected = metadata["selected_annotation_ids"]
        if set(manifest["source_hashes"]) != set(selected) or set(sources) & set(selected):
            raise ValueError("Shard source IDs overlap or differ from the declared selection")
        sources.update(manifest["source_hashes"])
        expected_pairs = {(annotation_id, arm) for annotation_id in selected for arm in config["arms"]}
        predictions = rows(bundle, "predictions.jsonl")
        if any(row.get("status") not in {"ok", "abstention", "failure"} for row in predictions):
            raise ValueError("Unknown shard prediction status")
        pairs = [(row.get("annotation_id"), row.get("arm")) for row in predictions]
        if Counter(pairs) != Counter(expected_pairs):
            raise ValueError("Shard case-by-arm prediction coverage is incomplete or duplicated")
        observed = {}
        for name in ("contexts.jsonl", "citation-catalogs.jsonl", "extraction.jsonl"):
            entries = rows(bundle, name)
            keys = [(row.get("annotation_id"), row.get("arm")) for row in entries]
            if name == "extraction.jsonl":
                keys = [row.get("annotation_id") for row in entries]
                expected_keys = set(selected) if set(config["arms"]) & {"flat", "flat_roles", "graph"} else set()
                if Counter(keys) != Counter(expected_keys):
                    raise ValueError("Shard extraction coverage differs")
            elif len(keys) != len(set(keys)) or set(keys) - expected_pairs:
                raise ValueError("Shard context/citation IDs are duplicated or unknown")
            observed[name] = set(keys)
        successful = {
            (row["annotation_id"], row["arm"]) for row in predictions
            if row.get("status") in {"ok", "abstention"}
        }
        if not successful <= observed["contexts.jsonl"]:
            raise ValueError("Successful shard predictions lack source contexts")
        if config.get("citation_style") == "source_ids" and not successful <= observed["citation-catalogs.jsonl"]:
            raise ValueError("Successful shard predictions lack citation catalogs")
        events = rows(bundle, "usage.jsonl")
        if any(event.get("origin") != "local" or event.get("external_api_cost_usd") != 0 for event in events):
            raise ValueError("Execution shards must contain local-only usage")
        if json.loads(bundle["actual-run-usage.json"]) != actual_usage(events):
            raise ValueError("Shard actual usage differs from raw request events")
        for name in RAW_FILES:
            rows(bundle, name)
        manifests.append(manifest)
    first = manifests[0]
    pilot, config = first["pilot"], first["config"]
    count = first["execution_shard"]["count"]
    if len(bundles) != count or indices != set(range(count)):
        raise ValueError("Missing execution shard indices")
    if any(manifest["execution_shard"]["count"] != count for manifest in manifests):
        raise ValueError("Shard counts differ")
    ids = pilot["annotation_ids"]
    if len(ids) != config["limit"] or pilot["limit"] != config["limit"] or pilot["split"] != config["split"]:
        raise ValueError("Original whole-pilot freeze differs from configuration")
    if set(sources) != set(ids):
        raise ValueError("Execution shard union differs from the original pilot")
    if pilot_path is not None and json.loads(Path(pilot_path).read_text()) != pilot:
        raise ValueError("Pilot manifest changed")
    if sha256_file(Path(dataset_dir) / (config["split"] + ".jsonl")) != pilot["split_sha256"]:
        raise ValueError("Frozen query/gold split bytes changed")
    cases = load_split(dataset_dir, config["split"], annotation_ids=ids)
    if {case.annotation_id: source_hash(case.documents) for case in cases} != sources:
        raise ValueError("Shard source bytes changed")
    return manifests, seals, sources


def merged_manifest(manifests, seals, directories, sources):
    manifest = {key: value for key, value in manifests[0].items() if key != "execution_shard"}
    manifest.update(
        mode="merged fresh execution shards", source_hashes=sources,
        execution_shards=[{
            **value["execution_shard"], "directory": directory,
            "manifest_sha256": seal["manifest.json"],
        } for value, seal, directory in zip(manifests, seals, directories, strict=True)],
    )
    return manifest


def merge_shards(dataset_dir, pilot_path, shard_directories, output):
    from .runner import score_run
    output = Path(output)
    if output.exists():
        raise ValueError("Merged output must not already exist")
    directories = [str(Path(path).resolve()) for path in shard_directories]
    bundles = [read_bundle(path) for path in directories]
    manifests, seals, sources = validate_shards(bundles, dataset_dir, pilot_path)
    order = sorted(range(len(bundles)), key=lambda index: manifests[index]["execution_shard"]["index"])
    bundles, manifests, seals, directories = (
        [values[index] for index in order] for values in (bundles, manifests, seals, directories)
    )
    combined = {name: b"" for name in RAW_FILES if any(name in bundle for bundle in bundles)}
    provenance = []
    for bundle, directory in zip(bundles, directories, strict=True):
        ranges = {}
        for name in combined:
            if name in bundle:
                ranges[name] = {"start": len(combined[name]), "size": len(bundle[name])}
                combined[name] += bundle[name]
        provenance.append({
            "directory": directory,
            "metadata": {name: bundle[name].decode("utf-8") for name in (*METADATA_FILES, SEAL)},
            "raw_ranges": ranges,
        })
    manifest = merged_manifest(manifests, seals, directories, sources)
    manifest["created_at"] = datetime.now(timezone.utc).isoformat()
    files = {
        **combined, "manifest.json": encoded(manifest),
        "actual-run-usage.json": encoded(actual_usage(rows(combined, "usage.jsonl"))),
        PROVENANCE: encoded({"shards": provenance}),
    }
    files[SEAL] = encoded({name: sha(content) for name, content in files.items()})
    output.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (output / name).write_bytes(content)
    return score_run(dataset_dir, pilot_path, output)


def validate_merged(output, dataset_dir, pilot_path=None):
    files = read_bundle(output)
    checked_seal(files, merged=True)
    proof = json.loads(files[PROVENANCE])
    if not isinstance(proof, dict) or set(proof) != {"shards"} or not isinstance(proof["shards"], list):
        raise ValueError("Invalid merged shard provenance")
    bundles, directories = [], []
    offsets = {name: 0 for name in RAW_FILES if name in files}
    for shard in proof["shards"]:
        if not isinstance(shard, dict) or set(shard) != {"directory", "metadata", "raw_ranges"}:
            raise ValueError("Invalid merged shard provenance entry")
        metadata = shard["metadata"]
        if set(metadata) != {*METADATA_FILES, SEAL}:
            raise ValueError("Merged shard provenance metadata differs")
        bundle = {name: value.encode("utf-8") for name, value in metadata.items()}
        for name, span in shard["raw_ranges"].items():
            if name not in offsets or set(span) != {"start", "size"}:
                raise ValueError("Unknown merged shard raw range")
            start, size = span["start"], span["size"]
            if (
                type(start) is not int or type(size) is not int or size < 0
                or start != offsets[name] or start + size > len(files[name])
            ):
                raise ValueError("Merged shard ranges overlap or are incomplete")
            bundle[name] = files[name][start:start + size]
            offsets[name] += size
        bundles.append(bundle)
        directories.append(shard["directory"])
    if any(offset != len(files[name]) for name, offset in offsets.items()):
        raise ValueError("Merged raw files contain unaccounted bytes")
    manifests, seals, sources = validate_shards(bundles, dataset_dir, pilot_path)
    expected = merged_manifest(manifests, seals, directories, sources)
    observed = json.loads(files["manifest.json"])
    expected["created_at"] = observed.get("created_at")
    if observed != expected:
        raise ValueError("Merged inference identity/provenance differs")
    if json.loads(files["actual-run-usage.json"]) != actual_usage(rows(files, "usage.jsonl")):
        raise ValueError("Merged actual usage differs from raw request events")
