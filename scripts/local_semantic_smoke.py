import asyncio
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from armature.extraction import ClinicalExtractor
from armature.graph import ClinicalGraph
from armature.local import LocalProvider
from armature.gmi import GMIProvider


TEXT = (
    "SYNTHETIC ENGINEERING FIXTURE; this is not a real clinical trial. "
    "In this invented randomized study, Alpha compared with Beta significantly decreased score at week 2. "
    "Alpha compared with Gamma showed no significant difference in score at week 2. "
    "This example does not establish any clinical benefit or equivalence."
)


async def main(config_path):
    config = json.loads(Path(config_path).read_text())
    backend = "gmi" if config.get("provider") == "gmi" else "local"
    output = Path(f"runs/{backend}-semantic-smoke-" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    provider = (GMIProvider if backend == "gmi" else LocalProvider)(config, output / "usage.jsonl")
    extractor = ClinicalExtractor(provider, config["extraction_model"], "synthetic-local")
    async with ClinicalGraph("local-semantic-smoke-" + uuid4().hex, extractor) as graph:
        inserted = await graph.insert("synthetic-local", TEXT)
        roles = await graph.roles(extractor.records)
        records, paths = await graph.close_roles([
            role for role in roles if role["kind"] == "HAS_COMPARATOR" and role["text"] == "Beta"
        ])
        proof = {
            "kind": f"real {backend}-model extraction + genuine SelfGraph/HydraDB; synthetic engineering text only",
            "benchmark_examples": 0, "input_text": TEXT,
            "records": extractor.records, "insert": inserted,
            "beta_query_records": records, "native_paths": paths,
            "provider_calls": provider.calls,
            "external_api_catalog_estimate_usd": sum(c.get("external_api_cost_usd") or 0 for c in provider.calls),
            "machine_compute_cost_usd": None, "invoice_cost_verified": False,
        }
        Path(f"artifacts/{backend}-semantic-smoke.json").write_text(json.dumps(proof, indent=2) + "\n")
        print(json.dumps({
            "findings": len(extractor.records), "insert": inserted,
            "comparisons": [(r["intervention"]["name"], r["comparator"]["name"],
                             r["outcome"]["name"], r["reported_direction"]) for r in extractor.records],
            "native_beta_paths": len(paths), "provider_calls": len(provider.calls),
            "usage": [c["usage"] for c in provider.calls],
            "seconds": [c["seconds"] for c in provider.calls],
            "external_api_catalog_estimate_usd": proof["external_api_catalog_estimate_usd"],
            "benchmark_examples": 0,
        }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/local-pilot.json")
    asyncio.run(main(parser.parse_args().config))
