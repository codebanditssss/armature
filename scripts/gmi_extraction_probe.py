import argparse
import asyncio
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from armature.data import load_split
from armature.extraction import ClinicalExtractor
from armature.gmi import GMIProvider
from armature.graph import ClinicalGraph


async def main(output_tokens):
    config = json.loads(Path("configs/gmi-pilot.json").read_text())
    config["max_output_tokens"] = output_tokens
    case = load_split("data/evidence_inference", "train", ["3633"])[0]
    docid, doc = next(iter(case.documents.items()))
    out = Path("runs/gmi-extraction-probe-" + uuid4().hex[:8])
    out.mkdir(parents=True)
    provider = GMIProvider(config, out / "usage.jsonl")
    extractor = ClinicalExtractor(provider, config["extraction_model"], docid)
    result = {"train_example": case.annotation_id, "output_limit": output_tokens}
    try:
        async with ClinicalGraph("gmi-probe-" + uuid4().hex, extractor) as graph:
            result["insert"] = await graph.insert(docid, doc.text)
            result["findings"] = len(extractor.records)
            result["status"] = "ok"
    except Exception as error:
        chain = []
        while error is not None:
            chain.append(type(error).__name__)
            error = error.__cause__
        result.update(status="failure", error_types=chain)
    result["calls"] = provider.calls
    result["source_text_retained_in_shared_artifact"] = False
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-tokens", type=int, default=4096)
    asyncio.run(main(parser.parse_args().output_tokens))
