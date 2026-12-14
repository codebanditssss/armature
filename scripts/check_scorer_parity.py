#!/usr/bin/env python3
"""Reproduce hard-rationale parity using hash-pinned official pure functions."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, namedtuple
import json
import os
from pathlib import Path
import random
import sys
import typing
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from armature.data import load_split, sha256_file
from armature.scoring import (
    ERASER_METRICS_SHA256, ERASER_SCORER_COMMIT,
    _hard_scores, _partial_scores, _tokens,
)


UTILS_SHA256 = "d84c226647e2bb814f4ed65fba7bfa1620f5b6f23e182e87dbd5bf14912ca606"
BASE_URL = (
    f"https://raw.githubusercontent.com/jayded/eraserbenchmark/{ERASER_SCORER_COMMIT}"
    "/rationale_benchmark"
)


def fetch_pinned(cache: Path, filename: str, expected_sha256: str) -> Path:
    path = cache / filename
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        try:
            with urlopen(f"{BASE_URL}/{filename}", timeout=60) as response:
                content = response.read(1024 * 1024 + 1)
            if len(content) > 1024 * 1024:
                raise ValueError("Unexpectedly large official source file")
            temporary.write_bytes(content)
            if sha256_file(temporary) != expected_sha256:
                raise ValueError(f"Official {filename} checksum mismatch")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"Cached official {filename} checksum mismatch")
    return path


def selected_functions(path: Path, names: set[str], namespace: dict) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("Pinned official source lacks expected pure functions")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def assert_close_structure(actual, expected, context: str) -> None:
    if actual != expected:
        raise AssertionError(f"Official parity mismatch: {context}\n{actual!r}\n{expected!r}")


def check_metrics(source: Path, fixtures: int, seed: int) -> None:
    rationale = namedtuple("Rationale", "ann_id docid start_token end_token")
    official = selected_functions(
        source,
        {"_f1", "_keyed_rationale_from_list", "partial_match_score", "score_hard_rationale_predictions"},
        {
            "Rationale": rationale, "defaultdict": defaultdict,
            "List": typing.List, "Dict": typing.Dict, "Tuple": typing.Tuple, "Any": typing.Any,
        },
    )
    rng = random.Random(seed)
    for fixture in range(fixtures):
        truth = {
            (str(rng.randrange(3)), str(rng.randrange(2)), start, start + rng.randrange(1, 5))
            for start in [rng.randrange(10) for _ in range(10)]
        }
        predicted = {
            (str(rng.randrange(3)), str(rng.randrange(2)), start, start + rng.randrange(1, 5))
            for start in [rng.randrange(10) for _ in range(10)]
        }
        convert = lambda values: [rationale(*value) for value in values]
        for name, actual, guess in (
            ("hard spans", truth, predicted),
            ("token spans", _tokens(truth), _tokens(predicted)),
        ):
            assert_close_structure(
                _hard_scores(actual, guess),
                official["score_hard_rationale_predictions"](convert(actual), convert(guess)),
                f"fixture {fixture}: {name}",
            )
        assert_close_structure(
            _partial_scores(truth, predicted, (0.1, 0.5, 0.9)),
            official["partial_match_score"](convert(truth), convert(predicted), [0.1, 0.5, 0.9]),
            f"fixture {fixture}: IoU",
        )


def check_tokenization(source: Path, dataset_dir: Path) -> dict:
    if not (dataset_dir / "docs").is_dir() or (dataset_dir / "docs.jsonl").exists():
        raise ValueError("Expected the locally prepared ERASER docs directory")
    official = selected_functions(
        source, {"load_documents"},
        {"os": os, "Dict": typing.Dict, "List": typing.List, "Set": typing.Set},
    )
    counts = {}
    for split in ("train", "val"):
        cases = load_split(dataset_dir, split)
        documents = {docid: doc for case in cases for docid, doc in case.documents.items()}
        reference = official["load_documents"](str(dataset_dir), set(documents))
        for docid, document in documents.items():
            sentences = reference[docid]
            tokens = tuple(token for sentence in sentences for token in sentence)
            bounds, offset = [], 0
            for sentence in sentences:
                bounds.append((offset, offset + len(sentence)))
                offset += len(sentence)
            assert_close_structure(document.tokens, tokens, f"{split}/{docid}: source tokens")
            assert_close_structure(
                document.sentence_token_spans, tuple(bounds), f"{split}/{docid}: sentence tokens",
            )
        counts[split] = {"queries": len(cases), "articles": len(documents)}
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/official-scorer"))
    parser.add_argument("--report", type=Path, default=Path(".cache/scorer-parity.json"))
    parser.add_argument("--fixtures", type=int, default=100)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument(
        "--dataset-dir", type=Path,
        help="Optional already-prepared train/val directory; never downloads or reads test data",
    )
    args = parser.parse_args()
    if args.fixtures < 1:
        parser.error("--fixtures must be positive")
    metrics = fetch_pinned(args.cache_dir, "metrics.py", ERASER_METRICS_SHA256)
    utils = fetch_pinned(args.cache_dir, "utils.py", UTILS_SHA256)
    check_metrics(metrics, args.fixtures, args.seed)
    tokenization = check_tokenization(utils, args.dataset_dir) if args.dataset_dir else None
    report = {
        "official_scorer_commit": ERASER_SCORER_COMMIT,
        "metrics_sha256": ERASER_METRICS_SHA256,
        "utils_sha256": UTILS_SHA256,
        "official_source_urls": [f"{BASE_URL}/metrics.py", f"{BASE_URL}/utils.py"],
        "comparison": "AST-selected unmodified official pure scoring functions, not complete CLI",
        "synthetic_fixtures": args.fixtures,
        "random_seed": args.seed,
        "metrics": ["hard spans", "token spans", "IoU 0.1/0.5/0.9"],
        "parity": "identical",
        "official_tokenizer_parity": tokenization,
        "test_read": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
