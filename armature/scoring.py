"""Full-denominator answers and explicitly scoped ERASER-convention evidence scores."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random
from typing import Iterable, Mapping

from armature.data import GoldCase, LABELS, SourceDocument


ERASER_SCORER_COMMIT = "36467f1662812cbd4fbdd66879946cd7338e08ec"
ERASER_METRICS_SHA256 = "8b11a0814f419937c910973aaf248f3754de36386bb0478982b049e3768f19d8"
ERASER_METRICS_URL = (
    f"https://github.com/jayded/eraserbenchmark/blob/{ERASER_SCORER_COMMIT}"
    "/rationale_benchmark/metrics.py"
)
Rationale = tuple[str, str, int, int]


def _divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _prf(tp: int, predicted: int, truth: int) -> dict:
    precision, recall = _divide(tp, predicted), _divide(tp, truth)
    return {"p": precision, "r": recall, "f1": _divide(2 * precision * recall, precision + recall)}


def _index(predictions: Iterable[Mapping], expected: set[str]) -> dict[str, Mapping]:
    indexed = {}
    for prediction in predictions:
        if not isinstance(prediction, Mapping):
            raise ValueError("Each prediction must be a mapping with annotation_id")
        annotation_id = prediction.get("annotation_id")
        if annotation_id not in expected:
            raise ValueError(f"Unexpected prediction annotation_id: {annotation_id!r}")
        if annotation_id in indexed:
            raise ValueError("Duplicate prediction annotation_id")
        indexed[annotation_id] = prediction
    return indexed


def _outcome(prediction: Mapping | None) -> tuple[str | None, str]:
    if prediction is None:
        return None, "missing"
    status = prediction.get("status", "ok")
    if status == "abstention":
        return None, "abstention"
    label = prediction.get("classification")
    if status != "ok" or label not in LABELS:
        return None, "failure"
    return label, "ok"


def classification_metrics(truth: Iterable[str], predicted: Iterable[str | None]) -> dict:
    truth, predicted = tuple(truth), tuple(predicted)
    if len(truth) != len(predicted) or not truth:
        raise ValueError("Nonempty, equal-length truth and prediction sequences are required")
    if any(label not in LABELS for label in truth):
        raise ValueError("Unknown gold classification")
    matrix = {label: {column: 0 for column in (*LABELS, "__unanswered__")} for label in LABELS}
    for actual, guess in zip(truth, predicted):
        matrix[actual][guess if guess in LABELS else "__unanswered__"] += 1
    per_class = {}
    for label in LABELS:
        support = sum(matrix[label].values())
        count = sum(row[label] for row in matrix.values())
        per_class[label] = {**_prf(matrix[label][label], count, support), "support": support}
    return {
        "denominator": len(truth),
        "accuracy": sum(actual == guess for actual, guess in zip(truth, predicted)) / len(truth),
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(LABELS),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def validate_citation(citation: Mapping, documents: Mapping[str, SourceDocument]) -> dict:
    """Validate raw-char or token citations without access to any gold fields."""
    if not isinstance(citation, Mapping):
        return {"valid": False, "reason": "citation_not_mapping"}
    error = citation.get("citation_validation_error")
    if isinstance(error, str) and error in {"unknown_source_id", "duplicate_source_id"}:
        return {"valid": False, "reason": error}
    if citation.get("source_context_valid") is False:
        return {"valid": False, "reason": "outside_supplied_context"}
    docid = citation.get("docid")
    if not isinstance(docid, str) or docid not in documents:
        return {"valid": False, "reason": "unknown_document"}
    document = documents[docid]
    quote = citation.get("quote")
    if not isinstance(quote, str) or not quote:
        return {"valid": False, "reason": "missing_quote"}
    try:
        if "start" in citation or "end" in citation:
            start, end = citation.get("start"), citation.get("end")
            start_token, end_token = document.char_to_token_span(start, end, encompass=True)
            if document.text[start:end] != quote:
                return {"valid": False, "reason": "quote_mismatch"}
            if "start_token" in citation or "end_token" in citation:
                if (citation.get("start_token"), citation.get("end_token")) != (start_token, end_token):
                    return {"valid": False, "reason": "char_token_mismatch"}
        else:
            start_token, end_token = citation.get("start_token"), citation.get("end_token")
            start, end = document.token_span_chars(start_token, end_token)
            if document.text[start:end] != quote:
                return {"valid": False, "reason": "quote_mismatch"}
    except (ValueError, TypeError, IndexError):
        return {"valid": False, "reason": "invalid_offsets"}
    return {
        "valid": True, "docid": docid, "start_token": start_token, "end_token": end_token,
        "start": start, "end": end,
    }


def _keyed(rationales: set[Rationale]) -> dict[tuple[str, str], set[Rationale]]:
    result = defaultdict(set)
    for rationale in rationales:
        result[rationale[:2]].add(rationale)
    return result


def _hard_scores(truth: set[Rationale], predicted: set[Rationale]) -> dict:
    actual_by_key, pred_by_key = _keyed(truth), _keyed(predicted)
    rows = []
    for key in actual_by_key.keys() | pred_by_key.keys():
        actual, guess = actual_by_key[key], pred_by_key[key]
        rows.append(_prf(len(actual & guess), len(guess), len(actual)))
    return {
        "instance_micro": _prf(len(truth & predicted), len(predicted), len(truth)),
        "instance_macro": {
            metric: _divide(sum(row[metric] for row in rows), len(rows)) for metric in ("p", "r", "f1")
        },
    }


def _tokens(rationales: set[Rationale]) -> set[Rationale]:
    return {
        (annotation_id, docid, index, index + 1)
        for annotation_id, docid, start, end in rationales for index in range(start, end)
    }


def _partial_scores(truth: set[Rationale], predicted: set[Rationale], thresholds: tuple[float, ...]) -> list[dict]:
    actual_by_key, pred_by_key = _keyed(truth), _keyed(predicted)
    ious = {}
    for key, guesses in pred_by_key.items():
        ious[key] = []
        for _, _, left, right in guesses:
            best = 0.0
            for _, _, actual_left, actual_right in actual_by_key.get(key, ()):
                intersection = max(0, min(right, actual_right) - max(left, actual_left))
                union = (right - left) + (actual_right - actual_left) - intersection
                best = max(best, _divide(intersection, union))
            ious[key].append(best)
    results = []
    for threshold in thresholds:
        tps = {key: sum(value >= threshold for value in values) for key, values in ious.items()}
        macro_p = _divide(sum(_divide(tps.get(key, 0), len(value)) for key, value in pred_by_key.items()), len(pred_by_key))
        macro_r = _divide(sum(_divide(tps.get(key, 0), len(value)) for key, value in actual_by_key.items()), len(actual_by_key))
        results.append({
            "threshold": threshold,
            "micro": _prf(sum(tps.values()), len(predicted), len(truth)),
            "macro": {"p": macro_p, "r": macro_r, "f1": _divide(2 * macro_p * macro_r, macro_p + macro_r)},
        })
    return results


@dataclass(frozen=True)
class _CaseScore:
    annotation_id: str
    article: str
    truth: str
    guess: str | None
    status: str
    gold_rationales: frozenset[Rationale]
    predicted_rationales: frozenset[Rationale]
    citations: tuple[dict, ...]
    malformed_citations: bool
    token_counts: tuple[int, int, int]


def _prepare(
    gold_cases: Iterable[GoldCase],
    predictions: Iterable[Mapping],
    documents: Mapping[str, SourceDocument],
) -> tuple[_CaseScore, ...]:
    gold_cases = tuple(gold_cases)
    expected = {case.annotation_id for case in gold_cases}
    if not gold_cases or len(expected) != len(gold_cases):
        raise ValueError("Gold cases must be nonempty and uniquely identified")
    indexed = _index(predictions, expected)
    rows = []
    for case in gold_cases:
        prediction = indexed.get(case.annotation_id)
        guess, status = _outcome(prediction)
        gold = set()
        scoped_docs = {docid: documents[docid] for docid in case.docids}
        for group in case.evidences:
            for span in group:
                if span.docid not in scoped_docs:
                    raise ValueError("Gold evidence outside declared source documents")
                scoped_docs[span.docid].token_span_chars(span.start_token, span.end_token)
                gold.add((case.annotation_id, span.docid, span.start_token, span.end_token))
        raw_citations = prediction.get("citations", []) if prediction else []
        malformed = not isinstance(raw_citations, (list, tuple))
        raw_citations = [] if malformed else raw_citations
        validations = tuple(validate_citation(citation, scoped_docs) for citation in raw_citations)
        predicted = {
            (case.annotation_id, item["docid"], item["start_token"], item["end_token"])
            for item in validations if item["valid"]
        }
        gold_tokens, pred_tokens = _tokens(gold), _tokens(predicted)
        rows.append(_CaseScore(
            case.annotation_id, case.docids[0] if len(case.docids) == 1 else "",
            case.classification, guess, status, frozenset(gold), frozenset(predicted),
            validations, malformed, (len(gold_tokens & pred_tokens), len(pred_tokens), len(gold_tokens)),
        ))
    return tuple(rows)


def score_predictions(
    gold_cases: Iterable[GoldCase],
    predictions: Iterable[Mapping],
    documents: Mapping[str, SourceDocument],
    *,
    iou_thresholds: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> dict:
    if any(not 0 < value <= 1 for value in iou_thresholds):
        raise ValueError("IoU thresholds must be in (0, 1]")
    rows = _prepare(gold_cases, predictions, documents)
    classification = classification_metrics((row.truth for row in rows), (row.guess for row in rows))
    statuses = Counter(row.status for row in rows)
    classification["statuses"] = {key: statuses[key] for key in ("ok", "abstention", "failure", "missing")}
    classification["coverage"] = statuses["ok"] / len(rows)
    answered = [row for row in rows if row.status == "ok"]
    classification["selective_accuracy"] = (
        sum(row.truth == row.guess for row in answered) / len(answered) if answered else None
    )
    truth = set().union(*(row.gold_rationales for row in rows))
    predicted = set().union(*(row.predicted_rationales for row in rows))
    overlap_pairs = 0
    for spans in _keyed(predicted).values():
        spans = sorted(spans)
        for index, left in enumerate(spans):
            for right in spans[index + 1:]:
                overlap_pairs += max(left[2], right[2]) < min(left[3], right[3])
    citation_results = [item for row in rows for item in row.citations]
    valid = sum(item["valid"] for item in citation_results)
    return {
        "classification": classification,
        "citations": {
            "submitted": len(citation_results),
            "valid": valid,
            "invalid": len(citation_results) - valid,
            "validity_rate": valid / len(citation_results) if citation_results else None,
            "malformed_containers": sum(row.malformed_citations for row in rows),
            "cases_with_valid_citation": sum(bool(row.predicted_rationales) for row in rows),
            "case_valid_citation_coverage": sum(bool(row.predicted_rationales) for row in rows) / len(rows),
            "invalid_reasons": dict(Counter(item["reason"] for item in citation_results if not item["valid"])),
        },
        "evidence": {
            "implementation": "official-convention equivalent, not official scorer execution",
            "official_scorer_commit": ERASER_SCORER_COMMIT,
            "valid_citations_only": True,
            "overlapping_prediction_pairs": overlap_pairs,
            "hard_rationale": _hard_scores(truth, predicted),
            "token_rationale": _hard_scores(_tokens(truth), _tokens(predicted)),
            "partial_match_rationale": _partial_scores(truth, predicted, iou_thresholds),
        },
        "cases": [
            {
                "annotation_id": row.annotation_id, "article": row.article,
                "correct": row.truth == row.guess, "status": row.status,
                "valid_citations": sum(item["valid"] for item in row.citations),
                "submitted_citations": len(row.citations),
            } for row in rows
        ],
    }


def _resampled_metrics(rows: list[_CaseScore]) -> dict[str, float]:
    metrics = classification_metrics((row.truth for row in rows), (row.guess for row in rows))
    tp = predicted = truth = 0
    for row in rows:
        token_tp, token_predicted, token_truth = row.token_counts
        tp += token_tp
        predicted += token_predicted
        truth += token_truth
    return {
        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        "token_micro_f1": _prf(tp, predicted, truth)["f1"],
    }


def _quantile(values: list[float], probability: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * probability
    left, right = math.floor(position), math.ceil(position)
    return values[left] + (values[right] - values[left]) * (position - left)


def paired_cluster_bootstrap(
    gold_cases: Iterable[GoldCase],
    predictions_a: Iterable[Mapping],
    predictions_b: Iterable[Mapping],
    documents: Mapping[str, SourceDocument],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261213,
    confidence: float = 0.95,
) -> dict:
    """Percentile intervals for A minus B, resampling whole articles with replacement."""
    if type(n_bootstrap) is not int or n_bootstrap < 1 or not 0 < confidence < 1:
        raise ValueError("Positive bootstrap count and confidence in (0, 1) required")
    gold_cases = tuple(gold_cases)
    a = _prepare(gold_cases, predictions_a, documents)
    b = _prepare(gold_cases, predictions_b, documents)
    if any(not row.article for row in a):
        raise ValueError("Article-cluster bootstrap requires exactly one docid per case")
    clusters = defaultdict(list)
    for index, row in enumerate(a):
        clusters[row.article].append(index)
    articles = sorted(clusters)
    observed_a, observed_b = _resampled_metrics(list(a)), _resampled_metrics(list(b))
    samples = {metric: [] for metric in observed_a}
    rng = random.Random(seed)
    for _ in range(n_bootstrap):
        indices = [
            index for _ in articles for index in clusters[rng.choice(articles)]
        ]
        sample_a = _resampled_metrics([a[index] for index in indices])
        sample_b = _resampled_metrics([b[index] for index in indices])
        for metric in samples:
            samples[metric].append(sample_a[metric] - sample_b[metric])
    alpha = (1 - confidence) / 2
    return {
        "direction": "a_minus_b", "unit": "article", "clusters": len(articles),
        "examples": len(a), "n_bootstrap": n_bootstrap, "seed": seed,
        "confidence": confidence, "method": "paired percentile, linear quantiles",
        "warning": "Pilot intervals are exploratory; few article clusters are not confirmatory evidence.",
        "metrics": {
            metric: {
                "a": observed_a[metric], "b": observed_b[metric],
                "delta": observed_a[metric] - observed_b[metric],
                "ci_low": _quantile(values, alpha), "ci_high": _quantile(values, 1 - alpha),
            } for metric, values in samples.items()
        },
    }
