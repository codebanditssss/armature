import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from armature.data import (
    EvidenceSpan, GoldCase, LABELS, SourceDocument, ensure_dataset,
    freeze_pilot, load_gold, load_split,
)
from armature.scoring import (
    _hard_scores, _partial_scores, classification_metrics,
    paired_cluster_bootstrap, score_predictions, validate_citation,
)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "docs").mkdir()
        self.text = "  alpha  beta \n\n gamma delta epsilon\n"
        (self.root / "docs" / "article").write_bytes(self.text.encode())
        self.rows = [
            {
                "annotation_id": f"id-{index}",
                "classification": LABELS[index % 3],
                "query": f"query {index}",
                "docids": ["article"],
                "query_type": "DO_NOT_SEND",
                "evidences": [[{
                    "docid": "article", "start_token": 0, "end_token": 2,
                    "start_sentence": 0, "end_sentence": 1, "text": "GOLD_SECRET",
                }]],
            } for index in range(20)
        ]
        self.write_rows()

    def write_rows(self):
        for split in ("train", "val"):
            (self.root / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8",
            )

    def test_raw_source_and_exact_coordinates(self):
        doc = load_split(self.root, "val")[0].documents["article"]
        self.assertEqual(doc.text, self.text)
        self.assertEqual(doc.tokens, ("alpha", "beta", "gamma", "delta", "epsilon"))
        self.assertEqual(doc.token_char_spans, ((2, 7), (9, 13), (17, 22), (23, 28), (29, 36)))
        self.assertEqual(doc.sentence_token_spans, ((0, 2), (2, 5)))
        self.assertEqual(doc.sentence_char_spans, ((2, 13), (17, 36)))
        self.assertEqual(doc.quote(1, 3), "beta \n\n gamma")
        self.assertEqual(doc.char_to_token_span(9, 22), (1, 3))
        with self.assertRaises(ValueError):
            doc.char_to_token_span(10, 21)
        self.assertEqual(doc.char_to_token_span(10, 21, encompass=True), (1, 3))
        for bounds in ((-1, 5), (2, 2), (7, 9), (2, 999), (True, 5)):
            with self.assertRaises(ValueError):
                doc.char_to_token_span(*bounds)

    def test_official_space_tokenization_and_unicode_char_offsets(self):
        doc = SourceDocument.from_text("x", " café\tword  β \n\n last\vtoken\n")
        self.assertEqual(doc.tokens, ("café\tword", "β", "last\vtoken"))
        for token, (start, end) in zip(doc.tokens, doc.token_char_spans):
            self.assertEqual(doc.text[start:end], token)

    def test_raw_universal_newlines_do_not_rebuild_or_shift_char_coordinates(self):
        text = "alpha beta\r\ngamma\rdelta\n"
        doc = SourceDocument.from_text("x", text)
        self.assertEqual(doc.text, text)
        self.assertEqual(doc.tokens, ("alpha", "beta", "gamma", "delta"))
        self.assertEqual(doc.sentence_token_spans, ((0, 2), (2, 3), (3, 4)))
        self.assertEqual(doc.quote(1, 3), "beta\r\ngamma")

    def test_model_allowlist_and_question_blind_extraction(self):
        case = load_split(self.root, "val")[0]
        self.assertEqual(set(case.model_input()), {"query", "documents"})
        self.assertEqual(set(case.extraction_input()), {"documents"})
        serialized = json.dumps(case.model_input())
        self.assertNotIn("GOLD_SECRET", serialized)
        self.assertNotIn("classification", serialized)
        self.assertNotIn("evidences", serialized)
        self.assertNotIn("DO_NOT_SEND", serialized)
        self.assertNotIn(case.query, json.dumps(case.extraction_input()))
        old_input = case.model_input()
        self.rows[0]["classification"] = LABELS[1]
        self.rows[0]["evidences"] = [[{"deliberately": "invalid gold"}]]
        self.write_rows()
        self.assertEqual(load_split(self.root, "val")[0].model_input(), old_input)

    def test_gold_is_separate_and_preserved(self):
        gold = load_gold(self.root, "train")[0]
        self.assertEqual(gold.evidences[0][0].text, "GOLD_SECRET")
        self.assertEqual((gold.evidences[0][0].start_sentence, gold.evidences[0][0].end_sentence), (0, 1))
        self.assertFalse(hasattr(load_split(self.root, "train")[0], "classification"))

    def test_no_gold_fallback_for_source_ids(self):
        self.rows[0]["docids"] = []
        self.write_rows()
        with self.assertRaises(ValueError):
            load_split(self.root, "val")

    def test_train_val_only_and_subset_order(self):
        for loader in (load_split, load_gold):
            for split in ("test", "test_exhaustive", "../test", "dev"):
                with self.assertRaises(ValueError):
                    loader(self.root, split)
            cases = loader(self.root, "val", ["id-4", "id-1"])
            self.assertEqual([case.annotation_id for case in cases], ["id-4", "id-1"])
            with self.assertRaises(ValueError):
                loader(self.root, "val", ["missing"])
            with self.assertRaises(ValueError):
                loader(self.root, "val", ["id-1", "id-1"])

    def test_pilot_is_hash_predeclared_create_once_and_capped(self):
        path = self.root / "pilot.json"
        pilot = freeze_pilot(self.root, path)
        expected = sorted(
            (row["annotation_id"] for row in self.rows),
            key=lambda value: (hashlib.sha256(value.encode()).hexdigest(), value),
        )[:12]
        self.assertEqual(pilot["annotation_ids"], expected)
        self.assertEqual(freeze_pilot(self.root, path), pilot)
        with self.assertRaises(ValueError):
            freeze_pilot(self.root, path, limit=11)
        for limit in (0, 13, True):
            with self.assertRaises(ValueError):
                freeze_pilot(self.root, self.root / "other.json", limit=limit)
        self.rows[0]["classification"] = LABELS[2]
        self.write_rows()
        with self.assertRaises(ValueError):
            freeze_pilot(self.root, path)
        other = freeze_pilot(self.root, self.root / "label-change.json")
        self.assertEqual(other["annotation_ids"], expected)

    def test_downloader_extracts_only_allowlist_and_restores_modified_sources(self):
        cache = self.root / "cache"
        cache.mkdir()
        archive = cache / "evidence_inference.tar.gz"
        content = {
            "train.jsonl": (json.dumps(self.rows[0]) + "\n").encode(),
            "val.jsonl": (json.dumps(self.rows[1]) + "\n").encode(),
            "docs/article": self.text.encode(),
            "LICENSE": b"fixture license",
            "test.jsonl": b"NEVER_READ",
            "test_exhaustive.jsonl": b"NEVER_READ",
            "docs/test-only": b"NEVER_READ",
        }
        with tarfile.open(archive, "w:gz") as tar:
            for relative, data in content.items():
                member = tarfile.TarInfo(f"evidence_inference/{relative}")
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with patch("armature.data.ARCHIVE_SHA256", digest):
            root = ensure_dataset(cache)
            self.assertEqual(
                {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()},
                {"train.jsonl", "val.jsonl", "docs/article", "LICENSE", "download-manifest.json"},
            )
            (root / "docs/article").write_text("modified")
            ensure_dataset(cache)
            self.assertEqual((root / "docs/article").read_text(), self.text)
        with self.assertRaises(ValueError):
            ensure_dataset(cache)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.documents = {
            docid: SourceDocument.from_text(docid, "alpha beta\ngamma delta epsilon\n")
            for docid in ("article-a", "article-b")
        }
        self.gold = tuple(
            GoldCase(
                annotation_id, label, (docid,),
                ((EvidenceSpan(docid, start, end, 0, 1, "scorer-only"),),),
            )
            for annotation_id, label, docid, start, end in (
                ("a", LABELS[2], "article-a", 0, 2),
                ("b", LABELS[0], "article-a", 1, 3),
                ("c", LABELS[1], "article-b", 4, 5),
            )
        )
        self.predictions = [
            self.prediction("a", LABELS[2], "article-a", 0, 2),
            self.prediction("b", LABELS[2], "article-a", 2, 4),
            {"annotation_id": "c", "classification": None, "status": "abstention", "citations": []},
        ]

    def prediction(self, annotation_id, label, docid, start, end):
        return {
            "annotation_id": annotation_id, "classification": label, "status": "ok",
            "citations": [{
                "docid": docid, "start_token": start, "end_token": end,
                "quote": self.documents[docid].quote(start, end),
            }],
        }

    def test_full_denominator_three_class_macro_f1(self):
        result = score_predictions(self.gold, self.predictions, self.documents)["classification"]
        self.assertEqual(result["denominator"], 3)
        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 9)
        self.assertAlmostEqual(result["coverage"], 2 / 3)
        self.assertEqual(result["selective_accuracy"], .5)
        self.assertEqual(result["statuses"], {"ok": 2, "abstention": 1, "failure": 0, "missing": 0})
        self.assertEqual(result["confusion_matrix"][LABELS[1]]["__unanswered__"], 1)

    def test_missing_malformed_failure_and_abstention_never_drop_cases(self):
        for predictions in (
            [],
            [{"annotation_id": "a", "classification": "not a label"}],
            [{"annotation_id": "a", "classification": LABELS[2], "status": "failure"}],
            [{"annotation_id": "a", "classification": LABELS[2], "status": "abstention"}],
        ):
            result = score_predictions(self.gold, predictions, self.documents)
            self.assertEqual(result["classification"]["denominator"], 3)
            self.assertEqual(result["classification"]["accuracy"], 0)
            self.assertEqual(result["classification"]["macro_f1"], 0)
            self.assertEqual(result["evidence"]["token_rationale"]["instance_micro"]["f1"], 0)

    def test_hard_span_token_and_iou_official_convention_fixture(self):
        result = score_predictions(self.gold, self.predictions, self.documents)["evidence"]
        hard = result["hard_rationale"]
        self.assertAlmostEqual(hard["instance_micro"]["p"], 1 / 2)
        self.assertAlmostEqual(hard["instance_micro"]["r"], 1 / 3)
        self.assertAlmostEqual(hard["instance_micro"]["f1"], .4)
        self.assertAlmostEqual(hard["instance_macro"]["f1"], 1 / 3)
        token = result["token_rationale"]
        self.assertAlmostEqual(token["instance_micro"]["p"], 3 / 4)
        self.assertAlmostEqual(token["instance_micro"]["r"], 3 / 5)
        self.assertAlmostEqual(token["instance_micro"]["f1"], 2 / 3)
        self.assertAlmostEqual(token["instance_macro"]["f1"], .5)
        loose, middle, strict = result["partial_match_rationale"]
        self.assertAlmostEqual(loose["micro"]["r"], 2 / 3)
        self.assertAlmostEqual(middle["micro"]["f1"], .4)
        self.assertEqual(middle["micro"], strict["micro"])

    def test_official_group_union_and_duplicate_span_deduplication(self):
        gold = self.gold[0]
        duplicate_gold = GoldCase(gold.annotation_id, gold.classification, gold.docids, gold.evidences * 2)
        prediction = self.predictions[0].copy()
        prediction["citations"] = prediction["citations"] * 2
        result = score_predictions([duplicate_gold], [prediction], self.documents)
        self.assertEqual(result["evidence"]["hard_rationale"]["instance_micro"]["f1"], 1)
        self.assertEqual(result["citations"]["submitted"], 2)

    def test_partial_match_retains_official_many_to_one_behavior(self):
        truth = {("a", "d", 0, 4)}
        predicted = {("a", "d", 0, 3), ("a", "d", 1, 4)}
        result = _partial_scores(truth, predicted, (.5,))[0]
        self.assertEqual(result["micro"]["r"], 2)
        self.assertEqual(result["micro"]["p"], 1)
        self.assertAlmostEqual(result["micro"]["f1"], 4 / 3)

    def test_empty_evidence_convention_is_defined_as_zero(self):
        self.assertEqual(_hard_scores(set(), set())["instance_micro"], {"p": 0, "r": 0, "f1": 0})

    def test_raw_char_citation_and_exact_quote_validation(self):
        doc = self.documents["article-a"]
        start, end = doc.token_span_chars(1, 3)
        citation = {"docid": doc.docid, "start": start, "end": end, "quote": doc.text[start:end]}
        validated = validate_citation(citation, self.documents)
        self.assertTrue(validated["valid"])
        self.assertEqual((validated["start_token"], validated["end_token"]), (1, 3))
        self.assertFalse(validate_citation({**citation, "quote": "invented"}, self.documents)["valid"])
        self.assertFalse(validate_citation({**citation, "start": True}, self.documents)["valid"])
        self.assertFalse(validate_citation({**citation, "start_token": 0, "end_token": 2}, self.documents)["valid"])
        partial = {**citation, "start": start + 1, "quote": doc.text[start + 1:end]}
        self.assertTrue(validate_citation(partial, self.documents)["valid"])

    def test_citations_are_scoped_and_invalidity_not_misrepresented_as_evidence(self):
        prediction = self.predictions[0].copy()
        prediction["citations"] = [
            self.predictions[0]["citations"][0],
            self.predictions[0]["citations"][0] | {"quote": "wrong"},
            {"docid": "article-b", "start_token": 0, "end_token": 1, "quote": "alpha"},
        ]
        result = score_predictions(self.gold, [prediction], self.documents)
        self.assertEqual(result["citations"]["submitted"], 3)
        self.assertEqual(result["citations"]["valid"], 1)
        self.assertEqual(result["citations"]["invalid"], 2)
        self.assertAlmostEqual(result["citations"]["validity_rate"], 1 / 3)
        self.assertTrue(result["evidence"]["valid_citations_only"])

    def test_malformed_citation_container_is_reported(self):
        prediction = self.predictions[0] | {"citations": "not a list"}
        result = score_predictions(self.gold, [prediction], self.documents)
        self.assertEqual(result["citations"]["malformed_containers"], 1)
        self.assertIsNone(result["citations"]["validity_rate"])
        self.assertEqual(result["citations"]["case_valid_citation_coverage"], 0)

    def test_nonidentical_overlapping_predictions_are_explicitly_flagged(self):
        prediction = self.predictions[0].copy()
        prediction["citations"] = [
            self.predictions[0]["citations"][0],
            self.prediction("a", LABELS[2], "article-a", 1, 3)["citations"][0],
        ]
        result = score_predictions(self.gold, [prediction], self.documents)
        self.assertEqual(result["evidence"]["overlapping_prediction_pairs"], 1)

    def test_duplicate_and_unknown_predictions_raise(self):
        for predictions in (
            [self.predictions[0], self.predictions[0]],
            [{"annotation_id": "unexpected"}],
        ):
            with self.assertRaises(ValueError):
                score_predictions(self.gold, predictions, self.documents)

    def test_classification_macro_is_fixed_three_labels_not_observed_labels(self):
        result = classification_metrics([LABELS[0]], [LABELS[0]])
        self.assertEqual(result["accuracy"], 1)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)

    def test_paired_bootstrap_is_clustered_paired_reproducible_and_directional(self):
        perfect = [
            self.prediction(
                case.annotation_id, case.classification, case.docids[0],
                case.evidences[0][0].start_token, case.evidences[0][0].end_token,
            ) for case in self.gold
        ]
        kwargs = dict(n_bootstrap=100, seed=4)
        result = paired_cluster_bootstrap(self.gold, perfect, [], self.documents, **kwargs)
        self.assertEqual(result, paired_cluster_bootstrap(self.gold, perfect, [], self.documents, **kwargs))
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["examples"], 3)
        self.assertEqual(result["direction"], "a_minus_b")
        self.assertEqual(result["metrics"]["accuracy"]["delta"], 1)
        self.assertEqual(result["metrics"]["accuracy"]["ci_low"], 1)
        self.assertEqual(result["metrics"]["token_micro_f1"]["ci_high"], 1)
        paired = paired_cluster_bootstrap(self.gold, perfect, perfect, self.documents, **kwargs)
        for metric in paired["metrics"].values():
            self.assertEqual((metric["delta"], metric["ci_low"], metric["ci_high"]), (0, 0, 0))
        reverse = paired_cluster_bootstrap(self.gold, [], perfect, self.documents, **kwargs)
        self.assertEqual(reverse["metrics"]["accuracy"]["delta"], -1)

    def test_bootstrap_rejects_invalid_parameters_or_multidocument_clusters(self):
        for kwargs in ({"n_bootstrap": 0}, {"confidence": 1}):
            with self.assertRaises(ValueError):
                paired_cluster_bootstrap(self.gold, [], [], self.documents, **kwargs)
        case = self.gold[0]
        multi = GoldCase(case.annotation_id, case.classification, tuple(self.documents), case.evidences)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap([multi], [], [], self.documents, n_bootstrap=1)


if __name__ == "__main__":
    unittest.main()
