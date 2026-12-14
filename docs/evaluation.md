# Armature train/validation evaluation contract

This is a development harness for **ERASER Evidence Inference**, not a test-set
result, clinical validation, or an official leaderboard submission. It evaluates
reported statistical direction and supporting evidence, not whether a treatment
is beneficial. No significant difference does not establish equivalence.

## Reproducible inputs and holdout boundary

Publisher archive:
<https://www.eraserbenchmark.com/zipped/evidence_inference.tar.gz>

SHA-256:
`6b748f359d745df79f05e0ed4edf57c19279955126c3b603cb46dc23d36e0555`.

`ensure_dataset(cache_dir)` downloads that archive, verifies its complete hash
even when cached, and returns `cache_dir/evidence_inference`. It materializes
only `train.jsonl`, `val.jsonl`, `LICENSE`, and documents named in the **source
`docids`** of those splits. It never opens, parses, or extracts test annotations,
exhaustive test rationales, or test-only source documents. Archive headers are
traversed to find permitted members; no model uses the compressed archive.
`download-manifest.json` records hashes of every materialized file. Repeating
preparation restores changed local source files from the verified archive.

Actual verified development denominators:

| Official split | Queries | Articles |
|---|---:|---:|
| train | 7,958 | 1,924 |
| val | 972 | 247 |

Both loaders reject all other split names, including `test` and
`test_exhaustive`. This implementation does not authorize a later test run.
Freeze prompts, models, retrieval, schemas, budgets, and scorer before separately
authorizing any test evaluation. The prior research inspected public test
metadata for eligibility; do not call the overall project a pristine blind
holdout.

### Predeclared pilot

Call `freeze_pilot(dataset_dir, manifest_path, limit=12)` **before inference**.
It selects at most 12 validation annotation IDs by ascending
`sha256(utf8(annotation_id))`, breaking ties by ID. No labels, rationales,
document length, retrieval results, or model outputs enter selection. The
create-once manifest records IDs, rank hashes, population size, archive hash,
and validation-file hash. An existing different manifest raises an error;
it is never silently overwritten or reselected.

The runner integration also supports an explicit keyword-only `split="train"`;
the default remains validation. A train freeze must use its own manifest, never
replace the predeclared validation pilot.

The frozen `artifacts/pilot-val.json` contains, in order:

```text
5848 4076 6167 6955 4541 2379 4539 5728 4009 6572 6598 9686
```

Validation file SHA-256:
`7fe099b3ed7a82c1e523597e902d15c7858b79c65f0ac0ffba5170b8768a7408`.
This is an exploratory pilot, not a representative full-validation estimate.

## Python interfaces and leakage boundary

The modules require only Python's standard library. From the project root:

```python
from armature.data import ensure_dataset, freeze_pilot, load_split, load_gold
from armature.scoring import score_predictions, paired_cluster_bootstrap

root = ensure_dataset(".cache")
pilot = freeze_pilot(root, "artifacts/pilot-val.json", limit=12)
cases = load_split(root, "val", annotation_ids=pilot["annotation_ids"])

# Run fresh inference here using ONLY ModelCase inputs.
# predictions = [...]

# Only the scoring phase receives gold:
gold = load_gold(root, "val", annotation_ids=pilot["annotation_ids"])
documents = {docid: doc for case in cases for docid, doc in case.documents.items()}
# scores = score_predictions(gold, predictions, documents)
```

`load_split(dataset_dir, split, annotation_ids=None) -> tuple[ModelCase, ...]`.
Requested IDs determine order; unknown or duplicate IDs raise an error.

```text
ModelCase(
  annotation_id: str,                 # routing only, not semantic model input
  query: str,
  documents: dict[str, SourceDocument]
)
SourceDocument(
  docid: str,
  text: str,
  tokens: tuple[str, ...],
  token_char_spans: tuple[tuple[int, int], ...],
  sentence_token_spans: tuple[tuple[int, int], ...],
  sentence_char_spans: tuple[tuple[int, int], ...]
)
```

`case.model_input()` explicitly allowlists `{query, documents}`.
`case.extraction_input()` returns `{documents}` only, with **no query**.
Both construct new dictionaries containing source fields only. `classification`,
`evidences`, `query_type`, and unknown raw annotation fields are never copied.
Do not hand raw JSONL rows, dataset paths, `GoldCase`, or scorer outputs to
extractors/retrievers/models. Source selection uses `docids`, never gold evidence.
The local dataset contains gold; this is a typed process boundary, not an OS
sandbox. The runner must enforce which objects and files each phase can access.

`load_gold(...) -> tuple[GoldCase, ...]` is scorer-only:

```text
GoldCase(annotation_id, classification, docids, evidences)
EvidenceSpan(docid, start_token, end_token, start_sentence, end_sentence, text)
```

`docids` and evidence groups are tuples; each evidence span preserves its
original token/sentence coordinates and gold text.

### Exact source coordinates

`SourceDocument.text` is the publisher's raw file bytes decoded as UTF-8:
no article reconstruction, whitespace normalization, Unicode normalization,
or sentence resegmentation. Offsets are **Python Unicode character indices**,
not UTF-8 byte indices, JavaScript UTF-16 indices, or LLM tokenizer positions.
All intervals are `[start, end)`; source tokens follow the official scorer's
nonempty, stripped lines with literal-space splitting and empty-token filtering.
Sentence indices refer to those nonempty supplied lines, not new NLP sentences.

`document.token_span_chars(start_token, end_token)` validates a nonempty,
in-bounds integer token interval and returns its raw character boundaries.
`document.quote(...)` returns the exact corresponding raw substring, including
internal spaces/newlines.
`document.char_to_token_span(start, end, encompass=False)` requires exact token
boundaries. With `encompass=True`, it returns all tokens overlapping the exact
raw character citation; it rejects whitespace-only spans. This conservative
projection is used for evidence scoring of raw-character citations.

All train/val token and sentence-token sequences were compared with the
unchanged official `load_documents` function and matched (1,924 train and 247
val articles). All development gold token intervals were in bounds; these
files contained neither CR nor a leading BOM.

## Prediction and scoring contracts

```python
score_predictions(
    gold_cases, predictions, documents,
    *, iou_thresholds=(0.1, 0.5, 0.9)
) -> dict
```

`gold_cases` is an iterable of `GoldCase`. `documents` maps document IDs to
`SourceDocument`. Predictions are mappings:

```json
{
  "annotation_id": "routing ID",
  "classification": "significantly increased",
  "status": "ok",
  "citations": [
    {"docid": "article ID", "start": 10, "end": 20, "quote": "exact text"}
  ]
}
```

Allowed labels, in fixed reporting order:

1. `significantly decreased`
2. `no significant difference`
3. `significantly increased`

`status` is `ok`, `abstention`, or `failure`; absent status defaults to `ok`.
Use a null classification and empty citation list for an abstention/failure.
Unknown labels or statuses count as failures even if other fields look valid.
Absent prediction records count as `missing`, never disappear from denominators.
Duplicate or unexpected annotation IDs raise an error instead of choosing an
arbitrary record. The runner should convert malformed raw model responses to
one failure record per expected ID.

Token citations `{docid, start_token, end_token, quote}` are also supported.
If raw and token coordinates coexist they must agree under conservative
character-to-token projection. `validate_citation(citation, documents)` can be
called independently without gold; pass only that case's permitted documents.

### Returned metrics

- `classification`: full-denominator three-class accuracy, fixed-three-class
  macro-F1, per-class precision/recall/F1/support, confusion matrix with an
  explicit `__unanswered__` column, status counts, coverage, and additional
  selective accuracy. Absent classes have F1 zero, including in pilot/bootstrap
  samples. Failure/abstention labels never become a fourth macro-F1 class.
- `citations`: submitted/valid/invalid counts, exact validity rate (null if no
  citation was submitted), malformed-container count, invalid reasons, and
  fraction of **all cases** with a valid citation. A valid citation must name a
  case-permitted document, have valid nonempty coordinates, and quote the raw
  source substring exactly. Validity establishes provenance, **not entailment**.
- `evidence.hard_rationale`: exact-span precision/recall/F1.
- `evidence.token_rationale`: union-token precision/recall/F1.
- `evidence.partial_match_rationale`: span IoU precision/recall/F1 at the
  explicitly recorded thresholds.
- `cases`: per-case routing ID, article ID, correctness/status, and citation
  counts for audit. This scorer output must not flow back into inference.

### Official scorer provenance and limitations

Inspected official source:
[rationale_benchmark/metrics.py](https://github.com/jayded/eraserbenchmark/blob/36467f1662812cbd4fbdd66879946cd7338e08ec/rationale_benchmark/metrics.py)
and `utils.py`, commit
`36467f1662812cbd4fbdd66879946cd7338e08ec`.

Source hashes:

```text
metrics.py  8b11a0814f419937c910973aaf248f3754de36386bb0478982b049e3768f19d8
utils.py    d84c226647e2bb814f4ed65fba7bfa1620f5b6f23e182e87dbd5bf14912ca606
```

This is a **dependency-free official-convention equivalent**, not execution of
the complete official scorer/CLI. It avoids requiring Torch/SciPy/scikit-learn
just for hard rationales. The mapping to official output keys is:

| Harness key | Official CLI key/function |
|---|---|
| `hard_rationale` | `rationale_prf` / `score_hard_rationale_predictions` |
| `token_rationale` | `token_prf` / same function on unit token spans |
| `partial_match_rationale` | `iou_scores` / `partial_match_score` |

Evidence groups are unioned, exact spans deduplicated, tokens unioned, and
macro hard/token P/R/F1 averaged over annotation-document pairs as in the
official functions. IoU macro F1 is F1 of macro P/R, **not** mean per-pair F1;
macro precision includes predicted pairs and macro recall includes gold pairs.
The official partial matcher independently matches each prediction to its best
gold span, not one-to-one. Multiple predicted spans may therefore produce
recall greater than one; this behavior is deliberately retained and fixture
tested, not capped or presented as a new metric.

Important explicit departures/limits:

- Empty predictions score zero, rather than the official hard function's
  division-by-zero or CLI's conditional skipping. This preserves failure
  denominators.
- Answer scoring extends official three-class conventions to failed/missing
  answers and explicitly fixed three-class macro averaging.
- Invalid citations are counted in citation validity but **excluded** from
  evidence coordinates. Evidence scores are prominently marked
  `valid_citations_only`; do not present evidence precision without the
  accompanying validity and full-case citation coverage.
- Raw-character citations are conservatively projected to overlapping source
  tokens. Their exact raw coordinates/quotes remain available in predictions.
- Overlapping nonidentical predicted spans are measured by the pure functions;
  `overlapping_prediction_pairs` records them. The official CLI's format
  verifier rejects overlaps, so such runs are not official-submission-ready.
- Soft-token/sentence AUPRC, average precision, ROC-AUC, comprehensiveness,
  sufficiency, and faithfulness are **not computed**. No fabricated model
  probabilities or counterfactual model calls substitute for them.

Verification: `tests/test_data_scoring.py` contains fixed numeric fixtures for
span/token/IoU scoring and pathological/empty cases. Additionally, the unchanged
official pure functions were AST-selected from the hash-verified source and
executed against 100 seeded synthetic fixtures: hard-span, token, and IoU
outputs matched exactly. This validates those functions, not the whole official
CLI. Local verification metadata is `.cache/scorer-parity.json`; no benchmark
test example participated.

Reproduce the 100 synthetic fixture comparisons (only two small official source
files are downloaded; no dataset is downloaded or copied):

```sh
python3 scripts/check_scorer_parity.py
```

Optionally repeat the complete train/val tokenizer audit against already
prepared local data:

```sh
python3 scripts/check_scorer_parity.py --dataset-dir .cache/evidence_inference
```

The script verifies both source hashes before executing the selected, unchanged
pure functions. It intentionally does not import the heavyweight official
package or execute its CLI. Cached source hash mismatches fail closed.

## Paired uncertainty

```python
paired_cluster_bootstrap(
    gold_cases, predictions_a, predictions_b, documents,
    *, n_bootstrap=2000, seed=20261213, confidence=0.95
) -> dict
```

All queries from an article are one cluster. Draw the same article clusters
with replacement for both arms, preserve every query and repeated cluster
multiplicity, recompute metrics, and report percentile intervals for **A minus
B** accuracy, fixed-three-class macro-F1, and token-micro-F1. Quantiles use
linear interpolation. Missing/failing answers remain in each resample.
The implementation rejects multi-document cases because a single article
cluster would be ambiguous. Do not bootstrap queries independently or treat
12 pilot cases/few articles as confirmatory evidence.

## Fresh evaluation versus replay

### Implemented source-ID protocol and paid-request guard

The active local/GMI profiles use `extraction_citations="source_ids"`.
Question-blind extraction receives only a document identifier and canonical
compact source spans, over every1500-token chunk with one-sentence overlap.
The model selects supplied IDs rather than copying quotes or calculating
offsets. Code maps IDs to exact full-source occurrences, counting overlapping
matches. Unknown/out-of-chunk IDs fail atomically; no partial article or
query-conditioned repair is admitted. Identical grounded record IDs are
deduplicated after all chunks succeed. Chunk boundaries can lose cross-chunk
clinical context; coordinate validity does not establish entailment.

Final answers use the same source-ID schema in every arm. Submitted payloads
have canonical JSON rendering and exact UTF-8 hashes; graph and `flat_roles`
must submit byte-identical inputs. Rejected/duplicate IDs count explicitly as
invalid submissions, attempted-answer time survives resolution failure, and
label-task classification is reported separately from grounded classification.

GMI reasoning tokens exceeded requested output caps in actual diagnostics.
Before each paid call the adapter therefore reserves the full saved catalog
context at the maximum catalog tier price, currently$15.75, not the requested
output size. Only valid complete usage reconciles that reservation; failed or
unknown usage retains it. The next reservation must fit under the declared
$25 run ceiling. Exhaustion writes an incomplete manifest and prevents all
comparative scoring. This assumes catalog bounds/prices are honored and is
per provider instance/run, not an account-level billing cap. Do not restart a
hosted run to evade an unresolved hold. Local fallback is a separate condition.

Manifests hash active extraction/answer prompts and schemas, module code,
config, saved GMI catalog, source bytes and frozen pilot. Hosted alias weights
and provider-managed cache state remain unverified; identical requested aliases
do not prove an immutable hosted snapshot. Usage-times-catalog-rate amounts are
estimates, not verified invoices.

Local-only execution shards optionally select pilot indices modulo a fixed shard
count **after freezing the original full pilot**. Every case still gets an
independent cold source graph/index. Shards seal raw measurements and cannot
independently score. Merge requires every unique shard, complete case×arm
coverage, identical inference/code/model/config/hardware, unchanged sources and
split, and matching raw-file seals. Only their complete original-pilot union is
scored. Original raw bytes and provenance are retained for independent replay.
The combined latency/cost values are originally measured per-case history, not
new measurements at merge time. Hosted sharding is rejected to prevent financial
hold evasion. Freeze all code/settings before the first validation shard.

`make eval` must perform **fresh per-example ingestion/index and graph
construction, inference, scoring, real cost accounting, and build-plus-query
latency measurement**. Reusing the verified immutable download is fine;
reusing extraction, graph/index state, embeddings, retrieval decisions, or
answers is not a fresh run. Build an independent source-only namespace for
each example, even for repeated queries about the same article. Do not share
answers, corrections, or query-conditioned extraction between examples.

`make score` alone replays cached prediction artifacts. It must not be called
fresh inference, fresh timing, or a measured cost run.

These modules deliberately generate **no cost or latency measurements**.
The main runner owns provider response usage, retries, real token billing
against a frozen price schedule, embedding/reranking/extraction/final-answer
usage, per-example cold ingestion, wall-clock timing, and failure records.
Capture failures and partial spend too. Missing usage is unknown, not zero;
missing credentials mean blocked inference, not benchmark abstention by a
model that was never called.

Use equal source text, final model, decoding, output schema, query parsing,
context and retry budgets across strong dense, hybrid/rerank/neighbors,
full-context, same-extraction flat-ledger/role-aware controls, and graph arms.
Charge all extraction and graph construction, and expose exact extracted facts
to the flat controls. Retrieval/extraction may not consult gold or scorer
outputs. A graph path is not proof of source entailment. Report losses honestly.

## Rights and local verification

Keep the official archive and full articles in ignored local cache only;
publish code, download instructions, hashes, manifests, and aggregate results,
not a new corpus mirror. Preserve the archive's license and article IDs.
The archive's MIT notice and the scorer repository's Apache-2.0 license do not
clear every underlying article for commercial redistribution. PMC article
licenses vary; demo displays require article-level rights review.

Run the offline fixture suite:

```sh
python3 -m unittest discover -s tests -p test_data_scoring.py -v
```

The suite uses synthetic source text and a synthetic archive; it makes no
network requests, reads no test data, and invokes no paid/model APIs.
