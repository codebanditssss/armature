# Armature experiment risks and stop rules

Status: independent design review, 2026-12-14. No model experiment, benefit measurement, customer validation or official-test run was performed for this document. It audits the parent brief against Captain reports KIKI-18, KIKI-19 and KIKI-20; their empirical research findings remain attributed to those reports.

This is the earlier experiment risk review, not a current product-completion
report. The bounded reviewer is now shipped separately from the still-paused
benchmark. The root README records current implementation and limits.

## 1. Verdict

The workflow is a defensible **product hypothesis**: help a professional check the comparison behind an existing trial-evidence row. It is not evidence that graph retrieval beats strong RAG, that the workflow saves review hours, or that it is novel. Full-context inference and the exact same extracted findings as a flat ledger are credible ways to eliminate the proposed graph advantage.

This phase must remain **official train/validation only**. Freeze methods before any later official-test inference. If scoped graph traversal loses or ties the strongest controls without a credible measured Pareto advantage, **stop the graph-performance thesis**. Do not rescue it with weaker retrieval, hidden preprocessing, selected errors, changed tasks or a handmade “official” test. An independently useful review workflow may remain worth evaluating; it is a different claim.

## 2. Evidence and scope already established

From KIKI-19's archive audit:

- Benchmark is **ERASER Evidence Inference**, not interchangeable with raw Evidence Inference v2. Train has 7,958 examples/1,924 papers; validation 972/247. The already-audited official test has 959/240. These are research audit counts, not scores obtained in this task.
- Task: reported intervention/comparator/outcome direction, three labels, plus source evidence. It does **not** validate dose, population, timepoint, applicability, cross-trial contradiction, clinical benefit, adjudication accuracy or review-time savings.
- Publisher archive: `https://www.eraserbenchmark.com/zipped/evidence_inference.tar.gz`; SHA-256 `6b748f359d745df79f05e0ed4edf57c19279955126c3b603cb46dc23d36e0555`.
- Official example boundaries prohibit information sharing. Use independent per-example source-only graph/index, even when another example references the same paper. Charge a complete cold build for each. Reuse, human corrections and multi-user history belong to a separate production experiment.
- Research already inspected test eligibility/schema. Do not call the later run pristine blind testing or an accepted leaderboard submission.

This phase may download the publisher archive into a restricted data area for integrity verification, but development loaders/model workers must not open, enumerate, embed or extract from test examples or test-only documents. A train/validation source shared with another split is used only through its authorized train/validation example. No test metadata-based “hard case” selection.

KIKI-18 smoke-tested real SelfGraph→HydraDB ingestion, bounded traversal, provenance and temporal mechanics. Regex output was inadequate for semantic roles; no semantic-model quality was established. Pin its verified SDK/server pair, not untested `latest`, and do not mistake stack execution for a useful extractor.

KIKI-20 documents direct/adjacent competition, including EvidenceHunt, Elicit, Consensus and prior evidence-compiler work; KIKI-19 additionally identifies DistillerSR and Trialstreamer. These establish prior art and substitutes, not incumbent failures or willingness to pay.

## 3. Correct the command contract now

**KIKI-19, “Reproducibility deliverable,” currently proposes cached scoring as `make eval`. That suggestion is superseded by the parent/event requirement.** No historical research report is silently rewritten here.

| Command | Required semantics |
|---|---|
| `make eval` | Fresh run: source ingestion/canonical validation, extraction, per-example graph/index build, retrieval, answer inference, scoring, metering and latency summaries for the configured arms/split. Creates a new run ID and all logs needed to regenerate every claimed number. Default split is validation. |
| `make score RUN=<id>` | Cached replay only: verify source/config/prediction hashes and execute pinned scorer/aggregators on immutable saved artifacts. Reproduces score calculations and historical accounting summaries; does **not** remeasure inference cost or latency. |
| Optional `make reproduce` / `make bench` | Aliases or explicitly narrower diagnostics, documented as such; cannot substitute for the full fresh `make eval` contract. |

Illustrative configuration: `make eval SPLIT=val ARMS=dense,hybrid,full,flat,graph CONFIG=configs/frozen-pilot.json`. Exact CLI spelling may follow the harness, but semantics may not change. This specification is not a claim that targets already exist.

Fresh means no cached extraction, answers, embeddings, per-example graphs/indexes or provider prompt-cache discount silently reused for a “cold” number. Model weights and a ready database process may be preloaded if identical across arms and disclosed; distinguish environment startup from per-example cold input processing. Record unavoidable provider caching/discounts and report actual charges; never label a cache hit a fresh cold extraction.

Within one paired run, generate the source-only extraction once for a graph/flat pair and supply **the exact immutable bytes** to both. Physically sharing this common computation is allowed for experimental pairing, but attribute its full cost/latency to each independently deployable method. `make eval` must regenerate it for a new fresh run. No cross-example artifact reuse.

Missing authorized model access produces a failed/blocked run with stage information, not fake scores, zero-cost unrun inference or a regex substitute advertised as equivalent. No uncontrolled/full-test spend, new purchases or external outreach is authorized.

## 4. Predeclare the comparison

Before observing system errors, save a dated/hash-pinned experiment plan with:

1. Train/validation IDs, deterministic sampling procedure and seed if running a pilot; number of examples and unique articles; all allowed exclusions with source-based reasons. Exclusions cannot depend on which method is wrong. Count run-time failures in the original denominator.
2. Primary claim and metric, comparator selection rule, quality/cost/latency tradeoff criteria, repeated-run plan and uncertainty procedure. A pilot subset is diagnostic, not “full validation” or “test.”
3. Input allowlist, schema/prompt/model versions, source normalization, chunking/retrieval configurations, context cap, tool/retry limits, hardware/concurrency and metering rates.
4. Development budget for each method and selected configuration. Give strong controls genuine validation tuning. Log model/provider changes and separate configuration-selection from final frozen validation reporting where possible; disclose reuse of validation for tuning.
5. Stop/continue criteria below. Numerical minimum meaningful improvement, noninferiority margin or cost/latency ceilings must be chosen **before** results, not reverse-engineered afterward. If no domain-grounded threshold is yet available, call the run exploratory rather than confirmatory.

The primary topology claim is: **with the same source, extracted findings and answer model, scoped relational traversal improves end-answer quality or a predeclared quality/resource frontier over the best non-graph control**. “It creates a plausible path” is not this claim.

### Required arms

| Arm | Strong implementation, not a token control | Risk it tests |
|---|---|---|
| Dense RAG | Same article, sentence/paragraph-aware chunks with headings, development-tuned overlap/top-k; competent pinned embeddings; original exact evidence text returned. | Does ordinary semantic retrieval already solve the task? |
| Hybrid + reranker + neighbor expansion | Lexical and dense candidates with documented fusion; strong pinned reranker; expand adjacent paragraphs/section heading and deduplicate under the final context cap. Give the same allowed tool access and count expansion/reranking costs. | Does explicit terminology/significance language and local context remove graph benefit? |
| Full-document | Complete supplied article, identical source/citation IDs, same final LLM and output budget. Reserve adequate question/output tokens. | Does retaining all qualifiers beat lossy extraction/retrieval? |
| Same-extraction flat ledger | Exact graph extraction JSON, including all competing findings, role labels, qualifiers, unknowns, warnings, quotes and provenance, serialized as records. Non-graph retrieval/reranking or full-ledger context tuned fairly on validation. Original source context remains available under the same tool/token budget. | Is any gain just extra LLM preprocessing or structured records rather than topology? |
| Scoped graph | Genuine supported SelfGraph source extraction, genuine HydraDB persistence and bounded typed traversal of reified comparison/finding/occurrence records; include alternatives and source context, not just a shortest path. | Does topology select the correct scoped evidence? |

The flat ledger is not an independently re-extracted set of facts, an inferior summary, or graph output with the useful qualifiers stripped. Publish its serializer and extraction hash equality assertion. Do not privilege graph-only rerankers, oracle role matching, calculators, retry/repair calls or gold evidence.

All arms use identical permitted source text/version, current legitimate query, final answer-model snapshot/decoding, constrained output schema, answer budget, allowed tools and retry budget. Context-limited arms share the same maximum final context budget. Full-document receives the complete article where it fits; do not truncate it merely to make retrieval necessary. Report actual tokens, not only caps. If a paper exceeds a selected model's real window, disclose it and use a predeclared fair long-document policy; do not claim “full document” for a truncated input.

Before any traversal-specific claim, test ablations if an apparent gain appears:

- Remove comparison/role edges while preserving candidate records and token budget.
- Retain only section/adjacency expansion.
- Graph-off over the same records.
- Diagnostic role/topology perturbations with original records unchanged, marked as artificial controls and not official gold examples.

Ablations must not silently remove information only from the control. A no-document diagnostic may probe question priors/public-benchmark contamination; it is not the competitive RAG baseline.

## 5. Leakage and extraction controls

### Source-only extraction

The extractor receives only the current example's permitted source text and non-answer metadata. It must be **question-blind**: no current ICO query, query-derived seed terms, gold class, rationale, evidence offsets or prior answers in extraction input, schema customization or source-selection logic. Query grounding happens after the frozen extraction, at retrieval/inference time.

Use separate typed payloads for model input and gold. Classification, gold `evidences`, exhaustive rationale files and label maps that reveal the answer belong only to a scorer process. Query itself is legitimate final inference input. Gold evidence must never determine chunks, span repairs, comparison links or fallback context.

Retain byte-level request manifests proving the allowlist. Add sentinel tests: inject distinctive fake gold fields into scorer fixtures and assert they never appear in extraction/retrieval/generation requests. Hash the exact extraction supplied to graph and flat arms. A passing data-schema check alone does not prove prompt hygiene; inspect serialized requests.

### Independent example environments

- Unique run/example namespace, graph/index and source identity boundary; no model memory/session reuse containing prior examples. Do not share a graph merely because document IDs match.
- Do not use SDK personal-preference/decision-learning passes for benchmark extraction. Clear or disable all conversational memory and human-review adapters.
- Use bounded, namespace-filtered native templates and paginate evidence. A partial/truncated graph or missing source cannot be called a valid complete extraction. Log extraction omissions and count failures.
- Gold remains scorer-only even after an error. Development fixes may use train/validation labels, but final reported configurations and analysis must disclose that tuning; never repair individual official-test graphs.
- Source normalization is identical for every arm. Preserve a deterministic canonical-character → official-token/sentence map. Native benchmark token offsets are **not** UI character offsets. Gold spans never drive that map.

### Production corrections are a separate condition

The UI's human correction makes a reviewed overlay and scoped draft-staleness events; it does not improve the untouched benchmark score retroactively. A correction demo is labeled “human-reviewed workflow,” has its own namespace/logs/costs, and is excluded from all unassisted metric numerators and denominators. If deliberately seeding an error to exercise the UI, say so; do not depict it as an actual baseline output.

## 6. Metrics, denominators and costs

Report every selected example for every arm, including malformed output, infrastructure failures, missing citations and abstentions. Do not improve accuracy by silently dropping failed builds.

- End answer: three-class accuracy, macro-F1 and confusion matrix. An abstention/unresolved prediction is a product-safe option, but is not a fourth gold class; it fails full-denominator classification accuracy. Fix macro-F1's label set to the three gold classes: abstentions/malformed/failure outputs contribute false negatives, not an accidentally introduced fourth averaged class. Show an error/abstention prediction column in the confusion table and report selective accuracy/coverage separately.
- Evidence: pinned official ERASER scorer output keys and configuration, with official token/sentence/span conventions as applicable. Validate adapters against known local fixtures. Do not call substring validity, retrieval recall or an LLM judge “official evidence F1.”
- Source integrity: fraction of all emitted citations satisfying exact source/version/bounds/substring checks; invalid/missing evidence reported separately. Exact quotation is necessary, not sufficient for correct role binding or entailment.
- Additional audits: preselected train/validation cases for correct comparison, qualifier reporting, high-confidence wrong answers and unsupported directional assertions, using a domain-review protocol. Distinguish human audit coverage from automatic metrics; no claimed 959-case clinical verification.
- Uncertainty: paired differences, clustered by source article, not independent-query intervals pretending repeated queries are independent. Report seeds/run variation, bootstrap procedure and intervals; disclose multiple arms/metrics and selection effects. A pilot can be underpowered; a noisy positive is not a proven benefit.

Cold per-example time:

`canonical validation + source-only extraction + graph/index build + retrieval/reranking/expansion + final generation + required validation/retries`

Record each stage and end-to-end wall clock at fixed disclosed concurrency. Scoring/report computation is measured separately from user-answer latency. Report p50/p95, total elapsed runtime, build/query subtotals, failure timeouts and queueing convention. Full-document still incurs its actual source preparation/tokenization/generation costs; it does not inherit fictitious graph build costs. Common physical extraction for graph/flat is attributed fully to both methods, not hidden.

Monetary accounting includes actual extraction/answer/embedding/reranking input/output tokens, provider cache reads/writes, retries/failed calls, pricing date/model snapshot, compute/storage assumptions and unpriced resources. “Unpriced” is not zero. Distinguish metered API charges from estimates and agent/development platform usage.

Production amortization may separately show measured `build + N × query` costs for stated reuse counts. It cannot replace official independent per-example cold accounting. Do not claim graph speed/cost savings without measured end-to-end comparison.

## 7. Risk register

Severity expresses potential invalidation of a claim, not a measured incident probability.

| Risk | Severity and concrete failure | Required mitigation / falsifier |
|---|---|---|
| Benchmark weakly tests role sensitivity | Critical to graph thesis. Trialstreamer's prior paper reported about 4% outcome variation across I+C links in its own annotated setting; this is **not an ERASER rate**. Outcome/evidence language alone may dominate. | Keep full benchmark target; analyze only predeclared train/validation role-sensitive slices, publish coverage, never present slice gains as whole-task gains. A weak/negative overall result stops the broad performance claim. |
| Extraction is the whole advantage | Critical. Extra semantic LLM calls solve the problem before traversal. | Exact-same-extraction flat arm, same original source access and metering. A tie/loss to flat stops topology attribution. |
| Baselines underengineered | Critical. Tiny chunks, no reranking or truncated full text manufacture a win. | Strong dense and hybrid/reranked/neighbor controls plus genuine full document, validation tuning and shared budgets. |
| Gold/query leakage | Critical. Query-shaped extraction or gold rationale repair appears accurate. | Model-input allowlist, question-blind extractor, scorer separation, sentinel/request audits and per-example isolation. Contaminated results are invalid, not publishable with a small caveat. |
| Scientific semantics erased | High. “Decrease” becomes benefit; null significance becomes equivalence; different populations become contradiction. | Constrained labels, scoped records, source bindings, explicit unknowns and professional-review language. Benchmark score cannot license applicability claims. |
| Scope/identity collapse | High. Default relation identity merges endpoint/type pairs across doses/findings/occurrences. | Reified, scoped stable IDs; separate canonical identities and source occurrences; opposing-findings persistence tests. |
| Quote/path mistaken for proof | High. Correct quote is attached to wrong comparison, or shortest path omits an alternative. | Separate occurrence validity from entailment/binding, retrieve competing findings, report incomplete/truncated context. No path means unknown. |
| Partial or racing store writes | High. Event saves but stale drafts do not; SDK writes partially complete. | Idempotent serialized publication/reconciliation, real HydraDB fault-injection, explicit pending state. No multi-step transaction assumption. |
| Hidden warm/cold or amortization advantage | High. Graph build off-clock, extraction reused across examples, cached replay presented as timing. | Correct `make eval` semantics, per-stage logs and full independent cold attribution. |
| Public benchmark contamination | High for interpretation. Pretraining may contain articles/questions/answers; metadata already audited. | Disclose public benchmark status, optional no-document diagnostic, no “blind”/contamination-free claims; diagnostics cannot prove absence of memorization. |
| Rights and redistribution | High. Dataset/code license applied to every PMC article. | Article-level rights manifest; official downloader + hashes rather than mirrored corpus; rights-cleared demo, controlled quote exports. |
| Novelty/demand overclaim | High to product thesis. Incumbents already offer extraction, citations and audit logs. | Describe a second-pass comparison-integrity hypothesis; benchmark is not customer validation. No invented incumbent gap or outreach in this phase. |
| Validation overfit or cherry-picking | High. Pick rows after seeing errors; repeated tuning recast as confirmation. | Predeclare pilot IDs/configuration-selection, full denominators, separate tuning/frozen reports and disclose exploratory analyses. |

## 8. Continue, stop or narrow

1. **Integrity failure**: leakage, unequal text/tool access, missing cold cost, malformed scoring adapter, rights failure: invalidate the affected run, fix the protocol and rerun only authorized train/validation work. Do not interpret it as evidence for or against graph quality.
2. **Graph loses/ties strongest control** without the predeclared credible Pareto advantage: stop the graph superiority thesis. Publish the loss/tie and limits. Do not weaken controls, swap benchmarks or highlight a handpicked rescue slice.
3. **Graph beats raw RAG but not same-extraction flat:** attribute any gain to extraction/structuring, not graph topology. Dependency tracking may remain a functional implementation choice, not a demonstrated answer-quality advantage.
4. **Positive validation indication:** require uncertainty analysis and role/topology ablations, verify equal inputs and all costs, then freeze a later evaluation package. No test invocation is authorized by a positive pilot.
5. **Workflow value still unknown:** test review reliability, critical comparison errors and time with qualified reviewers in a separately authorized study. No benchmark result establishes clinical utility or willingness to pay. If that workflow also has no advantage, stop that product thesis rather than making medical claims.

No numeric results should be placed in a pitch until produced by a valid run. A positive result must be described with its actual split, sample, configurations, uncertainty and limits; a negative result is an intended scientific outcome.

## 9. Implementation acceptance checklist

- [ ] Default loader/CLI permits only train/validation; test requires a future explicit frozen-release gate that remains closed this phase.
- [ ] Per-example source/index/graph namespaces are independent; no reusable human corrections or prior-answer memory.
- [ ] Serialized extraction requests are question/gold blind; sentinel tests prove prohibited fields are absent.
- [ ] Real SelfGraph→HydraDB integration is exercised with pinned versions and semantic structured extraction; no regex or mock result substituted for a model run.
- [ ] Dense, strong hybrid/rerank/neighbor, full-document, exact-same-extraction flat and scoped graph arms exist with matched final model/tools/budgets.
- [ ] Graph/flat extraction equality, source text equality and budget checks fail closed.
- [ ] Fresh `make eval` executes all stages and accounting; `make score` explicitly labels cached replay and historical timing/cost.
- [ ] Official metric adapter, malformed/abstention handling and full denominators are checked with local fixtures.
- [ ] Actual usage, retries, per-stage cold timing and failure states retained for every example/arm; no unmeasured benefit claims.
- [ ] Configuration, selection plan, source hashes, scorer pin, outputs and analysis manifests are sufficient for another authorized fresh run.
- [ ] Correction/staleness demo is labeled and isolated; no article corpus is mirrored into shared/public handoff.

Unchecked items are implementation/verification work, not completed assertions. The adjudication specification in [adjudication-ui.md](adjudication-ui.md) likewise describes required behavior rather than an already-tested interface.
