# Exploratory validation pilot

This is a frozen 12-case validation pilot across 11 articles, not the official
test or clinical validation. On classification accuracy, graph scored 9/12,
dense 11/12 and hybrid 12/12. The graph did not outperform those baselines.
The sample is too small to establish general performance.

| Method | Accuracy | Token rationale micro F1 | Historical total p50 |
|---|---:|---:|---:|
| Dense | 11/12 | 0.343 | 418 s |
| Hybrid with reranking | 12/12 | 0.376 | 979 s |
| Full context | 11/12 | 0.448 | 605 s |
| Flat extraction | 8/12 | 0.396 | 1,965 s |
| Role-aware flat | 9/12 | 0.377 | 1,896 s |
| Graph | 9/12 | 0.377 | 1,911 s |

All 12 cases remain in each denominator, including abstentions and failures.
The flat arm had three failed predictions. Graph and role-aware flat use
identical selection semantics; this pilot does not establish a topology
advantage. Citation validity is not evidence entailment. Full aggregate
metrics, status counts and p95 timings are in
[validation-pilot-summary.json](validation-pilot-summary.json).

All arms use the same pinned local Qwen3-14B answer model and independent
per-case source indexing; graph and flat controls share question-blind
extraction only within each case. The run recorded 3,419 successful model
requests and 1,331,713 tokens. External API spend was zero; compute cost is
unknown. Per-arm totals charge common cold preprocessing independently.
Startup, dataset verification, global case construction and scoring are not
included in those component times. The reported times are historical, not
remeasured during scoring replay.

The final four cases ran on separate identity-matched workers in parallel,
an exception to the original frozen sequential schedule. Earlier infrastructure
failures and the interrupted shard were excluded and preserved separately.
One additional primary-machine failed-attempt directory was deleted in error;
its prior contents are unavailable. No official test or selective subset was
scored. The evidence scorer implements the official convention, but is not
an execution of the official scorer CLI.

## Frozen inputs

SHA-256 values unless otherwise noted:

- [Configuration](../configs/local-pilot.json): `fbec10324a7512645876764afe9970988b505cb7d406f824611d84dc4b4a0c8e`
- [Selected pilot](../artifacts/pilot-val.json): `6bfc2a2c2a1da406abe2b5120f2435993ea28e2d70819bbb9eed89c397c006d1`
- [Full freeze](../artifacts/validation-freeze.json): `aa3dbff952393f807bd4fa622eb62d8101f328bb696b20304d33de4e261d6f4f`
- ERASER archive: `6b748f359d745df79f05e0ed4edf57c19279955126c3b603cb46dc23d36e0555`; validation split: `7fe099b3ed7a82c1e523597e902d15c7858b79c65f0ac0ffba5170b8768a7408`
- Source-hash map digest: `d41def7a43e705dde8e694abe628e80460d710180413205d9e8f2b4d79d5a395`, using sorted-key UTF-8 JSON as in `armature.contracts.digest`. Pilot source texts and raw run outputs are not included in this repository.
- [Model pins](../configs/local-models.json): `43d47c761bde235a62c0e5af9385ef532e4b14dd209043aa9a07fc97fc1fdb15`. Chat GGUF: `a0dfe649137410b7d82f06a209240508e218f32f5b6fd81b69d6932160cfcd9d`; embedding GGUF: `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439`.
- [Scoring implementation](../armature/scoring.py): `8270380b11ee648f2bf7c0476e80d816c2a5074026d8e61d71fea9d1ee0d323c`. Official scorer reference commit: `36467f1662812cbd4fbdd66879946cd7338e08ec`.
- Result summary before public aggregation: `d947830cd0cdf60b623d341c11b68f1cc6f42540d80cbb5fb2b856257d15a13d`.

The freeze records the remaining source, code, prompt and schema hashes.
SelfGraph was pinned to `3b3025361b1e9800051a071817220ece74ab0b5b`;
the HydraDB image digest was
`sha256:6edb164cfe06015443bbc67003c68ee5e04e42b2d4f088779867ff1654b9bc0b`.

## Reproduction

The original raw runs are not public because they contain source excerpts.
Consequently, the published aggregate cannot be independently replayed from
this repository alone. A new run is a separate measurement and may differ.

On a **fresh isolated Linux machine**, install the
[development prerequisites](development.md#prerequisites), then:

```sh
make setup
make local-setup
make db-up
make local-serve
```

Keep `make local-serve` running. In a second terminal:

```sh
make eval CONFIG=configs/local-pilot.json RUN=runs/independent-pilot
```

This downloads the pinned train/validation data as needed and performs fresh
inference for all pilot cases. It can take many CPU hours. `make db-up` replaces
the local benchmark container, so do not run it against a workspace whose
benchmark database must be preserved. Verify article rights separately; the
dataset notice does not relicense every article.

After a completed run, `make score RUN=runs/independent-pilot` replays its
cached outputs without rerunning inference or measuring fresh timing. See the
[evaluation protocol](evaluation.md) for selection, controls and scoring.
