# ARMATURE

**Review one clinical-trial evidence row against its exact source, record a decision, and see which draft claims need review.**

This is a working, bounded reviewer, not a clinical-validation system or a benchmark-performance claim. The evidence-folio interface uses the real FastAPI API, genuine SelfGraph and HydraDB. It contains no embedded fake project data.

Walkthrough state, completed-import receipts, runtime availability and measured
timings describe the original verified development workspace. A fresh clone
contains the licensed saved example, not that workspace's private runtime,
imports, installed weights or ongoing services.

## Open the app

The Capy preview is **ARMATURE · Evidence reviewer**, route `/`.

- **Review queue** opens the existing comparisons.
- Read the ordered intervention, comparator, outcome and reported direction.
- The center pane preserves canonical article text. **Locate quote** highlights the exact saved code-point occurrence. Opening a candidate never changes the row.
- **Browse all extraction candidates** searches alternatives without silently filtering or re-ranking the server's findings.
- **Correct row**, **Accept row** and **Reject row** require a reviewer label and rationale. Accept/correct also require a source-binding attestation.
- **Preview impact** shows changed fields, source-scope mismatches and direct/transitive dependent drafts before saving. Deliberate differences from a machine candidate require a separate source-interpretation attestation.
- **Decision history** retains original and revised fields, prior and new source selections, actor labels and chained event hashes.
- **Linked drafts** shows only that row's native dependency closure. Use **Review** to retain or manually revise text with a reason and source check. Review a parent draft before its child. Each review pins exact source, evidence-row and parent-review versions; a later dependency change makes affected drafts stale again.
- **Download audit ZIP** includes JSON, spreadsheet-safe CSV, row history, final linked draft text/status, dependency snapshots, manual draft-review history and member hashes. Pending, rejected, unresolved and stale items remain downloadable but explicitly incomplete. A complete workflow label means the required items were reviewed against current versions, not clinical validation.

The shared preview includes AI-assisted walkthrough decisions, explicitly labeled in history. A duplicate row was accepted and then excluded from export to exercise both actions, not to dispute the paper. Reviewer names are unverified labels, not authenticated professional identities.

## Two distinct source modes

### Saved real example

One complete rights-cleared article, Jones et al. (2007), DOI [10.1186/1476-511X-6-28](https://pmc.ncbi.nlm.nih.gov/articles/PMC2194675/), is included under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Author attribution and the canonical-text adaptation notice are in the source pane and fixture.

The app replays 30 genuine saved local Qwen3-14B findings through SelfGraph, then reads their 90 native role-path records from HydraDB. This is not fresh extraction. Model records include semantic errors; exact quotation placement does not establish correct role binding. The three initial rows are illustrative existing rows prepared from these unchanged model outputs, not customer data or engineered baseline failures.

### Fresh local text import

**Import trial text** accepts 200–60,000 Unicode code points, a permission attestation and one existing evidence row. It runs the actual pinned local14B model over source-only chunks, with no paid public extraction endpoint or silent saved-result fallback. CPU inference can take minutes per chunk. Excerpts remain excerpts; article completeness and user-attested rights are not automatically verified.

The shared preview permits two fresh imports in total. One completed example used one model call, 3,266 reported tokens and 307.72 seconds of model-request wall time. It contains a permitted 2,100-character article excerpt and 12 unverified findings. **Recent imports → Open saved import** reopens that result without inference. A saved result is not presented as a new extraction.

An import failure leaves the previous workspace available. Status errors offer a retry without submitting another extraction. A completed source whose workspace publication failed can be reopened from Recent imports. **Saved example** is available in the header and in **System & study status**, including on mobile.

No private health data. No arbitrary URL ingestion, PDF parsing or whole-review automation.

## Run from source

Linux x86_64, Python 3.12+, `uv`, Docker, Rust 1.99+, a C/C++ toolchain, CMake and native libraries are required:

```sh
sudo apt-get update
sudo apt-get install -y build-essential clang cmake libclang-dev \
  libcypher-parser-dev libgraphblas-dev pkg-config
make reviewer-setup
make reviewer
```

`reviewer-setup` installs Python dependencies and compiles pinned official HydraDB source. This can take substantial time and memory. The saved example needs no model weights or API key.

The launcher serves IPv4 port 8010 and reuses the reviewer database rather than forcibly replacing it. It waits for a bounded operational write probe, not HTTP readiness alone; an unclean database stop can leave a 30-second writer-lease grace period. Database ports 17688/18444/19091 and model ports 18080/18081 are loopback-only. Graph state persists in Docker volume `armature-reviewer-hydradb-data`; workspace/import metadata stays under ignored `runtime/reviewer/`. Keep both when backing up a workspace. Source archives deliberately exclude private runtime state.

For a reverse-proxied deployment, set `ARMATURE_PUBLIC_ORIGIN` to its exact HTTPS origin before launch. Do not put secret values in a launch command. The prototype has no application-level login or production multi-user isolation; do not expose it as a clinical service.

For fresh inference, separately provision the pinned local weights:

```sh
make local-setup
make local-serve
```

The launcher can start the existing local supervisor when both model endpoints are down and the weights are already installed. It does not download weights or replace an already-running shared model server. Weights total about 16.34 GB; the current machine is 8 CPU / 32 GiB with no GPU. Local inference has zero external API spend, not zero compute cost.

## Persistence repair and stack identity

SelfGraph remains pinned to `3b3025361b1e9800051a071817220ece74ab0b5b`.

Live verification exposed the official HydraDB 0.5.0 local-store restart defect: after an unclean stop, reads worked but writer-lease takeover failed with `PutMode::Update not yet implemented by LocalFileSystem`. The reviewer uses a **local build of unmodified official upstream source** at `1b69fb6b2e35061d52400ba6b942c1020d800f3b`, containing upstream fix `83694cfa02731727c59b3a7b2fd1bbff67b676b5`. This is not a newly released official image. Build features, binary hash, image identity and Cargo lock hash are recorded in `reviewer/proofs/database-build.json`.

The reviewer database uses a separate volume and port. The frozen benchmark's original 0.5.0 image, code, configuration and sealed result files are not upgraded or rerun. The local repair is product infrastructure work, not a rescored benchmark retry.

HydraDB is ELv2; SelfGraph is Apache-2.0. Upstream source and dependencies are fetched from their official repositories, not bundled in this archive.

## Verify

After `make reviewer` has initialized the reviewer database:

```sh
make reviewer-test
```

This exercises real graph persistence, native dependency closure, source-scope and unresolved-role guards, ordered manual draft reviews, re-staling, optimistic revisions/context conflicts, idempotency, interrupted-publication recovery, complete/incomplete export hashes and mocked GMI accounting/crash cases. Run database-writing checks sequentially with manual review activity.

`reviewer/proofs/live-folio-verification.json` records the real published-app browser checks. The desktop infrastructure was unavailable, so verification used installed headless Chromium, not fixture screenshots. The fresh-inference receipt is separate in `reviewer/proofs/fresh-local-import.json`.

## Honest limits

- A quote or graph path is provenance, not entailment. Respectively constructions, combined labels and unresolved roles are flagged, but these checks are not a clinical reasoning validator.
- Unknown arms/outcomes cannot be accepted as an asserted statistical result without resolving scope or using `not established`. Missing qualifiers remain unknown.
- Outcome direction is not clinical benefit; no significant difference is not equivalence.
- Review events are create-only through this API and published by final commit markers. Hash chains detect inconsistency, not malicious administrator tampering. This is a serialized prototype, not notarized storage or a production multiwriter transaction system.
- Draft invalidation is dependency-scoped. Linked drafts are explicitly illustrative authored dependencies, not customer documents or an external-editor integration. The app does not regenerate drafts or invalidate scientific truth.
- No clinical validity, graph superiority, workflow savings, buyer demand or professional-reviewer identity is established.

## Benchmark and provider status

Product work takes priority. Eight of twelve frozen local validation shards are sealed; the ninth was paused with its unsealed partial output and incomplete marker preserved. No partial comparative validation score was computed. Do not resume or score a selected eight-case subset. The separate evaluation contract is in `docs/evaluation.md`; core inference code/configuration remain frozen.

The authorized GMI retry reached the authenticated 72-model catalog, but its single Qwen235B semantic call returned HTTP 400 without usable error/usage detail. No healthy new hosted semantic route was established. No more paid calls were made.

The carried guarded state is **$16.180951600**: $0.06395 known catalog estimate, $15.75 earlier unknown hold and $0.367001600 new unknown hold. Historical unguarded failures remain additionally unquantified; invoices and machine cost are unknown. These are not billed-total claims.

`reviewer/proofs/gmi-budget-ledger.json` is the safe authoritative ledger snapshot. A future operator must retain it byte-for-byte and follow `reviewer/GMI_RETRY.md`, never initialize a replacement ledger to drop holds. Do not run a new hosted evaluation to evade the guard. The app's review/import workflow does not invoke this paid adapter.

The repository is [codebanditssss/armature](https://github.com/codebanditssss/armature). The owner authorized the verified source batches and the separate workflow-completion increment to be pushed directly to main. No benchmark was resumed and no new clinical claim was added. See [source provenance](docs/source-import.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

The separate manual draft-review increment is documented in [draft-review.md](docs/draft-review.md). Earlier source-import hashes describe the import baseline, not these later product changes.
