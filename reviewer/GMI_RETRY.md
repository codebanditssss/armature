# Operator-only GMI retry

The authenticated catalog snapshot is deliberately excluded from the public
repository because it includes account-linked discount fields. Its original
hashes remain provenance of private evidence, not a claim that the file is
included here. The configured private snapshot path is git-ignored. The paid
adapter fails closed without its required inputs; ordinary reviewer workflows
do not depend on it. No new paid retry is authorized by this source import.

The 2026-12-14 authenticated catalog request succeeded (72 models). The single
small semantic retry to `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` returned HTTP 400
in 2.72 seconds. No allowlisted error code or parameter was supplied. The route
is **not verified healthy**, and no further call or blind correction was made.

## Authoritative state to copy before any later call

Copy `runtime/reviewer-gmi-budget.json` together with this adapter and its config.
Do not initialize a replacement ledger. The guarded state is **$16.180951600**:

- $0.06395 earlier known catalog estimate, not a verified invoice.
- $15.75 earlier unknown hold, unchanged.
- $0.367001600 new unknown hold from this HTTP 400.
- Historical unguarded failed calls remain separately unquantified.

The guarded phase ceiling remains $25. Filesystem locks coordinate only callers
using the same machine-local ledger and lock path. Once the parent copies this
ledger, the parent is the sole GMI operator; this child makes no further calls.

The source archive includes its byte-identical safe snapshot at
`reviewer/proofs/gmi-budget-ledger.json`, SHA-256
`b262fa3b5585c19c34da26bd4db703d4b234b12f11c53025597ca189dedc3f1d`.
On a new machine, restore it to `runtime/reviewer-gmi-budget.json` only if no
ledger already exists. Never overwrite a newer ledger, discard an unknown hold,
or run the frozen hosted benchmark adapter to evade this state. Restoration is
not permission to make another paid call.

## Implementation

`DurableGMIProvider(config, usage_log_path, ledger_path)` exposes `.json(...)`.
It takes an exclusive file lock across the whole request, persists the full
catalog-context maximum-rate hold with fsync before transport, and reconciles
only valid reported usage to uncached nominal catalog cost. A process crash
leaves the prewritten hold. Missing ledgers fail closed. Embeddings are disabled.

The adapter is separate from the frozen experiment. It uses the existing
catalog parser/costing code without modifying or monkey-patching that code.
Its request layer retains the same full-context reservation math, omits the
undocumented `cache_prompt` parameter, and retains mandatory context-overflow
errors. Requested output caps are never used as billed reasoning bounds.

The origin is fixed to `https://api.gmi-serving.com/v1/chat/completions`.
`GMI_CLOUD_API_KEY` is read only at runtime. Redirects/proxies are disabled, TLS
verification is unchanged, and the transparent User-Agent is required. Logs
contain usage/budget/identity metadata, not prompts, raw responses, or raw errors.
HTTP 400 diagnostics admit only known error-code and parameter-name values.

CLI commands require `--operator-confirm`; there are no automatic retries.
An optional response-format correction additionally requires a preceding
concrete unsupported-parameter diagnostic and can occur only once. The current
failure provides no such diagnostic, so that correction is not permitted.

```text
python -m reviewer.gmi_retry probe --operator-confirm --proof NEW-PROOF.json
python -m reviewer.gmi_retry extract --operator-confirm --input ARTICLE.txt \
  --output NEW-EXTRACTION.json --proof NEW-PROOF.json
```

These are paid operator actions, not instructions to retry the unhealthy route.
Extraction results have code-checked source coordinates, not verified medical
entailment, and require human review. Safe evidence is retained under
`reviewer/proofs/`. No frozen pilot files or local models were changed or used.
