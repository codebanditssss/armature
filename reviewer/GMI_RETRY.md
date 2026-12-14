# Operator-only GMI retry

The authenticated catalog snapshot is deliberately excluded from the public
repository because it includes account-linked discount fields. Its original
hashes remain provenance of private evidence, not a claim that the file is
included here. The configured private snapshot path is git-ignored. The paid
adapter fails closed without its required inputs; ordinary reviewer workflows
do not depend on it. No new paid retry is authorized by this source import.

The 2026-12-14 authenticated catalog request succeeded (72 models). The single
small semantic retry to `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` returned HTTP 400
in 2.72 seconds. No allowlisted error code or parameter was retained. That model
was absent from the catalog checked later on 2026-12-14.

A separate Qwen3.5-35B plaintext control returned the expected response. A
train-only source-grounded extraction request then timed out after 90 seconds,
without usable output or usage. This does not establish a working extraction
route. See [the finalization ledger](proofs/gmi-budget-finalization.json).

## Authoritative state to copy before any later call

Copy `runtime/reviewer-gmi-budget.json` together with this adapter and its config.
Do not initialize a replacement ledger. The latest observed guarded state is
**$16.705561100**:

- $0.06395 earlier known catalog estimate, not a verified invoice.
- $15.75 earlier unknown hold, unchanged.
- $0.367001600 unknown hold from the earlier HTTP 400.
- $0.000321500 nominal estimate for the later plaintext control.
- $0.524288000 unknown hold from the later extraction timeout.
- Historical unguarded failed calls remain separately unquantified.

The guarded phase ceiling remains $25, and its three-attempt ceiling is
exhausted. Filesystem locks coordinate only callers using the same machine-local
ledger and lock path. None of these figures is a verified invoice.

The earlier historical snapshot is `reviewer/proofs/gmi-budget-ledger.json`, SHA-256
`b262fa3b5585c19c34da26bd4db703d4b234b12f11c53025597ca189dedc3f1d`.
The newer snapshot, `reviewer/proofs/gmi-budget-finalization.json`, has SHA-256
`fddb087d515c348139b258a17146a0059c4cf5d08ad6b223af321887fdd8e78a`.
Never restore the older snapshot over a newer ledger, discard an unknown hold,
or run the frozen hosted benchmark adapter to evade this state. A snapshot is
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
