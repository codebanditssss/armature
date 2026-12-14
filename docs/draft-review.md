# Manual linked-draft review

This is a bounded completion of the evidence-row review workflow, not automatic
draft generation or a claim of novelty, clinical approval or scientific truth.

## Review order

1. Review the evidence row against the exact source.
2. Open **Linked drafts → Review** on the first affected draft.
3. Inspect the current row fields, exact quoted occurrence, canonical source
   hash and direct parent versions. Retain the text or manually revise it.
4. Supply a reviewer label, source-based rationale and explicit source check.
5. Review downstream drafts in order. Reviewing D1 does not clear D2.

The API reads native HydraDB `DEPENDS_ON` relations in both directions.
Display metadata is not a second dependency registry. Missing targets and
cycles fail closed. Parent rows must be accepted/corrected with an explicit
source check; parent drafts must have a current manual review.

The source version is content-addressed canonical text (`sha256:<hash>`),
not a publisher PDF page or an invented model version. A review records its
direct dependency snapshots plus the exact upstream rows, source occurrences,
review hashes and current draft text. These are separate from immutable paper
and model-extraction records.

## History and conflicts

Draft review events are create-only and hash-chained. The final commit marker
publishes a review only after its graph writes complete. Interrupted events
remain unpublished; a retry with the same request/key can finish publication
without adding a second review.

Expected draft revision and server context hash must both match. A changed
parent or evidence row returns a conflict rather than clearing a stale draft.
Retain cannot change text; revise must change it. Repeating retain against
already-reviewed identical dependency versions is a no-op error, not a new
approval. Retry keys cannot be reused for a different request.

A later row correction, parent text revision, parent re-review or dependency
change makes affected descendants stale. Earlier draft text, rationale,
source snapshots and decisions remain in history. Unrelated drafts are not
rewritten or marked stale.

A repeated row acceptance is also a new audited row revision. Its impact
preview and event list the dependent drafts even if comparison fields do not
change. This is separate from retrying the same request/key, which publishes
no second revision.

## One audit export

The existing `/api/export?row_id=...` endpoint now produces
`armature.export.v2`. It is downloadable even when review is incomplete.

- `evidence-row.json`: selected row, exact source, scope attestations and workflow completeness.
- `evidence-row.csv`: spreadsheet-safe current row.
- `review-events.jsonl`: required evidence-row review history.
- `linked-drafts.json`: final draft text/status, original text, dependency
  versions, canonical source reference, upstream rows and complete manual review histories.
- `manifest.json`: schema version, current row/draft review heads, explicit
  completeness issues and SHA-256 of every payload member.

Only the selected row's native linked-draft closure, its recursive parent
draft prerequisites and required upstream rows determine completeness. Parent
review history and manifest heads are included, not only a hash reference;
unrelated descendants of those parents are not pulled into the export.
A pending, rejected, unchecked or unresolved required
row, or an unreviewed/stale required draft, keeps the bundle incomplete.
Unrelated pending work does not silently block that scope. Even a complete
workflow bundle is not a clinical-validity or entailment guarantee.

## Operational boundary

This uses the same serialized single-user workspace and publication-marker
contract as row review. It adds no multiwriter protocol, undo system, generic
correction SDK or inference call. Existing source/model/provider bytes and
frozen benchmark methods are unchanged.

Startup also tolerates transient HTTP connection resets while the retained
database becomes read/write ready. This does not bypass readiness or replace
persisted data.
