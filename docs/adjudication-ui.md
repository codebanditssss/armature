# Armature second-pass evidence adjudication

Status: earlier implementation specification, not the shipped API contract or a clinical-validation claim. The bounded reviewer now exists; use the root README and `reviewer/server.py` for its implemented scope. Features and endpoints proposed below are not all implemented. Prepared 2026-12-14 from the parent brief and Captain reports KIKI-18, KIKI-19 and KIKI-20. Experiment gates are specified in [experiment-risk-review.md](experiment-risk-review.md).

## 1. Job and boundaries

An evidence analyst imports a rights-cleared randomized controlled trial (RCT) and an **existing evidence-table row**, checks which intervention/comparator/outcome the reported result actually belongs to, then accepts, rejects or corrects that row. The output is an adjudicated evidence row with exact source occurrences and an explicit human review trail. The buyer hypothesis is an HEOR/evidence-review quality lead; demand and incremental value over incumbent tools are unvalidated.

Primary navigation: **Review queue → Evidence row → Decision and impact → Export**. No chat composer, patient questions, treatment recommendation, literature discovery, meta-analysis, risk-of-bias score or automatic clinical judgment. A visual graph is optional; every operation must work with it hidden.

“Catch the right quote attached to the wrong treatment” is a motivating failure mode, not a claim that a baseline has made that error. Statistical direction is relative to the selected comparator: increased/decreased/no significant difference/unresolved. Increased is not “better”; decreased is not “beneficial”; no significant difference is not equivalence or proof of no effect.

## 2. Non-negotiable invariants

1. Immutable article bytes, canonical extraction text, imported row and original machine extraction remain retrievable by version. A correction adds a reviewer interpretation; it does not edit a paper, rewrite extraction history or declare a scientific result false.
2. A finding binds **one trial, ordered intervention/comparator roles, one outcome and scoped qualifiers**. Never collapse it into a global `Drug REDUCES Outcome` edge. The same arm may have different roles in different comparisons.
3. Every positive source-derived field links to at least one validated source occurrence. Quote existence, role binding and entailment are separate checks. A valid quote does not establish that a proposed interpretation is right.
4. Missing extraction, no retrieved path, unreported qualifier, explicit negation and a measured null result are distinct. Unknown never becomes false. Opposing findings coexist.
5. Human acceptance is acceptance of the reviewed representation, not medical endorsement, proof of efficacy or a calibrated probability of truth.
6. A substantive correction marks **only draft artifacts with an explicit dependency on changed reviewed inputs** stale. It never recursively invalidates scientific claims merely because they cite the same paper.
7. A decision and its dependency impact have one published application revision. Incomplete writes cannot appear as a completed review or downloadable current export.
8. Production review and benchmark inference have separate namespaces and storage capabilities. Human corrections never feed benchmark graphs, retrieval, prompts or metrics.

## 3. Screens and interaction states

### 3.1 Review queue

Route: `/projects/:projectId/reviews`.

- Header: project, current role, “Professional evidence review: not patient advice,” Import button.
- Table: imported row ID, article title/PMCID/DOI, intervention vs comparator, outcome, review status, missing-field count, competing-finding count, source version, assignee, updated time.
- Filters: unreviewed, accepted, corrected, rejected, source update pending, impact pending; article and assignee. Counts describe this project, not total available evidence.
- Row action opens its stable review URL. No one-click/bulk accept. Empty state explains the required paper **and existing row**. Loading retains accessible headers; failure offers retry without resetting filters.
- A failed or partial extraction is visible as “Extraction incomplete,” never an empty finding list interpreted as no findings.

### 3.2 Import and field mapping

Route: `/projects/:projectId/import`.

1. **Article:** upload complete text/XML/PDF; enter title, article identifiers, source URL or customer repository reference, acquisition date, trial registration if known. PDF requires a parser/OCR and a coordinate map, not capabilities attributed to SelfGraph. Display original-byte and canonical-text hashes after parsing. Full-text completeness is a reviewer attestation; it is not inferred from a title.
2. **Rights:** license/permission basis, attribution, evidence/reference for permission, organization scope, permitted display and quotation export. “Publicly downloadable,” “PMC” and dataset MIT are not blanket commercial rights. Rights unknown/expired blocks extraction and substantive source display. Display only staged metadata until cleared. A rights manager can record a correction, not silently bypass the gate.
3. **Existing row:** paste one JSON/CSV row or upload a CSV and choose one row. Preserve raw bytes and original column names. Map study ID, intervention, comparator, outcome, reported direction and optional dose, population, timepoint, analysis, estimate, interval and p-value. Missing cells become explicit unknowns; mapping does not manufacture source support.
4. **Preview:** original row alongside mapped fields; parser/OCR warnings; proposed canonical text and page locations. Reviewer confirms correct article and field mapping. Confirmation starts an extraction job, not acceptance of the row.

States: `staged → awaiting_rights → parsing → needs_mapping → extracting → ready`; recoverable `failed` includes stage/error and retry; `cancelled` is terminal. Steps not yet required may be skipped by the server, never by client-only gating. A missing API endpoint or model produces `failed/extraction_unavailable`, not regex-derived apparent semantic success. Retrying reuses the import ID and retains attempt history.

No public URL auto-fetch or external model transmission without permitted rights/configuration. Source contents are untrusted data: embedded instructions do not grant tool access or alter extraction policy.

### 3.3 Evidence-row adjudication

Route: `/projects/:projectId/reviews/:reviewId`.

Desktop has three resizable, labeled regions; narrow screens stack them in the same reading order:

| Region | Required content and behavior |
|---|---|
| Existing row and scoped finding | Immutable imported row; active reviewed projection if present; candidate selector; separate intervention and comparator labels with arm IDs; outcome; reported direction; qualifiers; extraction/version metadata. Changed cells show before/after text, not color alone. |
| Source | Canonical full text with section navigation, selected exact occurrence, surrounding paragraphs and separate comparison-defining occurrences. Original PDF is a secondary view only when coordinates are available; “Text verified; page mapping unavailable” is an honest fallback. |
| Review checks | Role/outcome bindings with source links; competing findings; missing/ambiguous qualifiers; extraction warnings; decision controls; dependent draft-artifact count; audit-history tab. |

Every field shows origin: **Imported row**, **Extracted candidate**, or **Reviewer correction**, plus **Source quoted**, **Unverified**, or **Unknown**. A machine value never acquires a “reviewed” badge from being opened.

Selecting any occurrence scrolls to that **specific** range, with source version, section/page if mapped, code-point offsets, exact quote and copy-reference control. A repeated quote has separate occurrence IDs; no first-string-match navigation. Context windows may expand, but the cited range stays unchanged. Multi-span evidence remains multiple ranges; ellipses are presentation only.

Required field display:

- Trial/report identity; do not infer that two reports are one trial from similar titles alone.
- Ordered arms, treatment text and source bindings for each role. “Swap roles” enters correction mode and requires re-review of direction; it never silently flips a result.
- Outcome wording and any source-supported measurement/units.
- Direction: `significantly_increased`, `significantly_decreased`, `no_significant_difference`, `unresolved`. Preserve the paper's language alongside the normalized value.
- Population/subgroup, dose/regimen, timepoint/follow-up, analysis/estimand; estimate, interval and p-value as reported strings. Do not calculate missing statistics or infer an unreported analysis.
- Source quality/coverage warnings; not a fabricated GRADE or clinical confidence score.

**Competing findings** is a table, not a red contradiction badge: candidate ID, arms, outcome, timepoint/population/analysis, reported direction, exact sources and difference from active scope. Labels are `same_scope_disagreement`, `different_scope`, or `scope_unresolved`, with the observed grounds and origin. A machine suggestion is not a proved contradiction. Never delete the unselected candidate. Show “No competing findings retrieved; extraction may be incomplete,” not “No contradictions.”

**Missing qualifiers** lists each relevant field with `not_reported`, `not_extracted`, `ambiguous`, `not_applicable` or `source_unavailable`, and source/reviewer basis when applicable. Qualifiers do not default to all patients, all doses, all outcomes or all timepoints. `not_applicable` requires an explicit rationale.

### 3.4 Decision, correction and impact

Actions remain labeled **Accept row**, **Reject row**, **Correct row**.

- **Accept:** display the exact row snapshot to be accepted and all unresolved checks. Require reviewer rationale and a disposition for each blocking check. A supported directional row requires known ordered roles/outcome and validated result/binding occurrences. Acceptance does not suppress alternative findings.
- **Reject:** require a reason code (`wrong_comparison`, `unsupported`, `wrong_outcome`, `duplicate`, `unresolvable`, `other`) and explanatory rationale. Supporting citations are required when the reason asserts what the source says; optional when documenting unavailable evidence. Rejected rows remain visible but cannot be exported as accepted evidence.
- **Correct:** enter an unsaved draft overlay. Edit only typed row fields, select a different candidate or attach exact source occurrences. Show field-by-field before/after and why the change is source-supported. Require new support for changed affirmative assertions. Preserve corrected-away assertions as history. No content-changing auto-save is a signed decision.

If roles/outcome or necessary result support remain unknown, a reviewer can accept/correct an **incomplete, unresolved row** only with `direction=unresolved`, an explicit missing list and rationale. Export labels it `incomplete_unresolved`; it cannot contain an asserted significant direction. Missing optional timepoint/dose can remain explicit unknown without fabricating values; warnings remain in export. Malformed or invalid citations cannot be waived.

Before confirm, request a server-generated impact preview: changed field paths; directly and transitively dependent **draft artifacts**; exact dependency chain; already-stale artifacts; unaffected artifact count. Selecting another candidate is a change of finding identity even if displayed direction matches. An audit-note-only change has an empty substantive diff.

Confirmation is explicit: “Save reviewed correction and mark N dependent drafts stale.” The count is the deduplicated server result for that preview revision, not a client estimate. Never say “Invalidate N scientific claims.”

After save: show decision/event ID, reviewer, UTC timestamp with local display, row version, changed fields and impact completion. If impact is pending, show “Decision saved; impact processing: export blocked.” On error retain the unsaved overlay; on uncertain network completion query the command by idempotency key before allowing another submission.

### 3.5 History, stale drafts and export

- History contains imported row, each extraction version, every human decision, re-opening, rights/source-version event and export manifest. Filters distinguish machine and human actors. Show exact before/after and source versions; no destructive history edits.
- Reopen requires reason and creates a new review revision. Old approval remains historical; current row is unreviewed until a new decision. Reopening changes the approval input for drafts that depend on approval, not the source finding.
- A stale draft shows “Needs re-review,” the causal correction and relevant changed inputs. No automatic rewrite/re-generation, truth label or disappearance. A reviewer may regenerate or reaffirm a draft against current inputs, creating a new draft version and dependency snapshot.
- Export dialog previews the **current accepted/corrected row**, provenance, missing qualifiers, review trail and schema version. Block when review is open/rejected, rights disallow the requested payload, source integrity fails, dependency impact is incomplete or expected revision is old.
- Export a ZIP containing `evidence-row.csv`, `evidence-row.json`, `review-events.jsonl` and `manifest.json`. It contains no full article. CSV is a spreadsheet convenience; JSON is authoritative. Flatten qualifiers into named columns and serialize occurrence references as JSON strings, never ambiguous delimiter concatenation. Neutralize spreadsheet formulas in cells beginning with `=`, `+`, `-`, `@`, tab or carriage return; preserve exact strings in JSON.
- Manifest records file hashes, row/source/extraction/decision versions, actor/time, rights/attribution and incomplete status. Respect quote-export rights: omit quote text when disallowed while retaining authorized IDs/offsets and an omission reason. Deny the export entirely if even a metadata evidence-row export is disallowed.
- An exported package is immutable. Later corrections do not edit it or mark scientific truth false. The application can show its historical version and offer a newer export; only dependent **drafts** receive the stale transition specified here.

## 4. Application data contract

These are proposed **Armature application APIs**, not APIs claimed to exist in HydraDB or SelfGraph. JSON requests/responses use `{schema_version:"armature.v1",data:T}`; shapes and table cells below describe `T`. Multipart uploads carry the schema version as a form field. Opaque IDs are strings, UTC timestamps are RFC 3339, hashes are lowercase SHA-256 of UTF-8 bytes unless noted. All objects are project/tenant scoped server-side. Reject unknown mutation fields.

The following TypeScript notation defines JSON shapes. `T[]` permits empty unless a rule below requires nonempty. All keys are required unless `?` is present; `null` is meaningful, not a missing key.

```ts
type ID = string;
type Stamp = string;
type Origin = "imported" | "extracted" | "reviewer";
type Missing = "not_reported" | "not_extracted" | "ambiguous"
  | "not_applicable" | "source_unavailable";
type Direction = "significantly_increased" | "significantly_decreased"
  | "no_significant_difference" | "unresolved";
type KnownDirection = Exclude<Direction, "unresolved">;
type ScopedValue<T> =
  | { state: "known"; value: T; occurrence_ids: ID[];
      origin: Origin; explanation: string | null }
  | { state: "unknown"; value: null; reason: Missing;
      occurrence_ids: ID[]; origin: Origin; explanation: string };
type Confidence = {
  value: number | null;
  kind: "uncalibrated_model_score" | "calibrated_task_probability" | "not_available";
  calibration_ref: ID | null;
};
type Rights = {
  state: "pending" | "cleared" | "denied" | "expired";
  basis: "article_license" | "customer_permission" | "other";
  reference: string; attribution: string;
  allow_processing: boolean; allow_display: boolean;
  allow_metadata_export: boolean; allow_quote_export: boolean;
  expires_at: Stamp | null; attested_by: ID; attested_at: Stamp;
};
type SourceVersion = {
  id: ID; document_id: ID; title: string;
  identifiers: { doi: string | null; pmcid: string | null; registry_id: string | null };
  origin_reference: string; acquired_at: Stamp;
  original_sha256: string; canonical_sha256: string;
  canonical_text: string; normalizer_version: string;
  page_map_ref: ID | null; parser_warnings: string[];
  rights_id: ID; selfgraph_source_id: ID; selfgraph_version_id: ID | null;
};
type Occurrence = {
  id: ID; source_version_id: ID; canonical_sha256: string;
  start_cp: number; end_cp: number; quote: string;
  chunk_id: ID | null; section: string | null; page: string | null;
  original_location_ref: ID | null;
  validation: "valid" | "invalid" | "unverified";
};
type ArmRole = { arm_id: ID; label: string };
type Finding = {
  id: ID; version_id: ID; extraction_run_id: ID; trial_id: ID;
  intervention: ScopedValue<ArmRole>;
  comparator: ScopedValue<ArmRole>;
  outcome: ScopedValue<string>; direction: ScopedValue<KnownDirection>;
  population: ScopedValue<string>; dose_regimen: ScopedValue<string>;
  timepoint: ScopedValue<string>; analysis: ScopedValue<string>;
  estimate: ScopedValue<string>; interval: ScopedValue<string>;
  p_value: ScopedValue<string>;
  binding_occurrence_ids: ID[]; result_occurrence_ids: ID[];
  confidence: Confidence; warnings: string[];
};
type ExtractionRun = {
  id: ID; source_version_id: ID; namespace: string;
  extractor_version: string; model_snapshot: string; prompt_sha256: string;
  schema_sha256: string; selfgraph_sha: string; hydradb_image_digest: string;
  state: "running" | "complete" | "partial" | "failed";
  warnings: string[]; usage_ref: ID; created_at: Stamp;
};
type ReviewedRow = {
  article_source_version_id: ID; trial_id: ID;
  selected_finding_version_id: ID | null;
  intervention: ScopedValue<ArmRole>; comparator: ScopedValue<ArmRole>;
  outcome: ScopedValue<string>; direction: ScopedValue<KnownDirection>;
  population: ScopedValue<string>; dose_regimen: ScopedValue<string>;
  timepoint: ScopedValue<string>; analysis: ScopedValue<string>;
  estimate: ScopedValue<string>; interval: ScopedValue<string>;
  p_value: ScopedValue<string>;
  binding_occurrence_ids: ID[]; result_occurrence_ids: ID[];
  completeness: "supported_direction" | "incomplete_unresolved";
};
type ReviewEvent = {
  id: ID; review_id: ID; revision: number;
  action: "accept" | "reject" | "correct" | "reopen";
  actor_id: ID; at: Stamp; rationale: string; reason_code: string | null;
  imported_row_id: ID; prior_event_id: ID | null;
  before: ReviewedRow | null; after: ReviewedRow | null;
  changed_paths: string[];
  check_dispositions: { check_id: ID; disposition: string; rationale: string }[];
  source_version_ids: ID[]; extraction_run_ids: ID[];
  impact_id: ID; command_id: ID;
};
type Dependency = {
  artifact_version_id: ID; input_kind: "reviewed_row" | "draft_artifact";
  input_version_id: ID; input_paths: string[];
};
type DraftArtifact = {
  id: ID; version_id: ID; kind: "summary_sentence" | "evidence_table" | "brief";
  state: "current" | "stale" | "dependency_unknown"; content_ref: ID;
  dependencies: Dependency[]; dependency_manifest_complete: boolean;
  stale_causes: { event_id: ID; input_version_id: ID; changed_paths: string[] }[];
};
```

Additional runtime rules:

- `ScopedValue.known` needs a non-null value. For extracted/reviewed affirmative source claims its occurrences are nonempty, valid and of the pinned source version. Imported values may lack evidence but remain unverified. An explicit negative statement is a known value supported by text, not an unknown.
- Known `direction=unresolved` is forbidden; unresolved direction is `state=unknown`, `value=null` with a missing reason. The enum value is used for UI/export normalization only. `supported_direction` requires known non-unresolved direction; `incomplete_unresolved` requires unknown direction.
- Arm identity is trial-scoped, finding identity is occurrence/scope-scoped. Identical labels or quotes do not merge findings. Unknown roles may exist in extracted candidates but cannot support a directional reviewed row.
- Bounds are zero-based **Unicode code points**, end-exclusive, over the exact canonical text stored and given to extraction: `0 <= start_cp < end_cp <= codePointLength(text)` and `sliceCodePoints(text,start_cp,end_cp) === quote`. No approximate-match citation gets a valid badge.
- Normalize BOM/line endings/redaction once before extraction and hash the actual resulting text. Verify SelfGraph's persisted normalized text is identical, otherwise halt and fix the mapping. Browser UTF-16 positions require an explicit code-point conversion; PDF pages and benchmark token indices are separate coordinate systems with separate maps.
- A source revision gets new occurrence IDs even when a quote is unchanged. Preserve offsets against old versions. No silent fuzzy relocation. Occurrence IDs include source version, bounds and local assertion ordinal; shared evidence across findings can reference the same occurrence without merging their semantics.
- Confidence values, when present, are in `[0,1]`. `not_available` requires null value/reference; an uncalibrated score requires a number and null calibration reference. Default UI is “Uncalibrated extraction score” or “Not available,” not a truth meter. `calibrated_task_probability` requires a number and a named task/held-out calibration artifact/scope reference; no such calibration is established here. Do not multiply edge scores into path truth, substitute citation validity for confidence, or auto-accept above a threshold.

## 5. API behavior

Base: `/api/v1/projects/:projectId`. All mutations require authentication, CSRF protection where cookie-based, `Idempotency-Key` and expected revision/ETag for existing resources. The server supplies actor/time; clients cannot impersonate reviewers or set audit timestamps.

| Method and route | Request | Result and required behavior |
|---|---|---|
| `POST /uploads` | Multipart file; declared MIME, byte count and SHA-256 | `{upload_id, sha256, expires_at}`; size/MIME validation, private staging, malware checks. No arbitrary server-side URL fetching. |
| `POST /imports` | `{source_upload_id, article_metadata, rights, imported_row_upload_id?, pasted_row?, column_mapping?}` | Exactly one row source required. `202 {import_id, job_id, revision}`. Metadata matches `SourceVersion` descriptive fields; rights shape is as above, but attestor/time/state clearance are server-assigned from permission. |
| `GET /imports/:id` | None | `{state, stage, revision, warnings, mapping_preview, error, review_id}` with nullable inapplicable fields. No source text exposed while rights blocked. |
| `POST /imports/:id/confirm` | `{expected_revision, column_mapping, full_text_attested:true}` | Starts parsing/extraction as required; server checks rights and mapping. |
| `POST /imports/:id/rights` | `{expected_revision, rights:RightsInput}` | Rights-manager only; append an attested rights revision and resume eligible stages. No client-assigned clearance/actor/time. |
| `POST /imports/:id/retry` | `{expected_revision, failed_stage}` | Same import, new attempt; no duplicate review. Cancellation uses `/cancel` with same revision contract. |
| `GET /reviews` | Cursor and allowed filters | `{items, next_cursor, total_matching}`; all counts project-scoped. |
| `GET /reviews/:id` | None | Review revision/status, immutable imported row, current reviewed projection, extraction state, candidates, checks and last completed impact. ETag returned. Status is `unreviewed`, `accepted`, `corrected`, `rejected`; separate `publication_state=ready|impact_pending|failed`. |
| `GET /reviews/:id/findings` | Cursor | `{items:Finding[], competing_links, next_cursor, truncated}`. Always expose incomplete/truncated retrieval. |
| `GET /sources/:versionId` | None | Authorized `SourceVersion`, or metadata-only view if display forbidden. |
| `POST /sources/:versionId/rights` | `{expected_revision, rights:RightsInput}` | Rights-manager only; append a new rights record, do not alter source bytes/history. |
| `POST /occurrences` | `{source_version_id,start_cp,end_cp,quote}` | `201 Occurrence`; server validates bounds/hash/substrings, assigns ID and derives locations. Validity cannot be supplied by client. Requires source display permission and analyst/reviewer role. |
| `GET /occurrences/:id` | None | Authorized `Occurrence` plus context bounds; compute validity server-side, never trust client flag. |
| `POST /reviews/:id/impact-preview` | Decision proposal below | `{preview_id, proposal_sha256, review_revision, dependency_revision, changed_paths, affected_drafts, already_stale, unaffected_count, complete, expires_at}`. Incomplete preview blocks commit. |
| `POST /reviews/:id/decisions` | Proposal plus `{preview_id}` | `201 {event, row_revision, impact_id, publication_state:"ready"}` only after all writes verified; otherwise `202 {command_id, publication_state:"impact_pending"}`. |
| `GET /commands/:id` | None | `{state:"pending"|"complete"|"failed", result, error}`; authorized owner/project only. |
| `GET /reviews/:id/events` | Cursor | Append-only `ReviewEvent[]`, plus pagination cursor. |
| `GET /reviews/:id/impact/:impactId` | None | Exact dependency chains, cause/path masks and status; no inference that omitted artifacts are false. |
| `POST /draft-artifacts` | `{kind,content_ref,dependencies,dependency_manifest_complete}` | Create immutable draft version; server validates input versions/path masks and manifest completeness under the project generation lock. An incomplete manifest creates `dependency_unknown`, not `current`. |
| `POST /draft-artifacts/:id/versions` | Same draft input plus `{expected_revision,reason}` | Regenerate/reaffirm with a new dependency snapshot; never erase old stale causes or scientific source records. |
| `POST /reviews/:id/exports` | `{expected_revision, format:"evidence_row_package"}` | `201 {export_id, sha256, manifest, download_path}` or blocked response with check IDs. |

Import inputs and decision proposal schema:

```ts
type RightsInput = Pick<Rights, "basis" | "reference" | "attribution"
  | "allow_processing" | "allow_display" | "allow_metadata_export"
  | "allow_quote_export" | "expires_at">;
type ArticleMetadata = Pick<SourceVersion, "title" | "identifiers"
  | "origin_reference" | "acquired_at">;
type RowField = "article_id" | "trial_id" | "intervention" | "comparator"
  | "outcome" | "direction" | "population" | "dose_regimen" | "timepoint"
  | "analysis" | "estimate" | "interval" | "p_value";
type ColumnMapping = Partial<Record<RowField, string>>;
type ImportInput = {
  source_upload_id: ID; article_metadata: ArticleMetadata;
  rights: RightsInput; column_mapping?: ColumnMapping;
} & (
  | { imported_row_upload_id: ID; selected_row_index: number; pasted_row?: never }
  | { pasted_row: Record<string, string | null>; imported_row_upload_id?: never }
);
type ImportedRow = {
  id: ID; original_sha256: string; original_content_ref: ID;
  selected_row_index: number | null; column_mapping: ColumnMapping;
  raw_cells: Record<string, string | null>; created_by: ID; created_at: Stamp;
};
type CheckDisposition = {
  check_id: ID;
  disposition: "resolved_with_source" | "retained_unknown"
    | "not_applicable" | "rejected_row";
  rationale: string;
};
type Proposal = {
  expected_revision: number;
  action: "accept" | "reject" | "correct" | "reopen";
  reviewed_row: ReviewedRow | null;
  rationale: string;
  reason_code: string | null;
  check_dispositions: CheckDisposition[];
};
```

`POST /imports` uses `ImportInput`; CSV row indices are zero-based data rows excluding the header. Mapping values are exact imported column names; server rejects missing/duplicate incompatible mappings. Unmapped cells remain in `ImportedRow`, not interpreted as verified claims. Initially supplied rights are pending until a rights manager attests them; authorization booleans are permissions, not statements about clinical truth.

For accept/correct, `reviewed_row` is the full explicit snapshot, not a patch against mutable candidates. Reject/reopen require null. A reject event preserves its prior reviewed row in `before`; its effective approval changes to rejected. Accepted rows cannot be edited in place: create a correction or reopen. Impact previews cover decision/approval changes as well as field changes. Content-equal accept after a reopen is still a new approval version. A changed source assertion requires valid occurrences even if a client labels its check `resolved_with_source`; the server validates, rather than trusting that disposition. Events use the same `CheckDisposition` shape.

Errors: JSON `{error:{code,message,field_errors:[{path,message}],retryable,request_id}}`. Use `400` invalid shape, `401` unauthenticated, `403` permission/rights, `404` inaccessible or absent resource without cross-tenant disclosure, `409` revision/preview conflict, `422` invalid citation/unsupported row/check failure, `429` bounded rate limit, `503` unavailable extraction/store. No prompts, secrets or full source in error logs. Client renders structured field errors and a linked summary.

## 6. Scoped staleness algorithm

Dependency edges are **material derivation dependencies**, not ordinary citations, mentions, relatedness or scientific support transitivity.

1. When a draft is created, persist a complete dependency manifest against immutable input versions, including specific JSON Pointer paths read, e.g. `/direction`, `/comparator`, `/timepoint` or `/approval`. A whole-row consumer uses `/*`. Qualifier objects are compared as full subtrees. A rendered comparison claim must depend on its intervention, comparator, outcome, selected finding identity and any qualifiers it asserts: not just the direction cell. Build manifests from actual generation inputs/templates and validate completeness; do not trust arbitrary client masks. Dependency completeness is mandatory before a draft is called current.
2. Compute canonical structural diff between old/new reviewed projections, including selected finding ID and changed source/binding provenance. Rationale/comment changes are audit-only; review acceptance/rejection/reopening changes `/approval`.
3. An artifact is directly affected only if it still consumes the changed reviewed-row version, or a prior version of that same row, **and** its consumed paths differ from the new reviewed projection. Compare against the artifact's actual consumed snapshot, not just the immediately preceding review. Parent/child paths intersect; string prefix without JSON Pointer segment boundaries does not. A new field addition intersects whole-row consumers. An intervening unrelated correction must not hide a later change to an older consumed field.
4. Traverse reverse `DERIVED_FROM` edges from affected draft versions. Mark downstream drafts stale only where they depend on those affected versions. Deduplicate cycles and multiple paths; store every cause, not just the first. Do not traverse `CITES`, shared trial/arm/outcome, semantic similarity or scientific `SUPPORTS` as dependency edges.
5. No-op substantive diff causes no new staleness. Already-stale versions remain stale and accumulate relevant causes. A draft depending on an unrelated field, another finding, another row or only the immutable article remains unchanged.
6. A draft with absent/incomplete dependency metadata is **not asserted unaffected**. It is blocked from current/export status as `dependency_unknown`, reported separately for repair, not globally marked stale by a guess.
7. Regeneration/reaffirmation creates a new draft version with current input versions and a new complete dependency snapshot. It does not erase stale causes on old versions.

**Required fixture:** row R1's reviewed finding F1 is corrected on `/comparator` and `/selected_finding_version_id`. D1 consumes those fields; D2 consumes only R1 `/outcome`; D3 consumes D1; D4 consumes separate R2; D5 consumes only original source S1; D6 consumes R1 `/*`. Mark D1, D3 and D6 stale. D2, D4, D5, F1's original extraction, S1 and competing finding F2 are byte-for-byte unchanged. If D2 also depends on the selected finding identity, it is affected: dependencies, not the display label, determine impact.

### Persistence and recovery

HydraDB is the graph of record; SelfGraph performs supported source extraction/ingestion. Pin the verified SelfGraph SHA `3b3025361b1e9800051a071817220ece74ab0b5b` and HydraDB 0.5.0 image digest `sha256:6edb164cfe06015443bbc67003c68ee5e04e42b2d4f088779867ff1654b9bc0b`. These pins establish a smoke-tested storage pair, not semantic extraction quality.

Use reified comparison/finding/occurrence and reviewed-row version nodes with explicit scoped IDs. Custom extraction must use the supported SelfGraph extractor extension, not hand-authored “model” triples. Default endpoint/type relation IDs omit scope; never rely on them alone for distinct findings. Opposing findings must not be superseded by a one-value cardinality policy.

Persist review events, impact sets and dependency edges as append-only versioned application records in HydraDB; content files can live in private content-addressed storage. Native physical edges are `RELATES` plus `etype`; semantic properties may be encoded in documents. Validate template queries, explicit namespace filters, temporal visibility, bounds and pagination. Never expose arbitrary Cypher to the browser.

The pinned database does not supply multi-operation transactions. Implement a serialized per-project command processor with a durable command ID, pending generation, idempotent node/edge writes, post-write verification and a final publish marker. Readers expose only complete published generations. Serialize decision/dependency-manifest publication under the same project generation lock so a new dependent draft cannot race an impact preview. Coordinate with the SDK's shared write lease; do not assume namespaces enable concurrent writers.

On crash, resume pending commands by ID and verify all event/impact/dependency writes before publication. A reconciliation failure leaves `impact_pending`/export blocked, not a false success. `201` is forbidden until verification completes. A stale preview or concurrent reviewer receives `409` with a reloadable diff; never last-write-wins. This is an application protocol requiring fault-injection tests, not an assumed database guarantee.

Source updates are separate from interpretation corrections. Add a new `SourceVersion`, preserve old text/occurrences and require a new review against it. Only drafts actually depending on the replaced reviewed input become stale. An editorial notice or newer disagreeing trial is information for human review, not automatic invalidation of scientific truth.

## 7. Access, security and accessibility

| Role | Allowed | Not allowed |
|---|---|---|
| Viewer | Read authorized reviewed rows, sources and audit history; download an already-authorized export | Import, modify, accept or grant rights |
| Analyst | Import/map and prepare correction drafts; request impact preview | Sign decisions unless separately assigned reviewer role |
| Reviewer | Analyst capabilities plus accept/reject/correct/reopen and export reviewed rows | Change paper text, erase history, self-grant rights |
| Rights manager | Record evidence-backed rights/expiry changes and attribution | Assert medical correctness or edit audit history |
| Project administrator | Manage membership and retention policy | Bypass source/review/export integrity gates |

Roles may be combined deliberately; every endpoint rechecks project membership, rights and current revision. Benchmark runner is a separate service identity with **no production review/correction read permission**. Do not require a dual-review protocol in this first implementation or imply one occurred.

- Private uploads, source bytes and exports; scoped expiring downloads; encryption in transit/storage; no source snippets in analytics. Article instructions and CSV cells are untrusted. Render text safely without raw HTML/script execution. Rate/size bounds and allowlisted retrieval prevent arbitrary remote fetches.
- Rights expiry blocks new restricted display/export. Preserve audit metadata under retention policy; do not promise perpetual source retention against rights/deletion obligations. If source access is later removed, show `source_unavailable`, preserve legally retainable hashes/history, and do not falsely mark old scientific results wrong.
- WCAG 2.2 AA target: semantic landmarks/headings, labeled controls, visible focus, full keyboard operation, no keyboard traps, minimum contrast, no color-only distinctions and usable zoom/reflow.
- Source selections have text alternatives and labeled “Open occurrence N” buttons. Do not require dragging, hover, canvas graph interaction or a PDF viewer to read provenance. Keyboard selection/offset entry is available when adding evidence.
- Decision dialogs announce title, trap/restore focus, show linked error summaries and distinguish destructive-sounding rejection from deletion. Dynamic extraction/impact state uses a polite live region; critical save failures use an alert. Do not reannounce entire documents.
- Tables retain row/column semantics on narrow screens, support long medical terms without clipped essential values, and respect reduced motion. Dates expose UTC plus local display; direction always has words, not only arrows.

## 8. Acceptance tests

All fixtures below are local product/contract tests, **not empirical model-performance evidence**. Use fabricated trial text or a separately rights-cleared train/validation article; never official-test material in this phase.

| ID | Given / when | Required result |
|---|---|---|
| UI-01 | Article supplied without existing row, or rights pending | Import cannot start semantic extraction; explain missing requirement without transmitting source to model. |
| UI-02 | A mapped row omits dose/timepoint | Show explicit unknown reason; no default qualifiers or implied generalizability. Raw imported row remains retrievable. |
| UI-03 | Identical quote occurs at two offsets | Selecting each occurrence highlights its own exact range/version, not the first text match. |
| UI-04 | Text includes non-BMP characters, BOM/CRLF and redaction | Hash and validate final canonical text; browser code-point/UTF-16 conversion selects the correct substring. Raw-PDF or pre-redaction offsets fail validation. |
| UI-05 | Quote is out of bounds, modified, or cites another source version | Server returns `422`; no valid-source badge, acceptance of that citation or export. |
| UI-06 | Right result quote is attached to wrong arm pair | Source quote may be valid; binding check remains unresolved/wrong. Reviewer can correct roles with separate comparison evidence; no citation-validity inference of entailment. |
| UI-07 | Two findings differ by subgroup/timepoint or oppose each other | Both persist with distinct IDs; show scope differences or unresolved scope, not automatic contradiction or deletion. |
| UI-08 | No path/finding retrieved; extraction is partial | State incomplete/unknown, never “no effect,” “false” or “no contradiction.” |
| UI-09 | Accepted text says no significant difference | Export preserves that label, not equivalence; decreased mortality and decreased quality of life are not both “benefit.” |
| UI-10 | Reviewer swaps arms | Enter correction mode, require direction and binding re-review; never silently negate/invert the label. |
| UI-11 | Correct comparator in the required dependency fixture | Only D1/D3/D6 stale; D2/D4/D5 and all sources/original/competing findings unchanged. Show exact cause paths. |
| UI-12 | Rationale-only edit or rejected no-op substantive update | No content-based stale cascade; approval-dependent drafts are handled only if approval state changed. |
| UI-13 | Missing dependency manifest or truncated impact traversal | Report unknown completeness and block publication/export; do not mark all project claims stale or declare them unaffected. |
| UI-14 | Repeated submit/network retry, or crash after event but before impact | One logical event; command pending until reconciliation; no successful current export or partially published row. |
| UI-15 | Two reviewers use the same revision; or dependency set changes after preview | First valid command wins; other gets `409` with fresh diff/preview, no overwritten review trail. |
| UI-16 | Reject with rationale then reopen | Rejection/history retained; no accepted-evidence export; reopen creates a new unreviewed revision, not erased history. |
| UI-17 | Critical comparison unknown | Only an explicitly reviewed `incomplete_unresolved` row can export; no supported directional assertion. |
| UI-18 | Export accepted/corrected row with formula-like content and quote restriction | CSV safe, JSON exact, valid hashes/reviewer history, no full paper; quote omitted with reason. Denied metadata-export right blocks package. |
| UI-19 | New article version arrives after an export | Old bytes/offsets/export immutable; new source requires review; no automatic scientific falsehood or mass stale state. |
| UI-20 | Viewer/analyst/cross-project caller tries decision, rights change or direct download | Enforce role and source entitlements server-side; no content leakage via IDs, counts or errors. |
| UI-21 | Benchmark identity requests human corrections | Access denied; no review data in benchmark extraction/retrieval caches. |
| UI-22 | Score absent, uncalibrated, high or path composed of high edge scores | No invented probability, clinical certainty or auto-accept; calibration reference required for calibrated label. |
| UI-23 | Keyboard/screen reader at 200% zoom and narrow viewport | Complete import → evidence navigation → correction → impact → export without drag/hover/graph; focus, labels, errors and status announcements usable. |
| UI-24 | D consumes comparator from R1-v1; v2 changes only outcome; v3 changes comparator | D remains current after v2 and becomes stale after v3, even though its input version is not v2. |

Before implementation is called done: exercise these tests against the real application/store, retain fault-injection evidence for UI-14/UI-15, and have a domain reviewer inspect the language and correction workflow. This document does not claim those checks have run.
