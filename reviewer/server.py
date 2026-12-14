import asyncio
from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4
import zipfile

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from selfgraph.models import InsertWarning

from armature.contracts import digest
from armature.extraction import ClinicalExtractor, graph_facts
from armature.graph import ClinicalGraph
from armature.local import LocalProvider
from armature.runner import usage_summary


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "reviewer/fixtures/plant-sterol-study.json"
RUNTIME = ROOT / "runtime/reviewer"
DIRECTIONS = Literal[
    "significantly increased", "significantly decreased",
    "no significant difference", "not established",
]
UNRESOLVED = {"unknown", "not applicable", "not established", "not reported", "unspecified"}
DEPENDENTS = """
MATCH (d:Entity)-[e:RELATES]->(r:Entity)
WHERE d.ns = $ns AND r.ns = $ns AND e.ns = $ns
AND e.etype = 'DEPENDS_ON' AND e.is_current = true AND r.sid = $target
AND d.type = 'DraftArtifact'
RETURN d.sid AS id
"""
PATHS = """
MATCH (f:Entity)-[fc:RELATES]->(c:Entity)-[cr:RELATES]->(r:Entity)
WHERE f.ns = $ns AND c.ns = $ns AND r.ns = $ns
AND fc.ns = $ns AND cr.ns = $ns AND fc.is_current = true AND cr.is_current = true
AND fc.etype = 'HAS_COMPARISON'
AND cr.etype IN ['HAS_INTERVENTION', 'HAS_COMPARATOR', 'HAS_OUTCOME']
RETURN f.sid AS finding, c.sid AS comparison, r.sid AS role, r.name AS name,
cr.etype AS kind, fc.sid AS comparison_edge, cr.sid AS role_edge
"""


def now():
    return datetime.now(timezone.utc).isoformat()


def unpack(value):
    return json.loads(value) if isinstance(value, str) else value


def storage_id(sid):
    if sid == "reviewer:article":
        return "reviewarticle:article"
    if sid == "reviewer:ready":
        return "reviewworkspace:ready"
    if sid.startswith("row-"):
        return "reviewrow:" + sid
    if sid.startswith("draft-"):
        return "draftartifact:" + sid
    if sid.startswith("review:"):
        return "reviewevent:" + sid.removeprefix("review:")
    if sid.startswith("commit:"):
        return "reviewcommit:" + digest(sid)[:32]
    return sid


def fields(record):
    return {
        **{key: record[key]["name"] for key in ("intervention", "comparator", "outcome")},
        "direction": record["reported_direction"],
    }


def binding_warnings(record):
    warnings = []
    if "respectively" in record["citation"]["quote"].casefold():
        warnings.append("Paired 'respectively' construction: verify each outcome-to-arm pairing; the model can misbind it.")
    for role in ("intervention", "comparator", "outcome"):
        name = record[role]["name"].casefold()
        if name in UNRESOLVED:
            warnings.append(role.title() + " is not established in this machine draft. An unknown role is not a negative result.")
        elif " and " in name or " or " in name:
            warnings.append(role.title() + " combines labels. Check whether this is a true combined scope or separate alternatives.")
    return warnings


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class RowFields(Strict):
    intervention: str = Field(min_length=1, max_length=240)
    comparator: str = Field(min_length=1, max_length=240)
    outcome: str = Field(min_length=1, max_length=240)
    direction: DIRECTIONS


class ImportRow(RowFields):
    selected_finding_id: str = Field(min_length=1, max_length=120)


class Decision(Strict):
    action: Literal["accept", "reject", "correct"]
    expected_revision: int = Field(ge=0)
    fields: RowFields
    selected_finding_id: str = Field(min_length=1, max_length=120)
    rationale: str = Field(min_length=10, max_length=2000)
    reviewer: str = Field(min_length=2, max_length=100)
    binding_confirmed: bool = False
    scope_override_confirmed: bool = False
    idempotency_key: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{12,100}$")


class TrialImport(Strict):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=False)
    title: str = Field(min_length=5, max_length=350)
    text: str = Field(min_length=200, max_length=60000)
    rights_basis: str = Field(min_length=10, max_length=1000)
    rights_reference: str = Field(min_length=5, max_length=1000)
    rights_attested: bool
    row: RowFields

    @field_validator("title", "rights_basis", "rights_reference")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("A nonblank value is required")
        return value.strip()


class SavedExtractor:
    def __init__(self, fixture):
        self.fixture = fixture

    async def extract(self, document):
        if hashlib.sha256(document.text.encode()).hexdigest() != self.fixture["article"]["sha256"]:
            raise ValueError("Saved extraction source hash differs")
        return graph_facts(self.fixture["records"])

    def pop_warnings(self):
        return [InsertWarning(
            code="saved_model_example", source_id=self.fixture["article"]["id"],
            message="Replay of saved real local14B extraction, not fresh model inference or clinical validation.",
        )]


class Workspace:
    def __init__(self, fixture, namespace):
        self.fixture = fixture
        self.graph = ClinicalGraph(namespace, SavedExtractor(fixture))
        self.lock = asyncio.Lock()

    @property
    def db(self):
        return self.graph.graph

    async def create(self, sid, kind, name, payload):
        return await self.db.entities.create(name, kind, id=storage_id(sid), properties={"payload": payload})

    async def payload(self, sid):
        entity = await self.db.entities.get(storage_id(sid))
        return unpack(entity.properties["payload"]) if entity else None

    async def all(self, kind):
        result, cursor = [], None
        while True:
            page = await self.db.entities.list(type=kind, limit=100, cursor=cursor)
            result.extend(page.items)
            cursor = page.next_cursor
            if not cursor:
                return result

    async def edge(self, source, kind, target):
        sid = "relation:review-" + digest([source, kind, target])[:32]
        if await self.db.relations.get(sid) is None:
            await self.db.relations.create(storage_id(source), kind, storage_id(target), id=sid)

    async def initialize(self):
        await self.graph.__aenter__()
        if await self.payload("reviewer:ready"):
            return
        article = self.fixture["article"]
        await self.graph.insert(article["id"], article["text"])
        if isinstance(self.graph.extractor, ClinicalExtractor):
            self.fixture["records"] = self.graph.extractor.records
            if not self.fixture["records"]:
                raise ValueError("No complete comparison findings were extracted; absence of a finding is not a negative result")
            if any(record["source_sha256"] != article["sha256"] for record in self.fixture["records"]):
                raise ValueError("Extraction source version differs from displayed canonical text")
        if await self.payload("reviewer:article") is None:
            await self.create("reviewer:article", "ReviewArticle", article["title"], article)
        records = self.fixture["records"][:3] if "existing_row" not in self.fixture else [
            max(self.fixture["records"], key=lambda item: sum(
                fields(item)[key].casefold() == value.casefold()
                for key, value in self.fixture["existing_row"].items()
            ))
        ]
        for index, record in enumerate(records):
            sid = f"row-{index + 1:03}"
            if await self.payload(sid) is None:
                await self.create(sid, "ReviewRow", record["outcome"]["name"], {
                    "id": sid, "original": self.fixture.get("existing_row", fields(record)), "selected_finding_id": record["id"],
                    "origin": "User-imported existing row; assertions unverified" if "existing_row" in self.fixture else
                    "Illustrative existing row prepared from saved model extraction; not customer data",
                    "created_at": now(),
                })
            await self.edge(sid, "REVIEWS_FINDING", record["id"])
        drafts = [
            ("draft-001", "Lipid evidence note", "row-001"),
            ("draft-002", "Draft synthesis paragraph", "draft-001"),
            ("draft-003", "Carotenoid evidence note", "row-002"),
        ]
        if "existing_row" in self.fixture:
            drafts = drafts[:2]
        for sid, label, dependency in drafts:
            if await self.payload(sid) is None:
                await self.create(sid, "DraftArtifact", label, {
                    "id": sid, "label": label, "depends_on_row": dependency,
                    "text": "Illustrative dependent draft. Not a scientific finding or medical recommendation.",
                })
            await self.edge(sid, "DEPENDS_ON", dependency)
        await self.create("reviewer:ready", "ReviewWorkspace", "Armature reviewer", {
            "created_at": now(), "mode": "saved_model_example",
        })

    async def committed_events(self):
        result = []
        for entity in await self.all("ReviewEvent"):
            event = unpack(entity.properties["payload"])
            if await self.payload("commit:" + event["id"]):
                result.append(event)
        result.sort(key=lambda event: (event["row_id"], event["revision"]))
        chains = {}
        for event in result:
            previous = chains.get(event["row_id"])
            if event["revision"] != (previous["revision"] + 1 if previous else 1):
                raise RuntimeError("Review history has conflicting or missing revisions")
            if event["previous_hash"] != (previous["hash"] if previous else None):
                raise RuntimeError("Review history hash chain differs")
            if digest({key: value for key, value in event.items() if key != "hash"}) != event["hash"]:
                raise RuntimeError("Review history hash differs")
            chains[event["row_id"]] = event
        return result

    async def rows(self, events):
        result = []
        for entity in await self.all("ReviewRow"):
            row = unpack(entity.properties["payload"])
            history = [event for event in events if event["row_id"] == row["id"]]
            last = history[-1] if history else None
            result.append({
                **row, "current": last["after"] if last else row["original"],
                "original_selected_finding_id": row["selected_finding_id"],
                "selected_finding_id": last["selected_finding_id"] if last else row["selected_finding_id"],
                "status": {"accept": "accepted", "reject": "rejected", "correct": "corrected"}[last["action"]]
                if last else "unreviewed",
                "revision": last["revision"] if last else 0,
            })
        return sorted(result, key=lambda row: row["id"])

    async def article(self):
        article = await self.payload("reviewer:article")
        if not article or hashlib.sha256(article["text"].encode()).hexdigest() != article["sha256"]:
            raise RuntimeError("Source integrity failed")
        return article

    async def findings(self):
        article = await self.article()
        paths = (await self.db.run_cypher(PATHS, {"ns": self.graph.namespace}, max_rows=500)).rows
        result = {}
        for entity in await self.all("Finding"):
            record = unpack(entity.properties["record"])
            citation = record["citation"]
            if not 0 <= citation["start"] < citation["end"] <= len(article["text"]):
                raise RuntimeError("Source citation out of bounds")
            if article["text"][citation["start"]:citation["end"]] != citation["quote"]:
                raise RuntimeError("Source citation changed")
            result[record["id"]] = {
                "id": record["id"], **fields(record), "citation": citation,
                "qualifiers": record["qualifiers"],
                "native_paths": [row for row in paths if row["finding"] == record["id"]],
                "warnings": binding_warnings(record),
                "missing_qualifiers": [
                    {"kind": kind, "state": "not_extracted"}
                    for kind in ("population", "timepoint", "dose", "analysis")
                    if kind not in {item["kind"] for item in record["qualifiers"]}
                ],
                "binding_status": "needs_review",
            }
        return result

    async def affected(self, row_id):
        result, frontier = [], [row_id]
        while frontier:
            target = frontier.pop(0)
            rows = (await self.db.run_cypher(
                DEPENDENTS, {"ns": self.graph.namespace, "target": storage_id(target)}, max_rows=100,
            )).rows
            for row in rows:
                sid = (await self.payload(row["id"]))["id"]
                if sid not in result:
                    result.append(sid)
                    frontier.append(sid)
            if len(result) > 100:
                raise RuntimeError("Dependency limit exceeded")
        return result

    async def bootstrap(self):
        events = await self.committed_events()
        stale = {sid for event in events for sid in event["affected_draft_ids"]}
        row_items = await self.rows(events)
        closures = {row["id"]: await self.affected(row["id"]) for row in row_items}
        drafts = [
            {
                **unpack(entity.properties["payload"]),
                "status": "stale" if unpack(entity.properties["payload"])["id"] in stale else "current",
                "dependent_row_ids": [
                    row_id for row_id, ids in closures.items()
                    if unpack(entity.properties["payload"])["id"] in ids
                ],
            }
            for entity in await self.all("DraftArtifact")
        ]
        proof_path = ROOT / "artifacts/reviewer-gmi-probe.json"
        model = {
            "status": "separate retry in progress", "alias": "GMI Cloud",
            "message": "This workspace uses saved local14B findings. Fresh GMI checks are separately metered.",
        }
        if proof_path.exists():
            proof = json.loads(proof_path.read_text())
            model = proof.get("ui_status", model)
        completed = len(list((ROOT / "runs").glob("local-val-shard-*/frozen-files.json")))
        return {
            "project": {"name": "ARMATURE · Trial evidence review", "namespace": self.graph.namespace},
            "article": await self.article(), "rows": row_items,
            "findings": list((await self.findings()).values()), "drafts": drafts,
            "history": sorted(events, key=lambda event: event["at"], reverse=True),
            "benchmark": {
                "status": "paused · product work prioritized" if completed < 12 else "awaiting full-union scoring",
                "sealed_cases": completed, "total_cases": 12, "claim": "No graph-superiority or clinical-validity claim",
            },
            "model": model,
            "limits": "Shared single-user prototype. Reviewer names are unverified labels. No private health data.",
        }

    async def preview(self, row_id, command):
        events = await self.committed_events()
        row = next((row for row in await self.rows(events) if row["id"] == row_id), None)
        if not row:
            raise HTTPException(404, "Unknown evidence row")
        if row["revision"] != command.expected_revision:
            raise HTTPException(409, "This row changed. Reload before saving; your draft has not been committed.")
        findings = await self.findings()
        if command.selected_finding_id not in findings:
            raise HTTPException(422, "Choose a source-grounded finding from this article")
        after = command.fields.model_dump()
        if command.action != "reject" and after["direction"] != "not established" and any(
            after[key].casefold() in UNRESOLVED for key in ("intervention", "comparator", "outcome")
        ):
            raise HTTPException(422, "Unresolved arms or outcome require an unresolved direction, not an asserted result")
        candidate = findings[command.selected_finding_id]
        mismatches = [
            {"field": key, "reviewed_value": value, "candidate_value": candidate[key]}
            for key, value in after.items() if value != candidate[key]
        ]
        changed = [key for key in after if after[key] != row["current"][key]]
        if command.selected_finding_id != row["selected_finding_id"]:
            changed.append("selected_finding_id")
        if command.action != "correct" and changed:
            raise HTTPException(422, "Use Correct row to change fields or the source finding")
        if command.action == "correct" and not changed:
            raise HTTPException(422, "A correction must change a field or source finding")
        if command.action == "reject" and row["status"] != "rejected":
            changed.append("approval")
        affected = await self.affected(row_id) if changed else []
        drafts = {unpack(entity.properties["payload"])["id"]: unpack(entity.properties["payload"]) for entity in await self.all("DraftArtifact")}
        return row, {
            "changed_fields": changed,
            "affected_drafts": [{"id": sid, "label": drafts[sid]["label"]} for sid in affected],
            "unaffected_count": len(drafts) - len(affected),
            "scope_mismatches": mismatches,
            "validation_warnings": candidate["warnings"] + ([
                "Reviewed fields differ from the selected machine draft. Select the matching scope or explicitly attest a manual source interpretation."
            ] if mismatches else []),
        }

    async def decide(self, row_id, command):
        if not command.idempotency_key:
            raise HTTPException(422, "An idempotency key is required")
        if command.action in {"accept", "correct"} and not command.binding_confirmed:
            raise HTTPException(422, "Explicitly confirm that you checked ordered arms, outcome and direction against the source")
        async with self.lock:
            event_id = "review:" + digest([row_id, command.idempotency_key])[:32]
            request_hash = digest(command.model_dump())
            existing = await self.payload(event_id)
            if existing and existing["request_hash"] != request_hash:
                raise HTTPException(409, "Idempotency key was already used for a different decision")
            if existing and await self.payload("commit:" + event_id):
                return await self.bootstrap()
            row, impact = await self.preview(row_id, command)
            if command.action in {"accept", "correct"} and impact["scope_mismatches"] and not command.scope_override_confirmed:
                raise HTTPException(422, "Reviewed fields differ from the selected draft. Match its scope or explicitly confirm a manual source interpretation.")
            if existing:
                event = existing
            else:
                history = [event for event in await self.committed_events() if event["row_id"] == row_id]
                event = {
                    "id": event_id, "row_id": row_id, "action": command.action,
                    "reviewer": command.reviewer, "rationale": command.rationale, "at": now(),
                    "revision": row["revision"] + 1, "before": row["current"],
                    "after": command.fields.model_dump(), "selected_finding_id": command.selected_finding_id,
                    "before_selected_finding_id": row["selected_finding_id"],
                    "binding_confirmed": command.binding_confirmed,
                    "manual_source_interpretation": command.scope_override_confirmed,
                    "candidate_scope_mismatches": impact["scope_mismatches"],
                    "changed_fields": impact["changed_fields"],
                    "affected_draft_ids": [draft["id"] for draft in impact["affected_drafts"]],
                    "previous_hash": history[-1]["hash"] if history else None,
                    "request_hash": request_hash, "origin": "Reviewer interpretation, not a source modification",
                }
                event["hash"] = digest(event)
                await self.create(event_id, "ReviewEvent", command.action + " · " + row_id, event)
            await self.edge(row_id, "HAS_REVIEW_EVENT", event_id)
            await self.edge(event_id, "SELECTS_FINDING", command.selected_finding_id)
            for sid in event["affected_draft_ids"]:
                await self.edge(event_id, "MARKS_DRAFT_STALE", sid)
            await self.create("commit:" + event_id, "ReviewCommit", "Published review revision", {
                "event_id": event_id, "hash": event["hash"],
            })
            return await self.bootstrap()


@asynccontextmanager
async def lifespan(app):
    fixture = json.loads(FIXTURE.read_text())
    RUNTIME.mkdir(parents=True, exist_ok=True)
    path = RUNTIME / "workspace.json"
    if not path.exists():
        path.write_text(json.dumps({"namespace": "armature-reviewer-" + uuid4().hex}))
    app.state.workspace = Workspace(fixture, json.loads(path.read_text())["namespace"])
    await app.state.workspace.initialize()
    app.state.example_workspace = app.state.workspace
    app.state.open_workspaces = {app.state.workspace.graph.namespace: app.state.workspace}
    app.state.jobs = {}
    app.state.import_task = None
    imports = RUNTIME / "imports"
    imports.mkdir(exist_ok=True)
    for saved in imports.glob("*.json"):
        job = json.loads(saved.read_text())
        if job["status"] in {"queued", "extracting"}:
            job.update(status="failed", message="Server restarted before completion; no completed extraction published")
            saved.write_text(json.dumps(job, ensure_ascii=False))
        app.state.jobs[job["id"]] = job
    active = json.loads(path.read_text()).get("active_job")
    if active in app.state.jobs and app.state.jobs[active]["status"] == "complete":
        job = app.state.jobs[active]
        workspace = Workspace(job["fixture"], job["namespace"])
        await workspace.initialize()
        app.state.workspace = workspace
        app.state.open_workspaces[workspace.graph.namespace] = workspace
    yield
    for workspace in app.state.open_workspaces.values():
        await workspace.graph.__aexit__(None, None, None)


app = FastAPI(title="Armature reviewer prototype", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def boundaries(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        hosts = {request.headers.get("host"), request.headers.get("x-forwarded-host")}
        allowed = {str(request.url.scheme) + "://" + host for host in hosts if host}
        public_origin = RUNTIME / "public-origin.txt"
        if public_origin.exists():
            allowed.add(public_origin.read_text().strip().rstrip("/"))
        if origin and origin.rstrip("/") not in allowed:
            return JSONResponse({"detail": "Cross-origin mutations are not allowed"}, status_code=403)
        if not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"detail": "JSON required"}, status_code=415)
        if len(await request.body()) > (150000 if request.url.path == "/api/imports" else 16384):
            return JSONResponse({"detail": "Request too large"}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'"
    return response


@app.exception_handler(Exception)
async def unavailable(request, exc):
    return JSONResponse(
        {"detail": "The graph operation did not complete. Reload history before retrying; no local fallback is used.",
         "error_type": type(exc).__name__}, status_code=503,
    )


@app.get("/")
async def index():
    return FileResponse(ROOT / "reviewer/static/index.html")


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health(request: Request):
    article = await request.app.state.workspace.article()
    return {"status": "ok", "store": "genuine SelfGraph + HydraDB", "mode": article["mode"]}


@app.get("/api/bootstrap")
async def bootstrap(request: Request):
    workspace = request.app.state.workspace
    async with workspace.lock:
        return await workspace.bootstrap()


def public_job(job):
    provider = job.get("_provider")
    return {
        key: value for key, value in {
            "id": job["id"], "status": job["status"], "message": job["message"],
            "title": job["title"],
            "source_calls": sum(event["stage"] == "extraction" and event.get("seconds") is not None for event in provider.calls)
            if provider else job.get("source_calls", 0),
            "usage": usage_summary(provider.calls) if provider else job.get("usage"),
            "source_complete": job.get("source_complete", job["status"] == "complete"),
        }.items()
    }


def save_job(job):
    payload = {key: value for key, value in job.items() if not key.startswith("_")}
    if job.get("_provider"):
        payload["usage"] = usage_summary(job["_provider"].calls)
        payload["source_calls"] = sum(event["stage"] == "extraction" and event.get("seconds") is not None for event in job["_provider"].calls)
    path = RUNTIME / "imports" / (job["id"] + ".json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False))
    temporary.replace(path)


async def perform_import(app, job, body):
    config = json.loads((ROOT / "configs/local-pilot.json").read_text())
    config.update(timeout_seconds=1800, max_requests=2000)
    directory = RUNTIME / "imports" / job["id"]
    directory.mkdir(exist_ok=True)
    log = directory / "usage.jsonl"
    provider = LocalProvider(config, log)
    job["_provider"] = provider
    text = body.text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    article = {
        "id": "trial-" + job["id"], "title": body.title,
        "url": body.rights_reference if body.rights_reference.startswith(("https://", "http://")) else "",
        "license": "User-attested permission", "license_url": "",
        "attribution": body.rights_basis + " · Reference: " + body.rights_reference,
        "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "original_sha256": hashlib.sha256(body.text.encode()).hexdigest(),
        "mode": "Completed local14B extraction result; saved after generation, not clinically validated",
        "extraction_run_id": job["id"],
        "source_mapping": "UTF-8 text, BOM removed and CRLF normalized to LF. Input completeness is not verified; excerpts remain excerpts.",
    }
    fixture = {"article": article, "records": [], "existing_row": body.row.model_dump()}
    workspace = Workspace(fixture, job["namespace"])
    workspace.graph = ClinicalGraph(
        job["namespace"], ClinicalExtractor(provider, config["extraction_model"], article["id"]),
    )
    job.update(status="extracting", message="Local14B is extracting question-blind source chunks. CPU inference can take minutes per chunk.")
    save_job(job)
    try:
        await workspace.initialize()
        job.update(
            status="complete", message="Real local extraction completed. All findings remain unverified drafts.",
            fixture=workspace.fixture, source_complete=True,
        )
        save_job(job)
        path = RUNTIME / "workspace.json"
        state = json.loads(path.read_text())
        state["active_job"] = job["id"]
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(path)
        app.state.open_workspaces[workspace.graph.namespace] = workspace
        app.state.workspace = workspace
    except Exception as exc:
        job.update(
            status="failed",
            message="Extraction did not complete (" + type(exc).__name__ + "). No saved output has been substituted; the previous workspace remains available.",
        )
        save_job(job)
        await workspace.graph.__aexit__(None, None, None)


async def extract_import(app, job, body):
    try:
        await perform_import(app, job, body)
    except Exception as exc:
        job.update(
            status="failed",
            message="Extraction preparation failed (" + type(exc).__name__ + "). Previous workspace retained; no cached result substituted.",
        )
        save_job(job)


@app.post("/api/imports")
async def import_trial(body: TrialImport, request: Request):
    if not body.rights_attested:
        raise HTTPException(422, "Attest that you may process and display this trial text")
    state = request.app.state
    if state.import_task and not state.import_task.done():
        raise HTTPException(409, "One local extraction is already running; inspect its status before starting another")
    if len(state.jobs) >= 2:
        raise HTTPException(429, "This shared preview is limited to two fresh text imports; saved-example review remains available")
    job_id = uuid4().hex
    job = {
        "id": job_id, "title": body.title, "status": "queued",
        "namespace": "armature-reviewer-import-" + job_id, "message": "Queued real local extraction",
    }
    state.jobs[job_id] = job
    save_job(job)
    state.import_task = asyncio.create_task(extract_import(request.app, job, body))
    return public_job(job)


@app.get("/api/imports/{job_id}")
async def import_status(job_id: str, request: Request):
    job = request.app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown import job")
    return public_job(job)


@app.get("/api/imports")
async def import_list(request: Request):
    return [public_job(job) for job in request.app.state.jobs.values()]


@app.post("/api/imports/{job_id}/open")
async def open_import(job_id: str, request: Request):
    state = request.app.state
    job = state.jobs.get(job_id)
    if not job or not job.get("fixture") or not job.get("source_complete", job["status"] == "complete"):
        raise HTTPException(409, "This import has no complete extraction to open")
    workspace = state.open_workspaces.get(job["namespace"])
    if workspace is None:
        workspace = Workspace(job["fixture"], job["namespace"])
        await workspace.initialize()
    path = RUNTIME / "workspace.json"
    index = json.loads(path.read_text())
    index["active_job"] = job_id
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(index))
    temporary.replace(path)
    state.open_workspaces[workspace.graph.namespace] = workspace
    state.workspace = workspace
    return await workspace.bootstrap()


@app.post("/api/workspaces/example")
async def example(request: Request):
    request.app.state.workspace = request.app.state.example_workspace
    path = RUNTIME / "workspace.json"
    state = json.loads(path.read_text())
    state.pop("active_job", None)
    path.write_text(json.dumps(state))
    return await request.app.state.workspace.bootstrap()


@app.post("/api/rows")
async def import_row(body: ImportRow, request: Request):
    workspace = request.app.state.workspace
    async with workspace.lock:
        if body.selected_finding_id not in await workspace.findings():
            raise HTTPException(422, "Unknown article finding")
        if len(await workspace.all("ReviewRow")) >= 100:
            raise HTTPException(422, "This bounded prototype permits at most100 rows")
        sid = "row-" + uuid4().hex[:12]
        await workspace.create(sid, "ReviewRow", body.outcome, {
            "id": sid, "original": body.model_dump(exclude={"selected_finding_id"}),
            "selected_finding_id": body.selected_finding_id, "created_at": now(),
            "origin": "User-imported existing row; assertions are unverified",
        })
        await workspace.edge(sid, "REVIEWS_FINDING", body.selected_finding_id)
        return await workspace.bootstrap()


@app.post("/api/rows/{row_id}/preview")
async def preview(row_id: str, body: Decision, request: Request):
    workspace = request.app.state.workspace
    async with workspace.lock:
        _, result = await workspace.preview(row_id, body)
        return result


@app.post("/api/rows/{row_id}/decisions")
async def decide(row_id: str, body: Decision, request: Request):
    return await request.app.state.workspace.decide(row_id, body)


@app.get("/api/export")
async def export(row_id: str, request: Request):
    workspace = request.app.state.workspace
    async with workspace.lock:
        events = await workspace.committed_events()
        row = next((row for row in await workspace.rows(events) if row["id"] == row_id), None)
        if not row:
            raise HTTPException(404, "Unknown evidence row")
        if row["status"] not in {"accepted", "corrected"}:
            raise HTTPException(409, "Only current accepted/corrected rows may be exported")
        article = await workspace.article()
        findings = await workspace.findings()
        history = [event for event in events if event["row_id"] == row_id]
        selected = findings[row["selected_finding_id"]]
        if row["current"]["direction"] != "not established" and any(
            row["current"][key].casefold() in UNRESOLVED for key in ("intervention", "comparator", "outcome")
        ):
            raise HTTPException(409, "Resolve the comparison scope or use an unresolved direction before export")
        scope_mismatches = [
            {"field": key, "reviewed_value": value, "candidate_value": selected[key]}
            for key, value in row["current"].items() if value != selected[key]
        ]
        if scope_mismatches and not history[-1].get("manual_source_interpretation", False):
            raise HTTPException(409, "Current reviewed fields do not match the selected draft. Re-review the scope before export.")
        document = {
            "schema_version": "armature.reviewer.v1", "row": row,
            "selected_source": findings[row["selected_finding_id"]]["citation"],
            "binding_review": {
                "candidate_fields": {key: findings[row["selected_finding_id"]][key] for key in ("intervention", "comparator", "outcome", "direction")},
                "reviewer_attested": history[-1].get("binding_confirmed", False),
                "manual_source_interpretation": history[-1].get("manual_source_interpretation", False),
                "candidate_scope_mismatches": scope_mismatches,
            },
            "rights": {key: article[key] for key in ("title", "url", "license", "license_url", "attribution", "sha256")},
            "completeness": "incomplete_unresolved" if row["current"]["direction"] == "not established" else "reviewer_asserted_direction",
            "warning": "Human review is not clinical validation, treatment advice or an immutable scientific truth claim.",
        }
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=["row_id", "status", "revision", *row["current"]])
        writer.writeheader()
        values = {"row_id": row_id, "status": row["status"], "revision": row["revision"], **row["current"]}
        writer.writerow({key: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value for key, value in values.items()})
        files = {
            "evidence-row.json": json.dumps(document, indent=2, ensure_ascii=False).encode(),
            "evidence-row.csv": stream.getvalue().encode(),
            "review-events.jsonl": "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in history).encode(),
        }
        files["manifest.json"] = json.dumps({
            "schema_version": "armature.export.v1", "at": now(), "row_id": row_id,
            "revision": row["revision"], "source_sha256": article["sha256"],
            "review_event_hash": history[-1]["hash"], "full_article_included": False,
            "files": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        }, indent=2).encode()
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        return Response(output.getvalue(), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="armature-{row_id}-r{row["revision"]}.zip"',
        })
