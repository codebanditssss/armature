import asyncio
import copy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import zipfile

import httpx
import pytest

from armature.contracts import digest
from reviewer.server import DraftReview, FIXTURE, Workspace, app


def draft(data, sid):
    return next(item for item in data["drafts"] if item["id"] == sid)


def review_command(item, action="retain", text=None):
    return {
        "action": action, "expected_revision": item["revision"],
        "text": item["text"] if text is None else text,
        "reviewer": "Integration check, not clinical review",
        "rationale": "Manual integration check of the source, reviewed row and exact dependency versions.",
        "context_hash": item["review_context_hash"], "binding_confirmed": True,
        "idempotency_key": uuid4().hex,
    }


def read_export(response):
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schema_version"] == "armature.export.v2"
        for name, expected in manifest["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
        linked = json.loads(archive.read("linked-drafts.json"))
        for item in linked["drafts"]:
            previous = None
            for event in item["history"]:
                assert event["previous_hash"] == previous
                assert event["hash"] == digest({k: v for k, v in event.items() if k != "hash"})
                previous = event["hash"]
            assert manifest["draft_review_heads"][item["id"]] == previous
        return manifest, linked


def test_manual_review_versions_dependencies_incomplete_export_and_retry():
    async def run():
        fixture = json.loads(FIXTURE.read_text())
        namespace = "armature-draft-review-test-" + uuid4().hex
        workspace = Workspace(fixture, namespace)
        await workspace.initialize()
        app.state.workspace = workspace
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                initial = (await client.get("/api/bootstrap")).json()
                unrelated = copy.deepcopy(draft(initial, "draft-003"))
                first = draft(initial, "draft-001")
                assert first["review_context"]["dependencies"][0]["kind"] == "row"
                assert draft(initial, "draft-002")["review_context"]["dependencies"][0]["kind"] == "draft"
                assert first["review_blockers"] and not first["manual_reviewed"]
                assert (await client.post("/api/drafts/draft-001/reviews", json=review_command(first))).status_code == 422
                manifest, linked = read_export(await client.get("/api/export?row_id=row-001"))
                assert not manifest["workflow_review"]["complete"]
                assert {item["id"] for item in linked["drafts"]} == {"draft-001", "draft-002"}
                row = next(item for item in initial["rows"] if item["id"] == "row-001")
                correction = {
                    "action": "correct", "expected_revision": 0,
                    "fields": {**row["current"], "comparator": "PS-OO"},
                    "selected_finding_id": row["selected_finding_id"],
                    "reviewer": "Integration check, not clinical review",
                    "rationale": "Source-scoped integration correction, not a clinical validation claim.",
                    "binding_confirmed": True, "scope_override_confirmed": True,
                    "idempotency_key": uuid4().hex,
                }
                response = await client.post("/api/rows/row-001/decisions", json=correction)
                assert response.status_code == 200, response.text
                data = response.json()
                assert {d["id"] for d in data["drafts"] if d["status"] == "stale"} == {"draft-001", "draft-002"}
                assert draft(data, "draft-003") == unrelated
                second = draft(data, "draft-002")
                assert (await client.post("/api/drafts/draft-002/reviews", json=review_command(second))).status_code == 422
                first = (await client.get("/api/drafts/draft-001")).json()
                assert first["upstream_rows"][0]["revision"] == 1
                assert first["review_context"]["source"]["version"] == "sha256:" + initial["article"]["sha256"]
                command = review_command(first)
                assert (await client.post("/api/drafts/draft-001/reviews", json={**command, "binding_confirmed": False})).status_code == 422
                assert (await client.post("/api/drafts/draft-001/reviews", json={**command, "action": "revise"})).status_code == 422
                response = await client.post("/api/drafts/draft-001/reviews", json=command)
                assert response.status_code == 200, response.text
                data = response.json()
                first = draft(data, "draft-001")
                assert first["reviewed_current"] and first["revision"] == 1
                assert first["text"] == first["original_text"]
                assert draft(data, "draft-002")["status"] == "stale"
                duplicate = await client.post("/api/drafts/draft-001/reviews", json=command)
                assert duplicate.status_code == 200 and len(draft(duplicate.json(), "draft-001")["history"]) == 1
                assert (await client.post("/api/drafts/draft-001/reviews", json={**command, "rationale": "A changed request must not reuse the same retry key."})).status_code == 409
                assert (await client.post("/api/drafts/draft-001/reviews", json=review_command(first))).status_code == 422
                second = draft(data, "draft-002")
                command2 = review_command(second, "revise", "Manually checked draft summary for the reviewed comparison; not clinical approval.")
                response = await client.post("/api/drafts/draft-002/reviews", json=command2)
                assert response.status_code == 200, response.text
                data = response.json()
                assert draft(data, "draft-002")["reviewed_current"]
                manifest, linked = read_export(await client.get("/api/export?row_id=row-001"))
                assert manifest["workflow_review"]["complete"] is True
                assert linked["drafts"][1]["text"] == command2["text"]
                saved_history = copy.deepcopy(draft(data, "draft-002")["history"])
                first = draft(data, "draft-001")
                revised = await client.post("/api/drafts/draft-001/reviews", json=review_command(
                    first, "revise", "Manually revised upstream draft text after checking the same exact source."
                ))
                assert revised.status_code == 200, revised.text
                data = revised.json()
                assert draft(data, "draft-001")["reviewed_current"]
                assert draft(data, "draft-002")["status"] == "stale"
                assert draft(data, "draft-002")["history"] == saved_history
                assert draft(data, "draft-002")["text"] == command2["text"]
                assert draft(data, "draft-003") == unrelated
                response = await client.post("/api/drafts/draft-002/reviews", json=review_command(draft(data, "draft-002")))
                assert response.status_code == 200
                data = response.json()
                old_context = review_command(draft(data, "draft-002"))
                later = {
                    **correction, "expected_revision": 1,
                    "fields": {**correction["fields"], "outcome": "fasting triglyceride concentrations"},
                    "idempotency_key": uuid4().hex,
                }
                response = await client.post("/api/rows/row-001/decisions", json=later)
                assert response.status_code == 200, response.text
                data = response.json()
                assert {d["id"] for d in data["drafts"] if d["status"] == "stale"} == {"draft-001", "draft-002"}
                assert draft(data, "draft-003") == unrelated
                assert (await client.post("/api/drafts/draft-002/reviews", json=old_context)).status_code == 409
                assert (await client.post("/api/drafts/draft-002/reviews", json=review_command(draft(data, "draft-002")))).status_code == 422
                current = draft(data, "draft-001")
                assert (await client.post("/api/drafts/draft-001/reviews", json={**review_command(current), "expected_revision": 0})).status_code == 409
                pending = review_command(current)
                original_create = workspace.create

                async def interrupt_marker(sid, kind, name, payload):
                    if kind == "ReviewCommit":
                        raise RuntimeError("Injected interruption before publication")
                    return await original_create(sid, kind, name, payload)

                workspace.create = interrupt_marker
                with pytest.raises(RuntimeError, match="Injected interruption"):
                    await workspace.review_draft("draft-001", DraftReview(**pending))
                workspace.create = original_create
                hidden = await workspace.bootstrap()
                assert draft(hidden, "draft-001")["revision"] == current["revision"]
                assert draft(hidden, "draft-001")["status"] == "stale"
                response = await client.post("/api/drafts/draft-001/reviews", json=pending)
                assert response.status_code == 200, response.text
                data = response.json()
                response = await client.post("/api/drafts/draft-002/reviews", json=review_command(draft(data, "draft-002")))
                assert response.status_code == 200
                final = response.json()
                assert all(draft(final, sid)["reviewed_current"] for sid in ("draft-001", "draft-002"))
                assert draft(final, "draft-003") == unrelated
                assert final["article"] == initial["article"]
                assert len(draft(final, "draft-001")["history"]) == 3
                assert len(draft(final, "draft-002")["history"]) == 3
                assert read_export(await client.get("/api/export?row_id=row-001"))[0]["workflow_review"]["complete"]
                await workspace.edge("draft-002", "DEPENDS_ON", "row-002")
                changed = await workspace.bootstrap()
                assert draft(changed, "draft-002")["status"] == "stale"
                assert len(draft(changed, "draft-002")["review_context"]["dependencies"]) == 2
                assert "row-002" in draft(changed, "draft-002")["dependent_row_ids"]
                assert draft(changed, "draft-001") == draft(final, "draft-001")
                assert draft(changed, "draft-003") == unrelated
                manifest, _ = read_export(await client.get("/api/export?row_id=row-001"))
                assert not manifest["workflow_review"]["complete"]
            await workspace.graph.__aexit__(None, None, None)
            workspace = Workspace(fixture, namespace)
            await workspace.initialize()
            restored = await workspace.bootstrap()
            assert restored["drafts"] == changed["drafts"]
        finally:
            await workspace.graph.__aexit__(None, None, None)
    asyncio.run(run())


def test_readiness_retries_a_connection_reset_without_changing_source(monkeypatch, tmp_path):
    from reviewer import database
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/client-token").write_text("test-only-token")
    monkeypatch.setattr(database, "ROOT", tmp_path)
    image = [{"Id": "test-image"}]
    container = [{"Image": "test-image", "State": {"Running": True}}]
    monkeypatch.setattr(database.subprocess, "run", lambda args, **kwargs: SimpleNamespace(
        returncode=0, stdout=json.dumps(image if args[1:3] == ["image", "inspect"] else container)
    ))
    calls, sleeps = [], []

    class Handle:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def session(self):
            return self

        def run(self, query, **kwargs):
            calls.append(query)
            return self

        def consume(self):
            return None

    count = 0

    def readiness(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 1:
            raise ConnectionResetError("simulated database startup")
        return Handle()

    monkeypatch.setattr(database.urllib.request, "urlopen", readiness)
    monkeypatch.setattr(database.GraphDatabase, "driver", lambda *args, **kwargs: Handle())
    monkeypatch.setattr(database.time, "sleep", lambda seconds: sleeps.append(seconds))
    database.main()
    assert count == 2 and sleeps == [1]
    assert len(calls) == 1 and "_ArmatureReviewerStartup" in calls[0]


def test_same_field_row_review_impact_and_required_parent_export_history():
    async def run():
        workspace = Workspace(json.loads(FIXTURE.read_text()), "armature-mixed-draft-test-" + uuid4().hex)
        await workspace.initialize()
        app.state.workspace = workspace
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                data = (await client.get("/api/bootstrap")).json()

                async def accept(row_id):
                    row = next(r for r in data["rows"] if r["id"] == row_id)
                    command = {
                        "action": "accept", "expected_revision": row["revision"], "fields": row["current"],
                        "selected_finding_id": row["selected_finding_id"], "binding_confirmed": True,
                        "scope_override_confirmed": True, "reviewer": "Integration check, not clinical review",
                        "rationale": "Check unchanged source fields as a new explicit evidence-row review revision.",
                        "idempotency_key": uuid4().hex,
                    }
                    preview = await client.post("/api/rows/" + row_id + "/preview", json=command)
                    assert preview.status_code == 200
                    result = await client.post("/api/rows/" + row_id + "/decisions", json=command)
                    assert result.status_code == 200, result.text
                    return result.json(), preview.json()

                async def retain(sid):
                    item = (await client.get("/api/drafts/" + sid)).json()
                    response = await client.post("/api/drafts/" + sid + "/reviews", json=review_command(item))
                    assert response.status_code == 200, response.text
                    return response.json()

                data, _ = await accept("row-001")
                data = await retain("draft-001")
                data = await retain("draft-002")
                unrelated = copy.deepcopy(draft(data, "draft-003"))
                data, preview = await accept("row-001")
                assert preview["changed_fields"] == []
                assert {d["id"] for d in preview["affected_drafts"]} == {"draft-001", "draft-002"}
                event = next(e for e in data["history"] if e["row_id"] == "row-001" and e["revision"] == 2)
                assert set(event["affected_draft_ids"]) == {"draft-001", "draft-002"}
                assert draft(data, "draft-001")["status"] == draft(data, "draft-002")["status"] == "stale"
                assert draft(data, "draft-003") == unrelated
                data = await retain("draft-001")
                data = await retain("draft-002")
                await workspace.edge("draft-002", "DEPENDS_ON", "row-002")
                data, _ = await accept("row-002")
                data = await retain("draft-002")
                data = await retain("draft-003")
                await workspace.create("draft-sibling", "DraftArtifact", "Unrelated sibling", {
                    "id": "draft-sibling", "label": "Unrelated sibling", "text": "Engineering test only.",
                    "depends_on_row": "draft-001",
                })
                await workspace.edge("draft-sibling", "DEPENDS_ON", "draft-001")
                manifest, linked = read_export(await client.get("/api/export?row_id=row-002"))
                assert manifest["workflow_review"]["complete"]
                assert {d["id"] for d in linked["drafts"]} == {"draft-001", "draft-002", "draft-003"}
                parent = next(d for d in linked["drafts"] if d["id"] == "draft-001")
                assert len(parent["history"]) == 2
                assert parent["history"][-1]["rationale"]
                assert manifest["draft_review_heads"]["draft-001"] == parent["history"][-1]["hash"]
                assert {r["id"] for r in linked["upstream_rows"]} == {"row-001", "row-002"}
        finally:
            await workspace.graph.__aexit__(None, None, None)
    asyncio.run(run())
