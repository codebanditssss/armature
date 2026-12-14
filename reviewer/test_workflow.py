import asyncio
import hashlib
import io
import json
from uuid import uuid4
import zipfile

import httpx

from reviewer.server import FIXTURE, Workspace, app


def test_real_graph_review_history_dependency_impact_and_export():
    async def run():
        namespace = "armature-reviewer-test-" + uuid4().hex
        fixture = json.loads(FIXTURE.read_text())
        workspace = Workspace(fixture, namespace)
        await workspace.initialize()
        app.state.workspace = workspace
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/bootstrap")
            assert response.status_code == 200, response.text
            initial = response.json()
            assert len(initial["findings"]) == 30
            assert sum(len(row["native_paths"]) for row in initial["findings"]) == 90
            row = next(row for row in initial["rows"] if row["id"] == "row-001")
            pending = await client.get("/api/export?row_id=row-001")
            assert pending.status_code == 200
            with zipfile.ZipFile(io.BytesIO(pending.content)) as archive:
                assert json.loads(archive.read("manifest.json"))["workflow_review"]["complete"] is False
            command = {
                "action": "correct", "expected_revision": 0,
                "fields": {**row["current"], "comparator": "PS-OO"},
                "selected_finding_id": row["selected_finding_id"],
                "rationale": "Integration example: review the separately reported comparator; not clinical approval.",
                "reviewer": "Prototype integration check", "idempotency_key": uuid4().hex,
                "binding_confirmed": True,
                "scope_override_confirmed": True,
            }
            impact = await client.post("/api/rows/row-001/preview", json=command)
            assert impact.status_code == 200, impact.text
            assert {draft["id"] for draft in impact.json()["affected_drafts"]} == {"draft-001", "draft-002"}
            assert impact.json()["scope_mismatches"][0]["field"] == "comparator"
            unconfirmed = await client.post("/api/rows/row-001/decisions", json={**command, "binding_confirmed": False})
            assert unconfirmed.status_code == 422
            unconfirmed_scope = await client.post("/api/rows/row-001/decisions", json={**command, "scope_override_confirmed": False})
            assert unconfirmed_scope.status_code == 422
            response = await client.post("/api/rows/row-001/decisions", json=command)
            assert response.status_code == 200, response.text
            state = response.json()
            updated = next(row for row in state["rows"] if row["id"] == "row-001")
            assert updated["original"]["comparator"] == "PS-SO"
            assert updated["original_selected_finding_id"] == row["selected_finding_id"]
            assert updated["current"]["comparator"] == "PS-OO"
            assert updated["status"] == "corrected" and updated["revision"] == 1
            assert state["history"][0]["before_selected_finding_id"] == row["selected_finding_id"]
            assert any(finding["warnings"] for finding in state["findings"])
            assert {draft["id"] for draft in state["drafts"] if draft["status"] == "stale"} == {"draft-001", "draft-002"}
            duplicate = await client.post("/api/rows/row-001/decisions", json=command)
            assert duplicate.status_code == 200 and len(duplicate.json()["history"]) == 1
            conflict = await client.post("/api/rows/row-001/decisions", json={**command, "idempotency_key": uuid4().hex})
            assert conflict.status_code == 409
            exported = await client.get("/api/export?row_id=row-001")
            assert exported.status_code == 200
            with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                assert manifest["full_article_included"] is False
                for name, digest in manifest["files"].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == digest
                assert json.loads(archive.read("evidence-row.json"))["row"]["current"]["comparator"] == "PS-OO"
            other = next(row for row in state["rows"] if row["id"] == "row-002")
            accept = {
                **command, "action": "accept", "fields": other["current"],
                "selected_finding_id": other["selected_finding_id"], "idempotency_key": uuid4().hex,
            }
            assert (await client.post("/api/rows/row-002/decisions", json=accept)).status_code == 200
            reject = {**accept, "action": "reject", "expected_revision": 1, "idempotency_key": uuid4().hex}
            assert (await client.post("/api/rows/row-002/decisions", json=reject)).status_code == 200
            rejected_export = await client.get("/api/export?row_id=row-002")
            assert rejected_export.status_code == 200
            with zipfile.ZipFile(io.BytesIO(rejected_export.content)) as archive:
                assert json.loads(archive.read("evidence-row.json"))["row"]["status"] == "rejected"
                assert json.loads(archive.read("manifest.json"))["workflow_review"]["complete"] is False
            assert (await client.post("/api/rows", json={}, headers={"Origin": "https://untrusted.invalid"})).status_code == 403
        await workspace.graph.__aexit__(None, None, None)
        reopened = Workspace(fixture, namespace)
        await reopened.initialize()
        restored = await reopened.bootstrap()
        assert len(restored["history"]) == 3
        assert restored["article"]["sha256"] == initial["article"]["sha256"]
        stored_first = next(finding for finding in restored["findings"] if finding["id"] == row["selected_finding_id"])
        assert stored_first["comparator"] == "PS-SO"
        await reopened.graph.__aexit__(None, None, None)
    asyncio.run(run())
