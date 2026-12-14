import asyncio
import io
import json
from uuid import uuid4
import zipfile

import httpx

from reviewer.server import FIXTURE, Workspace, app


def test_unresolved_comparison_is_not_an_asserted_negative_and_can_be_rejected():
    async def run():
        fixture = json.loads(FIXTURE.read_text())
        workspace = Workspace(fixture, "armature-scope-test-" + uuid4().hex)
        await workspace.initialize()
        app.state.workspace = workspace
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                data = (await client.get("/api/bootstrap")).json()
                assert {d["id"] for d in data["drafts"] if "row-001" in d["dependent_row_ids"]} == {"draft-001", "draft-002"}
                candidate = next(f for f in data["findings"] if f["comparator"] == "not applicable")
                assert any("unknown role is not a negative result" in text for text in candidate["warnings"])
                values = {key: candidate[key] for key in ("intervention", "comparator", "outcome", "direction")}
                created = await client.post("/api/rows", json={**values, "selected_finding_id": candidate["id"]})
                assert created.status_code == 200
                row = next(r for r in created.json()["rows"] if r["id"].startswith("row-") and r["id"] not in {"row-001", "row-002", "row-003"})
                command = {
                    "action": "accept", "expected_revision": 0, "fields": values,
                    "selected_finding_id": candidate["id"], "rationale": "Engineering test of unresolved scope; not clinical approval.",
                    "reviewer": "Integration test", "binding_confirmed": True,
                    "scope_override_confirmed": True, "idempotency_key": uuid4().hex,
                }
                path = "/api/rows/" + row["id"]
                assert (await client.post(path + "/preview", json=command)).status_code == 422
                assert (await client.post(path + "/decisions", json=command)).status_code == 422
                unresolved = {
                    **command, "action": "correct", "fields": {**values, "direction": "not established"},
                    "idempotency_key": uuid4().hex,
                }
                assert (await client.post(path + "/decisions", json=unresolved)).status_code == 200
                exported = await client.get("/api/export", params={"row_id": row["id"]})
                assert exported.status_code == 200
                with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
                    document = json.loads(archive.read("evidence-row.json"))
                    assert document["completeness"] == "incomplete"
                    assert any("unresolved" in issue["reason"] for issue in document["workflow_review"]["issues"])
                rejected = {
                    **unresolved, "action": "reject", "expected_revision": 1, "binding_confirmed": False,
                    "scope_override_confirmed": False, "idempotency_key": uuid4().hex,
                }
                assert (await client.post(path + "/decisions", json=rejected)).status_code == 200
                rejected_export = await client.get("/api/export", params={"row_id": row["id"]})
                assert rejected_export.status_code == 200
                with zipfile.ZipFile(io.BytesIO(rejected_export.content)) as archive:
                    assert json.loads(archive.read("manifest.json"))["workflow_review"]["complete"] is False
        finally:
            await workspace.graph.__aexit__(None, None, None)
    asyncio.run(run())
