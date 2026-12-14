import asyncio
import threading
from types import SimpleNamespace

import pytest

from armature.extraction import ClinicalExtractor
from armature import graph as graph_module


@pytest.mark.parametrize("config", [
    {},
    {"extraction_citations": "source_ids"},
    {"extraction_chunk_tokens": 8},
    {"extraction_citations": "source_ids", "extraction_chunk_tokens": 8},
])
def test_extraction_keeps_event_loop_responsive_and_model_calls_serial(config):
    entered, release = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    active = peak = calls = 0

    class Provider:
        def json(self, model, system, user, schema, stage, **kwargs):
            nonlocal active, peak, calls
            assert threading.get_ident() != main_thread
            active += 1
            peak = max(peak, active)
            calls += 1
            entered.set()
            try:
                assert release.wait(2), "Model wait starved the event loop"
                return schema(findings=[])
            finally:
                active -= 1

    provider = Provider()
    provider.config = config

    async def run():
        extractor = ClinicalExtractor(provider, "fixture", "synthetic")
        task = asyncio.create_task(extractor.extract(SimpleNamespace(
            text="Alpha compared with Beta. There was no significant difference in score.",
        )))
        try:
            assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 1), 1.5)
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(task, 2)
            assert extractor.completed
        finally:
            release.set()
            if not task.done():
                await task

    asyncio.run(run())
    assert calls >= 1 and peak == 1 and active == 0


def test_clinical_graph_checks_pooled_connection_liveness_without_query_retries(monkeypatch, tmp_path):
    token = tmp_path / "token"
    token.write_text("synthetic-not-a-real-token")
    monkeypatch.setenv("ARMATURE_DB_TOKEN_FILE", str(token))
    captured = {}

    def store(uri, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(graph_module, "HydraDBStore", store)
    monkeypatch.setattr(graph_module, "SelfGraph", lambda **kwargs: object())
    graph_module.ClinicalGraph("synthetic", object())
    assert captured["liveness_check_timeout"] == 0
    assert "max_transaction_retry_time" not in captured
