"""Opt-in, read-only regression for a dead Bolt socket hidden by a blocked loop.

Set ARMATURE_INTEGRATION=1 and ARMATURE_BOLT_READONLY_FIXTURE to an existing
extraction JSONL whose first row has a persisted namespace and grounded records.
Run from the project root with:

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest \
        -p no:cacheprovider tests/test_bolt_idle_connection.py

This closes only connections created by this test. It does not insert fixtures,
alter graph data, call models, or inspect the active training process. It
demonstrates a matching failure mode, not the original incident's proven cause.
The socket probe intentionally depends on the installed Neo4j driver internals.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
import time

import pytest

from selfgraph import HydraDBStore, SelfGraph
from selfgraph.errors import TransientError

from armature.graph import ClinicalGraph


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("ARMATURE_INTEGRATION") != "1"
        or not os.environ.get("ARMATURE_BOLT_READONLY_FIXTURE"),
        reason="requires explicit integration opt-in and an existing read-only fixture",
    ),
]


class ForbiddenExtractor:
    def __init__(self):
        self.calls = 0

    async def extract(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("Extraction is forbidden in this read-only regression")

    def json(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("Model calls are forbidden in this regression")

    def embed(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("Embedding calls are forbidden in this regression")


@pytest.mark.parametrize("liveness_check_timeout", [None, 0], ids=["default", "check"])
def test_own_idle_connection_peer_close(liveness_check_timeout):
    fixture_path = Path(os.environ["ARMATURE_BOLT_READONLY_FIXTURE"])
    with fixture_path.open() as stream:
        fixture = json.loads(next(stream))
    namespace, records = fixture["namespace"], fixture["records"][:1]
    assert isinstance(namespace, str) and namespace
    assert len(records) == 1
    token = Path(
        os.environ.get("ARMATURE_DB_TOKEN_FILE", "runtime/client-token")
    ).read_text().strip()
    secrets = [token, os.environ.get("GMI_CLOUD_API_KEY", "")]

    def redact(value):
        text = str(value)
        for secret in secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return text

    async def exercise():
        for _ in range(3):
            store = HydraDBStore(
                os.environ.get("ARMATURE_DB_URI", "bolt://127.0.0.1:17687"),
                auth=("neo4j", token),
                liveness_check_timeout=liveness_check_timeout,
            )
            graph = ClinicalGraph.__new__(ClinicalGraph)
            graph.namespace = namespace
            graph.extractor = ForbiddenExtractor()
            graph.graph = SelfGraph(
                store=store, namespace=namespace, extractor=graph.extractor,
            )
            try:
                async with asyncio.timeout(15):
                    await graph.__aenter__()
                    expected = await graph.roles(records)
                    assert len(expected) == 3
                    pool = store._driver._pool
                    owned = [
                        connection for group in pool.connections.values()
                        for connection in group
                    ]
                    assert len(owned) == 1
                    connection = owned[0]
                    assert not connection.in_use
                    assert not connection.closed()
                    assert not connection.defunct()
                    assert not connection.stale()
                    assert not connection.responses
                    await connection.socket.sendall(b"\x00\x02\xb0\x02\x00\x00")
                    time.sleep(0.05)
                    assert not connection._closed
                    assert not connection._defunct
                    assert not connection.socket.at_eof()
                    if liveness_check_timeout is None:
                        with pytest.raises(TransientError) as failure:
                            await graph.roles(records)
                        assert failure.value.code == "connection_lost"
                    else:
                        assert await graph.roles(records) == expected
                        assert connection.closed()
                        assert any(
                            other is not connection
                            for group in pool.connections.values()
                            for other in group
                        )
                    assert graph.extractor.calls == 0
            finally:
                await graph.__aexit__(None, None, None)

    previous_logging_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        try:
            asyncio.run(exercise())
        except Exception as exc:
            pytest.fail(
                f"{type(exc).__name__}: {redact(exc)}", pytrace=False,
            )
    finally:
        logging.disable(previous_logging_disable)
