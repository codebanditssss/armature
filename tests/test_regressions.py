import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from armature import data, runner
from armature.contracts import Answer, Citation, ground_finding
from armature.provider import BudgetExhausted, ModelAccessError, NoRedirect, Provider, tokens
from armature.scoring import validate_citation
from armature.retrieval import chunks
from test_contracts_retrieval import TEXT, finding


@contextmanager
def endpoint():
    observed = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            observed.append((self.path, self.headers.get("Authorization")))
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/target")
                self.end_headers()
                return
            body = json.dumps({"usage": {"prompt_tokens": 7, "completion_tokens": 3},
                               "data": []}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                if self.path == "/drip":
                    for byte in body:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                        time.sleep(0.1)
                else:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", observed
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def provider_config(timeout=5):
    return dict(
        max_requests=10, max_input_tokens=1000, max_spend_usd=1,
        timeout_seconds=timeout, rates_usd_per_million={"fixture": {"input": 1, "output": 2}},
    )


def test_redirects_never_forward_credentials(monkeypatch, tmp_path):
    with endpoint() as (base, observed):
        monkeypatch.setenv("ARMATURE_API_KEY", "nonsecret-fixture-only")
        monkeypatch.setenv("ARMATURE_BASE_URL", base)
        provider = Provider(provider_config(), tmp_path / "usage.jsonl")
        with pytest.raises(ModelAccessError, match="HTTP 302"):
            provider._request("redirect", {"model": "fixture"}, "fixture", 1)
        assert [path for path, _ in observed] == ["/redirect"]
        assert "nonsecret-fixture-only" not in (tmp_path / "usage.jsonl").read_text()
    request = urllib.request.Request("https://example.invalid/v1")
    with pytest.raises(urllib.error.HTTPError):
        NoRedirect().redirect_request(request, None, 302, "", {}, "http://example.invalid/")


def test_elapsed_deadline_bounds_slow_drip_and_preserves_unknown_usage(monkeypatch, tmp_path):
    with endpoint() as (base, observed):
        monkeypatch.setenv("ARMATURE_API_KEY", "nonsecret-fixture-only")
        monkeypatch.setenv("ARMATURE_BASE_URL", base)
        provider = Provider(provider_config(timeout=1.5), tmp_path / "usage.jsonl")
        start = time.perf_counter()
        with pytest.raises(ModelAccessError, match="elapsed deadline"):
            provider._request("drip", {"model": "fixture"}, "fixture", 1)
        assert time.perf_counter() - start < 2.5
        assert observed
        assert provider.calls[0]["usage"] is None
        assert provider.calls[0]["cost_usd"] is None


def test_real_response_usage_not_local_estimates_is_costed(monkeypatch, tmp_path):
    with endpoint() as (base, _):
        monkeypatch.setenv("ARMATURE_API_KEY", "nonsecret-fixture-only")
        monkeypatch.setenv("ARMATURE_BASE_URL", base)
        provider = Provider(provider_config(), tmp_path / "usage.jsonl")
        provider._request("ok", {"model": "fixture"}, "fixture", 999)
        assert provider.calls[0]["cost_usd"] == pytest.approx(13 / 1e6)


def test_citation_must_be_observed_in_source_packets_including_nested_record():
    citation = Citation(docid="x", start=3, end=7, quote="text")
    assert not runner.citation_in_context(citation, [])
    assert not runner.citation_in_context(citation, [{"docid": "x", "start": 0, "end": 2, "quote": "ab"}])
    assert runner.citation_in_context(citation, [{"finding": {"citation": {
        "docid": "x", "start": 0, "end": 9, "quote": "abcTEXTxy",
    }}}])
    assert not runner.citation_in_context(citation, [
        {"docid": "x", "start": 0, "end": 4, "quote": "abcd"},
        {"docid": "x", "start": 5, "end": 9, "quote": "fghi"},
    ])
    assert validate_citation({**citation.model_dump(), "source_context_valid": False}, {}) == {
        "valid": False, "reason": "outside_supplied_context",
    }


def test_unicode_full_document_uses_same_context_serialization():
    text = "évidence α " * 30
    case = SimpleNamespace(documents={"unicode": SimpleNamespace(text=text)})
    packets = [dict(docid="unicode", start=0, end=len(text), quote=text)]
    ceiling = tokens(json.dumps(packets, ensure_ascii=False))
    assert tokens(json.dumps(packets)) > ceiling
    actual, _, _, _ = asyncio.run(runner.context_for(
        "full", case, None, {"context_tokens": ceiling}, None, None,
    ))
    assert actual == packets


def test_role_names_have_canonical_bytes_before_graph_or_ledger():
    item = finding()
    item.intervention.name = "  Cafe\u0301  "
    record = ground_finding(TEXT, "synthetic", item)
    assert record["intervention"]["name"] == "Café"
    assert runner.ledger_roles([record])[0]["text"] == "Café"


def test_only_unique_exact_quote_ordinals_can_be_normalized():
    item = finding("Gamma")
    item.comparator.source.occurrence = 1
    record = ground_finding(TEXT, "synthetic", item)
    assert record["comparator"]["citation"]["quote"] == "Gamma"
    assert record["comparator"]["source"]["occurrence"] == 0
    assert record["alignment_warnings"] == [{
        "field": "comparator", "code": "unique_quote_ordinal_normalized",
        "supplied_occurrence": 1, "resolved_occurrence": 0,
    }]
    item.intervention.source.occurrence = 99
    with pytest.raises(ValueError, match="absent"):
        ground_finding(TEXT, "synthetic", item)
    item.intervention.source.quote = "invented quotation"
    with pytest.raises(ValueError, match="absent"):
        ground_finding(TEXT, "synthetic", item)


def test_long_sentence_is_split_not_a_dense_baseline_failure():
    text = "This is one deliberately long source sentence " * 40
    doc = SimpleNamespace(text=text, sentence_char_spans=((0, len(text)),))
    rows = chunks("x", doc, max_tokens=20)
    assert len(rows) > 1
    assert all(tokens(row["text"]) <= 20 for row in rows)
    assert rows[0]["start"] == 0 and rows[-1]["end"] == len(text)
    assert all(left["end"] >= right["start"] for left, right in zip(rows, rows[1:]))


@pytest.mark.parametrize("arms", [["full", "dense"], ["dense", "full"]])
def test_global_budget_exhaustion_blocks_entire_comparative_run(monkeypatch, tmp_path, arms):
    dataset = tmp_path / "evidence_inference"
    (dataset / "docs").mkdir(parents=True)
    text = "Alpha vs Beta decreased score."
    (dataset / "docs/x").write_text(text)
    row = dict(annotation_id="fixture", query="Alpha | Beta | score", docids=["x"],
               classification="significantly decreased", evidences=[])
    (dataset / "val.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(data, "ensure_dataset", lambda _: dataset)
    class CappedProvider:
        def __init__(self, config, log):
            self.calls = []
        def event(self):
            if self.calls:
                raise BudgetExhausted("Fixture request limit")
            self.calls.append(dict(usage={"prompt_tokens": 1}, cost_usd=0.0))
        def json(self, *args, **kwargs):
            self.event()
            return Answer(
                classification="significantly decreased", rationale="fixture",
                citations=[Citation(docid="x", start=0, end=len(text), quote=text)],
            )
        def embed(self, texts, stage):
            self.event()
            return [[1.0] for _ in texts]
    monkeypatch.setattr(runner, "Provider", CappedProvider)
    config = json.loads(Path("configs/pilot.json").read_text())
    config.update(arms=arms, limit=1, answer_model="fixture", extraction_model="fixture",
                  rerank_model="fixture", embedding_model="fixture",
                  model_revision_evidence="fixture", pricing_evidence="fixture")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    out, pilot = tmp_path / "run", tmp_path / "pilot.json"
    with pytest.raises(BudgetExhausted):
        asyncio.run(runner.evaluate(config_path, dataset, pilot, out))
    assert (out / "incomplete.json").exists()
    assert not (out / "summary.json").exists()
    with pytest.raises(ValueError, match="Incomplete/blocked"):
        runner.score_run(dataset, pilot, out)


def test_selfgraph_wrapped_extraction_budget_also_blocks_run(monkeypatch, tmp_path):
    from selfgraph.insert import Insert
    from selfgraph.models import ParsedDocument
    dataset = tmp_path / "evidence_inference"
    (dataset / "docs").mkdir(parents=True)
    (dataset / "docs/x").write_text("Alpha vs Beta decreased score.")
    row = dict(annotation_id="fixture", query="Alpha | Beta | score", docids=["x"],
               classification="significantly decreased", evidences=[])
    (dataset / "val.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(data, "ensure_dataset", lambda _: dataset)
    class CappedProvider:
        def __init__(self, config, log):
            self.calls = []
        def json(self, *args):
            raise BudgetExhausted("Fixture extraction reservation exhausted")
    closed = []
    class SDKWrapperGraph:
        def __init__(self, namespace, extractor):
            self.extractor = extractor
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            closed.append(True)
        async def insert(self, docid, text):
            return await Insert(None)._extract(
                self.extractor, ParsedDocument(text=text, media_type="text/plain"),
            )
    monkeypatch.setattr(runner, "Provider", CappedProvider)
    monkeypatch.setattr(runner, "ClinicalGraph", SDKWrapperGraph)
    config = json.loads(Path("configs/pilot.json").read_text())
    config.update(arms=["flat", "flat_roles", "graph"], limit=1,
                  answer_model="fixture", extraction_model="fixture",
                  rerank_model="fixture", embedding_model="fixture",
                  model_revision_evidence="fixture", pricing_evidence="fixture")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    out = tmp_path / "run"
    with pytest.raises(BudgetExhausted, match="reservation exhausted"):
        asyncio.run(runner.evaluate(config_path, dataset, tmp_path / "pilot.json", out))
    assert closed == [True]
    assert (out / "incomplete.json").exists()
    assert not (out / "summary.json").exists()
