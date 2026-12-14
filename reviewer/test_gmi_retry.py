from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from decimal import Decimal
import io
import json
import multiprocessing
import os
from pathlib import Path
import socket
import time
import urllib.error
import urllib.request
from unittest.mock import Mock

import pytest

from armature.provider import BudgetExhausted, ModelAccessError, NoRedirect
from reviewer import gmi_retry as retry


MODEL = "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
RESERVE = Decimal("0.367001600")
PRIOR = Decimal("15.81395")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("GMI_CLOUD_API_KEY", "nonsecret-retry-fixture")
    monkeypatch.setenv("ARMATURE_BASE_URL", "https://untrusted.invalid/v1")
    monkeypatch.setenv("ARMATURE_API_KEY", "nonsecret-other-fixture")

    def forbidden(*args, **kwargs):
        pytest.fail("Retry unit tests may not access the network")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(retry, "send_request", forbidden)


@pytest.fixture
def setup(tmp_path):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"models": [{
        "id": MODEL, "context_length": 262144,
        "pricing": {"prompt": "0.000000350", "completion": "0.000001400",
                    "input_cache_read": "0.000000070", "input_cache_write": "0", "request": "0"},
    }]}))
    config = json.loads(Path("reviewer/gmi-retry-config.json").read_text())
    config["gmi_catalog"] = str(catalog)
    ledger, log = tmp_path / "ledger.json", tmp_path / "usage.jsonl"
    retry.initialize_ledger(ledger)
    return config, ledger, log


@pytest.fixture
def response():
    return {
        "model": "Qwen3-235B-A22B-Instruct-2507-FP8", "system_fingerprint": None,
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "intervention": "Alpha", "comparator": "Beta", "outcome": "score",
            "direction": "significantly decreased",
        })}}],
    }


def request(provider):
    return provider.json(MODEL, "Extract the comparison.", "Synthetic fixture.", retry.ProbeAnswer, "fixture")


def test_prior_plus_full_hold_is_durable_before_transport_and_known_usage_reconciles_once(
    monkeypatch, setup, response,
):
    config, ledger, log = setup

    def transport(key, payload, timeout):
        state = retry.load_ledger(ledger)
        assert Decimal(state["budget_state_usd"]) == PRIOR + RESERVE
        assert state["attempts"][0]["status"] == "held_before_request"
        assert key == "nonsecret-retry-fixture"
        assert payload["context_length_exceeded_behavior"] == "error"
        assert "cache_prompt" not in payload
        assert payload["max_tokens"] == 512
        assert timeout == 90
        return deepcopy(response)

    monkeypatch.setattr(retry, "send_request", transport)
    provider = retry.DurableGMIProvider(config, log, ledger)
    assert request(provider).comparator == "Beta"
    state = retry.load_ledger(ledger)
    assert Decimal(state["budget_state_usd"]) == PRIOR + Decimal("0.000063")
    assert provider._budget_usd == Decimal(state["budget_state_usd"])
    assert state["attempts"][0]["status"] == "complete_known"
    assert state["carried_unknown_hold_usd"] == "15.75"
    assert "nonsecret-retry-fixture" not in log.read_text() + ledger.read_text()
    assert "Synthetic fixture." not in log.read_text()
    assert not (log.parent / "responses.jsonl").exists()


def test_unknown_failure_never_refunds_hold_and_request_limit_survives_new_instances(monkeypatch, setup):
    config, ledger, log = setup
    transport = Mock(side_effect=ModelAccessError("Fixture timeout; details redacted"))
    monkeypatch.setattr(retry, "send_request", transport)
    for _ in range(3):
        with pytest.raises(ModelAccessError):
            request(retry.DurableGMIProvider(config, log, ledger))
    with pytest.raises(BudgetExhausted):
        request(retry.DurableGMIProvider(config, log, ledger))
    assert transport.call_count == 3
    assert Decimal(retry.load_ledger(ledger)["budget_state_usd"]) == PRIOR + 3 * RESERVE


def test_actual_process_crash_leaves_prepaid_hold_on_disk(monkeypatch, setup):
    config, ledger, log = setup

    def child():
        retry.send_request = lambda *args: os._exit(7)
        request(retry.DurableGMIProvider(config, log, ledger))

    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join(10)
    assert process.exitcode == 7
    state = retry.load_ledger(ledger)
    assert Decimal(state["budget_state_usd"]) == PRIOR + RESERVE
    assert state["attempts"][0]["status"] == "held_before_request"


def test_flock_serializes_calls_across_provider_instances(monkeypatch, setup):
    config, ledger, log = setup
    config["max_requests"] = 1
    seen = []

    def transport(*args):
        seen.append(1)
        time.sleep(0.1)
        raise ModelAccessError("Fixture failure")
    monkeypatch.setattr(retry, "send_request", transport)

    def worker(index):
        try:
            request(retry.DurableGMIProvider(config, log.with_name(f"usage-{index}.jsonl"), ledger))
        except ModelAccessError as error:
            return type(error).__name__
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(worker, range(2)))
    assert sorted(outcomes) == ["BudgetExhausted", "ModelAccessError"]
    assert len(seen) == 1
    assert Decimal(retry.load_ledger(ledger)["budget_state_usd"]) == PRIOR + RESERVE


def test_preflight_overflow_and_missing_ledger_make_no_financial_change(setup):
    config, ledger, log = setup
    before = ledger.read_bytes()
    provider = retry.DurableGMIProvider(config, log, ledger)
    with pytest.raises(ModelAccessError, match="Input exceeds"):
        provider._request("chat/completions", {"model": MODEL, "max_tokens": 512}, "fixture", 16001)
    assert ledger.read_bytes() == before
    ledger.unlink()
    with pytest.raises(ModelAccessError, match="ledger"):
        request(provider)
    assert not ledger.exists()


def test_gpt_full_context_reservation_cannot_fit_remaining_carried_budget(setup):
    config, ledger, log = setup
    saved = json.loads(Path(config["gmi_catalog"]).read_text())
    saved["models"][0].update(context_length=1050000)
    saved["models"][0]["pricing"].update(prompt="0.000002", completion="0.000015", input_cache_read="0.0000001")
    Path(config["gmi_catalog"]).write_text(json.dumps(saved))
    config["rates_usd_per_million"][MODEL] = {"input": 2, "output": 15, "cached_input": 0.1}
    before = ledger.read_bytes()
    with pytest.raises(BudgetExhausted):
        request(retry.DurableGMIProvider(config, log, ledger))
    assert ledger.read_bytes() == before


def test_only_one_concretely_diagnosed_optional_parameter_correction(monkeypatch, setup, response):
    config, ledger, log = setup
    monkeypatch.setattr(retry, "send_request", Mock(side_effect=retry.SafeEndpointError(
        400, "unsupported_parameter", "response_format",
    )))
    with pytest.raises(retry.SafeEndpointError):
        request(retry.DurableGMIProvider(config, log, ledger))
    config["omit_response_format"] = True

    def corrected(key, payload, timeout):
        assert "response_format" not in payload
        assert payload["context_length_exceeded_behavior"] == "error"
        return deepcopy(response)
    monkeypatch.setattr(retry, "send_request", corrected)
    request(retry.DurableGMIProvider(config, log, ledger))
    state = retry.load_ledger(ledger)
    assert Decimal(state["budget_state_usd"]) == PRIOR + RESERVE + Decimal("0.000063")
    with pytest.raises(ModelAccessError, match="correction requires"):
        request(retry.DurableGMIProvider(config, log, ledger))


@pytest.mark.parametrize("code,param", [(None, None), ("unsupported_parameter", "context_length_exceeded_behavior")])
def test_undocumented_or_required_parameter_errors_never_allow_blind_correction(monkeypatch, setup, code, param):
    config, ledger, log = setup
    transport = Mock(side_effect=retry.SafeEndpointError(400, code, param))
    monkeypatch.setattr(retry, "send_request", transport)
    with pytest.raises(ModelAccessError):
        request(retry.DurableGMIProvider(config, log, ledger))
    config["omit_response_format"] = True
    with pytest.raises(ModelAccessError, match="concrete unsupported"):
        request(retry.DurableGMIProvider(config, log, ledger))
    transport.assert_called_once()


def test_unknown_usage_keeps_hold(monkeypatch, setup, response):
    config, ledger, log = setup
    response["usage"] = None
    monkeypatch.setattr(retry, "send_request", Mock(return_value=response))
    request(retry.DurableGMIProvider(config, log, ledger))
    state = retry.load_ledger(ledger)
    assert Decimal(state["budget_state_usd"]) == PRIOR + RESERVE
    assert state["attempts"][0]["status"] == "complete_unknown"


def test_ledger_cannot_be_reinitialized_or_reset(setup):
    _, ledger, _ = setup
    before = ledger.read_bytes()
    with pytest.raises(ModelAccessError, match="resetting"):
        retry.initialize_ledger(ledger)
    assert ledger.read_bytes() == before
    state = json.loads(before)
    state["budget_state_usd"] = "0"
    ledger.write_text(json.dumps(state))
    with pytest.raises(ModelAccessError, match="invalid carried-budget"):
        retry.load_ledger(ledger)


@pytest.mark.parametrize("body,expected", [
    (b'{"error":{"code":"unsupported_parameter","param":"response_format","message":"private"}}',
     ("unsupported_parameter", "response_format")),
    (b'{"error":{"code":"private-key-value","param":"private-param","message":"private"}}', (None, None)),
    (b"private body", (None, None)),
])
def test_error_diagnostics_are_allowlisted_only(body, expected):
    assert retry.safe_error_fields(body) == expected


def test_http_transport_fixed_origin_user_agent_no_proxy_no_redirect(monkeypatch):
    opener = Mock()
    opener.open.return_value = io.BytesIO(b'{"usage":{}}')
    builder = Mock(return_value=opener)
    monkeypatch.setattr(urllib.request, "build_opener", builder)
    connection = Mock()
    retry.http_worker(connection, "nonsecret-retry-fixture", {"model": MODEL}, 90)
    request = opener.open.call_args.args[0]
    assert request.full_url == "https://api.gmi-serving.com/v1/chat/completions"
    assert request.get_header("User-agent") == "Armature-Validation/0.1"
    assert request.get_header("Authorization") == "Bearer nonsecret-retry-fixture"
    assert any(isinstance(handler, NoRedirect) for handler in builder.call_args.args)
    assert any(isinstance(handler, urllib.request.ProxyHandler) and handler.proxies == {}
               for handler in builder.call_args.args)
    connection.send.assert_called_once_with(("ok", {"usage": {}}))


def test_http_400_never_returns_raw_error_body_or_arbitrary_diagnostics(monkeypatch):
    opener = Mock()
    opener.open.side_effect = urllib.error.HTTPError(
        "https://api.gmi-serving.com/v1/chat/completions", 400, "private error", {},
        io.BytesIO(b'{"error":{"code":"private-fixture","param":"private-param","message":"private-body"}}'),
    )
    monkeypatch.setattr(urllib.request, "build_opener", Mock(return_value=opener))
    connection = Mock()
    retry.http_worker(connection, "nonsecret-retry-fixture", {"model": MODEL}, 90)
    connection.send.assert_called_once_with(("http", {"status": 400, "code": None, "parameter": None}))


def test_requested_512_does_not_cap_billed_reasoning_reconciliation(monkeypatch, setup, response):
    config, ledger, log = setup
    response["usage"] = {
        "prompt_tokens": 100, "completion_tokens": 2652, "total_tokens": 2752,
        "completion_tokens_details": {"reasoning_tokens": 2627},
    }
    transport = Mock(return_value=response)
    monkeypatch.setattr(retry, "send_request", transport)
    request(retry.DurableGMIProvider(config, log, ledger))
    assert transport.call_args.args[1]["max_tokens"] == 512
    assert Decimal(retry.load_ledger(ledger)["budget_state_usd"]) == PRIOR + Decimal("0.003747800")


def test_schema_errors_are_redacted_but_known_usage_is_charged(monkeypatch, setup, response):
    config, ledger, log = setup
    response["choices"][0]["message"]["content"] = '{"private-body":"not the schema"}'
    monkeypatch.setattr(retry, "send_request", Mock(return_value=response))
    with pytest.raises(ModelAccessError, match="content redacted") as error:
        request(retry.DurableGMIProvider(config, log, ledger))
    assert "private-body" not in str(error.value) + log.read_text()
    assert Decimal(retry.load_ledger(ledger)["budget_state_usd"]) == PRIOR + Decimal("0.000063")


def test_probe_cannot_claim_health_without_reported_usage(monkeypatch, setup, response, tmp_path):
    config, ledger, log = setup
    response["usage"] = None
    monkeypatch.setattr(retry, "send_request", Mock(return_value=response))
    config_path, proof = tmp_path / "config.json", tmp_path / "proof.json"
    config_path.write_text(json.dumps(config))
    assert retry.main([
        "probe", "--operator-confirm", "--config", str(config_path),
        "--ledger", str(ledger), "--usage", str(log), "--proof", str(proof),
    ]) == 1
    saved = json.loads(proof.read_text())
    assert saved["status"] == "failed"
    assert Decimal(saved["ledger"]["budget_state_usd"]) == PRIOR + RESERVE
    assert saved["events"][0]["ledger_attempt_id"] == saved["ledger"]["attempts"][0]["id"]
