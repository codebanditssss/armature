from copy import deepcopy
import io
import json
from pathlib import Path
import socket
import urllib.error
import urllib.request
from unittest.mock import Mock

from pydantic import BaseModel
import pytest

from armature import local
from armature import provider as shared
from armature.gmi import (
    COST_BASIS, GMI_BASE_URL, GMI_USER_AGENT, GMIProvider, LOCAL_EMBEDDING_MODEL,
)
from armature.provider import BudgetExhausted, ModelAccessError, NoRedirect
from scripts import gmi_catalog


class Reply(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def mocked_only(monkeypatch):
    monkeypatch.setenv("GMI_CLOUD_API_KEY", "nonsecret-gmi-fixture")
    monkeypatch.delenv("ARMATURE_API_KEY", raising=False)
    monkeypatch.setenv("ARMATURE_BASE_URL", "https://untrusted.invalid/v1")

    def forbidden(*args, **kwargs):
        pytest.fail("Network requests must be replaced with unit mocks")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", forbidden)
    monkeypatch.setattr(shared, "request_with_deadline", forbidden)
    monkeypatch.setattr(local, "request_with_deadline", forbidden)


@pytest.fixture
def config(tmp_path):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"models": [{
        "id": "openai/gpt-6.2-sol", "context_length": 1050000,
        "pricing": {
            "prompt": "0.000002000", "completion": "0.000010000",
            "request": "0", "image": "0",
            "input_cache_read": "0.000000100", "input_cache_write": "0",
            "overrides": [{
                "min_prompt_tokens": 272000, "prompt": "0.000004000",
                "completion": "0.000015000", "input_cache_read": "0.000000200",
                "input_cache_write": "0",
            }],
        },
    }]}))
    return dict(
        max_requests=10, max_input_tokens=10000, max_output_tokens=200,
        embedding_max_tokens=128, max_spend_usd=25, timeout_seconds=5,
        embedding_model=LOCAL_EMBEDDING_MODEL,
        local_chat_url="http://127.0.0.1:18080/v1",
        local_embedding_url="http://127.0.0.1:18081/v1",
        gmi_catalog=str(catalog),
        rates_usd_per_million={
            "openai/gpt-6.2-sol": {"input": 2, "output": 10, "cached_input": 0.1},
        },
    )


@pytest.fixture
def response():
    return dict(
        model="gpt-6.2-sol", system_fingerprint=None,
        usage={
            "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
            "completion_tokens_details": {"reasoning_tokens": 10},
        },
        choices=[dict(finish_reason="stop", message={"content": '{"answer":"fixture"}'})],
    )


def mock_chat(monkeypatch, response):
    request = Mock(side_effect=lambda *args: deepcopy(response))
    monkeypatch.setattr(shared, "request_with_deadline", request)
    return request


def logged(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_chat_uses_only_fixed_origin_and_inherited_json_contract(
    monkeypatch, tmp_path, config, response,
):
    request = mock_chat(monkeypatch, response)
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    value = instance.json("openai/gpt-6.2-sol", "Return a reply.", "fixture", Reply, "answer")
    assert value.answer == "fixture"
    request.assert_called_once()
    url, key, payload, timeout = request.call_args.args
    assert url == "https://api.gmi-serving.com/v1/chat/completions"
    assert key == "nonsecret-gmi-fixture"
    assert timeout == config["timeout_seconds"]
    assert payload["model"] == "openai/gpt-6.2-sol"
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == config["max_output_tokens"]
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["context_length_exceeded_behavior"] == "error"
    assert payload["cache_prompt"] is False
    assert json.dumps(Reply.model_json_schema()) in payload["messages"][0]["content"]
    assert "nonsecret-gmi-fixture" not in (tmp_path / "usage.jsonl").read_text()
    assert "nonsecret-gmi-fixture" not in (tmp_path / "responses.jsonl").read_text()


def test_explicit_output_limit_and_truncation_override(monkeypatch, tmp_path, config, response):
    request = mock_chat(monkeypatch, response)
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer", output_tokens=37)
    assert request.call_args.args[2]["max_tokens"] == 37
    payload = {
        "model": "openai/gpt-6.2-sol", "max_tokens": 20,
        "context_length_exceeded_behavior": "truncate", "cache_prompt": True,
    }
    instance.base = "https://untrusted.invalid/v1"
    instance._request("chat/completions", payload, "fixture", 1)
    assert request.call_args.args[0] == GMI_BASE_URL + "/chat/completions"
    assert request.call_args.args[2]["context_length_exceeded_behavior"] == "error"
    assert request.call_args.args[2]["cache_prompt"] is False
    assert payload["context_length_exceeded_behavior"] == "truncate"


@pytest.mark.parametrize("endpoint", [
    "embeddings", "models", "/chat/completions", "../models",
    "https://untrusted.invalid/v1/chat/completions", "//untrusted.invalid/",
])
def test_non_chat_endpoints_rejected_without_request(tmp_path, config, endpoint):
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    with pytest.raises(ModelAccessError, match="only.*chat completions"):
        instance._request(endpoint, {"model": "openai/gpt-6.2-sol"}, "fixture", 1)
    assert instance.calls == []
    assert instance.reserved_usd == 0


def test_missing_gmi_key_never_uses_armature_key(monkeypatch, tmp_path, config):
    monkeypatch.delenv("GMI_CLOUD_API_KEY")
    monkeypatch.setenv("ARMATURE_API_KEY", "nonsecret-other-fixture")
    with pytest.raises(ModelAccessError, match="Missing GMI_CLOUD_API_KEY"):
        GMIProvider(config, tmp_path / "usage.jsonl")
    assert not (tmp_path / "usage.jsonl").exists()


@pytest.mark.parametrize("field", ["local_embedding_url", "local_chat_url"])
@pytest.mark.parametrize("url", [
    "https://untrusted.invalid/v1", "http://localhost:18081/v1",
    "http://127.0.0.1:18081/v1?forward=1",
    "http://user:pass@127.0.0.1:18081/v1",
])
def test_both_local_endpoints_still_validate_loopback(tmp_path, config, field, url):
    config[field] = url
    with pytest.raises(ModelAccessError, match="loopback"):
        GMIProvider(config, tmp_path / "usage.jsonl")


def test_embedding_model_must_be_pinned(tmp_path, config):
    config["embedding_model"] = "unconfigured-model"
    with pytest.raises(ModelAccessError, match="pinned local embedding"):
        GMIProvider(config, tmp_path / "usage.jsonl")


def test_local_embeddings_have_no_key_and_share_request_budget_and_usage_log(
    monkeypatch, tmp_path, config, response,
):
    mock_chat(monkeypatch, response)
    embedding = Mock(return_value={
        "data": [{"index": 0, "embedding": [0.25, 0.75]}],
        "usage": {"prompt_tokens": 3}, "timings": {"prompt_ms": 2},
    })
    monkeypatch.setattr(local, "request_with_deadline", embedding)
    config["max_requests"] = 2
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    assert instance.local_embeddings.calls is instance.calls
    assert instance.local_embeddings.log == instance.log
    assert instance.embed(["comparison"], "dense_query") == [[0.25, 0.75]]
    url, key, payload, timeout = embedding.call_args.args
    assert url == "http://127.0.0.1:18081/v1/embeddings"
    assert key is None
    assert payload["model"] == LOCAL_EMBEDDING_MODEL
    assert payload["input"] == [local.QUERY_PREFIX + "comparison"]
    assert payload["cache_prompt"] is False
    assert timeout == config["timeout_seconds"]
    assert instance.reserved_usd == 0
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    with pytest.raises(BudgetExhausted, match="request limit"):
        instance.embed(["another document"], "dense_build")
    with pytest.raises(BudgetExhausted, match="request limit"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert embedding.call_count == 1
    events = logged(path)
    assert [event["request_number"] for event in events] == [1, 2]
    assert events[0]["origin"] == "local"
    assert events[0]["cost_usd"] is None
    assert events[0]["external_api_cost_usd"] == 0
    assert events[1]["origin"] == "gmi"


def test_embedding_batch_cannot_bypass_global_request_limit(monkeypatch, tmp_path, config):
    config["max_requests"] = 1
    request = Mock(return_value={"data": [{"index": 0, "embedding": [1.0]}]})
    monkeypatch.setattr(local, "request_with_deadline", request)
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    with pytest.raises(BudgetExhausted):
        instance.embed(["one", "two"], "dense_build")
    request.assert_called_once()
    assert len(instance.calls) == 1


def test_local_embedding_length_guard_has_no_request(tmp_path, config):
    config["embedding_max_tokens"] = 1
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    with pytest.raises(ModelAccessError, match="Embedding input too long"):
        instance.embed(["many distinct words go here"], "dense_build")
    assert instance.calls == []


def test_identity_usage_and_nominal_cost_preserved_in_final_log(
    monkeypatch, tmp_path, config, response,
):
    mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    event = logged(path)[0]
    assert event == instance.calls[0]
    assert event["model"] == "openai/gpt-6.2-sol"
    assert event["response_model"] == "gpt-6.2-sol"
    assert event["system_fingerprint"] is None
    assert event["usage"] == response["usage"]
    assert event["estimated_input_tokens"] != event["usage"]["prompt_tokens"]
    assert event["cost_basis"] == COST_BASIS
    assert event["cost_usd"] == pytest.approx(0.0004)
    assert event["external_api_cost_usd"] == pytest.approx(0.0004)
    assert event["uncached_catalog_estimate_usd"] == pytest.approx(0.0004)
    assert event["cache_adjusted_catalog_estimate_usd"] is None
    assert event["cached_input_tokens"] is None
    assert event["cache_status"] == "unknown"
    assert instance.reserved_usd == pytest.approx(0.0004)
    assert event["budget_reserved_usd"] == pytest.approx(15.75)
    assert event["budget_state_after_usd"] == pytest.approx(0.0004)
    assert event["budget_reconciled"] is True


@pytest.mark.parametrize("cached", [0, 60, 100])
def test_reported_cache_counter_uses_only_explicit_catalog_rate(
    monkeypatch, tmp_path, config, response, cached,
):
    response["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
    response["system_fingerprint"] = "fixture-fingerprint"
    mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    GMIProvider(config, path).json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    event = logged(path)[0]
    expected = ((100 - cached) * 2 + cached * 0.1 + 20 * 10) / 1e6
    assert event["system_fingerprint"] == "fixture-fingerprint"
    assert event["cost_usd"] == pytest.approx(expected)
    assert event["external_api_cost_usd"] == pytest.approx(expected)
    assert event["uncached_catalog_estimate_usd"] == pytest.approx(0.0004)
    assert event["cache_adjusted_catalog_estimate_usd"] == pytest.approx(expected)
    assert event["cached_input_tokens"] == cached
    assert event["cache_status"] == "reported"


@pytest.mark.parametrize("cached_rate", [None, -1, float("nan"), True, "0.1"])
def test_no_cache_price_guess(monkeypatch, tmp_path, config, response, cached_rate):
    config["rates_usd_per_million"]["openai/gpt-6.2-sol"]["cached_input"] = cached_rate
    response["usage"]["prompt_tokens_details"] = {"cached_tokens": 60}
    path = tmp_path / "usage.jsonl"
    with pytest.raises(ModelAccessError, match="rates"):
        GMIProvider(config, path)
    assert not path.exists()


@pytest.mark.parametrize("cached", [-1, 101, True, "60"])
def test_invalid_cache_counter_never_gets_discount(monkeypatch, tmp_path, config, response, cached):
    response["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
    mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    GMIProvider(config, path).json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    event = logged(path)[0]
    assert event["cache_adjusted_catalog_estimate_usd"] is None
    assert event["cache_status"] == "unknown"
    assert event["cost_usd"] == pytest.approx(0.0004)


@pytest.mark.parametrize("usage", [None, {}, {"completion_tokens": 20}, {"prompt_tokens": 100}])
def test_unreported_usage_is_not_replaced_by_local_token_estimates(
    monkeypatch, tmp_path, config, response, usage,
):
    response["usage"] = usage
    response.pop("model")
    mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    GMIProvider(config, path).json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    event = logged(path)[0]
    assert event["usage"] == usage
    assert event["cost_usd"] is None
    assert event["external_api_cost_usd"] is None
    assert event["response_model"] is None


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_incomplete_output_never_retried(monkeypatch, tmp_path, config, response, finish_reason):
    response["choices"][0]["finish_reason"] = finish_reason
    request = mock_chat(monkeypatch, response)
    with pytest.raises(ModelAccessError, match="no repair retries"):
        GMIProvider(config, tmp_path / "usage.jsonl").json(
            "openai/gpt-6.2-sol", "", "", Reply, "answer",
        )
    request.assert_called_once()


def test_transport_error_not_retried_or_costed(monkeypatch, tmp_path, config):
    request = Mock(side_effect=ModelAccessError("Fixture transport failure; response redacted"))
    monkeypatch.setattr(shared, "request_with_deadline", request)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError, match="transport failure"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    request.assert_called_once()
    assert logged(path)[0]["usage"] is None
    assert logged(path)[0]["cost_usd"] is None
    assert instance.reserved_usd > 0


@pytest.mark.parametrize("change,exception", [
    ({"max_spend_usd": 0}, BudgetExhausted),
    ({"max_requests": 0}, ModelAccessError),
    ({"max_input_tokens": 1}, ModelAccessError),
    ({"rates_usd_per_million": {}}, ModelAccessError),
    ({"rates_usd_per_million": {"openai/gpt-6.2-sol": {"input": -1, "output": 10}}},
     ModelAccessError),
])
def test_preflight_guards_remain_in_force(tmp_path, config, change, exception):
    config.update(change)
    with pytest.raises(exception):
        instance = GMIProvider(config, tmp_path / "usage.jsonl")
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert not (tmp_path / "usage.jsonl").exists()


def mock_catalog(monkeypatch, body):
    opener = Mock()
    opener.open.return_value = io.BytesIO(body)
    build = Mock(return_value=opener)
    monkeypatch.setattr(urllib.request, "build_opener", build)
    return opener, build


def test_catalog_fixed_origin_headers_handlers_and_allowlisted_output(monkeypatch):
    row = dict(
        id="openai/gpt-6.2-sol", created=123, owned_by="fixture",
        context_length=1050000, pricing={"prompt": "2", "completion": "10"},
        quantization=None, discount_to_user=0,
        description="omit", api_key="nonsecret-omit-fixture", arbitrary="omit",
    )
    opener, build = mock_catalog(monkeypatch, json.dumps({
        "data": [row], "error": "omit", "api_key": "nonsecret-omit-fixture",
    }).encode())
    result = gmi_catalog.fetch_catalog()
    assert result == {"data": [{
        field: row[field] for field in gmi_catalog.CATALOG_FIELDS
    }]}
    request = opener.open.call_args.args[0]
    assert request.full_url == "https://api.gmi-serving.com/v1/models"
    assert request.get_method() == "GET"
    assert request.get_header("Authorization") == "Bearer nonsecret-gmi-fixture"
    assert request.get_header("User-agent") == "Armature-Validation/0.1"
    assert request.get_header("Accept") == "application/json"
    assert opener.open.call_args.kwargs == {"timeout": 30}
    handlers = build.call_args.args
    assert any(isinstance(handler, NoRedirect) for handler in handlers)
    assert any(isinstance(handler, urllib.request.ProxyHandler) and handler.proxies == {}
               for handler in handlers)


def test_catalog_cli_saves_only_filtered_records(monkeypatch, tmp_path, capsys):
    mock_catalog(monkeypatch, b'{"data":[{"id":"fixture","unexpected":"omit"}]}')
    output = tmp_path / "nested/catalog.json"
    assert gmi_catalog.main(["--output", str(output)]) == 0
    assert json.loads(output.read_text()) == {"data": [{"id": "fixture"}]}
    assert capsys.readouterr().out == "Saved 1 allowlisted model records\n"


def test_missing_catalog_key_is_clear_without_request_or_output(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("GMI_CLOUD_API_KEY")
    output = tmp_path / "catalog.json"
    assert gmi_catalog.main(["--output", str(output)]) == 1
    assert not output.exists()
    assert capsys.readouterr().err == (
        "Missing GMI_CLOUD_API_KEY; no catalog request was attempted\n"
    )


@pytest.mark.parametrize("status", [301, 302, 307, 308, 401, 403, 500])
def test_catalog_http_errors_never_expose_body_or_retry(monkeypatch, status):
    opener, _ = mock_catalog(monkeypatch, b"unused")
    opener.open.side_effect = urllib.error.HTTPError(
        GMI_BASE_URL + "/models", status, "sensitive-fixture-message", {},
        io.BytesIO(b"sensitive-fixture-body"),
    )
    with pytest.raises(ModelAccessError) as error:
        gmi_catalog.fetch_catalog()
    assert str(error.value) == f"GMI catalog HTTP {status}; response redacted"
    opener.open.assert_called_once()


@pytest.mark.parametrize("body", [
    b"malformed-sensitive-fixture", b'{"error":{"message":"sensitive-fixture"}}',
    b'{"data":{}}', b'{"data":[null]}', b'{"data":[{"id":4}]}',
])
def test_invalid_catalog_never_exposes_response_values(monkeypatch, body):
    mock_catalog(monkeypatch, body)
    with pytest.raises(ModelAccessError) as error:
        gmi_catalog.fetch_catalog()
    assert "sensitive-fixture" not in str(error.value)
    assert "redacted" in str(error.value)


def test_catalog_size_limit(monkeypatch):
    monkeypatch.setattr(gmi_catalog, "MAX_RESPONSE_BYTES", 10)
    mock_catalog(monkeypatch, b"x" * 11)
    with pytest.raises(ModelAccessError, match="size limit"):
        gmi_catalog.fetch_catalog()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True])
def test_catalog_requires_bounded_timeout(timeout):
    with pytest.raises(ModelAccessError, match="positive and finite"):
        gmi_catalog.fetch_catalog(timeout)


def test_shared_http_worker_has_transparent_user_agent_and_no_proxy(monkeypatch):
    opener, build = mock_catalog(monkeypatch, b'{"usage":{}}')
    connection = Mock()
    shared._http_worker(
        connection, GMI_BASE_URL + "/chat/completions", "nonsecret-gmi-fixture",
        {"model": "fixture"}, 5,
    )
    request = opener.open.call_args.args[0]
    assert request.get_header("User-agent") == GMI_USER_AGENT
    assert request.get_header("Authorization") == "Bearer nonsecret-gmi-fixture"
    assert any(isinstance(handler, NoRedirect) for handler in build.call_args.args)
    assert any(isinstance(handler, urllib.request.ProxyHandler) and handler.proxies == {}
               for handler in build.call_args.args)
    connection.send.assert_called_once_with(("ok", {"usage": {}}))
    connection.close.assert_called_once()


def test_success_releases_full_reservation_and_accumulates_only_nominal_usage(
    monkeypatch, tmp_path, config, response,
):
    request = mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    for _ in range(2):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert request.call_count == 2
    assert instance.reserved_usd == pytest.approx(0.0008)
    events = logged(path)
    assert [event["budget_reserved_usd"] for event in events] == [15.75, 15.75]
    assert [event["budget_state_after_usd"] for event in events] == pytest.approx([0.0004, 0.0008])
    assert all(event["budget_reconciled"] for event in events)
    assert "assumes advertised bounds honored" in events[0]["budget_basis"]


def test_known_spend_plus_new_full_hold_must_fit_budget(monkeypatch, tmp_path, config, response):
    response["usage"] = {"prompt_tokens": 100000, "completion_tokens": 700000}
    request = mock_chat(monkeypatch, response)
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    for _ in range(2):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert instance.reserved_usd == pytest.approx(14.4)
    with pytest.raises(BudgetExhausted, match="spend limit"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert request.call_count == 2
    assert len(instance.calls) == 2


def test_transport_failure_holds_full_context_and_blocks_second_paid_call(
    monkeypatch, tmp_path, config,
):
    request = Mock(side_effect=ModelAccessError("Model endpoint HTTP 524; response redacted"))
    monkeypatch.setattr(shared, "request_with_deadline", request)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError, match="524"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    with pytest.raises(BudgetExhausted, match="spend limit"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    request.assert_called_once()
    event = logged(path)[0]
    assert event["status"] == "failed"
    assert event["budget_reserved_usd"] == 15.75
    assert event["budget_state_after_usd"] == 15.75
    assert event["budget_reconciled"] is False
    assert event["origin"] == "gmi"
    assert event["cost_usd"] is None
    assert instance.reserved_usd == 15.75
    assert event["http_status"] == 524
    assert event["failure_category"] == "http_error"


@pytest.mark.parametrize("message,category", [
    ("Model endpoint elapsed deadline exceeded; billed usage unknown", "elapsed_deadline"),
    ("Model endpoint transport/response failure; details redacted", "transport_or_response"),
])
def test_failure_diagnostics_log_only_safe_classification(
    monkeypatch, tmp_path, config, message, category,
):
    request = Mock(side_effect=ModelAccessError(message))
    monkeypatch.setattr(shared, "request_with_deadline", request)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    event = logged(path)[0]
    assert event["http_status"] is None
    assert event["failure_category"] == category
    assert event["budget_state_after_usd"] == 15.75
    assert message not in path.read_text()
    assert "nonsecret-gmi-fixture" not in path.read_text()


@pytest.mark.parametrize("usage", [
    None, {}, {"prompt_tokens": 100}, {"prompt_tokens": -1, "completion_tokens": 20},
    {"prompt_tokens": True, "completion_tokens": 20},
    {"prompt_tokens": 100, "completion_tokens": "20"},
    {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 119},
    {"prompt_tokens": 100, "completion_tokens": 20,
     "completion_tokens_details": {"reasoning_tokens": 21}},
])
def test_unknown_or_invalid_usage_keeps_full_hold(
    monkeypatch, tmp_path, config, response, usage,
):
    response["usage"] = usage
    request = mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert instance.reserved_usd == 15.75
    event = logged(path)[0]
    assert event["budget_state_after_usd"] == 15.75
    assert event["budget_reconciled"] is False
    assert event["cost_usd"] is None
    with pytest.raises(BudgetExhausted):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    request.assert_called_once()


def test_local_embeddings_do_not_change_unknown_financial_hold(
    monkeypatch, tmp_path, config, response,
):
    response["usage"] = None
    mock_chat(monkeypatch, response)
    embedding = Mock(return_value={"data": [{"index": 0, "embedding": [1.0]}]})
    monkeypatch.setattr(local, "request_with_deadline", embedding)
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert instance.reserved_usd == 15.75
    instance.embed(["document"], "dense_build")
    assert instance.reserved_usd == 15.75
    assert instance.calls[-1]["origin"] == "local"
    assert instance.calls[-1]["external_api_cost_usd"] == 0
    assert instance.calls[-1]["request_number"] == 2
    assert embedding.call_args.args[1] is None


def test_overflow_input_preflight_reserves_nothing_and_next_valid_call_can_run(
    monkeypatch, tmp_path, config, response,
):
    request = mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError, match="Input exceeds"):
        instance._request("chat/completions", {
            "model": "openai/gpt-6.2-sol", "max_tokens": 64,
        }, "answer", config["max_input_tokens"] + 1)
    assert instance.reserved_usd == 0
    assert instance.calls == []
    assert not path.exists()
    request.assert_not_called()
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert instance.reserved_usd == pytest.approx(0.0004)


def test_billed_completion_can_exceed_requested_visible_output_cap(
    monkeypatch, tmp_path, config, response,
):
    response["usage"] = {
        "prompt_tokens": 100, "completion_tokens": 2652, "total_tokens": 2752,
        "completion_tokens_details": {"reasoning_tokens": 2627},
    }
    request = mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer", output_tokens=64)
    assert request.call_args.args[2]["max_tokens"] == 64
    event = logged(path)[0]
    assert event["budget_reserved_usd"] == 15.75
    assert event["budget_reconciled"] is True
    assert event["budget_state_after_usd"] == pytest.approx(0.02672)
    assert event["uncached_catalog_estimate_usd"] == pytest.approx(0.02672)
    assert event["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2627


@pytest.mark.parametrize("prompt,input_rate,output_rate", [
    (271999, 2, 10), (272000, 4, 15), (300000, 4, 15),
])
def test_reported_prompt_count_selects_catalog_tier_for_all_usage(
    monkeypatch, tmp_path, config, response, prompt, input_rate, output_rate,
):
    response["usage"] = {
        "prompt_tokens": prompt, "completion_tokens": 100000,
        "prompt_tokens_details": {"cached_tokens": 1000},
    }
    mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    nominal = (prompt * input_rate + 100000 * output_rate) / 1e6
    cache_rate = 0.1 if prompt < 272000 else 0.2
    adjusted = ((prompt - 1000) * input_rate + 1000 * cache_rate
                + 100000 * output_rate) / 1e6
    event = logged(path)[0]
    assert event["uncached_catalog_estimate_usd"] == pytest.approx(nominal)
    assert event["cost_usd"] == pytest.approx(adjusted)
    assert event["budget_state_after_usd"] == pytest.approx(nominal)
    assert instance.reserved_usd == pytest.approx(nominal)


def rewrite_model(config, change):
    path = Path(config["gmi_catalog"])
    document = json.loads(path.read_text())
    change(document["models"][0])
    path.write_text(json.dumps(document))


@pytest.mark.parametrize("field", ["prompt", "completion", "input_cache_read", "input_cache_write"])
def test_full_context_hold_uses_worst_rate_across_every_catalog_tier(
    monkeypatch, tmp_path, config, field,
):
    rewrite_model(config, lambda row: row["pricing"]["overrides"][0].update({field: "0.000020"}))
    request = Mock(side_effect=ModelAccessError("fixture unknown usage"))
    monkeypatch.setattr(shared, "request_with_deadline", request)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError, match="unknown usage"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert instance.reserved_usd == 21
    assert logged(path)[0]["budget_reserved_usd"] == 21


@pytest.mark.parametrize("change", [
    lambda row: row.pop("context_length"),
    lambda row: row.update(context_length=0),
    lambda row: row.update(context_length=True),
    lambda row: row.update(context_length="1050000"),
    lambda row: row.pop("pricing"),
    lambda row: row["pricing"].pop("completion"),
    lambda row: row["pricing"].update(prompt="-1"),
    lambda row: row["pricing"].update(completion="NaN"),
    lambda row: row["pricing"].update(request="0.01"),
    lambda row: row["pricing"].update(unrecognized_rate="0.01"),
    lambda row: row["pricing"].update(overrides={}),
    lambda row: row["pricing"]["overrides"][0].update(min_prompt_tokens=-1),
    lambda row: row["pricing"]["overrides"][0].update(completion="Infinity"),
    lambda row: row["pricing"]["overrides"][0].update(input_cache_write=True),
])
def test_invalid_catalog_fails_before_key_access_or_request(monkeypatch, tmp_path, config, change):
    rewrite_model(config, change)

    def no_key_access(*args, **kwargs):
        pytest.fail("Invalid catalog must fail before accessing credentials")

    with monkeypatch.context() as context:
        context.setattr("armature.gmi.os.environ.get", no_key_access)
        with pytest.raises(ModelAccessError):
            GMIProvider(config, tmp_path / "usage.jsonl")
    assert not (tmp_path / "usage.jsonl").exists()


@pytest.mark.parametrize("catalog", [None, "", "/nonexistent/catalog.json"])
def test_missing_saved_catalog_fails_preflight(tmp_path, config, catalog):
    config["gmi_catalog"] = catalog
    with pytest.raises(ModelAccessError, match="Saved GMI catalog"):
        GMIProvider(config, tmp_path / "usage.jsonl")


@pytest.mark.parametrize("saved", ["malformed-json", "[]", '{"models":[]}', '{"models":{}}'])
def test_invalid_saved_catalog_structure_is_redacted(tmp_path, config, saved):
    Path(config["gmi_catalog"]).write_text(saved)
    with pytest.raises(ModelAccessError):
        GMIProvider(config, tmp_path / "usage.jsonl")


def test_reported_usage_exceeding_catalog_bound_blocks_future_requests(
    monkeypatch, tmp_path, config, response,
):
    config["max_spend_usd"] = 100
    response["usage"] = {"prompt_tokens": 100, "completion_tokens": 1050000}
    request = mock_chat(monkeypatch, response)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError, match="catalog context bound"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert logged(path)[0]["budget_state_after_usd"] == 15.75
    with pytest.raises(BudgetExhausted):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    request.assert_called_once()


def test_invalid_response_holds_full_reservation(monkeypatch, tmp_path, config):
    request = mock_chat(monkeypatch, None)
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError, match="Invalid GMI model response"):
        instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert logged(path)[0]["budget_state_after_usd"] == 15.75
    assert logged(path)[0]["budget_reconciled"] is False
    request.assert_called_once()


@pytest.mark.parametrize("limit", [0, True, 201])
def test_invalid_output_preflight_has_no_charge(tmp_path, config, limit):
    path = tmp_path / "usage.jsonl"
    instance = GMIProvider(config, path)
    with pytest.raises(ModelAccessError, match="Output token limit"):
        instance._request("chat/completions", {
            "model": "openai/gpt-6.2-sol", "max_tokens": limit,
        }, "answer", 1)
    assert instance.reserved_usd == 0
    assert instance.calls == []
    assert not path.exists()


def test_catalog_cli_data_wrapper_is_accepted(monkeypatch, tmp_path, config, response):
    path = Path(config["gmi_catalog"])
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({"data": saved["models"]}))
    mock_chat(monkeypatch, response)
    instance = GMIProvider(config, tmp_path / "usage.jsonl")
    instance.json("openai/gpt-6.2-sol", "", "", Reply, "answer")
    assert instance.calls[0]["budget_reserved_usd"] == 15.75
