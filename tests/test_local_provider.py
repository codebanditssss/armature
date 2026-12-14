import json

from pydantic import BaseModel, ConfigDict, ValidationError
import pytest

from armature import local
from armature.local import DEFAULT_SAMPLING, LocalProvider, QUERY_PREFIX
from armature.provider import BudgetExhausted, ModelAccessError, tokens


class FixtureOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int


def config(**changes):
    return {
        "max_requests": 10, "max_input_tokens": 16000, "max_output_tokens": 200,
        "embedding_max_tokens": 8000, "timeout_seconds": 30,
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        **changes,
    }


def chat_response(content='{"count": 1}', finish_reason="stop", **changes):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 71, "completion_tokens": 9, "total_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        "timings": {
            "cache_n": 0, "prompt_n": 71, "prompt_ms": 240,
            "predicted_n": 9, "predicted_ms": 600,
        },
        **changes,
    }


def embedding_response(value=1.0, **changes):
    return {
        "data": [{"index": 0, "embedding": [value, 0.5]}],
        "usage": {"prompt_tokens": 17, "total_tokens": 17},
        **changes,
    }


@pytest.fixture
def transport(monkeypatch):
    observed = []
    responses = []

    def request(url, key, payload, timeout):
        observed.append((url, key, payload, timeout))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(local, "request_with_deadline", request)
    return observed, responses


def test_keyless_defaults_ignore_external_provider_environment(monkeypatch, tmp_path, transport):
    observed, responses = transport
    monkeypatch.delenv("ARMATURE_API_KEY", raising=False)
    monkeypatch.setenv("ARMATURE_BASE_URL", "https://external.invalid/v1")
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.append(chat_response())
    assert provider.json("chat-fixture", "system", "user", FixtureOutput, "answer").count == 1
    monkeypatch.setenv("ARMATURE_API_KEY", "nonsecret-fixture-must-not-be-used")
    responses.append(embedding_response())
    assert provider.embed(["passage"], "dense_index") == [[1.0, 0.5]]
    assert [(url, key) for url, key, _, _ in observed] == [
        ("http://127.0.0.1:18080/v1/chat/completions", None),
        ("http://127.0.0.1:18081/v1/embeddings", None),
    ]
    assert not hasattr(provider, "key")
    assert "Authorization" not in json.dumps(observed)
    assert "nonsecret-fixture" not in json.dumps(provider.calls)
    assert all(timeout == 30 for _, _, _, timeout in observed)


@pytest.mark.parametrize("key", ["local_chat_url", "local_embedding_url"])
@pytest.mark.parametrize("url", [
    "https://example.com/v1", "http://127.0.0.1.example.com/v1",
    "http://localhost:18080/v1", "http://[::1]:18080/v1",
    "http://0.0.0.0:18080/v1", "http://10.0.0.1:18080/v1",
    "http://2130706433:18080/v1", "http://127.1:18080/v1",
    "http://0177.0.0.1:18080/v1", "ftp://127.0.0.1:18080/v1",
    "http://user:password@127.0.0.1:18080/v1", "http://@127.0.0.1:18080/v1",
    "http://127.0.0.1:18080/v1?key=value", "http://127.0.0.1:18080/v1?",
    "http://127.0.0.1:18080/v1#fragment", "http://127.0.0.1:18080/v1#",
    "http://127.0.0.1:0/v1", "http://127.0.0.1:65536/v1",
    "http://127.0.0.1:/v1", "http://127.0.0.1:abc/v1",
    " http://127.0.0.1:18080/v1", "http://127.0.0.1:\n18080/v1",
    "http://127.0.0.1:18080/v1/../external", "http://127.0.0.1:18080/%76%31",
    "http://127.0.0.1:18080\\@external.invalid/v1", None,
])
def test_reject_nonloopback_or_ambiguous_urls_before_transport(key, url, tmp_path, transport):
    observed, _ = transport
    with pytest.raises(ModelAccessError, match="IPv4 loopback"):
        LocalProvider(config(**{key: url}), tmp_path / "usage.jsonl")
    assert not observed
    assert not (tmp_path / "usage.jsonl").exists()


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:18080/v1", "https://127.0.0.2:18080/v1/",
    "http://127.1.2.3/v1",
])
def test_canonical_ipv4_loopback_urls(url, tmp_path):
    provider = LocalProvider(config(local_chat_url=url), tmp_path / "usage.jsonl")
    assert provider.chat_base == url.rstrip("/")


def test_chat_uses_schema_guidance_and_one_shared_sampling_config(tmp_path, transport):
    observed, responses = transport
    settings = {
        "temperature": 0.4, "top_p": 0.9, "top_k": 15,
        "min_p": 0.01, "seed": 12, "presence_penalty": 1.2,
    }
    provider = LocalProvider(config(
        **{key: value for key, value in settings.items() if key != "top_k"},
        sampling_top_k=15, top_k=99,
    ), tmp_path / "usage.jsonl")
    for model in ("extraction-fixture", "rerank-fixture", "answer-fixture"):
        responses.append(chat_response())
        provider.json(model, "system", "user", FixtureOutput, model, output_tokens=150)
    for _, _, payload, _ in observed:
        assert {key: payload[key] for key in settings} == settings
        assert payload["max_tokens"] == 150
        assert payload["cache_prompt"] is False
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "FixtureOutput", "strict": True, "schema": FixtureOutput.model_json_schema(),
            },
        }
    assert len(provider.calls) == 3


def test_default_sampling_and_no_response_cache(tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    for count in (1, 2):
        responses.append(chat_response(content=json.dumps({"count": count})))
        assert provider.json("fixture", "same", "same", FixtureOutput, "answer").count == count
    assert len(observed) == len(provider.calls) == 2
    assert all({key: payload[key] for key in DEFAULT_SAMPLING} == DEFAULT_SAMPLING
               for _, _, payload, _ in observed)
    assert all(payload["cache_prompt"] is False for _, _, payload, _ in observed)
    assert all(payload["max_tokens"] == 200 for _, _, payload, _ in observed)
    raw = [json.loads(line) for line in (tmp_path / "responses.jsonl").read_text().splitlines()]
    assert [row["content"] for row in raw] == ['{"count": 1}', '{"count": 2}']


@pytest.mark.parametrize("stage", ["dense_query", "role_query", "flat_query"])
def test_embedding_query_instruction_and_individual_requests(stage, tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.extend([embedding_response(1.0), embedding_response(2.0)])
    assert provider.embed(["Alpha | Beta | score", "outcome"], stage) == [[1.0, 0.5], [2.0, 0.5]]
    assert [payload["input"] for _, _, payload, _ in observed] == [
        [QUERY_PREFIX + "Alpha | Beta | score"], [QUERY_PREFIX + "outcome"],
    ]
    assert [event["estimated_input_tokens"] for event in provider.calls] == [
        tokens(QUERY_PREFIX + "Alpha | Beta | score"), tokens(QUERY_PREFIX + "outcome"),
    ]
    assert all(payload["encoding_format"] == "float" for _, _, payload, _ in observed)
    assert all(payload["model"] == "Qwen/Qwen3-Embedding-0.6B" for _, _, payload, _ in observed)
    assert sum(event["usage"]["prompt_tokens"] for event in provider.calls) == 34


@pytest.mark.parametrize("stage", ["dense_index", "role_index", "flat_index", "query_index", "query"])
def test_embedding_documents_are_unprefixed(stage, tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.append(embedding_response())
    provider.embed(["original passage"], stage)
    assert observed[0][2]["input"] == ["original passage"]


def test_empty_embeddings_make_no_requests(tmp_path, transport):
    observed, _ = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    assert provider.embed([], "dense_index") == []
    assert not observed and not provider.calls


def test_identical_embedding_inputs_are_not_cached(tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.extend([embedding_response(1.0), embedding_response(2.0)])
    assert provider.embed(["same", "same"], "dense_index") == [[1.0, 0.5], [2.0, 0.5]]
    assert len(observed) == len(provider.calls) == 2
    assert all(payload["cache_prompt"] is False for _, _, payload, _ in observed)


def test_global_request_cap_counts_each_embedding_and_chat_attempt(tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(max_requests=2), tmp_path / "usage.jsonl")
    responses.extend([chat_response(), embedding_response()])
    provider.json("fixture", "system", "user", FixtureOutput, "answer")
    with pytest.raises(BudgetExhausted, match="request limit"):
        provider.embed(["first", "second"], "dense_index")
    assert len(provider.calls) == len(observed) == 2
    assert [event["request_number"] for event in provider.calls] == [1, 2]
    assert len((tmp_path / "usage.jsonl").read_text().splitlines()) == 2


def test_real_usage_and_backend_timers_preserved_compute_cost_unknown(tmp_path, transport):
    _, responses = transport
    provider = LocalProvider(config(rates_usd_per_million={
        "fixture": {"input": 1000, "output": 2000},
    }), tmp_path / "usage.jsonl")
    result = chat_response()
    responses.append(result)
    provider.json("fixture", "system", "user", FixtureOutput, "answer")
    event = provider.calls[0]
    assert event["usage"] == result["usage"]
    assert event["estimated_input_tokens"] != event["usage"]["prompt_tokens"]
    assert event["timings"] == result["timings"]
    assert event["origin"] == "local" and event["backend"] == "llama.cpp"
    assert event["external_api_cost_usd"] == 0.0 and event["cost_usd"] is None
    assert event["status"] == "ok" and event["seconds"] >= 0
    assert json.loads((tmp_path / "usage.jsonl").read_text()) == event


def test_elapsed_seconds_measure_transport_and_validation(monkeypatch, tmp_path, transport):
    _, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    clock = iter((10.0, 12.5))
    monkeypatch.setattr(local.time, "perf_counter", lambda: next(clock))
    responses.append(embedding_response())
    provider.embed(["passage"], "dense_index")
    assert provider.calls[0]["seconds"] == 2.5


@pytest.mark.parametrize("result", [
    ModelAccessError("Fixture transport failure"),
    chat_response(usage=None),
])
def test_unknown_usage_stays_unknown_and_failures_count(result, tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(max_requests=1), tmp_path / "usage.jsonl")
    responses.append(result)
    if isinstance(result, Exception):
        with pytest.raises(ModelAccessError, match="transport failure"):
            provider.json("fixture", "system", "user", FixtureOutput, "answer")
        assert provider.calls[0]["status"] == "failed"
    else:
        provider.json("fixture", "system", "user", FixtureOutput, "answer")
    assert provider.calls[0]["usage"] is None
    assert provider.calls[0]["cost_usd"] is None
    assert provider.calls[0]["external_api_cost_usd"] == 0.0
    assert provider.calls[0]["seconds"] >= 0
    with pytest.raises(BudgetExhausted):
        provider.embed(["passage"], "dense_index")
    assert len(observed) == 1


@pytest.mark.parametrize("result,error", [
    (chat_response('{"count":', "length"), ModelAccessError),
    (chat_response('{"count": 1}', truncated=True), ModelAccessError),
    (chat_response('{"count": 1}', __verbose={"truncated": True}), ModelAccessError),
    (chat_response('not JSON'), ValidationError),
    (chat_response('{"count": "1"}'), ValidationError),
    (chat_response('{"count": 1, "unexpected": true}'), ValidationError),
    (chat_response(content=None), ModelAccessError),
    (chat_response(choices=[]), ModelAccessError),
])
def test_incomplete_or_invalid_json_is_logged_and_fails_without_repair(result, error, tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.append(result)
    with pytest.raises(error):
        provider.json("fixture", "system", "user", FixtureOutput, "answer")
    assert len(observed) == len(provider.calls) == 1
    assert provider.calls[0]["status"] == "failed"
    assert provider.calls[0]["usage"] == result["usage"]
    raw = json.loads((tmp_path / "responses.jsonl").read_text())
    assert raw["content"] == (result["choices"][0]["message"]["content"] if result["choices"] else None)


def test_chat_estimated_input_ceiling_prevents_transport(tmp_path, transport):
    observed, _ = transport
    provider = LocalProvider(config(max_input_tokens=10), tmp_path / "usage.jsonl")
    with pytest.raises(ModelAccessError, match="never silently truncated"):
        provider.json("fixture", "system", "long user " * 20, FixtureOutput, "answer")
    assert not observed and not provider.calls


def test_embedding_ceiling_includes_query_prefix_and_preflights_all_texts(tmp_path, transport):
    observed, _ = transport
    provider = LocalProvider(config(embedding_max_tokens=tokens("passage")), tmp_path / "usage.jsonl")
    with pytest.raises(ModelAccessError, match="no encoder truncation"):
        provider.embed(["passage"], "dense_query")
    with pytest.raises(ModelAccessError, match="no encoder truncation"):
        provider.embed(["passage", "very long passage " * 30], "dense_index")
    assert not observed and not provider.calls


def test_embedding_global_input_ceiling_prevents_transport(tmp_path, transport):
    observed, _ = transport
    provider = LocalProvider(config(max_input_tokens=1), tmp_path / "usage.jsonl")
    with pytest.raises(ModelAccessError, match="never silently truncated"):
        provider.embed(["one two three"], "dense_index")
    assert not observed and not provider.calls


@pytest.mark.parametrize("data", [
    [], [{"index": 1, "embedding": [1.0]}],
    [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [2.0]}],
    [{"index": False, "embedding": [1.0]}], [{"index": 0, "embedding": []}],
    [{"index": 0, "embedding": [float("nan")]}], [{"index": 0, "embedding": ["1"]}],
])
def test_invalid_embedding_responses_fail_without_retry(data, tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.append(embedding_response(data=data))
    with pytest.raises(ModelAccessError):
        provider.embed(["passage"], "dense_index")
    assert len(observed) == 1 and provider.calls[0]["status"] == "failed"
    assert provider.calls[0]["usage"]["prompt_tokens"] == 17


def test_embedding_dimension_change_fails_but_both_requests_are_accounted(tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.extend([
        embedding_response(),
        embedding_response(data=[{"index": 0, "embedding": [1.0]}]),
    ])
    with pytest.raises(ModelAccessError, match="Invalid embedding vector"):
        provider.embed(["first", "second"], "dense_index")
    assert len(observed) == len(provider.calls) == 2
    assert [event["status"] for event in provider.calls] == ["ok", "failed"]
    assert sum(event["usage"]["prompt_tokens"] for event in provider.calls) == 34


def test_reported_embedding_truncation_is_an_error(tmp_path, transport):
    observed, responses = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    responses.append(embedding_response(truncated=True))
    with pytest.raises(ModelAccessError, match="was truncated"):
        provider.embed(["passage"], "dense_index")
    assert len(observed) == 1 and provider.calls[0]["status"] == "failed"


@pytest.mark.parametrize("changes", [
    {"temperature": float("inf")}, {"top_p": 0}, {"top_p": 1.1}, {"min_p": -0.1},
    {"presence_penalty": float("nan")}, {"sampling_top_k": True}, {"seed": -1},
    {"max_requests": 0}, {"embedding_max_tokens": True}, {"timeout_seconds": float("inf")},
])
def test_invalid_generation_and_resource_settings_fail_before_inference(changes, tmp_path, transport):
    observed, _ = transport
    with pytest.raises(ModelAccessError):
        LocalProvider(config(**changes), tmp_path / "usage.jsonl")
    assert not observed


@pytest.mark.parametrize("limit", [0, -1, 201, True])
def test_invalid_output_ceiling_never_calls_transport(limit, tmp_path, transport):
    observed, _ = transport
    provider = LocalProvider(config(), tmp_path / "usage.jsonl")
    with pytest.raises(ModelAccessError, match="Output token limit"):
        provider.json("fixture", "system", "user", FixtureOutput, "answer", output_tokens=limit)
    assert not observed and not provider.calls
