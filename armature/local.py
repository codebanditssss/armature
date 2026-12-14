import ipaddress
import json
import math
import time
from pathlib import Path
from urllib.parse import urlsplit

from .provider import BudgetExhausted, ModelAccessError, request_with_deadline, tokens


QUERY_PREFIX = (
    "Instruct: Given a clinical trial comparison query, retrieve passages reporting "
    "the comparison and outcome.\nQuery: "
)
DEFAULT_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "seed": 20261214,
    "presence_penalty": 1.5,
}


def loopback_url(value):
    try:
        if not isinstance(value, str) or any(ord(char) <= 32 for char in value):
            raise ValueError
        if any(char in value for char in ("?", "#", "\\", "%")):
            raise ValueError
        parsed = urlsplit(value)
        host = parsed.hostname
        address = ipaddress.IPv4Address(host)
        port = parsed.port
        authority = host if port is None else f"{host}:{port}"
        if (
            parsed.scheme not in {"http", "https"}
            or not address.is_loopback
            or parsed.username is not None or parsed.password is not None
            or parsed.netloc != authority
            or (port is not None and not 1 <= port <= 65535)
            or parsed.path not in {"/v1", "/v1/"}
        ):
            raise ValueError
    except (TypeError, ValueError):
        raise ModelAccessError(
            "Local endpoint must be an HTTP(S) IPv4 loopback /v1 URL "
            "without credentials, query, or fragment"
        ) from None
    return value.rstrip("/")


class LocalProvider:
    def __init__(self, config: dict, log: Path):
        self.config, self.log = config, Path(log)
        self.calls = []
        self.chat_base = loopback_url(config.get("local_chat_url", "http://127.0.0.1:18080/v1"))
        self.embedding_base = loopback_url(
            config.get("local_embedding_url", "http://127.0.0.1:18081/v1")
        )
        for key in ("max_requests", "max_input_tokens", "max_output_tokens", "embedding_max_tokens"):
            if type(config[key]) is not int or config[key] <= 0:
                raise ModelAccessError(f"{key} must be a positive integer")
        timeout = config["timeout_seconds"]
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ModelAccessError("timeout_seconds must be positive and finite")
        self.sampling = {
            key: config.get("sampling_top_k" if key == "top_k" else key, default)
            for key, default in DEFAULT_SAMPLING.items()
        }
        for key in ("temperature", "top_p", "min_p", "presence_penalty"):
            value = self.sampling[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ModelAccessError(f"Invalid local sampling {key}")
        if not 0 < self.sampling["top_p"] <= 1 or self.sampling["min_p"] > 1:
            raise ModelAccessError("Local sampling probabilities must lie within their bounds")
        for key in ("top_k", "seed"):
            if type(self.sampling[key]) is not int or self.sampling[key] < 0:
                raise ModelAccessError(f"Invalid local sampling {key}")

    def _request(self, url, payload, stage, input_tokens, validate):
        if len(self.calls) >= self.config["max_requests"]:
            raise BudgetExhausted("Predeclared request limit reached")
        if input_tokens > self.config["max_input_tokens"]:
            raise ModelAccessError("Input exceeds declared limit; never silently truncated")
        event = dict(
            stage=stage, model=payload["model"], request_number=len(self.calls) + 1,
            estimated_input_tokens=input_tokens, usage=None, cost_usd=None,
            external_api_cost_usd=0.0, origin="local", backend="llama.cpp",
            status="failed", seconds=None, timings=None,
        )
        self.calls.append(event)
        start = time.perf_counter()
        try:
            result = request_with_deadline(url, None, payload, self.config["timeout_seconds"])
            if not isinstance(result, dict):
                raise ModelAccessError("Invalid local model response")
            event["timings"] = result.get("timings")
            usage = result.get("usage")
            if usage is not None and not isinstance(usage, dict):
                raise ModelAccessError("Invalid local model usage; token usage unknown")
            event["usage"] = usage
            value = validate(result, event)
            event["status"] = "ok"
            return value
        finally:
            event["seconds"] = time.perf_counter() - start
            with self.log.open("a") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def json(self, model: str, system: str, user: str, schema, stage: str, *, output_tokens=None):
        limit = self.config["max_output_tokens"] if output_tokens is None else output_tokens
        if type(limit) is not int or not 0 < limit <= self.config["max_output_tokens"]:
            raise ModelAccessError("Output token limit must be positive and within the declared ceiling")
        definition = schema.model_json_schema()
        instruction = system + "\nReturn JSON matching this schema:\n" + json.dumps(definition)

        def validate(result, event):
            choices = result.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices else {}
            choice = choice if isinstance(choice, dict) else {}
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            with self.log.with_name("responses.jsonl").open("a") as handle:
                handle.write(json.dumps({
                    "stage": stage, "model": model, "request_number": event["request_number"],
                    "origin": "local", "finish_reason": choice.get("finish_reason"),
                    "content": content,
                }, ensure_ascii=False) + "\n")
            if (
                not isinstance(choices, list) or len(choices) != 1
                or choice.get("finish_reason") != "stop"
                or result.get("truncated")
                or (isinstance(result.get("__verbose"), dict)
                    and result["__verbose"].get("truncated"))
            ):
                raise ModelAccessError("Incomplete model output; no repair retries permitted")
            if not isinstance(content, str):
                raise ModelAccessError("Local model returned no JSON content; no repair retries permitted")
            return schema.model_validate_json(content, strict=True)

        return self._request(
            self.chat_base + "/chat/completions",
            dict(
                model=model,
                messages=[{"role": "system", "content": instruction},
                          {"role": "user", "content": user}],
                **self.sampling,
                max_tokens=limit, cache_prompt=False,
                chat_template_kwargs={"enable_thinking": False},
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "strict": True, "schema": definition},
                },
            ),
            stage, tokens(instruction) + tokens(user) + 32, validate,
        )

    def embed(self, texts: list[str], stage: str):
        inputs = [QUERY_PREFIX + text if stage.endswith("_query") else text for text in texts]
        counts = [tokens(text) for text in inputs]
        if any(count > self.config["embedding_max_tokens"] for count in counts):
            raise ModelAccessError("Embedding input too long; no encoder truncation")
        if any(count > self.config["max_input_tokens"] for count in counts):
            raise ModelAccessError("Input exceeds declared limit; never silently truncated")
        vectors = []

        def validate(result, event):
            rows = result.get("data")
            if (
                not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
                or type(rows[0].get("index")) is not int or rows[0]["index"] != 0
            ):
                raise ModelAccessError("Embedding response index mismatch")
            vector = rows[0].get("embedding")
            if (
                not isinstance(vector, list) or not vector
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
                or (vectors and len(vector) != len(vectors[0]))
            ):
                raise ModelAccessError("Invalid embedding vector")
            if result.get("truncated"):
                raise ModelAccessError("Embedding input was truncated")
            return vector

        for text, count in zip(inputs, counts, strict=True):
            vectors.append(self._request(
                self.embedding_base + "/embeddings",
                dict(model=self.config["embedding_model"], input=[text], encoding_format="float",
                     cache_prompt=False),
                stage, count, validate,
            ))
        return vectors
