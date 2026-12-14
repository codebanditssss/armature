import json
import math
import multiprocessing
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import tiktoken


ENCODER = tiktoken.get_encoding("cl100k_base")


def tokens(text: str) -> int:
    return len(ENCODER.encode(text, disallowed_special=()))


class ModelAccessError(RuntimeError):
    pass


class ExperimentInvalid(ModelAccessError):
    pass


class BudgetExhausted(ExperimentInvalid):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        raise urllib.error.HTTPError(request.full_url, code, "Redirect rejected", headers, None)


def _http_worker(connection, url, key, payload, timeout):
    try:
        headers = {"Content-Type": "application/json", "User-Agent": "Armature-Validation/0.1"}
        if key is not None:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            url, json.dumps(payload).encode(),
            headers,
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            body = response.read(32 * 1024 * 1024 + 1)
            if len(body) > 32 * 1024 * 1024:
                connection.send(("error", "Response size limit exceeded"))
            else:
                connection.send(("ok", json.loads(body)))
    except urllib.error.HTTPError as exc:
        connection.send(("error", f"Model endpoint HTTP {exc.code}; response redacted"))
    except Exception:
        connection.send(("error", "Model endpoint transport/response failure; details redacted"))
    finally:
        connection.close()


def request_with_deadline(url, key, payload, timeout):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_http_worker, args=(send, url, key, payload, timeout))
    start = time.perf_counter()
    try:
        process.start()
        send.close()
        remaining = max(0.0, timeout - (time.perf_counter() - start))
        if not receive.poll(remaining):
            raise ModelAccessError("Model endpoint elapsed deadline exceeded; billed usage unknown")
        try:
            status, result = receive.recv()
        except EOFError:
            raise ModelAccessError("Model request worker failed; billed usage unknown") from None
        if status != "ok":
            raise ModelAccessError(result)
        return result
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        receive.close()
        send.close()


class Provider:
    def __init__(self, config: dict, log: Path):
        self.config, self.log = config, log
        self.calls = []
        self.reserved_usd = 0.0
        self.key = os.environ.get("ARMATURE_API_KEY")
        if not self.key:
            raise ModelAccessError("Missing ARMATURE_API_KEY; no inference was attempted")
        self.base = os.environ.get("ARMATURE_BASE_URL", "https://api.openai.com/v1")
        if not self.base.startswith("https://") and not self.base.startswith("http://127.0.0.1:"):
            raise ModelAccessError("Endpoint must use HTTPS or loopback HTTP")

    def _request(self, endpoint: str, payload: dict, stage: str, input_tokens: int):
        if len(self.calls) >= self.config["max_requests"]:
            raise BudgetExhausted("Predeclared request limit reached")
        if input_tokens > self.config["max_input_tokens"]:
            raise ModelAccessError("Input exceeds declared limit; never silently truncated")
        model = payload["model"]
        rates = self.config["rates_usd_per_million"].get(model)
        if rates is None:
            raise ModelAccessError("Explicit model rates required for bounded spend")
        if any(
            type(rates.get(key)) not in (int, float)
            or not math.isfinite(rates[key]) or rates[key] < 0
            for key in ("input", "output")
        ):
            raise ModelAccessError("Model rates must be finite nonnegative numbers")
        output_limit = payload.get("max_tokens", 0)
        reserve = (
            self.config["max_input_tokens"] * rates["input"]
            + output_limit * rates["output"]
        ) / 1e6
        if self.reserved_usd + reserve > self.config["max_spend_usd"]:
            raise BudgetExhausted("Predeclared conservative spend limit reached")
        self.reserved_usd += reserve
        event = dict(
            stage=stage, model=model, request_number=len(self.calls) + 1,
            estimated_input_tokens=input_tokens, usage=None, cost_usd=None,
            status="failed", seconds=None,
        )
        self.calls.append(event)
        start = time.perf_counter()
        try:
            result = request_with_deadline(
                self.base.rstrip("/") + "/" + endpoint,
                self.key, payload, self.config["timeout_seconds"],
            )
            usage = result.get("usage")
            event["usage"] = usage
            if usage and "prompt_tokens" in usage:
                event["cost_usd"] = (
                    usage["prompt_tokens"] * rates["input"]
                    + usage.get("completion_tokens", 0) * rates["output"]
                ) / 1e6
            metadata = getattr(self, "response_metadata", None)
            if callable(metadata):
                event.update(metadata(result))
            event["status"] = "ok"
            return result
        except ModelAccessError as exc:
            match = re.search(r"Model endpoint HTTP (\d{3})", str(exc))
            event["http_status"] = int(match.group(1)) if match else None
            event["failure_category"] = (
                "http_error" if match else "elapsed_deadline"
                if "elapsed deadline" in str(exc) else "transport_or_response"
            )
            raise
        finally:
            event["seconds"] = time.perf_counter() - start
            with self.log.open("a") as handle:
                handle.write(json.dumps(event) + "\n")

    def json(self, model: str, system: str, user: str, schema, stage: str, *, output_tokens=None):
        instruction = system + "\nReturn JSON matching this schema:\n" + json.dumps(schema.model_json_schema())
        result = self._request(
            "chat/completions",
            dict(
                model=model,
                messages=[{"role": "system", "content": instruction},
                          {"role": "user", "content": user}],
                temperature=0,
                max_tokens=output_tokens or self.config["max_output_tokens"],
                response_format={"type": "json_object"},
            ),
            stage, tokens(instruction) + tokens(user) + 32,
        )
        choice = result["choices"][0]
        with self.log.with_name("responses.jsonl").open("a") as handle:
            handle.write(json.dumps({
                "stage": stage, "model": model,
                "finish_reason": choice.get("finish_reason"),
                "content": choice.get("message", {}).get("content"),
            }) + "\n")
        if choice.get("finish_reason") != "stop":
            raise ModelAccessError("Incomplete model output; no repair retries permitted")
        return schema.model_validate_json(choice["message"]["content"])

    def embed(self, texts: list[str], stage: str):
        for text in texts:
            if tokens(text) > self.config["embedding_max_tokens"]:
                raise ModelAccessError("Embedding input too long; no encoder truncation")
        result = self._request(
            "embeddings", dict(model=self.config["embedding_model"], input=texts),
            stage, sum(tokens(text) for text in texts),
        )
        rows = sorted(result["data"], key=lambda row: row["index"])
        if [r["index"] for r in rows] != list(range(len(texts))):
            raise ModelAccessError("Embedding response index mismatch")
        return [row["embedding"] for row in rows]
