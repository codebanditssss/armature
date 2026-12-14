import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.request
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from armature.gmi import GMI_BASE_URL, GMI_USER_AGENT, GMIProvider
from armature.provider import BudgetExhausted, ModelAccessError, NoRedirect, tokens


CAP = Decimal("25")
CARRIED_KNOWN = Decimal("0.06395")
CARRIED_HOLD = Decimal("15.75")
HISTORY = "unquantified; invoice unknown; excluded from guarded phase"
ERROR_CODES = {
    "unsupported_parameter", "unknown_parameter", "invalid_parameter",
    "invalid_request_error", "invalid_type", "invalid_value", "BadRequestError",
}
PARAMETERS = {
    "response_format", "cache_prompt", "context_length_exceeded_behavior",
    "max_tokens", "temperature", "model", "messages",
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".gmi-ledger-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def ledger_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def initialize_ledger(path):
    with ledger_lock(path):
        if Path(path).exists() or Path(path).is_symlink():
            raise ModelAccessError("Ledger already exists; resetting holds is forbidden")
        state = {
            "schema_version": 1, "phase_cap_usd": str(CAP),
            "carried_known_estimate_usd": str(CARRIED_KNOWN),
            "carried_unknown_hold_usd": str(CARRIED_HOLD),
            "historical_unguarded_failed_calls": HISTORY,
            "budget_state_usd": str(CARRIED_KNOWN + CARRIED_HOLD),
            "catalog_bound_breached": False, "attempts": [],
        }
        atomic_json(path, state)
        return state


def load_ledger(path):
    try:
        if Path(path).is_symlink():
            raise ValueError
        state = json.loads(Path(path).read_text())
        if (
            state["schema_version"] != 1 or Decimal(state["phase_cap_usd"]) != CAP
            or Decimal(state["carried_known_estimate_usd"]) != CARRIED_KNOWN
            or Decimal(state["carried_unknown_hold_usd"]) != CARRIED_HOLD
            or state["historical_unguarded_failed_calls"] != HISTORY
            or not isinstance(state["attempts"], list)
        ):
            raise ValueError
        total = CARRIED_KNOWN + CARRIED_HOLD
        ids = set()
        for attempt in state["attempts"]:
            reserve = Decimal(attempt["reserved_usd"])
            if (
                not reserve.is_finite() or reserve <= 0 or attempt["id"] in ids
                or attempt["status"] not in {"held_before_request", "failure_unknown", "complete_known", "complete_unknown"}
            ):
                raise ValueError
            ids.add(attempt["id"])
            known = attempt.get("known_uncached_estimate_usd")
            charge = reserve if known is None else Decimal(known)
            if not charge.is_finite() or not 0 <= charge <= reserve:
                raise ValueError
            if (known is not None) != (attempt["status"] == "complete_known"):
                raise ValueError
            total += charge
        if not total.is_finite() or Decimal(state["budget_state_usd"]) != total or total > CAP:
            raise ValueError
        return state
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
        raise ModelAccessError("Missing or invalid carried-budget ledger; no paid request permitted") from None


class SafeEndpointError(ModelAccessError):
    def __init__(self, status, code=None, parameter=None):
        self.http_status, self.error_code, self.parameter = status, code, parameter
        super().__init__(f"Model endpoint HTTP {status}; response redacted")


def safe_error_fields(body):
    try:
        error = json.loads(body).get("error", {})
        code, parameter = error.get("code"), error.get("param")
        return (
            code if isinstance(code, str) and code in ERROR_CODES else None,
            parameter if isinstance(parameter, str) and parameter in PARAMETERS else None,
        )
    except (ValueError, AttributeError, TypeError):
        return None, None


def http_worker(connection, key, payload, timeout):
    try:
        request = urllib.request.Request(
            GMI_BASE_URL + "/chat/completions", json.dumps(payload).encode(),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json",
             "User-Agent": GMI_USER_AGENT},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            body = response.read(4 * 1024 * 1024 + 1)
            if len(body) > 4 * 1024 * 1024:
                raise ValueError
            connection.send(("ok", json.loads(body)))
    except urllib.error.HTTPError as error:
        code, parameter = safe_error_fields(error.read(65536)) if error.code == 400 else (None, None)
        connection.send(("http", {"status": error.code, "code": code, "parameter": parameter}))
    except Exception:
        connection.send(("error", None))
    finally:
        connection.close()


def send_request(key, payload, timeout):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=http_worker, args=(send, key, payload, timeout))
    start = time.perf_counter()
    try:
        process.start()
        send.close()
        if not receive.poll(max(0, timeout - (time.perf_counter() - start))):
            raise ModelAccessError("Model endpoint elapsed deadline exceeded; billed usage unknown")
        try:
            status, result = receive.recv()
        except EOFError:
            raise ModelAccessError("Model endpoint transport failure; details redacted") from None
        if status == "http":
            raise SafeEndpointError(result["status"], result["code"], result["parameter"])
        if status != "ok":
            raise ModelAccessError("Model endpoint transport/response failure; details redacted")
        return result
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        receive.close()
        send.close()


class _RetryRequestProvider(GMIProvider):
    def preflight(self, endpoint, payload, input_tokens):
        if endpoint != "chat/completions" or payload.get("model") not in self.catalog:
            raise ModelAccessError("Only the configured fixed-origin chat model is permitted")
        if len(self.calls) >= self.config["max_requests"]:
            raise BudgetExhausted("Request ceiling reached")
        catalog = self.catalog[payload["model"]]
        if type(input_tokens) is not int or not 0 <= input_tokens <= min(
            self.config["max_input_tokens"], catalog["context_length"],
        ):
            raise ModelAccessError("Input exceeds predeclared ceiling; no truncation")
        if type(payload.get("max_tokens")) is not int or not 0 < payload["max_tokens"] <= self.config["max_output_tokens"]:
            raise ModelAccessError("Invalid requested visible-output ceiling")
        if self._budget_breached or self._budget_usd + catalog["reservation"] > self._spend_limit:
            raise BudgetExhausted("Carried spend plus full catalog reservation exceeds phase cap")
        return catalog

    def _request(self, endpoint, payload, stage, input_tokens):
        catalog = self.preflight(endpoint, payload, input_tokens)
        reserve = catalog["reservation"]
        payload = {**payload, "context_length_exceeded_behavior": "error"}
        self._budget_usd += reserve
        self.reserved_usd = float(self._budget_usd)
        event = dict(
            stage=stage, model=payload["model"], request_number=len(self.calls) + 1,
            origin="gmi", usage=None, cost_usd=None, external_api_cost_usd=None,
            budget_reserved_usd=float(reserve), budget_reconciled=False, status="failed",
            ledger_attempt_id=getattr(self, "_ledger_attempt_id", None),
            ledger_request_number=getattr(self, "_ledger_request_number", None),
        )
        self.calls.append(event)
        start = time.perf_counter()
        try:
            result = send_request(self.key, payload, self.config["timeout_seconds"])
            if not isinstance(result, dict):
                raise ModelAccessError("Invalid model response; billed usage unknown")
            event["usage"] = result.get("usage")
            event.update(self.response_metadata(result))
            nominal, _, _ = self._usage_cost(payload["model"], result)
            if nominal is not None:
                self._budget_usd += nominal - reserve
                self.reserved_usd = float(self._budget_usd)
                event["budget_reconciled"] = True
            event["status"] = "ok"
            return result
        except SafeEndpointError as error:
            event.update(http_status=error.http_status, error_code=error.error_code,
                         unsupported_parameter=error.parameter, failure_category="http_error")
            raise
        except ModelAccessError as error:
            event["failure_category"] = (
                "elapsed_deadline" if "elapsed deadline" in str(error) else "transport_or_response"
            )
            raise
        finally:
            event["seconds"] = time.perf_counter() - start
            event["budget_state_after_usd"] = float(self._budget_usd)
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as handle:
                handle.write(json.dumps(event) + "\n")

    def json(self, model, system, user, schema, stage, *, output_tokens=None):
        instruction = system + "\nReturn JSON matching this schema:\n" + json.dumps(schema.model_json_schema())
        payload = dict(
            model=model, messages=[{"role": "system", "content": instruction},
                                   {"role": "user", "content": user}],
            temperature=0, max_tokens=output_tokens or self.config["max_output_tokens"],
        )
        if not self.config.get("omit_response_format"):
            payload["response_format"] = {"type": "json_object"}
        result = self._request(
            "chat/completions", payload, stage, tokens(instruction) + tokens(user) + 32,
        )
        choices = result.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("finish_reason") != "stop":
            raise ModelAccessError("Incomplete model output; no automatic retries")
        try:
            return schema.model_validate_json(choices[0]["message"]["content"], strict=True)
        except Exception:
            raise ModelAccessError("Model output failed schema validation; content redacted; no retry") from None

    def embed(self, *args, **kwargs):
        raise ModelAccessError("Reviewer retry adapter cannot call local or hosted embeddings")


class DurableGMIProvider(_RetryRequestProvider):
    def __init__(self, config, log, ledger):
        if config.get("max_spend_usd") != 25 or not 1 <= config.get("max_requests", 0) <= 3:
            raise ModelAccessError("Retry phase requires a $25 cap and at most three attempts")
        if not 0 < config.get("timeout_seconds", 0) <= 90:
            raise ModelAccessError("Retry elapsed deadline must not exceed 90 seconds")
        super().__init__(config, Path(log))
        self.ledger = Path(ledger)

    def _request(self, endpoint, payload, stage, input_tokens):
        with ledger_lock(self.ledger):
            state = load_ledger(self.ledger)
            if state.get("catalog_bound_breached") or len(state["attempts"]) >= self.config["max_requests"]:
                raise BudgetExhausted("Persisted retry phase is blocked or attempt ceiling reached")
            self._budget_usd = Decimal(state["budget_state_usd"])
            self.reserved_usd = float(self._budget_usd)
            catalog = self.preflight(endpoint, payload, input_tokens)
            if self.config.get("omit_response_format"):
                last = state["attempts"][-1] if state["attempts"] else {}
                if (
                    any(attempt.get("corrected_optional_parameter") for attempt in state["attempts"])
                    or last.get("error_code") not in {"unsupported_parameter", "unknown_parameter"}
                    or last.get("unsupported_parameter") != "response_format"
                    or last.get("model") != payload["model"]
                ):
                    raise ModelAccessError("A correction requires a concrete unsupported response_format diagnostic")
            prior = self._budget_usd
            attempt = dict(
                id=uuid4().hex, model=payload["model"], started_at=stamp(),
                reserved_usd=str(catalog["reservation"]), status="held_before_request",
                state_before_usd=str(prior),
                catalog_sha256=hashlib.sha256(Path(self.config["gmi_catalog"]).read_bytes()).hexdigest(),
                corrected_optional_parameter="response_format" if self.config.get("omit_response_format") else None,
            )
            state["attempts"].append(attempt)
            state["budget_state_usd"] = str(prior + catalog["reservation"])
            atomic_json(self.ledger, state)
            self._ledger_attempt_id = attempt["id"]
            self._ledger_request_number = len(state["attempts"])
            before = len(self.calls)
            try:
                return super()._request(endpoint, payload, stage, input_tokens)
            finally:
                event = self.calls[-1] if len(self.calls) > before else {}
                if event.get("budget_reconciled"):
                    nominal = self._budget_usd - prior
                    attempt.update(status="complete_known", known_uncached_estimate_usd=str(nominal))
                else:
                    self._budget_usd = prior + catalog["reservation"]
                    attempt["status"] = "failure_unknown" if event.get("status") == "failed" else "complete_unknown"
                for name in ("http_status", "error_code", "unsupported_parameter", "failure_category", "usage",
                             "response_model", "system_fingerprint", "seconds"):
                    if name in event:
                        attempt[name] = event[name]
                attempt["finished_at"] = stamp()
                state["budget_state_usd"] = str(self._budget_usd)
                state["catalog_bound_breached"] = self._budget_breached
                atomic_json(self.ledger, state)


class ProbeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    intervention: str
    comparator: str
    outcome: str
    direction: str


def main(argv=None):
    parser = argparse.ArgumentParser(description="Operator-only bounded GMI requests; no automatic retries.")
    parser.add_argument("command", choices=["init-ledger", "catalog", "probe", "extract"])
    parser.add_argument("--config", default="reviewer/gmi-retry-config.json")
    parser.add_argument("--ledger", default="runtime/reviewer-gmi-budget.json")
    parser.add_argument("--usage", default="runtime/reviewer-gmi-usage.jsonl")
    parser.add_argument("--proof", default="reviewer/proofs/gmi-semantic-probe.json")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--operator-confirm", action="store_true")
    parser.add_argument("--correct-unsupported-response-format", action="store_true")
    args = parser.parse_args(argv)
    if not args.operator_confirm:
        parser.error("Explicit --operator-confirm is required")
    if args.command == "init-ledger":
        initialize_ledger(args.ledger)
        print("Carried-state ledger initialized; no HTTP call")
        return 0
    if args.command == "catalog":
        from scripts.gmi_catalog import fetch_catalog
        catalog = fetch_catalog(30)
        atomic_json("reviewer/proofs/gmi-catalog-fresh.json", {
            "source": GMI_BASE_URL + "/models", "retrieved_at_utc": stamp(),
            "authenticated_catalog_http_status": 200, "models": catalog["data"],
        })
        print("Authenticated catalog health check succeeded; no paid inference")
        return 0
    config = json.loads(Path(args.config).read_text())
    config["omit_response_format"] = args.correct_unsupported_response_format
    if Path(args.proof).exists():
        raise ModelAccessError("Choose a new proof filename; prior proof must not be overwritten")
    if args.command == "probe":
        system = "Extract the reported comparison from synthetic text. Use only the text; no medical advice."
        user = "Synthetic trial: Alpha compared with Beta significantly decreased score. Extract the comparison."
        schema = ProbeAnswer
    else:
        if not args.input or not args.output:
            parser.error("--input article text and --output extraction JSON are required")
        if Path(args.output).exists():
            raise ModelAccessError("Extraction output already exists")
        from armature.anchored_extraction import (
            ANCHORED_EXTRACT_PROMPT, AnchoredBatch, ground_anchored_finding, prepare_anchored_input,
        )
        from armature.citation_packets import render_payload
        from armature.data import SourceDocument
        document = SourceDocument.from_text("operator-article", Path(args.input).read_text())
        payload, catalog = prepare_anchored_input(document, 0, len(document.text))
        system, user, schema = ANCHORED_EXTRACT_PROMPT, render_payload(payload), AnchoredBatch
    provider = DurableGMIProvider(config, args.usage, args.ledger)
    proof = dict(
        created_at_utc=stamp(), requested_model=config["answer_model"],
        cost_basis="catalog rates x reported usage; invoice unverified",
        catalog_sha256=hashlib.sha256(Path(config["gmi_catalog"]).read_bytes()).hexdigest(),
        reservation_usd=str(provider.catalog[config["answer_model"]]["reservation"]),
        request_output_cap_is_not_billing_bound=True,
    )
    try:
        answer = provider.json(config["answer_model"], system, user, schema, "reviewer_" + args.command)
        if not provider.calls[-1].get("budget_reconciled"):
            raise ModelAccessError("Reported usage is missing or invalid; full reservation remains held")
        if args.command == "probe":
            if answer.model_dump() != {
                "intervention": "Alpha", "comparator": "Beta",
                "outcome": "score", "direction": "significantly decreased",
            }:
                raise ModelAccessError("Semantic probe did not match the synthetic comparison")
            proof["semantic_result"] = answer.model_dump()
        else:
            records = [ground_anchored_finding(document, catalog, finding) for finding in answer.findings]
            atomic_json(args.output, {
                "anchored": answer.model_dump(), "grounded_records": records,
                "source_sha256": hashlib.sha256(document.text.encode()).hexdigest(),
                "note": "Exact source coordinates do not establish clinical entailment; human review required.",
            })
        proof["status"] = "healthy_semantic_response"
    except Exception as error:
        proof["status"] = "failed"
        proof["failure_type"] = type(error).__name__
    proof["events"] = provider.calls
    with ledger_lock(args.ledger):
        proof["ledger"] = load_ledger(args.ledger)
    atomic_json(args.proof, proof)
    print(json.dumps({"status": proof["status"], "proof": args.proof,
                      "budget_state_usd": proof["ledger"]["budget_state_usd"]}))
    return 0 if proof["status"] == "healthy_semantic_response" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ModelAccessError, OSError, ValueError):
        raise SystemExit("Reviewer GMI preflight failed; details redacted; no automatic retry") from None
