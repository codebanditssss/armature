from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
import time

from . import provider as shared
from .local import LocalProvider
from .provider import BudgetExhausted, ModelAccessError, Provider


GMI_BASE_URL = "https://api.gmi-serving.com/v1"
GMI_USER_AGENT = "Armature-Validation/0.1"
LOCAL_EMBEDDING_MODEL = "armature-qwen3-embedding-0.6b-q8"
COST_BASIS = "catalog rates x reported usage; invoice unverified"
BUDGET_BASIS = "full catalog context x maximum catalog token rate; assumes advertised bounds honored"
TOKEN_RATES = ("prompt", "completion", "input_cache_read", "input_cache_write")


def catalog_rate(value):
    try:
        if type(value) not in (str, int, float):
            raise ValueError
        rate = Decimal(str(value))
        if not rate.is_finite() or rate < 0:
            raise ValueError
        return rate
    except (InvalidOperation, ValueError):
        raise ModelAccessError("Catalog rates must be explicit finite nonnegative numbers") from None


class GMIProvider(Provider):
    def __init__(self, config: dict, log: Path):
        self.config, self.log = config, Path(log)
        self.calls = []
        self.reserved_usd = 0.0
        self._budget_usd = Decimal(0)
        self._budget_breached = False
        self.base = GMI_BASE_URL
        self.catalog = self._load_catalog(config)
        self._spend_limit = catalog_rate(config.get("max_spend_usd"))
        if config.get("embedding_model") != LOCAL_EMBEDDING_MODEL:
            raise ModelAccessError("GMI mode requires the pinned local embedding model")
        self.local_embeddings = LocalProvider(config, self.log)
        self.local_embeddings.calls = self.calls
        self.key = os.environ.get("GMI_CLOUD_API_KEY")
        if not self.key:
            raise ModelAccessError("Missing GMI_CLOUD_API_KEY; no inference was attempted")

    def _load_catalog(self, config):
        try:
            path = config["gmi_catalog"]
            if not isinstance(path, str) or not path:
                raise ValueError
            saved = json.loads(Path(path).read_text())
            if not isinstance(saved, dict):
                raise ValueError
            rows = saved.get("models", saved.get("data"))
            if not isinstance(rows, list):
                raise ValueError
            models = {}
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                    raise ValueError
                if row["id"] in models:
                    raise ValueError
                models[row["id"]] = row
            configured = config["rates_usd_per_million"]
            if not isinstance(configured, dict) or not configured:
                raise ValueError
        except (OSError, KeyError, TypeError, ValueError):
            raise ModelAccessError("Saved GMI catalog and explicit model rates required") from None
        selected = {}
        for model, explicit in configured.items():
            row = models.get(model, {})
            context = row.get("context_length")
            pricing = row.get("pricing")
            if type(context) is not int or context <= 0 or not isinstance(pricing, dict):
                raise ModelAccessError("Selected GMI model requires catalog context and pricing")
            if not {"prompt", "completion"} <= pricing.keys():
                raise ModelAccessError("Catalog prompt and completion rates required")
            if set(pricing) - {*TOKEN_RATES, "overrides", "request", "image"}:
                raise ModelAccessError("Unsupported catalog pricing fields; budget bound unknown")
            if catalog_rate(pricing.get("request", "0")) != 0:
                raise ModelAccessError("Nonzero catalog request fees are not supported")
            base = {key: catalog_rate(pricing[key]) for key in TOKEN_RATES if key in pricing}
            tiers = [(0, base)]
            overrides = pricing.get("overrides", [])
            if not isinstance(overrides, list):
                raise ModelAccessError("Invalid catalog pricing overrides")
            thresholds = {0}
            for override in overrides:
                if not isinstance(override, dict):
                    raise ModelAccessError("Invalid catalog pricing overrides")
                threshold = override.get("min_prompt_tokens")
                if (
                    type(threshold) is not int or not 0 < threshold <= context
                    or threshold in thresholds
                    or set(override) - {*TOKEN_RATES, "min_prompt_tokens"}
                ):
                    raise ModelAccessError("Invalid catalog pricing overrides")
                thresholds.add(threshold)
                tiers.append((threshold, {
                    **base,
                    **{key: catalog_rate(override[key]) for key in TOKEN_RATES if key in override},
                }))
            if not isinstance(explicit, dict):
                raise ModelAccessError("Explicit model rates must match the saved catalog")
            for key, source in (("input", "prompt"), ("output", "completion"),
                                ("cached_input", "input_cache_read")):
                if key == "cached_input" and key not in explicit:
                    continue
                if (
                    type(explicit.get(key)) not in (int, float) or source not in base
                    or catalog_rate(explicit.get(key)) != base[source] * 1000000
                ):
                    raise ModelAccessError("Explicit model rates must match the saved catalog")
            maximum = max(rate for _, rates in tiers for rate in rates.values())
            selected[model] = dict(
                context_length=context, tiers=sorted(tiers),
                reservation=Decimal(context) * maximum,
            )
        return selected

    def _request(self, endpoint: str, payload: dict, stage: str, input_tokens: int):
        if endpoint != "chat/completions":
            raise ModelAccessError("GMI credentials may only be used for chat completions")
        if len(self.calls) >= self.config["max_requests"]:
            raise BudgetExhausted("Predeclared request limit reached")
        model = payload.get("model")
        catalog = self.catalog.get(model)
        if catalog is None:
            raise ModelAccessError("Explicit selected-model catalog metadata required")
        if (
            type(input_tokens) is not int or input_tokens < 0
            or input_tokens > min(self.config["max_input_tokens"], catalog["context_length"])
        ):
            raise ModelAccessError("Input exceeds declared limit; never silently truncated")
        limit = payload.get("max_tokens")
        if type(limit) is not int or not 0 < limit <= self.config["max_output_tokens"]:
            raise ModelAccessError("Output token limit must be positive and within the declared ceiling")
        reserve = catalog["reservation"]
        if self._budget_breached or self._budget_usd + reserve > self._spend_limit:
            raise BudgetExhausted("Predeclared conservative spend limit reached")
        payload = {
            **payload, "context_length_exceeded_behavior": "error", "cache_prompt": False,
        }
        self._budget_usd += reserve
        self.reserved_usd = float(self._budget_usd)
        event = dict(
            stage=stage, model=model, request_number=len(self.calls) + 1,
            estimated_input_tokens=input_tokens, usage=None, cost_usd=None,
            external_api_cost_usd=None, origin="gmi", cost_basis=COST_BASIS,
            budget_basis=BUDGET_BASIS, budget_reserved_usd=float(reserve),
            budget_reconciled=False, status="failed", seconds=None,
        )
        self.calls.append(event)
        start = time.perf_counter()
        try:
            result = shared.request_with_deadline(
                GMI_BASE_URL + "/chat/completions", self.key, payload,
                self.config["timeout_seconds"],
            )
            if not isinstance(result, dict):
                raise ModelAccessError("Invalid GMI model response; usage unknown")
            event["usage"] = result.get("usage")
            event.update(self.response_metadata(result))
            nominal, _, _ = self._usage_cost(model, result)
            if nominal is not None:
                if nominal > reserve:
                    self._budget_breached = True
                    raise ModelAccessError("Reported usage exceeds catalog budget bound")
                self._budget_usd += nominal - reserve
                self.reserved_usd = float(self._budget_usd)
                event["budget_reconciled"] = True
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
            event["budget_state_after_usd"] = float(self._budget_usd)
            event["seconds"] = time.perf_counter() - start
            with self.log.open("a") as handle:
                handle.write(json.dumps(event) + "\n")

    def _usage_cost(self, model, result):
        usage = result.get("usage")
        if not isinstance(usage, dict):
            return None, None, None
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if type(prompt) is not int or prompt < 0 or type(completion) is not int or completion < 0:
            return None, None, None
        total = usage.get("total_tokens", prompt + completion)
        details = usage.get("completion_tokens_details")
        reasoning = details.get("reasoning_tokens", 0) if isinstance(details, dict) else 0
        if (
            type(total) is not int or total != prompt + completion
            or type(reasoning) is not int or not 0 <= reasoning <= completion
        ):
            return None, None, None
        if total > self.catalog[model]["context_length"]:
            self._budget_breached = True
            raise ModelAccessError("Reported usage exceeds catalog context bound")
        rates = self.catalog[model]["tiers"][0][1]
        for threshold, tier in self.catalog[model]["tiers"]:
            if prompt >= threshold:
                rates = tier
        nominal = prompt * rates["prompt"] + completion * rates["completion"]
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        adjusted, cached_tokens = None, None
        if type(cached) is int and 0 <= cached <= prompt:
            cached_tokens = cached
            if cached == 0:
                adjusted = nominal
            elif "input_cache_read" in rates:
                adjusted = ((prompt - cached) * rates["prompt"]
                            + cached * rates["input_cache_read"] + completion * rates["completion"])
        return nominal, adjusted, cached_tokens

    def response_metadata(self, result):
        event = self.calls[-1]
        nominal, adjusted, cached_tokens = self._usage_cost(event["model"], result)
        uncached_cost = float(nominal) if nominal is not None else None
        adjusted_cost = float(adjusted) if adjusted is not None else None
        cost = adjusted_cost if cached_tokens is not None else uncached_cost
        return dict(
            response_model=result.get("model"),
            system_fingerprint=result.get("system_fingerprint"),
            origin="gmi",
            cost_basis=COST_BASIS,
            cached_input_tokens=cached_tokens,
            cache_status="reported" if cached_tokens is not None else "unknown",
            uncached_catalog_estimate_usd=uncached_cost,
            cache_adjusted_catalog_estimate_usd=adjusted_cost,
            cost_usd=cost,
            external_api_cost_usd=cost,
        )

    def embed(self, texts: list[str], stage: str):
        return self.local_embeddings.embed(texts, stage)
