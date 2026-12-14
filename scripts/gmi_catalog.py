import argparse
import json
import math
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from armature.gmi import GMI_BASE_URL, GMI_USER_AGENT
from armature.provider import ModelAccessError, NoRedirect


CATALOG_FIELDS = (
    "id", "created", "owned_by", "context_length", "pricing",
    "quantization", "discount_to_user",
)
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def fetch_catalog(timeout=30):
    key = os.environ.get("GMI_CLOUD_API_KEY")
    if not key:
        raise ModelAccessError("Missing GMI_CLOUD_API_KEY; no catalog request was attempted")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ModelAccessError("Catalog timeout must be positive and finite")
    request = urllib.request.Request(
        GMI_BASE_URL + "/models",
        headers={
            "Authorization": "Bearer " + key,
            "User-Agent": GMI_USER_AGENT,
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ModelAccessError("Catalog response size limit exceeded")
            catalog = json.loads(body)
    except urllib.error.HTTPError as exc:
        raise ModelAccessError(f"GMI catalog HTTP {exc.code}; response redacted") from None
    except ModelAccessError:
        raise
    except Exception:
        raise ModelAccessError("GMI catalog transport/response failure; details redacted") from None
    rows = catalog.get("data") if isinstance(catalog, dict) else None
    if (
        not isinstance(rows, list)
        or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in rows)
    ):
        raise ModelAccessError("Invalid GMI catalog structure; response redacted")
    return {"data": [{field: row[field] for field in CATALOG_FIELDS if field in row} for row in rows]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save the allowlisted GMI model catalog.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/gmi-catalog.json"))
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args(argv)
    try:
        catalog = fetch_catalog(args.timeout)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    except ModelAccessError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except OSError:
        print("Could not save GMI catalog; filesystem details redacted", file=sys.stderr)
        return 1
    print(f"Saved {len(catalog['data'])} allowlisted model records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
