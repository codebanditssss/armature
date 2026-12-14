import json
import http.client
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "1b69fb6b2e35061d52400ba6b942c1020d800f3b"
BASE_IMAGE = "ghcr.io/hydra-db/hydradb@sha256:6edb164cfe06015443bbc67003c68ee5e04e42b2d4f088779867ff1654b9bc0b"
IMAGE = "armature-hydradb:upstream-" + UPSTREAM[:12]
NAME = "armature-reviewer-hydradb"
VOLUME = "armature-reviewer-hydradb-data"
URI = "bolt://127.0.0.1:17688"


def main():
    image = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, text=True)
    if image.returncode:
        raise SystemExit("Build the pinned upstream local-store repair first: python -m reviewer.build_database")
    image_id = json.loads(image.stdout)[0]["Id"]
    existing = subprocess.run(["docker", "inspect", NAME], capture_output=True, text=True)
    if not existing.returncode:
        container = json.loads(existing.stdout)[0]
        if container["Image"] != image_id:
            raise SystemExit("Reviewer database image differs from the pinned local build; inspect it before replacing the container")
        if not container["State"]["Running"]:
            subprocess.run(["docker", "start", NAME], check=True, stdout=subprocess.DEVNULL)
    else:
        runtime = ROOT / "runtime"
        runtime.mkdir(exist_ok=True, mode=0o700)
        if not (runtime / "client-token").exists():
            import secrets
            token = runtime / "client-token"
            token.write_text(secrets.token_urlsafe(48))
            token.chmod(0o600)
        subprocess.run(["docker", "volume", "create", VOLUME], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([
            "docker", "run", "--rm", "--user", "0", "--entrypoint", "/bin/sh",
            "-v", VOLUME + ":/data", "-v", str(runtime) + ":/host", IMAGE, "-c",
            "chown 10001:10001 /data && cp /host/client-token /host/reviewer-server-token && chown 10001:10001 /host/reviewer-server-token && chmod 600 /host/reviewer-server-token",
        ], check=True)
        command = ["docker", "run", "-d", "--name", NAME, "--stop-timeout", "120"]
        for mapping in ("17688:7687", "18444:8443", "19091:9090"):
            command += ["-p", "127.0.0.1:" + mapping]
        command += [
            "-v", VOLUME + ":/data",
            "-v", str(runtime / "reviewer-server-token") + ":/run/secrets/auth-token:ro",
        ]
        settings = {
            "CLOUD_PROVIDER": "local", "LOCAL_PATH": "/data", "GRAPH_NAMESPACE": "default",
            "GRAPH_ID": "default", "GRAPH_CELL_ID": "cell-0", "GRAPH_CELLS": "cell-0",
            "GRAPH_NODE_ID": "node-0", "GRAPH_AUTH_TOKEN_FILE": "/run/secrets/auth-token",
            "GRAPH_ALLOW_PLAINTEXT": "true", "GRAPH_USAGE_REPORT_ENABLED": "false",
            "GRAPH_ADVERTISED_BOLT_ADDR": "127.0.0.1:17688",
            "GRAPH_BOLT_NODE_ADDRESSES": "node-0=127.0.0.1:17688",
            "RUST_MIN_STACK": "33554432",
        }
        for key, value in settings.items():
            command += ["-e", key + "=" + value]
        subprocess.run(command + [IMAGE], check=True, stdout=subprocess.DEVNULL)
    token = (ROOT / "runtime/client-token").read_text().strip()
    with GraphDatabase.driver(
        URI, auth=("neo4j", token), max_transaction_retry_time=0,
        connection_timeout=2, connection_acquisition_timeout=3,
        liveness_check_timeout=0,
    ) as driver:
        for _ in range(120):
            try:
                with urllib.request.urlopen("http://127.0.0.1:19091/readyz", timeout=1) as response:
                    if response.status == 200:
                        with driver.session() as session:
                            session.run(
                                "UNWIND $rows AS row MERGE (n {id: row.id}) SET n:_ArmatureReviewerStartup, n.checked_at = row.at",
                                rows=[{"id": 7351298423401770241, "at": time.time()}],
                            ).consume()
                        print("Reviewer HydraDB read/write ready; official upstream repair; separate persistent volume; loopback only")
                        return
            except Neo4jError as exc:
                if (exc.code or "").startswith("Neo.ClientError"):
                    raise SystemExit("Reviewer database rejected its startup probe; inspect local diagnostics") from None
            except (OSError, http.client.HTTPException, ServiceUnavailable):
                pass
            time.sleep(1)
    raise SystemExit("Reviewer database read/write readiness failed; source data has not been substituted")


if __name__ == "__main__":
    main()
