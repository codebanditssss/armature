import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request


IMAGE = "ghcr.io/hydra-db/hydradb@sha256:6edb164cfe06015443bbc67003c68ee5e04e42b2d4f088779867ff1654b9bc0b"
NAME = "armature-hydradb"
ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "down":
        subprocess.run(["docker", "stop", NAME], check=True)
        return
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True, mode=0o700)
    data = runtime / "db"
    data.mkdir(exist_ok=True)
    token = runtime / "client-token"
    if not token.exists():
        token.write_text(secrets.token_urlsafe(48))
        token.chmod(0o600)
    volume = "armature-hydradb-data"
    subprocess.run(["docker", "volume", "create", volume], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([
        "docker", "run", "--rm", "--user", "0", "--entrypoint", "/bin/sh",
        "-v", f"{volume}:/data", IMAGE, "-c", "chown 10001:10001 /data",
    ], check=True)
    server_token = runtime / "server-token"
    subprocess.run([
        "docker", "run", "--rm", "--user", "0", "--entrypoint", "/bin/sh",
        "-v", f"{runtime}:/host", IMAGE, "-c",
        "cp /host/client-token /host/server-token && chown 10001:10001 /host/server-token && chmod 600 /host/server-token",
    ], check=True)
    subprocess.run(["docker", "rm", "-f", NAME], check=False, capture_output=True)
    command = ["docker", "run", "-d", "--name", NAME]
    for mapping in ("17687:7687", "18443:8443", "19090:9090"):
        command += ["-p", "127.0.0.1:" + mapping]
    command += ["-v", f"{volume}:/data", "-v", f"{server_token}:/run/secrets/auth-token:ro"]
    settings = dict(
        CLOUD_PROVIDER="local", LOCAL_PATH="/data", GRAPH_NAMESPACE="default",
        GRAPH_ID="default", GRAPH_CELL_ID="cell-0", GRAPH_CELLS="cell-0",
        GRAPH_NODE_ID="node-0", GRAPH_AUTH_TOKEN_FILE="/run/secrets/auth-token",
        GRAPH_ALLOW_PLAINTEXT="true", GRAPH_USAGE_REPORT_ENABLED="false",
        GRAPH_ADVERTISED_BOLT_ADDR="127.0.0.1:17687",
        GRAPH_BOLT_NODE_ADDRESSES="node-0=127.0.0.1:17687",
    )
    for key, value in settings.items():
        command += ["-e", f"{key}={value}"]
    subprocess.run(command + [IMAGE], check=True, stdout=subprocess.DEVNULL)
    for _ in range(90):
        try:
            with urllib.request.urlopen("http://127.0.0.1:19090/readyz", timeout=1) as response:
                if response.status == 200:
                    print("Pinned HydraDB ready; telemetry disabled; loopback only")
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    raise SystemExit("HydraDB readiness failed")


if __name__ == "__main__":
    main()
