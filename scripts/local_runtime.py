import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import tarfile
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime" / "local"
PINS = ROOT / "configs" / "local-models.json"


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fetch(kind, pin):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    path = RUNTIME / (pin.get("file") or "llama-cpu.tar.gz")
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".partial")
        print("Downloading public pinned", kind, pin["bytes"], "bytes", flush=True)
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
            "--silent", "--show-error", "--output", str(temporary), pin["url"],
        ], check=True)
        temporary.replace(path)
    if path.stat().st_size != pin["bytes"] or checksum(path) != pin["sha256"]:
        raise ValueError(f"{kind} file size/hash mismatch; no inference permitted")
    print("Verified pinned", kind, pin["sha256"], flush=True)
    return kind, path


def download():
    pins = json.loads(PINS.read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        paths = dict(pool.map(lambda pair: fetch(*pair), pins.items()))
    destination = RUNTIME / "llama"
    destination.mkdir(exist_ok=True)
    with tarfile.open(paths["runtime"]) as archive:
        archive.extractall(destination, filter="data")
    binaries = list(destination.rglob("llama-server"))
    if len(binaries) != 1:
        raise ValueError("Expected exactly one pinned llama-server")
    version = subprocess.check_output([str(binaries[0]), "--version"], stderr=subprocess.STDOUT, text=True)
    result = {
        "pins": pins, "binary": str(binaries[0]), "version_output": version,
        "files": {key: str(path) for key, path in paths.items()},
        "download_verified_at_unix": time.time(), "external_api_spend_usd": 0,
    }
    (RUNTIME / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(version, flush=True)


def commands(verified):
    binary = verified["binary"]
    common = [
        binary, "--host", "127.0.0.1", "--ctx-size", "32768", "--parallel", "1",
        "--threads", "8", "--threads-batch", "8", "--n-gpu-layers", "0",
        "--no-context-shift", "--cache-ram", "0", "--cache-reuse", "0",
        "--slot-prompt-similarity", "0.0",
    ]
    return {
        "chat": common + [
            "--model", verified["files"]["chat"], "--port", "18080",
            "--alias", "armature-qwen3-14b-q8",
            "--batch-size", "512", "--ubatch-size", "256",
            "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
        ],
        "embedding": common + [
            "--model", verified["files"]["embedding"], "--port", "18081",
            "--alias", "armature-qwen3-embedding-0.6b-q8",
            "--embedding", "--pooling", "last", "--batch-size", "8192", "--ubatch-size", "8192",
        ],
    }


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def serve():
    verified = json.loads((RUNTIME / "verified.json").read_text())
    if verified["pins"] != json.loads(PINS.read_text()):
        raise ValueError("Local pins changed; rerun local-setup")
    children, logs = [], []
    started = time.perf_counter()
    stopping = False
    def stop(*args):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for name, command in commands(verified).items():
            log = (RUNTIME / (name + "-server.log")).open("a")
            logs.append(log)
            children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT))
        for _ in range(600):
            if any(child.poll() is not None for child in children):
                raise RuntimeError("Local model server exited; inspect runtime/local/*-server.log")
            if health(18080) and health(18081):
                (RUNTIME / "startup.json").write_text(json.dumps({
                    "startup_seconds": time.perf_counter() - started,
                    "commands": commands(verified), "pins": verified["pins"],
                    "cpu_threads_visible": 8, "gpu": False,
                    "weights_warm_after_startup": True, "external_api_spend_usd": 0,
                }, indent=2) + "\n")
                print("Pinned local chat+embedding servers ready; loopback only; no key", flush=True)
                break
            if stopping:
                return
            time.sleep(1)
        else:
            raise RuntimeError("Local model startup deadline exceeded")
        while not stopping:
            if any(child.poll() is not None for child in children):
                raise RuntimeError("Local model server stopped")
            time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["download", "serve", "health"])
    args = parser.parse_args()
    if args.command == "download":
        download()
    elif args.command == "serve":
        serve()
    else:
        result = {"chat": health(18080), "embedding": health(18081)}
        print(json.dumps(result))
        if not all(result.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
