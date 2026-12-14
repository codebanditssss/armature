import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

from reviewer.database import URI


ROOT = Path(__file__).resolve().parents[1]


def healthy(port):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def main():
    os.chdir(ROOT)
    runtime = ROOT / "runtime/reviewer"
    runtime.mkdir(parents=True, exist_ok=True)
    public_origin = os.environ.get("ARMATURE_PUBLIC_ORIGIN")
    if public_origin:
        (runtime / "public-origin.txt").write_text(public_origin.rstrip("/") + "\n")
    children, logs = [], []

    def stop(*args):
        for process in reversed(children):
            if process.poll() is None:
                process.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        subprocess.run([sys.executable, "-m", "reviewer.database"], check=True)
        os.environ["ARMATURE_DB_URI"] = URI
        ready = [healthy(port) for port in (18080, 18081)]
        if not any(ready) and (ROOT / "runtime/local/Qwen3-14B-Q8_0.gguf").exists():
            log = (runtime / "model-supervisor.log").open("a")
            logs.append(log)
            children.append(subprocess.Popen(
                [sys.executable, "scripts/local_runtime.py", "serve"],
                stdout=log, stderr=subprocess.STDOUT,
            ))
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and children[-1].poll() is None:
                if all(healthy(port) for port in (18080, 18081)):
                    break
                time.sleep(1)
        children.append(subprocess.Popen([
            sys.executable, "-m", "uvicorn", "reviewer.server:app",
            "--host", "0.0.0.0", "--port", os.environ.get("REVIEWER_PORT", "8010"),
        ]))
        return children[-1].wait()
    finally:
        stop()
        for process in reversed(children):
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
