import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from reviewer.database import BASE_IMAGE, IMAGE, ROOT, UPSTREAM


def run(command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def main():
    started = time.monotonic()
    directory = ROOT / "runtime/hydradb-inspect"
    if not directory.exists():
        run(["git", "clone", "--no-checkout", "https://github.com/hydra-db/hydradb.git", str(directory)])
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()
    if current != UPSTREAM:
        run(["git", "fetch", "--depth", "1", "origin", UPSTREAM], cwd=directory)
        run(["git", "checkout", "--detach", UPSTREAM], cwd=directory)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=directory, text=True).strip():
        raise SystemExit("Upstream build tree must be unmodified")
    lagraph = ROOT / "runtime/lagraph"
    if not (lagraph / "lib/liblagraph.a").exists():
        run(["bash", "scripts/install_lagraph.sh", str(lagraph)], cwd=directory)
    features = "server-runtime,experimental-cypher-engine,datafusion-cypher-engine"
    environment = {
        **os.environ, "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "4"),
        "LAGRAPH_LIB_DIR": str(lagraph / "lib"), "GIT_SHA": UPSTREAM,
        "GIT_BRANCH": "armature-upstream-repair",
    }
    run(["cargo", "build", "--locked", "--release", "--features", features, "--bin", "graph-node"], cwd=directory, env=environment)
    context = ROOT / "runtime/reviewer-database-image"
    context.mkdir(exist_ok=True)
    binary = context / "graph-node"
    shutil.copyfile(directory / "target/release/graph-node", binary)
    binary.chmod(0o755)
    run(["strip", "--strip-debug", str(binary)])
    (context / "Dockerfile").write_text(
        "FROM " + BASE_IMAGE + "\n"
        "COPY --chown=10001:10001 graph-node /usr/local/bin/graph-node\n"
        "ENV RUST_MIN_STACK=33554432\n"
        'LABEL org.opencontainers.image.revision="' + UPSTREAM + '"\n'
    )
    run(["docker", "build", "-t", IMAGE, str(context)])
    image_id = subprocess.check_output(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], text=True).strip()
    proof = {
        "source": "https://github.com/hydra-db/hydradb", "commit": UPSTREAM,
        "upstream_local_store_fix_commit": "83694cfa02731727c59b3a7b2fd1bbff67b676b5",
        "source_tree_modified": False, "base_runtime_image": BASE_IMAGE,
        "features": features, "image": IMAGE, "local_image_id": image_id,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cargo_lock_sha256": hashlib.sha256((directory / "Cargo.lock").read_bytes()).hexdigest(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "build_script_wall_seconds": time.monotonic() - started,
        "benchmark_runtime_changed": False,
        "note": "Locally compiled official upstream source, not a newly published official image. Build time excludes any dependency installation and earlier compilation.",
    }
    (ROOT / "reviewer/proofs/database-build.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
