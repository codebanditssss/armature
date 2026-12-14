# Local setup and development

## Prerequisites

The reviewer setup targets Linux x86_64. Install Python 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/), [Rust 1.99+ with Cargo](https://rustup.rs/) and a running [Docker Engine](https://docs.docker.com/engine/install/ubuntu/). The user running the app must be able to run Docker commands.

On Ubuntu 24.04, install the native build dependencies:

```sh
sudo apt-get update
sudo apt-get install -y build-essential clang libclang-dev cmake pkg-config \
  libcypher-parser-dev libgraphblas-dev libffi-dev curl git python3-venv
```

The database build also compiles a pinned LAGraph static library. Its source and the Python dependencies are downloaded during setup. The first build can use substantial disk space and memory; compilation has been exercised on an 8-core, 32 GiB machine. `CARGO_BUILD_JOBS=2 make reviewer-setup` reduces build parallelism if needed, but is not a guarantee that a smaller machine will suffice.

## Start the saved example

From the repository root:

```sh
make reviewer-setup
.venv/bin/python -m reviewer.launch
```

Setup installs Python dependencies and builds an image from pinned official HydraDB source. The launcher starts or reuses the reviewer database, waits for read/write readiness, then serves the app on port 8010. Reviewing the saved article does not require local model files or an external model API.

Use the Python launcher directly. `make reviewer` currently resolves to the existing `reviewer/` directory rather than executing the launch recipe.

The database build and its pins are in [build_database.py](../reviewer/build_database.py) and [database.py](../reviewer/database.py); the Python SDK pin is in [pyproject.toml](../pyproject.toml). The reviewer uses a locally built, unmodified official upstream version with a local-store restart fix, not the original published 0.5.0 image.

### Persistence and deployment

- Keep the Docker volume `armature-reviewer-hydradb-data` together with the checkout's `runtime/` credentials and workspace/import metadata. Reusing the volume from a new checkout without those files will not restore a usable workspace.
- Database ports 17688, 18444 and 19091 are bound to loopback. An unclean database stop can require a writer-lease grace period before writes resume.
- The web server binds to `0.0.0.0:8010`. There is no application login; restrict access to a trusted environment.
- Behind a reverse proxy, set `ARMATURE_PUBLIC_ORIGIN` to the exact HTTPS origin before launch. Never put secret values in a shell command or commit runtime files.

## Fresh local extraction

After Python setup, download and verify the pinned runtime and model files:

```sh
make local-setup
make local-serve
```

Run `make local-health` from another terminal. Keep the model server running while using **Import trial text**. If the files are already installed and both model endpoints are down, the app launcher can start the local supervisor itself.

[Model pins](../configs/local-models.json) specify Qwen3-14B Q8, Qwen3-Embedding-0.6B Q8 and the llama.cpp binary. Model weights total about 16.34 GB; the runtime is additional. Models bind to loopback ports 18080 and 18081. CPU inference can take minutes per chunk.

Import accepts 200–60,000 Unicode code points, an existing comparison row and a permission attestation. It does not fetch URLs, parse PDFs or verify full-text completeness or permission. The prototype allows two fresh imports per workspace installation. Reopening a completed import reuses its saved result without inference.

There is no verified working hosted GMI route. It is not required by the reviewer. Historical provider diagnostics and guarded-accounting rules remain in [GMI_RETRY.md](../reviewer/GMI_RETRY.md); do not use that adapter as a substitute for the local setup.

## Development and tests

Core unit tests, without inference:

```sh
make test
```

After the launcher has initialized the reviewer database, run native review tests from the same checkout:

```sh
make reviewer-test
```

Those tests use the real local database with isolated namespaces. Run database-writing tests sequentially with manual review activity. An external test runner can set `ARMATURE_DB_TOKEN_FILE` to the existing token file's path; never copy its value into source.

- [reviewer/server.py](../reviewer/server.py): review API, dependency projection and export.
- [reviewer/static/index.html](../reviewer/static/index.html): browser interface.
- [draft-review.md](draft-review.md): manual draft-review and audit format.
- [evaluation.md](evaluation.md): separate evaluation methods and holdout rules.

`make eval` starts benchmark inference, unlike the test commands above. Do not resume a frozen run or score a selected subset while changing the product.
