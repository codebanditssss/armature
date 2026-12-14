import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    root = args.destination
    root.mkdir(parents=True, exist_ok=True)
    allowed = [Path(name) for name in ("README.md", "THIRD_PARTY_NOTICES.md", "Makefile", ".gitignore", "pyproject.toml", "requirements.lock")]
    for folder in ("armature", "configs", "scripts", "tests", "docs", "artifacts", "reviewer"):
        allowed.extend(path.relative_to(source) for path in (source / folder).rglob("*")
                       if path.is_file() and "__pycache__" not in path.parts)
    allowed = [path for path in allowed if path.as_posix() != "reviewer/proofs/gmi-catalog-fresh.json"]
    private = [os.environ[name].encode() for name in ("GMI_CLOUD_API_KEY", "ARMATURE_API_KEY")
               if os.environ.get(name)]
    token = source / "runtime/client-token"
    if token.exists():
        private.append(token.read_bytes().strip())
    (source / "runtime").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="armature-handoff-", dir=source / "runtime") as temporary:
        stage = Path(temporary)
        dest = stage / "armature"
        entries = {}
        for relative in sorted(allowed):
            original = source / relative
            if original.is_symlink():
                raise ValueError("Source handoff cannot include symlinks")
            content = original.read_bytes()
            if any(secret and secret in content for secret in private):
                raise ValueError(f"Private content detected in {relative}; handoff stopped")
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            entries["armature/" + str(relative)] = hashlib.sha256(content).hexdigest()
        manifest = {
            "files": entries, "count": len(entries), "source_articles_included": True,
            "licensed_source_articles": [{
                "path": "armature/reviewer/fixtures/plant-sterol-study.json",
                "article": "PMC2194675", "doi": "10.1186/1476-511X-6-28",
                "license": "CC BY 2.0",
                "license_url": "https://creativecommons.org/licenses/by/2.0/",
                "note": "Attributed canonical ERASER adaptation; punctuation and line breaks differ from publisher",
            }],
            "credentials_included": False,
            "excluded": ["runtime", "data", "runs", "vendor", ".venv", ".cache", "__pycache__", "model weights", "benchmark corpus", "private user imports", "authenticated GMI catalog snapshot"],
        }
        staged_manifest = stage / "file-manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staged_archive = stage / "armature-pov.tar.gz"
        with tarfile.open(staged_archive, "w:gz") as archive:
            archive.add(dest, arcname="armature")
            archive.add(staged_manifest, arcname="file-manifest.json")
        with tarfile.open(staged_archive) as archive:
            for name, expected in entries.items():
                if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                    raise ValueError("Staged archive failed hash verification")
        shutil.copytree(dest, root / "armature", dirs_exist_ok=True)
        archive_path = root / "armature-pov.tar.gz"
        shutil.copyfile(staged_archive, archive_path)
        for name, expected in entries.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Published source failed hash verification")
        if hashlib.sha256(archive_path.read_bytes()).digest() != hashlib.sha256(staged_archive.read_bytes()).digest():
            raise ValueError("Published archive failed hash verification")
        shutil.copyfile(staged_manifest, root / "file-manifest.json")
    print(json.dumps({
        "source_files": len(entries), "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "secret_scan": "passed; values never printed",
    }, indent=2))


if __name__ == "__main__":
    main()
