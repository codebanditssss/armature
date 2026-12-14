from pathlib import Path
import shutil
import subprocess


def test_reviewer_target_runs_when_package_directory_exists(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / "Makefile", tmp_path / "Makefile")
    (tmp_path / "reviewer").mkdir()

    result = subprocess.run(
        ["make", "--no-print-directory", "-n", "reviewer"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )

    assert result.stdout.strip() == ".venv/bin/python -m reviewer.launch"
