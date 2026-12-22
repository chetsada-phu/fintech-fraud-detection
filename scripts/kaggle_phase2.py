"""Run IEEE-CIS Phase 2 in a private Kaggle script kernel (CPU, internet on).

Raw links, prepared matrices and row-level scores stay under /tmp and are
deleted at the end. Only aggregate files are copied to the kernel output.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY = "https://github.com/chetsada-phu/payment-fraud-decisioning.git"
BRANCH = "claude/ieee-cis-fraud-rebuild-40675b"
WORK = Path("/tmp/phase2")
OUTPUT = Path("/kaggle/working")
KEEP = (
    "docs/ieee_cis_model_report.md",
    "docs/ieee_cis_data_report.md",
    "configs/ieee_selected.json",
    "data/processed/ieee-cis/fingerprint",
)


def run(*command, **options):
    print("+", *command, flush=True)
    return subprocess.run([str(part) for part in command], check=True, **options)


def keep(repo: Path, python: Path) -> None:
    for name in KEEP:
        if (repo / name).exists():
            shutil.copy(repo / name, OUTPUT / Path(name).name)
    fits = repo / "data/processed/ieee-cis/fits"
    if fits.exists():
        (OUTPUT / "fits").mkdir(exist_ok=True)
        for result in fits.glob("*.json"):
            shutil.copy(result, OUTPUT / "fits" / result.name)
    if python.exists():
        commit = run(
            "git", "-C", repo, "rev-parse", "HEAD", capture_output=True, text=True
        ).stdout.strip()
        frozen = run(python, "-m", "pip", "freeze", capture_output=True, text=True)
        version = run(python, "-V", capture_output=True, text=True).stdout.strip()
        (OUTPUT / "environment.txt").write_text(
            f"commit {commit}\n{version}\n{platform.platform()}\n"
            f"cpus {os.cpu_count()}\n\n{frozen.stdout}"
        )


def main() -> None:
    os.environ.pop("PYTHONPATH", None)
    repo, venv = WORK / "repo", WORK / "venv"
    python = venv / "bin" / "python"
    try:
        run("git", "clone", "--depth", "1", "--branch", BRANCH, REPOSITORY, repo)
        run(sys.executable, "-m", "pip", "install", "-q", "uv")
        run(sys.executable, "-m", "uv", "venv", "--seed", "--python", "3.13.7", venv)
        run(python, "-m", "pip", "install", "-q", ".[dev]", cwd=repo)
        raw = repo / "data" / "raw" / "ieee-cis"
        raw.mkdir(parents=True)
        for name in ("train_transaction.csv", "train_identity.csv"):
            found = sorted(Path("/kaggle/input").rglob(name))
            if not found:
                raise FileNotFoundError(f"{name} is not attached to this kernel")
            (raw / name).symlink_to(found[0])
        run(venv / "bin" / "fraud-ieee-data", cwd=repo)
        run(venv / "bin" / "fraud-ieee-train", "prepare", cwd=repo)
        run(venv / "bin" / "fraud-ieee-train", "run", "--allow-long", cwd=repo)
    finally:
        try:
            keep(repo, python)
        finally:
            shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
