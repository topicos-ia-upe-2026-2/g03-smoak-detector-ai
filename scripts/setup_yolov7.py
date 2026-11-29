"""Obtém a implementação oficial do YOLOv7 no commit usado no treinamento."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "third_party" / "yolov7"
REPOSITORY = "https://github.com/WongKinYiu/yolov7.git"
COMMIT = "a207844b1ce82d204ab36d87d496728d3d2348e7"


def run(*command: str, cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        run("git", "clone", REPOSITORY, str(TARGET))
    if not (TARGET / ".git").is_dir():
        raise SystemExit(f"A pasta existe, mas não é um repositório Git: {TARGET}")

    commit_exists = subprocess.run(
        ["git", "rev-parse", "--verify", f"{COMMIT}^{{commit}}"],
        cwd=TARGET,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0
    if not commit_exists:
        run("git", "fetch", "origin", COMMIT, cwd=TARGET)
    run("git", "checkout", "--detach", COMMIT, cwd=TARGET)
    current = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=TARGET, text=True
    ).strip()
    if current != COMMIT:
        raise SystemExit(f"Commit inesperado: {current}")
    print(f"YOLOv7 preparado em {TARGET}\nCommit: {current}")


if __name__ == "__main__":
    main()
