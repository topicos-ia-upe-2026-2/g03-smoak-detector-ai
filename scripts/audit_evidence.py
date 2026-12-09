"""Gera um inventário determinístico das evidências reproduzíveis da E4."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_record(path: Path, root: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def notebook_record(path: Path, root: Path) -> dict[str, object]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    executed = [cell for cell in code_cells if cell.get("execution_count") is not None]
    with_outputs = [cell for cell in code_cells if cell.get("outputs")]
    return {
        **file_record(path, root),
        "code_cells": len(code_cells),
        "executed_cells": len(executed),
        "cells_with_outputs": len(with_outputs),
        "execution_evidence_complete": bool(code_cells)
        and len(executed) == len(code_cells)
        and bool(with_outputs),
    }


def build_manifest(root: Path) -> dict[str, object]:
    notebooks = [notebook_record(path, root) for path in sorted((root / "notebooks").glob("*.ipynb"))]
    artifact_roots = (
        root / "results" / "e3_item_1_1",
        root / "results" / "e4_item_1_3",
        root / "results" / "e4_item_2_1" / "modelo_b_training",
    )
    artifacts = []
    for artifact_root in artifact_roots:
        if artifact_root.is_dir():
            artifacts.extend(
                file_record(path, root)
                for path in sorted(artifact_root.rglob("*"))
                if path.is_file()
            )
    return {
        "schema_version": 1,
        "notebooks": notebooks,
        "artifacts": artifacts,
        "summary": {
            "notebooks_total": len(notebooks),
            "notebooks_with_complete_execution_evidence": sum(
                bool(item["execution_evidence_complete"]) for item in notebooks
            ),
            "artifacts_total": len(artifacts),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/e4_item_2_1/evidence_manifest.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(build_manifest(root), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Manifesto criado:", output)


if __name__ == "__main__":
    main()
