"""Baixa checkpoints públicos do Google Drive e valida SHA-256."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weights import (
    DEFAULT_MANIFEST,
    WeightDownloadError,
    ensure_model,
    load_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models",
        nargs="*",
        help="Modelos do manifesto. O padrão baixa apenas modelo_a, usado pelo app.",
    )
    parser.add_argument("--all", action="store_true", help="Baixa todos os modelos.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    selected = list(manifest["models"]) if args.all else (args.models or ["modelo_a"])
    try:
        for model_name in selected:
            destination = ensure_model(model_name, manifest_path=args.manifest)
            print(f"{model_name}: íntegro em {destination}")
    except WeightDownloadError as exc:
        raise SystemExit(f"ERRO: {exc}") from exc


if __name__ == "__main__":
    main()
