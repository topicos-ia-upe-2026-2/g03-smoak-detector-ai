"""Executa a avaliação completa A x B exigida no item 1.1 da E3.

O script chama o ``test.py`` oficial do YOLOv7 em validação e teste, salva as
predições com confiança e calcula as métricas de presença por imagem. Os
limiares escolhidos na validação são obrigatoriamente reutilizados no teste.

Exemplo (CPU):

    python scripts/evaluate_e3.py \
      --dataset-root /caminho/dfire_clean \
      --data-yaml /caminho/dfire.yaml \
      --model-a /caminho/modelo_a.pt \
      --model-b /caminho/modelo_b.pt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EXPECTED_IMAGES = {"val": 3099, "test": 4306}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_images(dataset_root: Path, split: str) -> int:
    images_dir = dataset_root / split / "images"
    if not images_dir.is_dir():
        raise SystemExit(f"Pasta de imagens não encontrada: {images_dir}")
    return sum(
        path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        for path in images_dir.rglob("*")
    )


def validate_inputs(args: argparse.Namespace) -> dict[str, int]:
    for label, path in {
        "YOLOv7": args.yolov7,
        "dfire.yaml": args.data_yaml,
        "Modelo A": args.model_a,
        "Modelo B": args.model_b,
    }.items():
        if not path.exists():
            raise SystemExit(f"{label} não encontrado: {path}")
    if not (args.yolov7 / "test.py").is_file():
        raise SystemExit(f"test.py não encontrado em {args.yolov7}")

    counts = {split: count_images(args.dataset_root, split) for split in args.splits}
    if not args.allow_unexpected_counts:
        for split, count in counts.items():
            expected = EXPECTED_IMAGES[split]
            if count != expected:
                raise SystemExit(
                    f"Partição {split}: esperadas {expected} imagens, encontradas {count}. "
                    "Não use dados simulados. Confira --dataset-root ou, apenas para uma "
                    "execução deliberadamente parcial, use --allow-unexpected-counts."
                )
    return counts


def run_logged(command: list[str], *, cwd: Path, env: dict[str, str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("\n$", " ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as target:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            target.write(line)
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def prediction_command(
    args: argparse.Namespace, model_name: str, weights: Path, split: str
) -> tuple[list[str], Path]:
    run_name = f"{model_name}-{split}"
    run_dir = args.output / "yolo" / run_name
    command = [
        sys.executable,
        "test.py",
        "--data",
        str(args.data_yaml),
        "--img-size",
        str(args.img_size),
        "--batch-size",
        str(args.batch_size),
        "--device",
        args.device,
        "--weights",
        str(weights),
        "--task",
        split,
        "--conf-thres",
        "0.001",
        "--iou-thres",
        "0.65",
        "--save-txt",
        "--save-conf",
        "--verbose",
        "--project",
        str(args.output / "yolo"),
        "--name",
        run_name,
        "--exist-ok",
    ]
    return command, run_dir


def prediction_marker(
    args: argparse.Namespace, model_name: str, weights: Path, split: str
) -> dict[str, object]:
    return {
        "model": model_name,
        "checkpoint_sha256": sha256(weights),
        "split": split,
        "images": count_images(args.dataset_root, split),
        "image_size": args.img_size,
        "conf_threshold": 0.001,
        "iou_threshold": 0.65,
    }


def evaluate_command(
    args: argparse.Namespace, model_name: str, split: str, predictions: Path
) -> list[str]:
    metrics_dir = args.output / "metrics" / model_name
    command = [
        sys.executable,
        str(ROOT / "src" / "evaluate_image_level.py"),
        "--dataset-root",
        str(args.dataset_root),
        "--split",
        split,
        "--predictions",
        str(predictions),
        "--output",
        str(metrics_dir),
    ]
    if split == "test":
        validation_report = metrics_dir / "image_level_val.json"
        if not validation_report.is_file():
            raise SystemExit(
                f"Limiar de validação ausente para {model_name}: {validation_report}. "
                "Execute val antes de test."
            )
        command.extend(["--thresholds", str(validation_report)])
    return command


def write_run_metadata(
    args: argparse.Namespace,
    counts: dict[str, int],
    models: dict[str, Path],
) -> None:
    metadata = {
        "protocol": "E3 item 1.1",
        "image_size": args.img_size,
        "batch_size": args.batch_size,
        "device": args.device,
        "dataset_root": str(args.dataset_root),
        "data_yaml": str(args.data_yaml),
        "splits": counts,
        "models": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in models.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "run_config.json"
    if target.exists():
        previous = json.loads(target.read_text(encoding="utf-8"))
        if previous != metadata:
            raise SystemExit(
                f"A configuração difere da execução existente em {target}. "
                "Use outra pasta em --output para não misturar evidências."
            )
    else:
        target.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def consolidate(args: argparse.Namespace, models: dict[str, Path]) -> None:
    rows: list[dict[str, object]] = []
    for model_name in models:
        for split in args.splits:
            report_path = (
                args.output / "metrics" / model_name / f"image_level_{split}.json"
            )
            if not report_path.is_file():
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            for class_name, metrics in report["metrics"].items():
                rows.append(
                    {
                        "model": model_name,
                        "split": split,
                        "images": report["images"],
                        "class": class_name,
                        **metrics,
                    }
                )

    if not rows:
        return
    summary = args.output / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResumo consolidado: {summary}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--yolov7", type=Path, default=ROOT / "third_party" / "yolov7")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "e3_item_1_1")
    parser.add_argument("--device", default="cpu", help="Use 'cpu' localmente ou '0' com GPU.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument(
        "--splits", nargs="+", choices=("val", "test"), default=("val", "test")
    )
    parser.add_argument(
        "--allow-unexpected-counts",
        action="store_true",
        help="Permite execução parcial deliberada; não serve como evidência final da E3.",
    )
    parser.add_argument(
        "--reuse-predictions",
        action="store_true",
        help="Não chama test.py quando a pasta labels já existe e não está vazia.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.data_yaml = args.data_yaml.resolve()
    args.model_a = args.model_a.resolve()
    args.model_b = args.model_b.resolve()
    args.yolov7 = args.yolov7.resolve()
    args.output = args.output.resolve()

    counts = validate_inputs(args)
    models = {"modelo_a": args.model_a, "modelo_b": args.model_b}
    write_run_metadata(args, counts, models)

    env = os.environ.copy()
    compatibility = ROOT / "src" / "yolov7_compat"
    env["PYTHONPATH"] = str(compatibility) + os.pathsep + env.get("PYTHONPATH", "")
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    for model_name, weights in models.items():
        for split in (name for name in ("val", "test") if name in args.splits):
            predict, run_dir = prediction_command(args, model_name, weights, split)
            predictions = run_dir / "labels"
            marker_path = run_dir / "prediction_complete.json"
            expected_marker = prediction_marker(args, model_name, weights, split)
            marker_matches = False
            if marker_path.is_file():
                marker_matches = (
                    json.loads(marker_path.read_text(encoding="utf-8"))
                    == expected_marker
                )
            reuse = args.reuse_predictions and predictions.is_dir() and marker_matches
            if reuse:
                print(f"Reutilizando predições existentes: {predictions}")
            else:
                if args.reuse_predictions and predictions.exists():
                    print(
                        f"Predições parciais ou incompatíveis em {predictions}; "
                        "test.py será executado novamente."
                    )
                run_logged(
                    predict,
                    cwd=args.yolov7,
                    env=env,
                    log=args.output / "logs" / f"{model_name}-{split}.log",
                )
                marker_path.write_text(
                    json.dumps(expected_marker, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            evaluate = evaluate_command(args, model_name, split, predictions)
            run_logged(
                evaluate,
                cwd=ROOT,
                env=env,
                log=args.output / "logs" / f"{model_name}-{split}-image-level.log",
            )
            consolidate(args, models)

    print("\nAvaliação A x B concluída sem dados simulados.")


if __name__ == "__main__":
    main()
