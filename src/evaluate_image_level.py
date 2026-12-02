"""Avalia presença de fumaça e fogo por imagem a partir das caixas YOLOv7.

As predições devem ser geradas por ``test.py --save-txt --save-conf``. Na
validação, o script escolhe o limiar que maximiza F1. No teste, os limiares
salvos na validação devem ser reutilizados com ``--thresholds``.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = {0: "fumaça", 1: "fogo"}


@dataclass(frozen=True)
class BinaryMetrics:
    threshold: float
    ap: float
    precision: float
    recall: float
    f1: float
    negative_alert_rate: float
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    positives: int
    negatives: int


def average_precision(targets: list[int], scores: list[float]) -> float:
    positives = sum(targets)
    if positives == 0:
        return 0.0
    ordered = sorted(zip(scores, targets, strict=True), key=lambda item: item[0], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, (_, target) in enumerate(ordered, 1):
        if target:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / positives


def metrics_at_threshold(
    targets: list[int], scores: list[float], threshold: float
) -> BinaryMetrics:
    predictions = [score >= threshold for score in scores]
    true_positive = sum(target == 1 and prediction for target, prediction in zip(targets, predictions, strict=True))
    false_positive = sum(target == 0 and prediction for target, prediction in zip(targets, predictions, strict=True))
    false_negative = sum(target == 1 and not prediction for target, prediction in zip(targets, predictions, strict=True))
    true_negative = sum(target == 0 and not prediction for target, prediction in zip(targets, predictions, strict=True))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    negatives = false_positive + true_negative
    return BinaryMetrics(
        threshold=threshold,
        ap=average_precision(targets, scores),
        precision=precision,
        recall=recall,
        f1=f1,
        negative_alert_rate=false_positive / negatives if negatives else 0.0,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        true_negative=true_negative,
        positives=true_positive + false_negative,
        negatives=negatives,
    )


def select_f1_threshold(targets: list[int], scores: list[float]) -> BinaryMetrics:
    candidates = sorted({0.0, 1.0, *scores})
    results = [metrics_at_threshold(targets, scores, threshold) for threshold in candidates]
    return max(results, key=lambda result: (result.f1, result.recall, result.threshold))


def _classes_from_label(path: Path) -> set[int]:
    classes = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"{path}:{line_number}: rótulo YOLO inválido")
        class_id = int(parts[0])
        if class_id not in CLASS_NAMES:
            raise ValueError(f"{path}:{line_number}: classe inesperada {class_id}")
        classes.add(class_id)
    return classes


def _prediction_scores(path: Path) -> dict[int, float]:
    scores = {0: 0.0, 1: 0.0}
    if not path.is_file():
        return scores
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(
                f"{path}:{line_number}: execute test.py com --save-txt --save-conf"
            )
        class_id = int(parts[0])
        if class_id in scores:
            scores[class_id] = max(scores[class_id], float(parts[5]))
    return scores


def collect_samples(dataset_root: Path, split: str, predictions: Path):
    images_dir = dataset_root / split / "images"
    labels_dir = dataset_root / split / "labels"
    images = sorted(path for path in images_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"Nenhuma imagem encontrada em {images_dir}")

    stems: dict[str, Path] = {}
    samples = []
    for image in images:
        relative = image.relative_to(images_dir)
        label = labels_dir / relative.with_suffix(".txt")
        if not label.is_file():
            raise ValueError(f"Rótulo ausente: {label}")
        if image.stem in stems:
            raise ValueError(
                f"IDs repetidos não podem ser associados às predições: {stems[image.stem]} e {image}"
            )
        stems[image.stem] = image
        classes = _classes_from_label(label)
        scores = _prediction_scores(predictions / f"{image.stem}.txt")
        samples.append(
            {
                "image": relative.as_posix(),
                "target_0": int(0 in classes),
                "target_1": int(1 in classes),
                "score_0": scores[0],
                "score_1": scores[1],
            }
        )
    return samples


def evaluate(samples, thresholds: dict[str, float] | None = None):
    results = {}
    for class_id, class_name in CLASS_NAMES.items():
        targets = [int(sample[f"target_{class_id}"]) for sample in samples]
        scores = [float(sample[f"score_{class_id}"]) for sample in samples]
        if thresholds is None:
            result = select_f1_threshold(targets, scores)
        else:
            result = metrics_at_threshold(targets, scores, float(thresholds[class_name]))
        results[class_name] = asdict(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--thresholds",
        type=Path,
        help="JSON de métricas da validação. Obrigatório para --split test.",
    )
    args = parser.parse_args()
    if args.split == "test" and not args.thresholds:
        parser.error("O teste exige --thresholds escolhidos na validação")

    thresholds = None
    if args.thresholds:
        validation = json.loads(args.thresholds.read_text(encoding="utf-8"))
        thresholds = {
            class_name: float(validation["metrics"][class_name]["threshold"])
            for class_name in CLASS_NAMES.values()
        }

    samples = collect_samples(args.dataset_root.resolve(), args.split, args.predictions.resolve())
    metrics = evaluate(samples, thresholds)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "split": args.split,
        "dataset_root": str(args.dataset_root.resolve()),
        "predictions": str(args.predictions.resolve()),
        "images": len(samples),
        "threshold_source": str(args.thresholds.resolve()) if args.thresholds else "selected_on_this_split",
        "metrics": metrics,
    }
    report_path = output / f"image_level_{args.split}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with (output / f"image_level_{args.split}.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=samples[0].keys())
        writer.writeheader()
        writer.writerows(samples)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Relatório:", report_path)


if __name__ == "__main__":
    main()
