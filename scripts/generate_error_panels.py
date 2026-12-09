"""Gera seis painéis visuais de acertos e erros a partir da avaliação E3."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

CLASS_NAMES = {0: "fumaça", 1: "fogo"}
COLORS = {"ground_truth": "#22c55e", "prediction": "#ef4444"}


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


@dataclass(frozen=True)
class PanelCategory:
    case: str
    class_id: int
    filename: str
    title: str


CATEGORIES = (
    PanelCategory("true_positive", 0, "01_acerto_fumaca.png", "Acertos — fumaça"),
    PanelCategory("true_positive", 1, "02_acerto_fogo.png", "Acertos — fogo"),
    PanelCategory("false_positive", 0, "03_falso_positivo_fumaca.png", "Falsos positivos — fumaça"),
    PanelCategory("false_positive", 1, "04_falso_positivo_fogo.png", "Falsos positivos — fogo"),
    PanelCategory("false_negative", 0, "05_falso_negativo_fumaca.png", "Falsos negativos — fumaça"),
    PanelCategory("false_negative", 1, "06_falso_negativo_fogo.png", "Falsos negativos — fogo"),
)


def classify_case(target: int, score: float, threshold: float) -> str:
    predicted = score >= threshold
    if target and predicted:
        return "true_positive"
    if not target and predicted:
        return "false_positive"
    if target and not predicted:
        return "false_negative"
    return "true_negative"


def _read_boxes(path: Path, *, prediction: bool) -> list[tuple[int, float, float, float, float, float | None]]:
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        minimum = 6 if prediction else 5
        if len(parts) < minimum:
            continue
        class_id = int(parts[0])
        confidence = float(parts[5]) if prediction else None
        boxes.append((class_id, *(float(value) for value in parts[1:5]), confidence))
    return boxes


def _draw_boxes(
    image: Image.Image,
    boxes,
    *,
    prediction: bool,
    selected_class: int | None = None,
    threshold: float | None = None,
) -> None:
    draw = ImageDraw.Draw(image)
    width, height = image.size
    color = COLORS["prediction" if prediction else "ground_truth"]
    prefix = "PRED" if prediction else "GT"
    font = _font(max(12, min(20, width // 45)))
    for class_id, cx, cy, box_width, box_height, confidence in boxes:
        if selected_class is not None and class_id != selected_class:
            continue
        if threshold is not None and (confidence is None or confidence < threshold):
            continue
        x1 = int((cx - box_width / 2) * width)
        y1 = int((cy - box_height / 2) * height)
        x2 = int((cx + box_width / 2) * width)
        y2 = int((cy + box_height / 2) * height)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, width // 300))
        label = f"{prefix} {CLASS_NAMES.get(class_id, class_id)}"
        if confidence is not None:
            label += f" {confidence:.2f}"
        text_box = draw.textbbox((0, 0), label, font=font)
        label_width = text_box[2] - text_box[0] + 6
        label_height = text_box[3] - text_box[1] + 6
        label_y = max(0, y1 - label_height)
        draw.rectangle((x1, label_y, min(width, x1 + label_width), y1), fill=color)
        draw.text((x1 + 3, label_y + 2), label, fill="white", font=font)


def _card(
    image_path: Path,
    label_path: Path,
    prediction_path: Path,
    caption: str,
    class_id: int,
    threshold: float,
    card_size: tuple[int, int] = (600, 420),
) -> Image.Image:
    source = Image.open(image_path).convert("RGB")
    _draw_boxes(source, _read_boxes(label_path, prediction=False), prediction=False)
    _draw_boxes(
        source,
        _read_boxes(prediction_path, prediction=True),
        prediction=True,
        selected_class=class_id,
        threshold=threshold,
    )
    image_area = ImageOps.contain(source, (card_size[0], card_size[1] - 54))
    card = Image.new("RGB", card_size, "#111827")
    card.paste(image_area, ((card_size[0] - image_area.width) // 2, 0))
    draw = ImageDraw.Draw(card)
    caption_font = _font(15)
    draw.text((10, card_size[1] - 46), caption, fill="white", font=caption_font)
    draw.text(
        (10, card_size[1] - 25),
        "GT=verde | predição válida=vermelho",
        fill="#cbd5e1",
        font=caption_font,
    )
    return card


def _select(rows: list[dict[str, str]], category: PanelCategory, threshold: float, count: int):
    target_key = f"target_{category.class_id}"
    score_key = f"score_{category.class_id}"
    candidates = [
        row
        for row in rows
        if classify_case(int(row[target_key]), float(row[score_key]), threshold)
        == category.case
    ]
    reverse = category.case != "false_negative"
    return sorted(candidates, key=lambda row: float(row[score_key]), reverse=reverse)[:count]


def generate(args: argparse.Namespace) -> list[dict[str, object]]:
    required_paths = (
        args.metrics_csv,
        args.validation_report,
        args.predictions,
        args.dataset_root / args.split / "images",
        args.dataset_root / args.split / "labels",
    )
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise SystemExit("Caminhos obrigatórios ausentes:\n- " + "\n- ".join(missing))

    report = json.loads(args.validation_report.read_text(encoding="utf-8"))
    thresholds = {
        class_id: float(report["metrics"][class_name]["threshold"])
        for class_id, class_name in CLASS_NAMES.items()
    }
    with args.metrics_csv.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise SystemExit(f"CSV sem amostras: {args.metrics_csv}")

    images_dir = args.dataset_root / args.split / "images"
    labels_dir = args.dataset_root / args.split / "labels"
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    for category in CATEGORIES:
        threshold = thresholds[category.class_id]
        selected = _select(rows, category, threshold, args.examples_per_panel)
        if not selected:
            print(f"Sem exemplos para {category.title}")
            continue
        cards = []
        for row in selected:
            relative = Path(row["image"])
            score = float(row[f"score_{category.class_id}"])
            cards.append(
                _card(
                    images_dir / relative,
                    labels_dir / relative.with_suffix(".txt"),
                    args.predictions / f"{relative.stem}.txt",
                    f"{relative.name} | escore={score:.3f} | limiar={threshold:.3f}",
                    category.class_id,
                    threshold,
                )
            )
            manifest.append(
                {
                    "panel": category.filename,
                    "case": category.case,
                    "class": CLASS_NAMES[category.class_id],
                    "image": relative.as_posix(),
                    "score": score,
                    "threshold": threshold,
                }
            )

        panel = Image.new("RGB", (1200, 890), "#030712")
        draw = ImageDraw.Draw(panel)
        draw.text((20, 10), category.title, fill="white", font=_font(28))
        positions = ((0, 50), (600, 50), (0, 470), (600, 470))
        for card, position in zip(cards, positions, strict=False):
            panel.paste(card, position)
        panel.save(args.output / category.filename, format="PNG")
        print("Painel:", args.output / category.filename)

    (args.output / "panels_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples-per-panel", type=int, default=4, choices=range(1, 5))
    return parser.parse_args()


if __name__ == "__main__":
    generate(parse_args())
