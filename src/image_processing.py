"""Normalização, anotação e exportação dos resultados da aplicação."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .domain import Detection, PredictionResult

COLORS = {0: "#f59e0b", 1: "#ef4444"}
TABLE_HEADERS = ["Classe", "Confiança", "x1", "y1", "x2", "y2"]


def normalize_image(image: Image.Image) -> Image.Image:
    """Corrige orientação EXIF e converte qualquer modo suportado para RGB."""
    if not isinstance(image, Image.Image):
        raise TypeError("Envie uma imagem JPG ou PNG válida.")
    return ImageOps.exif_transpose(image).convert("RGB")


def annotate_image(image: Image.Image, detections: Iterable[Detection]) -> Image.Image:
    annotated = normalize_image(image).copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    for detection in detections:
        color = COLORS.get(detection.class_id, "#2563eb")
        box = (detection.x1, detection.y1, detection.x2, detection.y2)
        draw.rectangle(box, outline=color, width=4)
        label = f"{detection.class_name} {detection.confidence:.1%}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        label_width = right - left + 12
        label_height = bottom - top + 8
        label_y = max(0, detection.y1 - label_height)
        draw.rectangle(
            (detection.x1, label_y, detection.x1 + label_width, label_y + label_height),
            fill=color,
        )
        draw.text((detection.x1 + 6, label_y + 4), label, fill="white", font=font)

    return annotated


def table_rows(detections: Iterable[Detection]) -> list[list[object]]:
    return [detection.as_table_row() for detection in detections]


def write_csv(
    target: Path,
    result: PredictionResult,
    source_name: str = "imagem_enviada",
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arquivo",
        "detectado",
        "classe",
        "confianca",
        "x1",
        "y1",
        "x2",
        "y2",
        "limiar",
        "latencia_ms",
        "dispositivo",
    ]
    with target.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        if not result.detections:
            writer.writerow(
                {
                    "arquivo": source_name,
                    "detectado": False,
                    "limiar": f"{result.threshold:.2f}",
                    "latencia_ms": f"{result.latency_ms:.2f}",
                    "dispositivo": result.device,
                }
            )
        for detection in result.detections:
            writer.writerow(
                {
                    "arquivo": source_name,
                    "detectado": True,
                    "classe": detection.class_name,
                    "confianca": f"{detection.confidence:.6f}",
                    "x1": detection.x1,
                    "y1": detection.y1,
                    "x2": detection.x2,
                    "y2": detection.y2,
                    "limiar": f"{result.threshold:.2f}",
                    "latencia_ms": f"{result.latency_ms:.2f}",
                    "dispositivo": result.device,
                }
            )
    return target
