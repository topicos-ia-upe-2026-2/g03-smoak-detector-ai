"""Tipos compartilhados pela aplicação de inferência."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    def as_table_row(self) -> list[object]:
        return [
            self.class_name,
            round(self.confidence, 4),
            self.x1,
            self.y1,
            self.x2,
            self.y2,
        ]


@dataclass(frozen=True, slots=True)
class PredictionResult:
    detections: tuple[Detection, ...]
    latency_ms: float
    device: str
    threshold: float
