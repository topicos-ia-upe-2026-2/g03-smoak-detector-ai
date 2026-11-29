"""Regras de alerta orientadas à revisão humana."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from html import escape

from .domain import Detection


@dataclass(frozen=True, slots=True)
class Alert:
    level: str
    title: str
    message: str
    color: str

    def to_html(self) -> str:
        return (
            f'<div class="alert-card" style="border-left-color:{escape(self.color)}">'
            f'<strong>{escape(self.title)}</strong>'
            f'<span>{escape(self.message)}</span>'
            "</div>"
        )


def classify_alert(detections: Iterable[Detection]) -> Alert:
    classes = {detection.class_id for detection in detections}
    has_smoke = 0 in classes
    has_fire = 1 in classes

    if has_smoke and has_fire:
        return Alert(
            "elevado",
            "Possíveis sinais de fogo e fumaça",
            "Revisão humana prioritária recomendada.",
            "#b91c1c",
        )
    if has_fire:
        return Alert(
            "alto",
            "Possível foco de fogo",
            "Revise a imagem antes de qualquer encaminhamento.",
            "#dc2626",
        )
    if has_smoke:
        return Alert(
            "atenção",
            "Possível fumaça",
            "Revise a imagem para confirmar ou descartar o indício.",
            "#d97706",
        )
    return Alert(
        "normal",
        "Nenhum indício visual detectado",
        "O resultado não elimina a necessidade de acompanhamento humano.",
        "#15803d",
    )
