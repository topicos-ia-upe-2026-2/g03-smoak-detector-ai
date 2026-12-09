"""Interface web local do Smoak Detector AI."""

# ruff: noqa: I001 -- a telemetria precisa ser desativada antes do import.

from __future__ import annotations

import atexit
import html
import logging
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

# Evita que a inicialização local dependa da telemetria do Gradio.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from PIL import Image

from src.alert_service import classify_alert
from src.detector import DetectorSetupError, YoloV7Detector
from src.image_processing import TABLE_HEADERS, annotate_image, table_rows, write_csv
from src.weights import WeightDownloadError, ensure_model


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "smoak_detector_best.pt"
YOLOV7 = ROOT / "third_party" / "yolov7"
EXAMPLES_DIR = ROOT / "examples"
EXAMPLE_IMAGES = (
    EXAMPLES_DIR / "fire_smoke_cc0.jpg",
    EXAMPLES_DIR / "forest_fire_cc0.png",
    EXAMPLES_DIR / "distant_smoke_cc0.jpg",
    EXAMPLES_DIR / "forest_fog_public_domain.jpg",
)
SESSION_DIR = Path(tempfile.mkdtemp(prefix="smoak-detector-"))
atexit.register(lambda: shutil.rmtree(SESSION_DIR, ignore_errors=True))
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_detector() -> YoloV7Detector:
    try:
        verified_weights = ensure_model("modelo_a")
    except WeightDownloadError as exc:
        raise DetectorSetupError(str(exc)) from exc
    return YoloV7Detector(verified_weights, YOLOV7)


def error_alert(message: str) -> str:
    return (
        '<div class="alert-card" style="border-left-color:#b91c1c">'
        "<strong>Não foi possível analisar a imagem</strong>"
        f"<span>{html.escape(message)}</span></div>"
    )


def analyze_image(image: Image.Image | None, threshold: float):
    if image is None:
        return (
            None,
            error_alert("Envie uma imagem JPG ou PNG antes de iniciar."),
            [],
            "**Aguardando uma imagem válida.**",
            None,
            None,
        )

    try:
        detector = get_detector()
        result = detector.predict(image, float(threshold))
        annotated = annotate_image(image, result.detections)
        image_path = SESSION_DIR / "resultado_anotado.png"
        csv_path = SESSION_DIR / "deteccoes.csv"
        annotated.save(image_path, format="PNG")
        write_csv(csv_path, result)
        alert = classify_alert(result.detections)
        metrics = (
            f"**Tempo de inferência:** {result.latency_ms:.1f} ms  \n"
            f"**Dispositivo:** {result.device}  \n"
            f"**Limiar:** {result.threshold:.2f}  \n"
            f"**Detecções:** {len(result.detections)}"
        )
        return (
            annotated,
            alert.to_html(),
            table_rows(result.detections),
            metrics,
            str(image_path),
            str(csv_path),
        )
    except (DetectorSetupError, ValueError, TypeError) as exc:
        return None, error_alert(str(exc)), [], "**Análise não executada.**", None, None
    except RuntimeError as exc:
        message = str(exc)
        if "out of memory" in message.lower():
            message = "Memória de GPU insuficiente. Feche outros programas ou use a execução em CPU."
        return None, error_alert(message), [], "**Análise não executada.**", None, None
    except Exception:
        LOGGER.exception("Erro inesperado durante a análise")
        return (
            None,
            error_alert("Ocorreu um erro inesperado. Consulte o terminal para o diagnóstico."),
            [],
            "**Análise não executada.**",
            None,
            None,
        )


CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto;}
.hero {text-align:center; margin-bottom: 1rem;}
.hero h1 {margin-bottom:.25rem;}
.hero p {color:#64748b;}
.notice {padding:.75rem 1rem; border-radius:.75rem; background:#fff7ed; border:1px solid #fed7aa; color:#1e293b;}
.alert-card {display:flex; flex-direction:column; gap:.3rem; padding:1rem; border-left:6px solid; border-radius:.6rem; background:#f8fafc; color:#1e293b;}
.alert-card strong {font-size:1.05rem;}
.alert-card span {color:#475569;}
.footer-note {font-size:.9rem; color:#64748b; text-align:center;}
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Smoak Detector AI", css=CSS) as demo:
        gr.HTML(
            '<div class="hero"><h1>Smoak Detector AI</h1>'
            "<p>Detecção experimental de indícios visuais de fumaça e fogo</p></div>"
        )
        gr.HTML(
            '<div class="notice"><strong>Protótipo acadêmico.</strong> '
            "O resultado deve ser revisado por uma pessoa e não substitui sensores, "
            "equipes de emergência ou protocolos de segurança.</div>"
        )

        with gr.Row(equal_height=True):
            with gr.Column():
                input_image = gr.Image(
                    label="Imagem de entrada",
                    type="pil",
                    image_mode="RGB",
                    sources=["upload"],
                )
                threshold = gr.Slider(
                    minimum=0.10,
                    maximum=0.90,
                    value=0.25,
                    step=0.05,
                    label="Limiar de confiança",
                )
                analyze_button = gr.Button("Analisar imagem", variant="primary")
                gr.Examples(
                    examples=[[str(path), 0.25] for path in EXAMPLE_IMAGES],
                    inputs=[input_image, threshold],
                    label="Exemplos com licença verificada",
                )
            with gr.Column():
                output_image = gr.Image(label="Resultado anotado", interactive=False)
                alert_output = gr.HTML(
                    '<div class="alert-card" style="border-left-color:#64748b">'
                    "<strong>Aguardando análise</strong>"
                    "<span>Envie uma imagem e clique em Analisar imagem.</span></div>"
                )
                metrics_output = gr.Markdown("**Nenhuma análise executada.**")

        detections_table = gr.Dataframe(
            headers=TABLE_HEADERS,
            datatype=["str", "number", "number", "number", "number", "number"],
            label="Detecções",
            interactive=False,
            wrap=True,
        )
        with gr.Row():
            image_download = gr.DownloadButton("Baixar imagem anotada")
            csv_download = gr.DownloadButton("Baixar CSV")

        gr.HTML(
            '<p class="footer-note">Nenhum histórico é mantido. Os arquivos de download '
            "são temporários e substituídos na próxima análise.</p>"
        )

        outputs = [
            output_image,
            alert_output,
            detections_table,
            metrics_output,
            image_download,
            csv_download,
        ]
        analyze_button.click(
            analyze_image,
            inputs=[input_image, threshold],
            outputs=outputs,
            show_progress="full",
        )
        gr.ClearButton(
            [input_image, output_image, detections_table, image_download, csv_download],
            value="Limpar",
        )
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        ensure_model("modelo_a")
    except WeightDownloadError as exc:
        raise SystemExit(f"Não foi possível preparar o checkpoint: {exc}") from exc
    application = build_app()
    application.queue(default_concurrency_limit=1, max_size=4)
    application.launch(inbrowser=True, show_error=True)
