"""Adaptador de inferência para o checkpoint YOLOv7 do projeto."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .domain import Detection, PredictionResult
from .image_processing import normalize_image

CLASS_NAMES = {0: "fumaça", 1: "fogo"}


class DetectorSetupError(RuntimeError):
    """Erro de instalação ou configuração apresentado na interface."""


def _install_numpy_legacy_aliases() -> None:
    aliases = {
        "bool": bool,
        "complex": complex,
        "float": float,
        "int": int,
        "object": object,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)
    if "trapz" not in np.__dict__ and "trapezoid" in np.__dict__:
        np.trapz = np.trapezoid


class YoloV7Detector:
    def __init__(
        self,
        weights_path: Path,
        yolov7_path: Path,
        image_size: int = 640,
        iou_threshold: float = 0.45,
    ) -> None:
        self.weights_path = weights_path.resolve()
        self.yolov7_path = yolov7_path.resolve()
        self.image_size = image_size
        self.iou_threshold = iou_threshold
        self._validate_paths()

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        _install_numpy_legacy_aliases()
        if str(self.yolov7_path) not in sys.path:
            sys.path.insert(0, str(self.yolov7_path))

        try:
            import torch
            from models.experimental import attempt_load
            from utils.datasets import letterbox
            from utils.general import check_img_size, non_max_suppression, scale_coords
            from utils.torch_utils import select_device
        except (ImportError, RuntimeError) as exc:
            raise DetectorSetupError(
                "Não foi possível importar o YOLOv7. Execute scripts/setup_yolov7.py "
                "e instale requirements-app.txt no ambiente da aplicação."
            ) from exc

        self.torch = torch
        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
        self.scale_coords = scale_coords
        requested_device = "0" if torch.cuda.is_available() else "cpu"
        self.device = select_device(requested_device)

        try:
            self.model = attempt_load(str(self.weights_path), map_location=self.device)
        except Exception as exc:
            raise DetectorSetupError(
                "O checkpoint não pôde ser carregado. Confirme se ele foi baixado por completo "
                "e se corresponde ao YOLOv7 usado no treinamento."
            ) from exc

        model_names = getattr(self.model.module if hasattr(self.model, "module") else self.model, "names", None)
        if model_names is not None and len(model_names) != 2:
            raise DetectorSetupError(
                f"O checkpoint deveria ter duas classes, mas informou {len(model_names)}."
            )

        stride = int(self.model.stride.max())
        self.image_size = int(check_img_size(self.image_size, s=stride))
        self.use_half = self.device.type != "cpu"
        if self.use_half:
            self.model.half()
        self.model.eval()
        self.device_label = (
            torch.cuda.get_device_name(0) if self.device.type != "cpu" else "CPU"
        )
        self._warm_up()

    def _validate_paths(self) -> None:
        if not self.weights_path.is_file():
            raise DetectorSetupError(
                f"Checkpoint ausente: {self.weights_path}. Baixe smoak_detector_best.pt "
                "e coloque-o na pasta weights."
            )
        if not (self.yolov7_path / "models" / "experimental.py").is_file():
            raise DetectorSetupError(
                f"YOLOv7 não encontrado em {self.yolov7_path}. "
                "Execute: python scripts/setup_yolov7.py"
            )

    def _warm_up(self) -> None:
        if self.device.type == "cpu":
            return
        sample = self.torch.zeros(1, 3, self.image_size, self.image_size).to(self.device)
        sample = sample.half() if self.use_half else sample.float()
        with self.torch.inference_mode():
            self.model(sample)

    def predict(self, image: Image.Image, confidence: float) -> PredictionResult:
        if not 0.10 <= confidence <= 0.90:
            raise ValueError("O limiar de confiança deve ficar entre 0,10 e 0,90.")

        rgb_image = normalize_image(image)
        original = np.asarray(rgb_image)
        processed = self.letterbox(original, self.image_size, stride=int(self.model.stride.max()))[0]
        processed = processed.transpose((2, 0, 1))
        processed = np.ascontiguousarray(processed)

        tensor = self.torch.from_numpy(processed).to(self.device)
        tensor = tensor.half() if self.use_half else tensor.float()
        tensor /= 255.0
        if tensor.ndimension() == 3:
            tensor = tensor.unsqueeze(0)

        if self.device.type != "cpu":
            self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            prediction = self.model(tensor, augment=False)[0]
            predictions = self.non_max_suppression(
                prediction,
                confidence,
                self.iou_threshold,
                classes=None,
                agnostic=False,
            )
        if self.device.type != "cpu":
            self.torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000

        detections: list[Detection] = []
        detected = predictions[0]
        if detected is not None and len(detected):
            # Tensores criados por torch.inference_mode() não aceitam alterações
            # in-place fora desse contexto nas versões recentes do PyTorch.
            detected = detected.clone()
            detected[:, :4] = self.scale_coords(
                tensor.shape[2:], detected[:, :4], original.shape
            ).round()
            for x1, y1, x2, y2, score, class_id in detected.tolist():
                numeric_class = int(class_id)
                detections.append(
                    Detection(
                        class_id=numeric_class,
                        class_name=CLASS_NAMES.get(numeric_class, f"classe {numeric_class}"),
                        confidence=float(score),
                        x1=int(x1),
                        y1=int(y1),
                        x2=int(x2),
                        y2=int(y2),
                    )
                )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        return PredictionResult(
            detections=tuple(detections),
            latency_ms=latency_ms,
            device=self.device_label,
            threshold=float(confidence),
        )
