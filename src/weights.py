"""Download e validação dos checkpoints públicos do projeto."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "weights" / "weights_manifest.json"


class WeightDownloadError(RuntimeError):
    """Falha segura ao obter ou validar um checkpoint."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WeightDownloadError(f"Manifesto de pesos inválido ou ausente: {path}") from exc
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("models"), dict):
        raise WeightDownloadError(f"Formato inesperado no manifesto: {path}")
    return manifest


def _model_entry(manifest: dict[str, Any], model_name: str) -> dict[str, Any]:
    try:
        entry = manifest["models"][model_name]
    except KeyError as exc:
        available = ", ".join(sorted(manifest["models"]))
        raise WeightDownloadError(
            f"Modelo '{model_name}' não existe no manifesto. Disponíveis: {available}"
        ) from exc
    required = {"file_id", "destination", "size_bytes", "sha256", "view_url"}
    missing = sorted(required - set(entry))
    if missing:
        raise WeightDownloadError(
            f"Campos ausentes para {model_name}: {', '.join(missing)}"
        )
    expected_hash = str(entry["sha256"]).lower()
    if len(expected_hash) != 64 or any(char not in "0123456789abcdef" for char in expected_hash):
        raise WeightDownloadError(f"SHA-256 inválido para {model_name}")
    return entry


def is_valid_checkpoint(path: Path, expected_size: int, expected_hash: str) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == expected_size
        and sha256(path) == expected_hash.lower()
    )


def _download_from_drive(file_id: str, target: Path) -> None:
    try:
        import gdown
    except ImportError as exc:
        raise WeightDownloadError(
            "A dependência gdown não está instalada. Execute: "
            "python -m pip install -r requirements-app.txt"
        ) from exc

    url = f"https://drive.google.com/uc?id={file_id}"
    try:
        result = gdown.download(url=url, output=str(target), quiet=False, fuzzy=True)
    except Exception as exc:
        raise WeightDownloadError(
            "Falha ao baixar do Google Drive. Verifique a conexão e confirme que o "
            "checkpoint está compartilhado como 'Qualquer pessoa com o link — Leitor'. "
            f"Detalhe: {exc}"
        ) from exc
    if not result or not target.is_file():
        raise WeightDownloadError(
            "Download não concluído. Confirme a permissão pública do arquivo no Google Drive."
        )


def ensure_model(
    model_name: str = "modelo_a",
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    project_root: Path = ROOT,
    downloader: Callable[[str, Path], None] | None = None,
) -> Path:
    """Garante que o modelo existe e corresponde ao manifesto.

    Um arquivo existente e íntegro não é baixado novamente. Um download passa
    por tamanho e SHA-256 antes de substituir o destino definitivo.
    """

    manifest = load_manifest(manifest_path)
    entry = _model_entry(manifest, model_name)
    destination = (project_root / str(entry["destination"])).resolve()
    expected_size = int(entry["size_bytes"])
    expected_hash = str(entry["sha256"]).lower()

    if is_valid_checkpoint(destination, expected_size, expected_hash):
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    temporary.unlink(missing_ok=True)
    download = downloader or _download_from_drive

    try:
        download(str(entry["file_id"]), temporary)
        if not temporary.is_file():
            raise WeightDownloadError("O download não produziu um arquivo local.")
        actual_size = temporary.stat().st_size
        actual_hash = sha256(temporary)
        if actual_size != expected_size or actual_hash != expected_hash:
            raise WeightDownloadError(
                f"Integridade inválida para {model_name}: tamanho {actual_size} "
                f"(esperado {expected_size}), SHA-256 {actual_hash} "
                f"(esperado {expected_hash})."
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
        for sidecar in destination.parent.glob(f"{temporary.name}*.part"):
            sidecar.unlink(missing_ok=True)

    return destination
