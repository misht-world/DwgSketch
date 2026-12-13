"""Движок DwgSketch: превращает растр в набор полилиний (result.json)."""

ENGINE_VERSION = "0.1.0"
SCHEMA_VERSION = 1


def _offline_if_models_ready() -> None:
    """Все нужные модели уже скачаны — к Hugging Face не обращаемся (при плохой сети проверка метаданных висит).
    Должно выполниться до первого импорта transformers/huggingface_hub."""
    import os
    from pathlib import Path

    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DwgSketch" / "models"
    need = ("shi-labs__oneformer_ade20k_swin_large", "depth-anything__Depth-Anything-V2-Small-hf",
            "facebook__sam2.1-hiera-small", "IDEA-Research__grounding-dino-base")
    if all((base / n / ".dwgsketch_complete").exists() for n in need):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


_offline_if_models_ready()
