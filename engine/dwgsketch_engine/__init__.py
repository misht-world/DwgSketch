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
    def ready(d: Path) -> bool:  # метка или готовые веса в папке (метка не нужна, если модель скачана раньше)
        return (d / ".dwgsketch_complete").exists() or any(d.glob("*.safetensors")) or any(d.glob("*.bin"))

    if all(ready(base / n) for n in need):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


_offline_if_models_ready()
