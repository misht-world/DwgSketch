"""Понимание сцены: семантическая сегментация (OneFormer ADE20K, MIT) и глубина (Depth Anything V2 Small, Apache-2.0).
Модели грузятся по очереди и выгружаются из VRAM после использования (SPEC §8)."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEG_MODEL = "shi-labs/oneformer_ade20k_swin_large"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
FACADE_MODEL = "Xpitfire/segformer-finetuned-segments-cmp-facade"  # веса MIT; обучена на CMP Facade (проверить лицензию датасета)
# Классы CMP Facade
F_BACKGROUND, F_FACADE, F_WINDOW, F_DOOR, F_CORNICE, F_SILL, F_BALCONY, F_BLIND, F_MOLDING, F_DECO, F_PILLAR, F_SHOP = range(1, 13)

# Группы классов для правил рисования: растения и покрытия различаются, чтобы каждое рисовалось своим приёмом
(SKY, BUILDING, GLASS, TREE, SHRUB, GRASS, EARTH, PAVED, ROCK, WATER, PERSON, VEHICLE, OTHER) = range(13)
GROUP_NAMES = ["sky", "building", "glass", "tree", "shrub", "grass", "earth", "paved", "rock", "water", "person",
               "vehicle", "other"]
VEG_IDS = (TREE, SHRUB)
GROUND_IDS = (GRASS, EARTH, PAVED, ROCK)

_NAMES = {
    SKY: {"sky"},
    BUILDING: {"building", "house", "skyscraper", "wall", "tower", "hovel", "column", "pole", "roof"},
    GLASS: {"windowpane", "window", "door", "screen door", "glass"},
    TREE: {"tree", "palm"},
    SHRUB: {"plant", "flower", "bush", "pot", "vegetation"},
    GRASS: {"grass", "field"},
    EARTH: {"earth", "ground", "sand", "gravel", "dirt track", "land", "hill", "mountain"},
    PAVED: {"road", "route", "sidewalk", "pavement", "path", "floor", "runway", "stairs", "stairway"},
    ROCK: {"rock", "stone"},
    WATER: {"water", "sea", "river", "lake", "swimming pool", "pool", "waterfall", "fountain"},
    PERSON: {"person", "individual", "someone", "somebody", "mortal", "soul"},
    VEHICLE: {"car", "auto", "automobile", "bus", "truck", "van", "bicycle", "boat", "ship", "airplane"},
}


def models_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    d = Path(base) / "DwgSketch" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_path(repo: str) -> str:
    r"""Путь к модели в %LOCALAPPDATA%\DwgSketch\models\<имя>. Если модель уже скачана — сеть не трогаем
    (проверка Hugging Face при плохой сети зависает); иначе скачиваем один раз."""
    from huggingface_hub import snapshot_download

    target = models_dir() / repo.replace("/", "__")
    marker = target / ".dwgsketch_complete"
    if marker.exists() or any(target.glob("*.safetensors")) or any(target.glob("*.bin")):
        return str(target)
    path = snapshot_download(repo, local_dir=str(target), ignore_patterns=["*.pth", "*.msgpack", "*.h5", "*.onnx"])
    if any(target.glob("*.safetensors")) or any(target.glob("*.bin")):
        marker.write_text("ok", encoding="utf-8")
    return path


def pick_device(override: str | None = None) -> str:
    import torch

    want = override or os.environ.get("DWGSKETCH_DEVICE") or "auto"
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return want


@dataclass
class Scene:
    groups: np.ndarray   # uint8 HxW, значения — константы групп
    depth: np.ndarray    # float32 HxW, 0 — далеко, 1 — близко
    regions: np.ndarray | None = None  # int32 HxW: области SAM (0 — небо)
    facade: np.ndarray | None = None  # uint8 HxW, классы CMP Facade (0 — вне здания)
    glass: np.ndarray | None = None  # bool HxW: остекление (Grounding DINO + SAM)


def _release() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _group_lut(id2label: dict) -> np.ndarray:
    lut = np.full(max(int(k) for k in id2label) + 1, OTHER, np.uint8)
    for k, label in id2label.items():
        names = {n.strip().lower() for n in str(label).split(",")}
        for g, group in _NAMES.items():
            if names & group:
                lut[int(k)] = g
                break
    return lut


def segment(rgb: np.ndarray, device: str) -> np.ndarray:
    """rgb uint8 HxWx3 -> карта групп uint8 HxW."""
    import torch
    from PIL import Image
    from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

    proc = OneFormerProcessor.from_pretrained(model_path(SEG_MODEL))
    model = OneFormerForUniversalSegmentation.from_pretrained(model_path(SEG_MODEL)).to(device).eval()
    try:
        h, w = rgb.shape[:2]
        inputs = proc(images=Image.fromarray(rgb), task_inputs=["semantic"], return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
        seg = proc.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].cpu().numpy()
        return _group_lut(model.config.id2label)[seg]
    finally:
        del model
        _release()


def depth(rgb: np.ndarray, device: str) -> np.ndarray:
    """rgb uint8 -> относительная глубина 0..1 (1 — ближе)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    proc = AutoImageProcessor.from_pretrained(model_path(DEPTH_MODEL))
    model = AutoModelForDepthEstimation.from_pretrained(model_path(DEPTH_MODEL)).to(device).eval()
    try:
        h, w = rgb.shape[:2]
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            pred = model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False)
        d = pred[0, 0].float().cpu().numpy()
        lo, hi = np.percentile(d, [2, 98])
        return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    finally:
        del model
        _release()


def facade(rgb: np.ndarray, groups: np.ndarray, device: str) -> np.ndarray | None:
    """Элементы фасада (окна, двери, карнизы, балконы…) по вырезке со зданием. 0 — вне здания."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    bm = np.isin(groups, [BUILDING, GLASS])
    ys, xs = np.nonzero(bm)
    if len(xs) < 400:
        return None
    h, w = bm.shape
    m = int(0.03 * max(h, w))
    x0, x1 = max(0, xs.min() - m), min(w, xs.max() + m)
    y0, y1 = max(0, ys.min() - m), min(h, ys.max() + m)
    crop = rgb[y0:y1, x0:x1]
    proc = AutoImageProcessor.from_pretrained(model_path(FACADE_MODEL))
    model = SegformerForSemanticSegmentation.from_pretrained(model_path(FACADE_MODEL)).to(device).eval()
    try:
        inputs = proc(images=Image.fromarray(crop), return_tensors="pt", size={"height": 768, "width": 768})
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        logits = torch.nn.functional.interpolate(logits, size=crop.shape[:2], mode="bilinear", align_corners=False)
        lab = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        out = np.zeros((h, w), np.uint8)
        out[y0:y1, x0:x1] = lab
        out[~bm] = 0
        return out
    finally:
        del model
        _release()


SAM_LIMIT_S = 150.0
GLASS_LIMIT_S = 60.0
STUCK = False  # необязательный этап не уложился во время и брошен (процесс надо завершать жёстко)


def log(msg: str) -> None:
    r"""Журнал этапов: %LOCALAPPDATA%\DwgSketch\engine.log (по нему видно, где долго или завис)."""
    import time

    try:
        with open(models_dir().parent / "engine.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    except OSError:
        pass


def setting(key: str, default=None):
    """Значение из %APPDATA%\\DwgSketch\\settings.json (читает и плагин)."""
    import json

    try:
        with open(Path(os.environ.get("APPDATA", "")) / "DwgSketch" / "settings.json", encoding="utf-8-sig") as f:
            return json.load(f).get(key, default)
    except (OSError, ValueError):
        return default


def run_limited(fn, seconds: float, name: str):
    """Выполняет необязательный этап с лимитом времени. Не уложился — None (этап пропущен, рисунок строится без него)."""
    import threading
    import time

    global STUCK
    box: dict = {}

    def work() -> None:
        try:
            box["v"] = fn()
        except Exception as e:  # noqa: BLE001
            box["e"] = e

    t0 = time.time()
    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(seconds)
    if th.is_alive():
        STUCK = True
        log(f"{name}: превышен лимит {seconds:.0f} с — этап пропущен")
        return None
    if "e" in box:
        log(f"{name}: ошибка {box['e']}")
        raise box["e"]
    log(f"{name}: {time.time() - t0:.1f} с")
    return box.get("v")


def analyze(rgb: np.ndarray, device: str | None = None, progress=None) -> Scene:
    dev = pick_device(device)
    if progress:
        progress(15, "сегментация")
    log(f"--- запуск, устройство {dev}, кадр {rgb.shape[1]}x{rgb.shape[0]}")
    import time as _t

    _t0 = _t.time()
    groups = segment(rgb, dev)
    log(f"сегментация: {_t.time() - _t0:.1f} с")
    if progress:
        progress(30, "глубина")
    _t0 = _t.time()
    dep = depth(rgb, dev)
    log(f"глубина: {_t.time() - _t0:.1f} с")
    reg = None
    if os.environ.get("DWGSKETCH_REGIONS") != "0" and setting("regions", True) is not False:
        try:
            if progress:
                progress(36, "области (SAM)")
            from .regions import segment_regions

            reg = run_limited(lambda: segment_regions(rgb, groups, dev), SAM_LIMIT_S, "области SAM")
        except Exception as e:  # необязательный шаг
            import warnings

            warnings.warn(f"Нарезка на области недоступна: {e}", stacklevel=2)
    gl = None
    if reg is not None and os.environ.get("DWGSKETCH_GLASS") != "0":
        try:
            if progress:
                progress(40, "стекло")
            from .glass import glass_mask

            gl = run_limited(lambda: glass_mask(rgb, groups, reg, dev), GLASS_LIMIT_S, "стекло")
        except Exception as e:  # необязательный шаг
            import warnings

            warnings.warn(f"Поиск остекления недоступен: {e}", stacklevel=2)
    fac = None
    try:
        if os.environ.get("DWGSKETCH_FACADE") != "1":  # экспериментально: на современных рендерах работает плохо
            return Scene(groups=groups, depth=dep, regions=reg, glass=gl)
        if progress:
            progress(38, "элементы фасада")
        fac = facade(rgb, groups, dev)
    except Exception as e:  # модель фасада необязательна
        import warnings

        warnings.warn(f"Элементы фасада недоступны: {e}", stacklevel=2)
    return Scene(groups=groups, depth=dep, regions=reg, facade=fac, glass=gl)


def setup() -> None:
    """Скачивает веса заранее (команда `setup`)."""
    from transformers import (
        AutoImageProcessor,
        AutoModelForDepthEstimation,
        OneFormerForUniversalSegmentation,
        OneFormerProcessor,
        SegformerForSemanticSegmentation,
    )

    OneFormerProcessor.from_pretrained(model_path(SEG_MODEL))
    OneFormerForUniversalSegmentation.from_pretrained(model_path(SEG_MODEL))
    AutoImageProcessor.from_pretrained(model_path(DEPTH_MODEL))
    AutoModelForDepthEstimation.from_pretrained(model_path(DEPTH_MODEL))
    AutoImageProcessor.from_pretrained(model_path(FACADE_MODEL))
    SegformerForSemanticSegmentation.from_pretrained(model_path(FACADE_MODEL))
    model_path("facebook/sam2.1-hiera-small")
    model_path("IDEA-Research/grounding-dino-base")
