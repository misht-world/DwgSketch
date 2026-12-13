"""Остекление: Grounding DINO (Apache-2.0) находит стекло и окна по тексту, области SAM дают маску.

Только стекло: материалы стен по тексту модель не находит (docs/models.md)."""

from __future__ import annotations

import numpy as np

from . import scene as sc

DINO_MODEL = "IDEA-Research/grounding-dino-base"
QUERY = "glass window. glass door. glass facade."
BOX_SCORE = 0.22      # окна и двери
FACADE_SCORE = 0.30   # «стеклянный фасад»
MAX_WINDOW_BOX = 0.04  # окно/дверь крупнее доли кадра — не окно
MID_BOX = 0.015  # доля кадра: рамка больше — проверяем цвет областей отдельно
WARM = 0.03     # средний (R−B) области: больше — тёплый материал, не стекло
INSIDE = 0.70   # доля области внутри рамки


def detect_boxes(rgb: np.ndarray, device: str) -> list[tuple[float, list[float], bool]]:
    """(оценка, рамка, это фасад). Окна и двери — порог 0,22, фасад — 0,30."""
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    path = sc.model_path(DINO_MODEL)
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(device).eval()
    try:
        pil = Image.fromarray(rgb)
        inp = proc(images=pil, text=QUERY, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.22, text_threshold=0.2, target_sizes=[pil.size[::-1]])[0]
        labels = res.get("text_labels", res.get("labels"))
        out = []
        for lab, s, b in zip(labels, res["scores"], res["boxes"], strict=True):
            facade = "facade" in str(lab)
            if float(s) >= (FACADE_SCORE if facade else BOX_SCORE):
                out.append((float(s), b.tolist(), facade))
        return out
    finally:
        del model
        sc._release()


def glass_mask(rgb: np.ndarray, groups: np.ndarray, regions: np.ndarray, device: str) -> np.ndarray:
    """bool HxW: области SAM, лежащие в рамках «стекло/окно» (внутри здания). Рабочее разрешение groups."""
    h, w = groups.shape
    boxes = sorted(detect_boxes(rgb, device), key=lambda d: (d[1][2] - d[1][0]) * (d[1][3] - d[1][1]))
    out = np.zeros((h, w), bool)
    if not boxes:
        return out
    sy, sx = h / rgb.shape[0], w / rgb.shape[1]
    wall = np.isin(groups, [sc.BUILDING, sc.GLASS, sc.OTHER])
    import cv2

    rgbs = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    warm = cv2.GaussianBlur(rgbs[..., 0] - rgbs[..., 2], (0, 0), 1.5)  # кладка, дерево, камень — тёплые; стекло — нейтральное/холодное
    mid_area = MID_BOX * h * w
    # окно/дверь: рамка плотно облегает проём — берём её саму (в пределах здания), области SAM могут быть шире
    for _s, (x0, y0, x1, y1), is_facade in boxes:
        if is_facade or (x1 - x0) * (y1 - y0) * sx * sy > MAX_WINDOW_BOX * h * w:
            continue
        ix0, ix1, iy0, iy1 = int(x0 * sx), int(np.ceil(x1 * sx)), int(y0 * sy), int(np.ceil(y1 * sy))
        out[iy0:iy1, ix0:ix1] |= wall[iy0:iy1, ix0:ix1]
    for r in range(1, int(regions.max()) + 1):
        m = (regions == r) & wall
        if m.sum() < 150:
            continue
        ys, xs = np.nonzero(m)
        for _s, (x0, y0, x1, y1), is_facade in boxes:
            if not is_facade and (x1 - x0) * (y1 - y0) * sx * sy > MAX_WINDOW_BOX * h * w:
                continue
            inside = ((xs >= x0 * sx) & (xs <= x1 * sx) & (ys >= y0 * sy) & (ys <= y1 * sy)).mean()
            if inside > INSIDE:
                # большая рамка «стеклянный фасад» захватывает и стену: берём области, похожие на стекло
                big = (x1 - x0) * (y1 - y0) * sx * sy > mid_area
                if not big or float(np.mean(groups[m] == sc.GLASS)) > 0.25 or float(warm[m].mean()) < WARM:
                    out |= m
                break
    return out


def glints(mask: np.ndarray, cfg, k: float, rng: np.random.Generator):
    """Блики на стекле: короткие диагональные штрихи группами по 2–3, неровные, плывущий угол и шаг."""
    from .hatch import hatch_family
    from .shadow import organic_family

    if not mask.any():
        return []
    from dataclasses import replace

    cfg = replace(cfg, hatch_max_run=34.0 * k, hatch_min_run=10.0 * k, hatch_gap=4.0 * k, hatch_jitter=3.0 * k)
    t = np.where(mask, 0.0, 1.0).astype(np.float32)
    if cfg.glass_sets:  # скетч: диагональные блики
        lines = organic_family(t.shape, 5.0 * k, -62.0, rng, angle_var=6.0, keep=(0.0, 0.7))
        return hatch_family(t, lines, 0.5, cfg, rng)
    # гравюра: тонкие почти вертикальные штрихи, гуще к низу (отражение неба светлее вверху)
    cfg = replace(cfg, hatch_max_run=120.0 * k, hatch_min_run=16.0 * k, hatch_gap=6.0 * k)
    ys = np.nonzero(mask.any(axis=1))[0]
    y0, y1 = float(ys.min()), float(ys.max())
    out = []
    for pl in hatch_family(t, organic_family(t.shape, 3.4 * k, 84.0, rng, angle_var=3.0, keep=(0.55, 1.0)), 0.5, cfg, rng):
        ym = (pl[0][1] + pl[-1][1]) / 2
        if rng.random() < 0.12 + 0.8 * (ym - y0) / max(y1 - y0, 1.0):
            out.append(pl)
    return out
