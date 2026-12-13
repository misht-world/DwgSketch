"""Остекление: Grounding DINO (Apache-2.0) находит стекло и окна по тексту, области SAM дают маску.

Только стекло: материалы стен по тексту модель не находит (docs/models.md)."""

from __future__ import annotations

import numpy as np

from . import scene as sc

DINO_MODEL = "IDEA-Research/grounding-dino-base"
QUERY = "glass facade. window."
BOX_SCORE = 0.30
BIG_BOX = 0.08  # доля кадра: рамка больше — проверяем области отдельно
WARM = 0.03     # средний (R−B) области: больше — тёплый материал, не стекло
INSIDE = 0.70   # доля области внутри рамки


def detect_boxes(rgb: np.ndarray, device: str) -> list[tuple[float, list[float]]]:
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
            out, inp.input_ids, threshold=0.28, text_threshold=0.25, target_sizes=[pil.size[::-1]])[0]
        return [(float(s), b.tolist()) for s, b in zip(res["scores"], res["boxes"], strict=True) if float(s) >= BOX_SCORE]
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

    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    sm = cv2.GaussianBlur(gray, (0, 0), 0.8 * max(h, w) / 1280.0)
    rgbs = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    warm = cv2.GaussianBlur(rgbs[..., 0] - rgbs[..., 2], (0, 0), 1.5)  # кладка, дерево, камень — тёплые; стекло — нейтральное/холодное
    big_area = BIG_BOX * h * w
    for r in range(1, int(regions.max()) + 1):
        m = (regions == r) & wall
        if m.sum() < 150:
            continue
        ys, xs = np.nonzero(m)
        for _s, (x0, y0, x1, y1) in boxes:
            inside = ((xs >= x0 * sx) & (xs <= x1 * sx) & (ys >= y0 * sy) & (ys <= y1 * sy)).mean()
            if inside > INSIDE:
                # большая рамка «стеклянный фасад» захватывает и стену: берём области, похожие на стекло
                big = (x1 - x0) * (y1 - y0) * sx * sy > big_area
                if not big or float(np.mean(groups[m] == sc.GLASS)) > 0.25 or float(warm[m].mean()) < WARM:
                    out |= m
                break
    return out


def glints(mask: np.ndarray, cfg, k: float, rng: np.random.Generator):
    """Блики на стекле: диагональные штрихи группами по 2–3 с просветом, внутри маски стекла."""
    from .hatch import hatch_family
    from .perspective import family_lines

    if not mask.any():
        return []
    t = np.where(mask, 0.0, 1.0).astype(np.float32)
    lines = family_lines(t.shape, 4.2 * k, 0.0, np.zeros(2), None, -62.0)
    lines = [ln for i, ln in enumerate(lines) if i % 11 < 2 and rng.random() < 0.55]
    return hatch_family(t, lines, 0.5, cfg, rng)
