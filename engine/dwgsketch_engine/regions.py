"""Области кадра: SAM 2 нарезает изображение (панели, остекление, плиты, кусты, покрытия), каждой области — тип по сцене.
Границы областей дают чёткие линии разной весомости: силуэт здания — толстая, швы внутри — средняя."""

from __future__ import annotations

import numpy as np

from . import scene as sc
from .config import Polyline, StyleConfig

SAM_MODEL = "facebook/sam2.1-hiera-small"  # Apache-2.0
GRID = 32           # точек по стороне сетки подсказок
MAX_SIDE = 1024     # рабочий размер нарезки (метки затем растягиваются)
MIN_SCORE = 0.78
DEDUP_IOU = 0.85


def segment_regions(rgb: np.ndarray, groups: np.ndarray, device: str) -> np.ndarray:
    """Возвращает int32 HxW: номер области (1..N), 0 — небо/вне областей. Мелкие области лежат поверх крупных."""
    import cv2
    import torch
    from PIL import Image
    from transformers import Sam2Model, Sam2Processor

    h, w = rgb.shape[:2]
    f = min(1.0, MAX_SIDE / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else rgb
    hs, ws = small.shape[:2]
    proc = Sam2Processor.from_pretrained(sc.model_path(SAM_MODEL))
    model = Sam2Model.from_pretrained(sc.model_path(SAM_MODEL)).to(device).eval()
    try:
        img = Image.fromarray(small)
        inp0 = proc(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = model.get_image_embeddings(inp0["pixel_values"])
        gy, gx = np.mgrid[0:GRID, 0:GRID]
        pts = np.stack([(gx.ravel() + 0.5) / GRID * ws, (gy.ravel() + 0.5) / GRID * hs], 1)
        cand: list[tuple[float, np.ndarray]] = []
        for i in range(0, len(pts), 64):
            chunk = pts[i:i + 64]
            inp = proc(images=img, input_points=[[[p.tolist()] for p in chunk]], input_labels=[[[1] for _ in chunk]],
                       return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(image_embeddings=emb, input_points=inp["input_points"], input_labels=inp["input_labels"],
                            multimask_output=True)
            m = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0].reshape(-1, hs, ws).numpy()
            s = out.iou_scores.cpu()[0].reshape(-1).numpy()
            for mk, sv in zip(m, s):
                a = int(mk.sum())
                if sv >= MIN_SCORE and 120 * f * f <= a <= 0.6 * hs * ws:
                    cand.append((float(sv), mk))
    finally:
        del model
        sc._release()
    cand.sort(key=lambda t: -t[0])
    # отбор дублей: маски на сетке 64x64, IoU одним умножением матриц (прежний перебор был квадратичным по пикселям)
    kept: list[np.ndarray] = []
    small = np.zeros((len(cand), 64 * 64), np.float32)
    ksum = np.zeros(len(cand), np.float32)
    nk = 0
    for _, mk in cand:
        v = (cv2.resize(mk.astype(np.uint8), (64, 64), interpolation=cv2.INTER_AREA) > 0).ravel().astype(np.float32)
        sv = float(v.sum())
        if nk:
            inter = small[:nk] @ v
            if bool(np.any(inter / (ksum[:nk] + sv - inter + 1.0) > DEDUP_IOU)):
                continue
        small[nk] = v
        ksum[nk] = sv
        nk += 1
        kept.append(mk)
    kept.sort(key=lambda m: -int(m.sum()))
    lab = np.zeros((hs, ws), np.int32)
    for i, mk in enumerate(kept, 1):
        lab[mk] = i
    if f < 1:
        lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
    lab[groups == sc.SKY] = 0
    return lab


def region_groups(lab: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Тип каждой области — преобладающая группа сцены. Индекс — номер области."""
    n = int(lab.max()) + 1
    ng = len(sc.GROUP_NAMES)
    cnt = np.zeros((n, ng), np.int64)
    np.add.at(cnt, (lab.ravel(), groups.ravel()), 1)
    out = cnt.argmax(1).astype(np.uint8)
    out[0] = sc.SKY
    return out


def boundary_lines(lab: np.ndarray, groups: np.ndarray, rgroup: np.ndarray, cfg: StyleConfig,
                   k: float) -> tuple[list[Polyline], list[Polyline]]:
    """Границы областей -> (толстые: силуэт здания; средние: швы внутри здания). Остальное не рисуется (его ведут растения и тон)."""
    import cv2
    from skimage.morphology import skeletonize

    from .contours import _trace_skeleton

    h, w = lab.shape
    # здание = области типа building/glass; граница с небом — по маске неба (небо в lab = 0)
    bld_ids = np.isin(rgroup, [sc.BUILDING, sc.GLASS])
    # прямоугольные области (окна, панели, рамы): чёткий четырёхугольник вместо волнистого края SAM
    rect_ids = np.zeros(len(rgroup), bool)
    medium: list[Polyline] = []
    min_a, max_a = (14 * k) ** 2, 0.02 * h * w
    for rid in range(1, len(rgroup)):
        if not bld_ids[rid]:
            continue
        m = (lab == rid).astype(np.uint8)
        a = int(m.sum())
        if a < min_a or a > max_a:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        solidity = cv2.contourArea(c) / max(cv2.contourArea(hull), 1.0)
        if solidity < 0.7:
            continue
        quad = None
        for eps in (0.04, 0.06, 0.09):
            q = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
            if len(q) == 4:
                quad = q
                break
        if quad is None:
            if solidity < 0.85:
                continue
            quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)
        rect_ids[rid] = True
        for a_, b_ in zip(quad, np.roll(quad, -1, axis=0)):
            if np.hypot(*(b_ - a_)) >= 6 * k:
                medium.append([(float(a_[0]), float(a_[1])), (float(b_[0]), float(b_[1]))])
    isb = bld_ids[lab]
    edge = np.zeros((h, w), bool)
    isr = rect_ids[lab]
    edge[:, :-1] |= (lab[:, :-1] != lab[:, 1:]) & (isb[:, :-1] | isb[:, 1:]) & ~(isr[:, :-1] | isr[:, 1:])
    edge[:-1, :] |= (lab[:-1, :] != lab[1:, :]) & (isb[:-1, :] | isb[1:, :]) & ~(isr[:-1, :] | isr[1:, :])
    sk = skeletonize(edge)
    thick: list[Polyline] = []
    for chain in _trace_skeleton(sk):
        if len(chain) < 6 * k:
            continue
        pts = np.array([(x, y) for y, x in chain], dtype=float)
        # без сглаживания: острые углы, прямые участки (скруглённые края SAM не нужны)
        pts = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), 2.5 * k, False).reshape(-1, 2).astype(float)
        if len(pts) < 2:
            continue
        mid = pts[len(pts) // 2]
        xi, yi = min(w - 1, max(0, int(mid[0]))), min(h - 1, max(0, int(mid[1])))
        # соседи слева-справа / сверху-снизу: если с одной стороны не здание — силуэт
        sides = [lab[min(h - 1, max(0, yi + dy)), min(w - 1, max(0, xi + dx))] for dy, dx in ((0, 3), (0, -3), (3, 0), (-3, 0))]
        outside = any(not bld_ids[s] for s in sides)
        (thick if outside else medium).append([(float(x), float(y)) for x, y in pts])
    return thick, medium
