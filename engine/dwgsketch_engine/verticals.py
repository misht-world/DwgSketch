"""Вертикальные рёбра здания (углы, акценты, грани объёмов): длинные прямые, которые должны читаться сильнее прочих.

Ищем протяжённые вертикальные перепады яркости внутри здания, склеиваем разрывы, берём самые длинные и контрастные.
Самые сильные — толстые (контур), остальные — средние (деталь)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .config import Polyline

SKY_BONUS = 3.0  # вертикаль на границе с небом весит втрое: выступающий угол — главный акцент


def _fit(cand: np.ndarray, strength: np.ndarray, k: float, min_len: float, max_slope: float):
    """Вертикальные компоненты маски -> (оценка, длина, верх, низ) по прямой x = a*y + b."""
    close = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((int(22 * k) | 1, int(3 * k) | 1), np.uint8))
    lab, n = ndimage.label(close)
    items = []
    for i, sl in enumerate(ndimage.find_objects(lab) if n else [], 1):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        hh, ww = y1 - y0, x1 - x0
        if hh < min_len or ww > 0.2 * hh:
            continue
        ys, xs = np.nonzero((lab[sl] == i) & cand[sl])
        if len(ys) < 10:
            continue
        wgt = strength[sl][ys, xs]
        a, b = np.polyfit(ys.astype(np.float64), xs.astype(np.float64), 1, w=wgt.astype(np.float64))
        if abs(a) > max_slope:
            continue
        ya, yb = float(ys.min()), float(ys.max())
        if yb - ya < min_len:
            continue
        items.append((float(wgt.mean()), yb - ya, (a * ya + b + x0, ya + y0), (a * yb + b + x0, yb + y0)))
    return items


def vertical_edges(gray: np.ndarray, building: np.ndarray, k: float, count: int,
                   sky: np.ndarray | None = None) -> tuple[list[Polyline], list[Polyline]]:
    """(толстые, средние) двухточечные вертикальные линии. gray 0..1, building — маска здания (рабочее разрешение).
    sky — маска неба: вертикальные рёбра силуэта против неба (выступающие углы) — главные акценты, им приоритет."""
    _h, _w = gray.shape
    if not building.any():
        return [], []
    sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.6 * k)
    gx = np.abs(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
    vert = (gx > 1.6 * gy) & building
    vals = gx[building]
    thr = float(np.percentile(vals, 88)) if len(vals) else 0.0
    items = [(m * ln, ln, p0, p1, False) for m, ln, p0, p1 in _fit(vert & (gx > max(thr, 0.012)), gx, k, 45 * k, 0.06)]

    # выступающие в небо углы: вертикальные участки границы «здание — небо». Короче порог, вес выше: это акценты силуэта
    if sky is not None and sky.any():
        sf = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 2.0 * k)
        sx = np.abs(cv2.Sobel(sf, cv2.CV_32F, 1, 0, ksize=3))
        sy = np.abs(cv2.Sobel(sf, cv2.CV_32F, 0, 1, ksize=3))
        near = cv2.dilate(building.astype(np.uint8), np.ones((int(9 * k) | 1,) * 2, np.uint8)) > 0
        edge = (sx > 2.0 * sy) & (sx > 0.12) & near & ~building
        for m, ln, p0, p1 in _fit(edge, sx, k, 22 * k, 0.07):
            items.append((m * ln * SKY_BONUS, ln, p0, p1, True))

    items.sort(key=lambda t: -t[0])
    kept: list[tuple] = []
    for it in items:  # дубли: рядом лежащие линии с перекрытием по высоте (остаётся сильнейшая)
        xm = (it[2][0] + it[3][0]) / 2
        if any(abs(xm - (o[2][0] + o[3][0]) / 2) < 7 * k and min(it[3][1], o[3][1]) - max(it[2][1], o[2][1]) > 0.5 * min(it[1], o[1])
               for o in kept):
            continue
        kept.append(it)
        if len(kept) >= count:
            break
    if not kept:
        return [], []
    top = kept[0][0]
    thick, medium = [], []
    for sc_, ln, p0, p1, accent in kept:
        line = [p0, p1]
        if accent and ln >= 0.06 * gray.shape[0] or (sc_ >= 0.45 * top and ln >= 0.18 * gray.shape[0]):
            thick.append(line)
        else:
            medium.append(line)
    return thick, medium
