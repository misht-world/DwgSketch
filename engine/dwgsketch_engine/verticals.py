"""Вертикальные рёбра здания (углы, акценты, грани объёмов): длинные прямые, которые должны читаться сильнее прочих.

Ищем протяжённые вертикальные перепады яркости внутри здания, склеиваем разрывы, берём самые длинные и контрастные.
Самые сильные — толстые (контур), остальные — средние (деталь)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .config import Polyline


def vertical_edges(gray: np.ndarray, building: np.ndarray, k: float, count: int) -> tuple[list[Polyline], list[Polyline]]:
    """(толстые, средние) двухточечные вертикальные линии. gray 0..1, building — маска здания (рабочее разрешение)."""
    h, w = gray.shape
    if not building.any():
        return [], []
    sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.6 * k)
    gx = np.abs(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
    # вертикальное ребро: перепад по x заметно сильнее, чем по y
    vert = (gx > 1.6 * gy) & building
    vals = gx[building]
    thr = float(np.percentile(vals, 88)) if len(vals) else 0.0
    cand = vert & (gx > max(thr, 0.012))
    # склейка вертикальных разрывов и соседних колонок (ребро толщиной 1–3 px)
    close = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((int(22 * k) | 1, int(3 * k) | 1), np.uint8))
    lab, n = ndimage.label(close)
    if n == 0:
        return [], []
    objs = ndimage.find_objects(lab)
    items = []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        hh, ww = y1 - y0, x1 - x0
        if hh < 45 * k or ww > 0.2 * hh:
            continue
        m = (lab[sl] == i) & cand[sl]
        ys, xs = np.nonzero(m)
        if len(ys) < 12:
            continue
        # прямая x = a*y + b по методу наименьших квадратов (взвешенно по силе перепада)
        wgt = gx[sl][ys, xs]
        a, b = np.polyfit(ys.astype(np.float64), xs.astype(np.float64), 1, w=wgt.astype(np.float64))
        if abs(a) > 0.06:  # круче ~3.5° от вертикали — это не вертикаль (дальше работает перспектива)
            continue
        ya, yb = float(ys.min()), float(ys.max())
        length = yb - ya
        if length < 40 * k:
            continue
        score = length * float(wgt.mean())
        items.append((score, length, (a * ya + b + x0, ya + y0), (a * yb + b + x0, yb + y0)))
    items.sort(key=lambda t: -t[0])
    kept: list[tuple] = []
    for it in items:  # убрать дубли: рядом лежащие линии с перекрытием по высоте
        xm = (it[2][0] + it[3][0]) / 2
        if any(abs(xm - (o[2][0] + o[3][0]) / 2) < 6 * k and min(it[3][1], o[3][1]) - max(it[2][1], o[2][1]) > 0.5 * min(it[1], o[1])
               for o in kept):
            continue
        kept.append(it)
        if len(kept) >= count:
            break
    if not kept:
        return [], []
    top = kept[0][0]
    thick = [[it[2], it[3]] for it in kept if it[0] >= 0.45 * top and it[1] >= 0.18 * h]
    medium = [[it[2], it[3]] for it in kept if not (it[0] >= 0.45 * top and it[1] >= 0.18 * h)]
    return thick, medium
