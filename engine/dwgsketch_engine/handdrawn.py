"""«Ручная» погрешность скетча: перелёты прямых за край, лёгкий разворот, повторный обвод длинных линий."""

from __future__ import annotations

import math

import numpy as np

from .config import Polyline


def a_is_upper(p: np.ndarray, q: np.ndarray) -> bool:
    """Конец p выше конца q на кадре (меньше y) и линия не горизонтальна."""
    return bool(q[1] - p[1] > 0.3 * abs(q[0] - p[0]) and q[1] - p[1] > 0)


def hand_polylines(polys: list[Polyline], overshoot: float, double_prob: float, min_len: float,
                   rng: np.random.Generator) -> list[Polyline]:
    out: list[Polyline] = []
    for pl in polys:
        if len(pl) != 2:
            out.append(pl)
            continue
        p0, p1 = np.array(pl[0]), np.array(pl[1])
        d = p1 - p0
        length = float(np.hypot(*d))
        if length < min_len:
            out.append(pl)
            continue
        u = d / length
        ang = math.radians(rng.normal(0, 0.35))
        c, s = math.cos(ang), math.sin(ang)
        ur = np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c])
        mid = (p0 + p1) / 2
        # чем длиннее и чётче линия, тем больше вылет; в сторону неба (вверх по кадру) — ещё больше
        boost = 2.0 * (1.0 + 2.5 * min(1.0, max(0.0, (length - 2 * min_len) / (6 * min_len))))
        up_a = 1.7 if a_is_upper(p0, p1) else 1.0
        up_b = 1.7 if a_is_upper(p1, p0) else 1.0
        a = mid - ur * (length / 2 + rng.uniform(0.3, 1.0) * overshoot * boost * up_a)
        b = mid + ur * (length / 2 + rng.uniform(0.3, 1.0) * overshoot * boost * up_b)
        out.append([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
        if double_prob > 0 and length > 3 * min_len and rng.random() < double_prob:
            n = np.array([-ur[1], ur[0]]) * rng.uniform(-1.8, 1.8)
            t0, t1 = rng.uniform(0, 0.25), rng.uniform(0.7, 1.0)
            a2 = a + (b - a) * t0 + n
            b2 = a + (b - a) * t1 + n
            out.append([(float(a2[0]), float(a2[1])), (float(b2[0]), float(b2[1]))])
    return out


def opening_frames(comp: np.ndarray, k: float, rng: np.random.Generator) -> list[Polyline]:
    """Рамки проёмов: четырёхугольник по тёмной области, углы «с перекрестием» (концы линий выходят за угол)."""
    import cv2
    from scipy import ndimage

    lab, n = ndimage.label(comp)
    out: list[Polyline] = []
    for i in range(1, n + 1):
        m = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        if cv2.contourArea(hull) < 1 or cv2.contourArea(max(cnts, key=cv2.contourArea)) / cv2.contourArea(hull) < 0.75:
            continue
        quad = cv2.approxPolyDP(hull, 0.05 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
        if len(quad) != 4:
            continue
        for a, b in zip(quad, np.roll(quad, -1, axis=0)):
            d = b - a
            ln = float(np.hypot(*d))
            if ln < 12 * k:
                continue
            u = d / ln
            e0, e1 = rng.uniform(2, 6) * k, rng.uniform(2, 6) * k
            p0, p1 = a - u * e0, b + u * e1
            out.append([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
    return out
