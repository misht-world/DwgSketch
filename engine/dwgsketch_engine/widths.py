"""Переменная толщина штрихов (гравюра): сужение к концам и утолщение в тёмных местах.

Ширины пишутся для каждой вершины (в пикселях оригинала) и в DWG превращаются в ширину сегментов полилинии."""

from __future__ import annotations

import itertools
import math

import numpy as np

from .config import Layer, Polyline

W_MIN = 0.2   # ширина в светлом, px эталонной картинки 1280
W_MAX = 0.5   # ширина в самой тёмной зоне
TAPER = 0.18   # доля длины штриха (с каждого конца), на которой он сужается
SEG = 26.0     # макс. длина сегмента после разбиения, px эталона


def _resample(pl: Polyline, max_seg: float) -> np.ndarray:
    a = np.array(pl, float)
    out = [a[0]]
    for p, q in itertools.pairwise(a):
        d = float(np.hypot(*(q - p)))
        n = max(1, math.ceil(d / max_seg))
        for i in range(1, n + 1):
            out.append(p + (q - p) * (i / n))
    return np.array(out)


def assign_widths(layers: list[Layer], tone: np.ndarray, scale: float, k_ref: float,
                  only_prefix: str = "hatch_") -> dict[str, list[list[float]]]:
    """Возвращает {id слоя: ширины по вершинам}; полилинии слоёв разбиваются на сегменты, чтобы сужение было плавным.
    tone — рабочее изображение (0..1), scale — px оригинала на px рабочего, k_ref — px оригинала на px эталона 1280."""
    h, w = tone.shape
    out: dict[str, list[list[float]]] = {}
    for layer in layers:
        if not layer.id.startswith(only_prefix):
            continue
        ws: list[list[float]] = []
        new: list[Polyline] = []
        for pl in layer.polylines:
            pts = _resample(pl, SEG * k_ref)
            seg = np.hypot(*np.diff(pts, axis=0).T)
            s = np.concatenate([[0], np.cumsum(seg)])
            total = float(s[-1]) or 1.0
            xs = np.clip((pts[:, 0] / scale).astype(int), 0, w - 1)
            ys = np.clip((pts[:, 1] / scale).astype(int), 0, h - 1)
            dark = np.clip(1.0 - tone[ys, xs], 0.0, 1.0)
            width = (W_MIN + (W_MAX - W_MIN) * dark ** 1.1) * k_ref
            edge = np.minimum(s, total - s) / max(total * TAPER, 4.0 * k_ref)
            t = np.clip(edge, 0.0, 1.0)
            taper = 0.15 + 0.85 * (t * t * (3 - 2 * t))
            ws.append([round(float(v), 3) for v in width * taper])
            new.append([(float(x), float(y)) for x, y in pts])
        layer.polylines = new
        out[layer.id] = ws
    return out


# Толщина линий слоёв, px эталонной картинки 1280 (контуры толстые, тон тонкий). Умножается на размер/1280 и line_scale.
# Задаётся шириной полилинии, поэтому «почернение» (толщина к шагу штриховки) не зависит от размера вставки в чертёже.
# Только «глобальные» (толстые) слои имеют ширину, плавно нарастающую от 0 на концах. Остальные — самые тонкие линии,
# вес 0.00 без ширины.
LAYER_WIDTH = {"contour": 0.7, "detail": 0.25}
DEFAULT_WIDTH = 0.0
RAMP_REF = 45.0   # длина нарастания от 0 до полной ширины, px эталона (не больше трети линии)


def layer_width(layer_id: str, k_ref: float, line_scale: float = 1.0) -> float:
    return round(LAYER_WIDTH.get(layer_id, DEFAULT_WIDTH) * k_ref * line_scale, 3)


FAR_WIDTH = 0.3   # доля ширины на самом дальнем плане


def make_plan(depth: np.ndarray, sky: np.ndarray | None, scale: float, subject: np.ndarray | None = None):
    """Функция плана: (x, y) в px оригинала -> 0 (дальний) .. 1 (на уровне объекта и ближе), по карте глубины без неба."""
    d = depth if sky is None or not (~sky).any() else depth[~sky]
    lo, hi = np.percentile(d, [3, 95])
    if subject is not None and subject.sum() > 400:  # главный объект и всё ближе него — полный вес
        hi = float(np.percentile(depth[subject], 35))
    h, w = depth.shape
    norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)

    def plan(x: float, y: float) -> float:
        return float(norm[min(h - 1, max(0, int(y / scale))), min(w - 1, max(0, int(x / scale)))])

    return plan


def far_factor(t: float, far: float = FAR_WIDTH) -> float:
    return far + (1.0 - far) * (t ** 0.8)


def taper_widths(layers: list[Layer], k_ref: float, line_scale: float = 1.0, plan=None) -> dict[str, list[list[float]]]:
    """Ширина толстых линий плавно растёт от 0 на концах до нужной (smoothstep). Полилинии разбиваются на сегменты."""
    out: dict[str, list[list[float]]] = {}
    for layer in layers:
        full = layer_width(layer.id, k_ref, line_scale)
        if full <= 0:
            continue
        ws: list[list[float]] = []
        new: list[Polyline] = []
        for pl in layer.polylines:
            pts = _resample(pl, 14.0 * k_ref) if len(pl) <= 4 else np.array(pl, dtype=float)  # сложные линии не пересэмплируем
            seg = np.hypot(*np.diff(pts, axis=0).T)
            s = np.concatenate([[0], np.cumsum(seg)])
            total = float(s[-1]) or 1.0
            ramp = max(min(0.35 * total, RAMP_REF * k_ref), 1e-6)
            t = np.clip(np.minimum(s, total - s) / ramp, 0.0, 1.0)
            wv = full * (t * t * (3 - 2 * t))
            if plan is not None:  # дальше от камеры — тоньше, постепенно вдоль линии
                wv = wv * np.array([far_factor(plan(x, y)) for x, y in pts])
            ws.append([round(float(v), 3) for v in wv])
            new.append([(float(x), float(y)) for x, y in pts])
        layer.polylines = new
        out[layer.id] = ws
    return out
