"""Неровная обрезка краёв рисунка: линии у границы кадра обрываются по случайной «рваной» кромке (как в эскизе без рамки).
Концы обрезанных толстых линий затем сужаются до нуля (taper_widths)."""

from __future__ import annotations

import numpy as np

from .config import Layer, Polyline


def _side_margin(n: int, length: int, depth: float, rng: np.random.Generator) -> np.ndarray:
    """Отступ вдоль одной стороны: случайная глубина до depth и 1–2 плавные волны (больше волн — мелко и некрасиво)."""
    amp = depth * float(rng.uniform(0.2, 1.0))
    waves = int(rng.integers(1, 3))
    phase = float(rng.uniform(0, 2 * np.pi))
    t = np.linspace(0, 1, length, dtype=np.float32)
    return (amp * (0.5 + 0.5 * np.sin(2 * np.pi * waves * t + phase))).astype(np.float32)[:n]


def _inside_mask(w: int, h: int, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Маска «внутри»: у каждой стороны своя волнистая кромка, глубина случайная до frac * длинная сторона."""
    side = max(w, h) * frac
    left = _side_margin(h, h, side, rng)[:, None]
    right = _side_margin(h, h, side, rng)[:, None]
    top = _side_margin(w, w, side, rng)[None, :]
    bottom = _side_margin(w, w, side, rng)[None, :]
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    return (xx > left) & (xx < (w - 1) - right) & (yy > top) & (yy < (h - 1) - bottom)


def ragged_edge(layers: list[Layer], width: int, height: int, frac: float, rng: np.random.Generator) -> list[Layer]:
    """frac — максимальная глубина обрезки как доля длинной стороны (0 — выключено); у каждой стороны случайная глубина и 1–2 волны."""
    if frac <= 0:
        return layers
    f = 0.25  # маска считается в четверть разрешения
    w, h = max(2, round(width * f)), max(2, round(height * f))
    inside = _inside_mask(w, h, frac, rng)
    zone = frac * max(width, height)
    step = 6.0
    out: list[Layer] = []
    for layer in layers:
        res: list[Polyline] = []
        for pl in layer.polylines:
            a = np.array(pl, dtype=float)
            near = np.minimum.reduce([a[:, 0], a[:, 1], width - a[:, 0], height - a[:, 1]]).min() < zone
            if not near:
                res.append(pl)
                continue
            dense = [a[0]]
            for p, q in zip(a[:-1], a[1:], strict=True):
                n = max(1, int(np.hypot(*(q - p)) / step))
                for i in range(1, n + 1):
                    dense.append(p + (q - p) * (i / n))
            d = np.array(dense)
            xi = np.clip((d[:, 0] * f).astype(int), 0, w - 1)
            yi = np.clip((d[:, 1] * f).astype(int), 0, h - 1)
            ok = inside[yi, xi]
            i = 0
            while i < len(d):
                if not ok[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(d) and ok[j + 1]:
                    j += 1
                if j > i:
                    run = d[i:j + 1]
                    if len(run) > 2 and len(a) == 2:  # прямую оставляем двумя точками
                        run = np.array([run[0], run[-1]])
                    res.append([(float(x), float(y)) for x, y in run])
                i = j + 1
        out.append(Layer(layer.id, res))
    return out
