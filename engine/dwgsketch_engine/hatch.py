"""Тональная штриховка: уровни тона -> параллельные линии, тёмные — перекрёстные."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .config import Layer, Polyline, StyleConfig
from .perspective import family_lines


def _tone_map(gray: np.ndarray, cfg: StyleConfig) -> np.ndarray:
    """Растяжка тона по перцентилям, чтобы тусклый кадр не оставался пустым."""
    lo, hi = np.percentile(gray, [1, 99])
    t = np.clip((gray - lo) / max(hi - lo, 1e-3), 0, 1)
    return cv2.GaussianBlur(t.astype(np.float32), (0, 0), cfg.tone_blur)


def _clean_mask(mask: np.ndarray, min_area: int) -> np.ndarray:
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lab, n = ndimage.label(m)
    if n == 0:
        return m > 0
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], sizes >= min_area])
    return keep[lab]


def hatch_mask(mask: np.ndarray, angle_deg: float, spacing: float, min_run: float) -> list[Polyline]:
    """Параллельные отрезки под углом, лежащие внутри маски."""
    h, w = mask.shape
    diag = int(np.hypot(h, w)) + 2
    cx, cy = w / 2.0, h / 2.0
    rot = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    big = cv2.warpAffine(
        mask.astype(np.uint8) * 255, rot, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
    )  # маска, повёрнутая так, что штрихи горизонтальны
    inv = cv2.invertAffineTransform(rot)
    out: list[Polyline] = []
    y = spacing / 2.0
    del diag
    while y < h:
        row = big[int(y)] > 0
        if row.any():
            d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
            starts = np.nonzero(d == 1)[0]
            ends = np.nonzero(d == -1)[0]
            for s, e in zip(starts, ends):
                if e - s < min_run:
                    continue
                p0 = inv @ np.array([s, y, 1.0])
                p1 = inv @ np.array([e, y, 1.0])
                out.append([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
        y += spacing
    return out


def _jit(rng: np.random.Generator, j: float) -> float:
    """Сдвиг конца штриха: j>0 — укорачивает, j<0 — перелёт за край."""
    return float(rng.uniform(0, abs(j)) * (1.0 if j >= 0 else -1.0))


def _runs(row: np.ndarray, gap: float, min_run: float) -> list[tuple[int, int]]:
    """Непрерывные участки True; разрывы короче gap перекрываются (линия идёт сквозь), короткие участки отбрасываются."""
    if not row.any():
        return []
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    runs = [[int(a), int(b)] for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if b - a >= min_run]


def _split_run(a: float, b: float, cfg: StyleConfig, rng: np.random.Generator) -> list[tuple[float, float]]:
    """Скетч: длинный штрих режется на группы с разной длиной и началом («ручная» погрешность)."""
    if cfg.hatch_max_run <= 0 or b - a <= cfg.hatch_max_run:
        return [(a, b)]
    out = []
    t = a + rng.uniform(0, cfg.hatch_max_run * 0.5)
    while t < b:
        e = min(b, t + cfg.hatch_max_run * rng.uniform(0.6, 1.2))
        if e - t > cfg.hatch_min_run:
            out.append((t, e))
        t = e + rng.uniform(0.15, 0.6) * cfg.hatch_max_run
    return out


def _wobble(p0: np.ndarray, p1: np.ndarray, amp: float, rng: np.random.Generator) -> Polyline:
    """Штрих с лёгким изгибом (низкочастотная дрожь) — как от руки."""
    d = p1 - p0
    length = float(np.hypot(*d))
    n = max(1, int(length / 45))
    if amp <= 0 or n < 2:
        return [(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]
    normal = np.array([-d[1], d[0]]) / (length or 1.0)
    offs = rng.normal(0, amp, n + 1)
    offs[0] *= 0.3
    offs[-1] *= 0.3
    pts = [p0 + d * (i / n) + normal * offs[i] for i in range(n + 1)]
    return [(float(p[0]), float(p[1])) for p in pts]


def hatch_tone(tone: np.ndarray, angle_deg: float, cfg: StyleConfig, offset: float, thr: float,
               rng: np.random.Generator) -> list[Polyline]:
    """Параллельные штрихи там, где тон темнее thr; концы обрываются по градиенту тона."""
    h, w = tone.shape
    spacing = cfg.hatch_spacing
    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rt = cv2.warpAffine(tone, rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=1.0)
    inv = cv2.invertAffineTransform(rot)
    out: list[Polyline] = []
    y = spacing * offset + spacing / 2.0
    while y < h:
        row = rt[int(y)] < thr
        for s, e in _runs(row, cfg.hatch_gap, cfg.hatch_min_run):
            for s1, e1 in _split_run(float(s), float(e), cfg, rng):
                s2 = s1 + _jit(rng, cfg.hatch_jitter)
                e2 = e1 - _jit(rng, cfg.hatch_jitter)
                if e2 - s2 < cfg.hatch_min_run:
                    continue
                a = np.deg2rad(rng.normal(0, cfg.hatch_angle_jitter))
                mid = (s2 + e2) / 2.0
                half = (e2 - s2) / 2.0
                q0 = np.array([mid - half * np.cos(a), y - half * np.sin(a), 1.0])
                q1 = np.array([mid + half * np.cos(a), y + half * np.sin(a), 1.0])
                out.append(_wobble(inv @ q0, inv @ q1, cfg.hatch_wobble, rng))
        y += spacing * (1.0 + rng.uniform(-cfg.hatch_spacing_jitter, cfg.hatch_spacing_jitter))
    return out


def hatch_family(tone: np.ndarray, lines, thr: float, cfg: StyleConfig, rng: np.random.Generator) -> list[Polyline]:
    """Штрихи вдоль заданных прямых (лучи к точке схода / параллельные), где тон темнее thr."""
    from scipy.ndimage import map_coordinates

    out: list[Polyline] = []
    for p, u, t0, t1 in lines:
        if t1 - t0 < cfg.hatch_min_run:
            continue
        ts = np.arange(t0, t1, 1.0)
        xs, ys = p[0] + u[0] * ts, p[1] + u[1] * ts
        row = map_coordinates(tone, [ys, xs], order=1, mode="nearest") < thr
        for s, e in _runs(row, cfg.hatch_gap, cfg.hatch_min_run):
            for s1, e1 in _split_run(float(s), float(e), cfg, rng):
                s2 = t0 + s1 + _jit(rng, cfg.hatch_jitter)
                e2 = t0 + e1 - _jit(rng, cfg.hatch_jitter)
                if e2 - s2 < cfg.hatch_min_run:
                    continue
                out.append(_wobble(p + u * s2, p + u * e2, cfg.hatch_wobble, rng))
    return out


def _dark_openings(tone: np.ndarray, arch: np.ndarray, cfg: StyleConfig) -> np.ndarray:
    """Тёмные проёмы внутри здания (остекление): связные тёмные области разумного размера."""
    m = ((tone < 0.34) & arch).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    lab, n = ndimage.label(m)
    if n == 0:
        return np.zeros_like(m, bool)
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    lo = (cfg.hatch_spacing * 2.5) ** 2
    hi = 0.08 * m.size
    keep = np.concatenate([[False], (sizes >= lo) & (sizes <= hi)])
    return keep[lab]


def _dashify(lines: list[Polyline], rng: np.random.Generator, lo: float, hi: float, gap: float) -> list[Polyline]:
    """Режет штрихи на короткие отрезки с разрывами (трава, вода)."""
    out: list[Polyline] = []
    for pl in lines:
        p0, p1 = np.array(pl[0]), np.array(pl[-1])
        d = p1 - p0
        length = float(np.hypot(*d))
        if length < 1e-6:
            continue
        u = d / length
        t = rng.uniform(0, gap)
        while t < length:
            seg = rng.uniform(lo, hi)
            e = min(length, t + seg)
            if e - t > lo * 0.4:
                out.append([tuple(map(float, p0 + u * t)), tuple(map(float, p0 + u * e))])
            t = e + rng.uniform(gap * 0.5, gap * 1.5)
    return out


def _scribble(lines: list[Polyline], rng: np.random.Generator, r: float) -> list[Polyline]:
    """Петли («каракули») вдоль штриха: условная крона."""
    out: list[Polyline] = []
    for pl in lines:
        p0, p1 = np.array(pl[0]), np.array(pl[-1])
        d = p1 - p0
        length = float(np.hypot(*d))
        if length < r:
            continue
        u = d / length
        n = np.array([-u[1], u[0]])
        step = max(r * 0.3, 1.0)
        pts: Polyline = []
        t, ph = 0.0, rng.uniform(0, 6.28)
        w = rng.uniform(0.9, 1.4)
        while t <= length:
            a = ph + t / r * w * 2.0
            rr = r * (0.7 + 0.5 * rng.random())
            q = p0 + u * (t + rr * np.cos(a)) + n * (rr * np.sin(a))
            pts.append((float(q[0]), float(q[1])))
            t += step
        if len(pts) >= 2:
            out.append(pts)
    return out


def build_hatch_layers(gray: np.ndarray, cfg: StyleConfig, scene=None, persp=None) -> list[Layer]:
    """Без сцены — одна штриховка на всё. Со сценой — правила по классам (SPEC §7.1) и воздушная перспектива."""
    from . import scene as sc

    tone = _tone_map(gray, cfg)
    rng = np.random.default_rng(1)
    n = len(cfg.passes)
    by_id: dict[str, list[Polyline]] = {f"hatch_{i + 1}": [] for i in range(n)}
    veg: list[Polyline] = []
    glass_lines: list[Polyline] = []

    if scene is None:
        for i, (angle, offsets, thr) in enumerate(cfg.passes):
            for off in offsets:
                by_id[f"hatch_{i + 1}"] += hatch_tone(tone, angle, cfg, off, thr, rng)
    else:
        g = scene.groups
        # Воздушная перспектива: дальний план светлее
        tone = np.clip(tone + (1.0 - scene.depth) * 0.12, 0, 1)

        def only(*groups: int, gain: float = 1.0) -> np.ndarray:
            m = np.isin(g, groups)
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            return np.where(m, tone * gain, 1.0).astype(np.float32)

        t_bld = only(sc.BUILDING, sc.OTHER)
        if cfg.glass_sets and getattr(scene, "glass", None) is None:
            comp = _dark_openings(tone, np.isin(g, [sc.BUILDING, sc.GLASS, sc.OTHER]), cfg)
            if comp.any():
                t_open = np.where(comp, 0.0, 1.0).astype(np.float32)
                t_bld = np.where(comp, 1.0, t_bld).astype(np.float32)
                fl = family_lines(tone.shape, cfg.hatch_spacing * 0.55, 0.0, np.zeros(2), None, -65.0)
                fl = [ln for i, ln in enumerate(fl) if i % 5 < 3]  # группы по три штриха и просвет — блик
                glass_lines = hatch_family(t_open, fl, 0.5, cfg, rng)
        t_glass = only(sc.GLASS, gain=0.72)
        gm = getattr(scene, "glass", None)
        if gm is not None and gm.any() and not cfg.glass_sets:
            # гравюра: на стекле общей штриховки нет — его рисуют вертикальные штрихи glass.py
            t_bld = np.where(gm, 1.0, t_bld).astype(np.float32)
            t_glass = np.where(gm, 1.0, t_glass).astype(np.float32)
        t_ground = only(*sc.GROUND_IDS)
        t_water = only(sc.WATER)
        for i, (angle, offsets, thr) in enumerate(cfg.passes):
            lid = f"hatch_{i + 1}"
            for off in offsets:
                if persp is not None and angle == 45.0:
                    # фасады: штрих сходится к точке схода своей плоскости
                    for pi, vp in enumerate(persp.vps):
                        tp = np.where(persp.planes == pi, t_bld, 1.0).astype(np.float32)
                        ys, xs = np.nonzero(tp < 1.0)
                        if len(xs) == 0:
                            continue
                        center = np.array([xs.mean(), ys.mean()])
                        fl = family_lines(tone.shape, cfg.hatch_spacing, off, center, vp)
                        by_id[lid] += hatch_family(tp, fl, thr, cfg, rng)
                    by_id[lid] += hatch_family(t_glass, family_lines(tone.shape, cfg.hatch_spacing, off, np.zeros(2), None, 45.0), thr, cfg, rng)
                elif persp is not None and angle == 135.0:
                    # перекрёстная штриховка — вертикали
                    both = np.minimum(t_bld, t_glass)
                    by_id[lid] += hatch_family(both, family_lines(tone.shape, cfg.hatch_spacing, off, np.zeros(2), None, 90.0), thr, cfg, rng)
                else:
                    by_id[lid] += hatch_tone(t_bld, angle, cfg, off, thr, rng)
                    by_id[lid] += hatch_tone(t_glass, angle, cfg, off, thr, rng)
                if i < 3:  # земля: линии вдоль плоскостей здания (сходятся в перспективе) или горизонтали
                    if cfg.dash_ground and persp is not None and persp.vps and (t_ground < 1.0).any():
                        gy, gx = np.nonzero(t_ground < 1.0)
                        fl = family_lines(tone.shape, cfg.hatch_spacing * 0.8, off, np.array([gx.mean(), gy.mean()]),
                                          persp.vps[i % len(persp.vps)])
                        ln = hatch_family(t_ground, fl, thr, cfg, rng)
                    else:
                        a = float(rng.normal(0, 3.0)) + (0.0 if i % 2 == 0 else 2.0)
                        ln = hatch_tone(t_ground, a, cfg, off, thr, rng)
                    by_id[lid] += (_dashify(ln, rng, 8 * cfg.hatch_spacing / 12, 26 * cfg.hatch_spacing / 12,
                                            9 * cfg.hatch_spacing / 12) if cfg.dash_ground else ln)
                if i < 2:  # вода: горизонтальные штрихи с разрывами
                    ln = hatch_tone(t_water, 0.0, cfg, off, thr, rng)
                    by_id[lid] += (_dashify(ln, rng, 25 * cfg.hatch_spacing / 12, 80 * cfg.hatch_spacing / 12,
                                            12 * cfg.hatch_spacing / 12) if cfg.dash_ground else ln)
        # Растения рисует plants.py (силуэт, стволы, скупое заполнение), здесь тона зелени нет

    layers = [Layer(id=k, polylines=v) for k, v in by_id.items()]
    if scene is not None and glass_lines:
        layers.append(Layer(id="glass", polylines=glass_lines))
    if veg:
        layers.append(Layer(id="veg", polylines=veg))
    return layers
