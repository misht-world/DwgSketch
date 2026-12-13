"""Перспектива (этап 4): отрезки (LSD) -> точки схода (RANSAC) -> плоскости фасадов -> выпрямление контуров.
Предполагается «архитектурная» съёмка: вертикали остаются вертикальными, горизонтали сходятся в 1–2 точки."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Polyline

VERT_TOL = 10.0     # °: отрезок считается вертикальным
SNAP_VERT = 5.0     # °: контур прижимается к вертикали
SNAP_VP = 2.5       # °: контур прижимается к направлению на точку схода
INLIER_TOL = 1.8    # °: отрезок согласован с точкой схода


@dataclass
class Perspective:
    vps: list[np.ndarray] = field(default_factory=list)   # однородные (x, y, w)
    planes: np.ndarray | None = None                       # int8 HxW: индекс ТС или -1
    segments: np.ndarray | None = None                     # для отладки


def _detect_segments(g8: np.ndarray, min_len: float) -> np.ndarray:
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines = lsd.detect(g8)[0]
        segs = lines.reshape(-1, 4) if lines is not None else np.zeros((0, 4))
    except (AttributeError, cv2.error):
        h = cv2.HoughLinesP(cv2.Canny(g8, 50, 150), 1, np.pi / 360, 60, minLineLength=int(min_len), maxLineGap=4)
        segs = h.reshape(-1, 4).astype(np.float32) if h is not None else np.zeros((0, 4))
    ln = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[ln >= min_len]


def _angle_deg(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx)) % 180.0


def _dir_to_vp(vp: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    if abs(vp[2]) < 1e-9 * max(1.0, abs(vp[0]) + abs(vp[1])):
        d = vp[:2]
    else:
        d = vp[:2] / vp[2] - m
    n = float(np.hypot(*d)) or 1.0
    return float(d[0] / n), float(d[1] / n)


def _diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _inliers(vp: np.ndarray, mids: np.ndarray, angs: np.ndarray) -> np.ndarray:
    out = np.zeros(len(mids), bool)
    for i, (m, a) in enumerate(zip(mids, angs)):
        dx, dy = _dir_to_vp(vp, m)
        out[i] = _diff(a, _angle_deg(dx, dy)) < INLIER_TOL
    return out


def _ransac_vp(segs: np.ndarray, mids: np.ndarray, angs: np.ndarray, lens: np.ndarray,
               rng: np.random.Generator, iters: int = 500) -> tuple[np.ndarray, np.ndarray] | None:
    n = len(segs)
    if n < 6:
        return None
    hom = [np.cross([s[0], s[1], 1.0], [s[2], s[3], 1.0]) for s in segs]
    p = lens / lens.sum()
    best, best_score = None, 0.0
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False, p=p)
        if _diff(angs[i], angs[j]) < 1.0 and abs(np.dot(hom[i][:2], hom[j][:2])) > 0.0 and False:
            continue
        vp = np.cross(hom[i], hom[j])
        if np.allclose(vp, 0):
            continue
        inl = _inliers(vp, mids, angs)
        score = float(lens[inl].sum())
        if score > best_score:
            best, best_score = (vp, inl), score
    if best is None or best[1].sum() < 6:
        return None
    return best


def analyze(gray: np.ndarray, mask: np.ndarray | None, k: float, seed: int = 3) -> Perspective | None:
    """gray float 0..1; mask — где искать архитектуру (None — везде); k — масштаб относительно 1280 px."""
    g8 = np.clip(gray * 255, 0, 255).astype(np.uint8)
    h, w = g8.shape
    segs = _detect_segments(g8, 30.0 * k)
    if len(segs) == 0:
        return None
    mids = np.stack([(segs[:, 0] + segs[:, 2]) / 2, (segs[:, 1] + segs[:, 3]) / 2], axis=1)
    if mask is not None:
        mi = mask[np.clip(mids[:, 1].astype(int), 0, h - 1), np.clip(mids[:, 0].astype(int), 0, w - 1)]
        segs, mids = segs[mi], mids[mi]
    if len(segs) < 6:
        return Perspective(vps=[], planes=None, segments=segs) if len(segs) else None
    angs = np.array([_angle_deg(s[2] - s[0], s[3] - s[1]) for s in segs])
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    cand = np.array([_diff(a, 90.0) > VERT_TOL for a in angs])  # не вертикальные
    rng = np.random.default_rng(seed)
    vps: list[np.ndarray] = []
    inl_masks: list[np.ndarray] = []
    pool = np.nonzero(cand)[0]
    for _ in range(2):
        if len(pool) < 6:
            break
        res = _ransac_vp(segs[pool], mids[pool], angs[pool], lens[pool], rng)
        if res is None:
            break
        vp, inl = res
        if lens[pool][inl].sum() < 250.0 * k:
            break
        vps.append(vp)
        inl_masks.append(pool[inl])
        pool = pool[~inl]
    if not vps:
        return Perspective(vps=[], planes=None, segments=segs)

    # плоскости: к какой точке схода ближе всего её отрезки
    dist = []
    for idx in inl_masks:
        canvas = np.full((h, w), 255, np.uint8)
        for s in segs[idx]:
            cv2.line(canvas, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 0, 1)
        dist.append(cv2.distanceTransform(canvas, cv2.DIST_L2, 3))
    planes = np.argmin(np.stack(dist), axis=0).astype(np.uint8)
    planes = cv2.medianBlur(planes, 2 * int(max(7, 20 * k)) + 1)
    return Perspective(vps=vps, planes=planes.astype(np.int8), segments=segs)


def snap_polylines(polys: list[Polyline], persp: Perspective, min_len: float) -> list[Polyline]:
    """Прямые двухточечные отрезки прижимаются к вертикали или к направлению на точку схода."""
    out: list[Polyline] = []
    for pl in polys:
        if len(pl) != 2:
            out.append(pl)
            continue
        (x0, y0), (x1, y1) = pl
        length = math.hypot(x1 - x0, y1 - y0)
        if length < min_len:
            out.append(pl)
            continue
        mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        ang = _angle_deg(x1 - x0, y1 - y0)
        target: float | None = None
        if _diff(ang, 90.0) < SNAP_VERT:
            target = 90.0
        else:
            for vp in persp.vps:
                dx, dy = _dir_to_vp(vp, mid)
                a = _angle_deg(dx, dy)
                if _diff(ang, a) < SNAP_VP:
                    target = a
                    break
        if target is None:
            out.append(pl)
            continue
        # сохраняем ориентацию отрезка: от p0 к p1
        r = math.radians(target)
        u = np.array([math.cos(r), math.sin(r)])
        if np.dot(u, [x1 - x0, y1 - y0]) < 0:
            u = -u
        a, b = mid - u * length / 2, mid + u * length / 2
        out.append([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
    return out


def _clip_line(p: np.ndarray, u: np.ndarray, w: int, h: int) -> tuple[float, float] | None:
    t0, t1 = -1e9, 1e9
    for pi, ui, hi in ((p[0], u[0], w - 1), (p[1], u[1], h - 1)):
        if abs(ui) < 1e-12:
            if pi < 0 or pi > hi:
                return None
            continue
        a, b = (0 - pi) / ui, (hi - pi) / ui
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return (t0, t1) if t1 > t0 else None


def family_lines(shape: tuple[int, int], spacing: float, offset: float, region_center: np.ndarray,
                 vp: np.ndarray | None, direction_deg: float | None = None) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Семейство прямых: лучи из точки схода или параллельные. Возвращает (p, u, t0, t1) для каждой."""
    h, w = shape
    diag = math.hypot(h, w)
    lines: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    parallel_u: np.ndarray | None = None
    if vp is None:
        r = math.radians(direction_deg or 0.0)
        parallel_u = np.array([math.cos(r), math.sin(r)])
    else:
        far = abs(vp[2]) < 1e-9 * max(1.0, abs(vp[0]) + abs(vp[1]))
        v = None if far else vp[:2] / vp[2]
        if far or float(np.hypot(*(v - region_center))) > 8.0 * diag:
            parallel_u = np.array(_dir_to_vp(vp, region_center))
    if parallel_u is not None:
        n = np.array([-parallel_u[1], parallel_u[0]])
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
        proj = corners @ n
        s = proj.min() + spacing * offset
        while s < proj.max():
            p = n * s
            c = _clip_line(p, parallel_u, w, h)
            if c:
                lines.append((p, parallel_u, c[0], c[1]))
            s += spacing
        return lines
    assert vp is not None
    v = vp[:2] / vp[2]
    D = max(float(np.hypot(*(v - region_center))), 1.0)
    dth = spacing / D
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
    inside = 0 <= v[0] <= w and 0 <= v[1] <= h
    if inside:
        lo, hi = 0.0, math.pi
    else:
        base = math.atan2(*(region_center - v)[::-1])
        angs = [((math.atan2(c[1] - v[1], c[0] - v[0]) - base + math.pi) % (2 * math.pi)) - math.pi for c in corners]
        lo, hi = min(angs) + base, max(angs) + base
    th = lo + dth * offset
    while th < hi:
        u = np.array([math.cos(th), math.sin(th)])
        c = _clip_line(v, u, w, h)
        if c:
            lines.append((v.copy(), u, c[0], c[1]))
        th += dth
    return lines


def merge_segments(segs: np.ndarray, min_len: float, ang_tol: float = 2.0, off_tol: float = 2.5,
                   gap: float = 18.0) -> list[Polyline]:
    """Склеивает коллинеарные отрезки LSD в длинные чёткие линии."""
    if len(segs) == 0:
        return []
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    ln = np.hypot(dx, dy)
    th = np.degrees(np.arctan2(dy, dx)) % 180.0
    rad = np.radians(th)
    mx, my = (segs[:, 0] + segs[:, 2]) / 2, (segs[:, 1] + segs[:, 3]) / 2
    rho = mx * np.sin(rad) - my * np.cos(rad)
    keys: dict[tuple[int, int], list[int]] = {}
    for i in range(len(segs)):
        keys.setdefault((int(th[i] // ang_tol), int(rho[i] // off_tol)), []).append(i)
    # объединяем соседние корзины (по углу и смещению)
    used: set[int] = set()
    out: list[Polyline] = []
    for key in sorted(keys):
        group: list[int] = []
        for da in (0, 1):
            for dr in (-1, 0, 1):
                for i in keys.get((key[0] + da, key[1] + dr), []):
                    if i not in used and abs(th[i] - th[keys[key][0]]) < ang_tol * 1.2 and abs(rho[i] - rho[keys[key][0]]) < off_tol * 1.5:
                        group.append(i)
        if not group:
            continue
        used.update(group)
        w = ln[group]
        a = math.radians(float(np.average(th[group], weights=w)))
        d = np.array([math.cos(a), math.sin(a)])
        m = np.array([np.average(mx[group], weights=w), np.average(my[group], weights=w)])
        ivs = []
        for i in group:
            t0 = (np.array([segs[i, 0], segs[i, 1]]) - m) @ d
            t1 = (np.array([segs[i, 2], segs[i, 3]]) - m) @ d
            ivs.append((min(t0, t1), max(t0, t1)))
        ivs.sort()
        cur = list(ivs[0])
        for t0, t1 in ivs[1:]:
            if t0 - cur[1] <= gap:
                cur[1] = max(cur[1], t1)
            else:
                if cur[1] - cur[0] >= min_len:
                    out.append([tuple(map(float, m + d * cur[0])), tuple(map(float, m + d * cur[1]))])
                cur = [t0, t1]
        if cur[1] - cur[0] >= min_len:
            out.append([tuple(map(float, m + d * cur[0])), tuple(map(float, m + d * cur[1]))])
    return out


def fine_lines(gray: np.ndarray, mask: np.ndarray, k: float) -> list[Polyline]:
    """Мелкие прямые на здании: рамы, импосты, наличники, обрешётка, карнизы. Короче основных (от ~9 px эталона)."""
    g8 = np.clip(gray * 255, 0, 255).astype(np.uint8)
    h, w = g8.shape
    segs = _detect_segments(g8, 9.0 * k)
    if len(segs) == 0:
        return []
    mx = ((segs[:, 0] + segs[:, 2]) / 2).astype(int).clip(0, w - 1)
    my = ((segs[:, 1] + segs[:, 3]) / 2).astype(int).clip(0, h - 1)
    segs = segs[mask[my, mx]]
    return merge_segments(segs, 11.0 * k, ang_tol=2.5, off_tol=2.0, gap=7.0 * k)
