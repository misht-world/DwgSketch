"""Контуры: Canny -> скелет -> трассировка в полилинии -> упрощение."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import skeletonize

from .config import Polyline, StyleConfig

_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _trace_skeleton(sk: np.ndarray) -> list[list[tuple[int, int]]]:
    """Разбирает скелет на цепочки пикселей (y, x) между концами/развилками."""
    h, w = sk.shape
    padded = np.pad(sk, 1)
    cnt = ndimage.convolve(padded.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")[1:-1, 1:-1] - 1
    cnt = np.where(sk, cnt, 0)
    nodes = sk & (cnt != 2)
    sk_set = sk

    def neighbors(y: int, x: int):
        for dy, dx in _NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and sk_set[yy, xx]:
                yield yy, xx

    visited = np.zeros_like(sk, dtype=bool)
    used_edges: set[tuple[int, int, int, int]] = set()
    chains: list[list[tuple[int, int]]] = []

    def walk(start: tuple[int, int], first: tuple[int, int]) -> list[tuple[int, int]]:
        chain = [start, first]
        used_edges.add((*start, *first))
        used_edges.add((*first, *start))
        prev, cur = start, first
        while not nodes[cur] and cur != start:
            visited[cur] = True
            nxt = None
            for n in neighbors(*cur):
                if nxt is None and n != prev and (*cur, *n) not in used_edges:
                    nxt = n
            if nxt is None:
                break
            used_edges.add((*cur, *nxt))
            used_edges.add((*nxt, *cur))
            chain.append(nxt)
            prev, cur = cur, nxt
        return chain

    ys, xs = np.nonzero(nodes)
    for y, x in zip(ys.tolist(), xs.tolist()):
        for n in neighbors(y, x):
            if (y, x, *n) in used_edges:
                continue
            if not nodes[n] and visited[n]:
                continue
            chains.append(walk((y, x), n))
    # замкнутые петли без узлов
    ys, xs = np.nonzero(sk & ~visited & ~nodes)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if visited[y, x]:
            continue
        for n in neighbors(y, x):
            if (y, x, *n) not in used_edges:
                chains.append(walk((y, x), n))
                break
    return chains


def _rdp_indices(pts: np.ndarray, eps: float) -> list[int]:
    """Индексы вершин Дугласа–Пекера (итеративно)."""
    keep = {0, len(pts) - 1}
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = pts[b] - pts[a]
        n = float(np.hypot(*seg)) or 1e-9
        d = np.abs(seg[0] * (pts[a + 1:b, 1] - pts[a, 1]) - seg[1] * (pts[a + 1:b, 0] - pts[a, 0])) / n
        i = int(np.argmax(d))
        if d[i] > eps:
            m = a + 1 + i
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


def smooth_chain(pts: np.ndarray, cfg: StyleConfig) -> np.ndarray:
    """Сглаживает лесенку пикселей, затем длинные почти прямые участки заменяет отрезками."""
    if len(pts) >= 5 and cfg.smooth_sigma > 0:
        sm = gaussian_filter1d(pts, cfg.smooth_sigma, axis=0, mode="nearest")
        sm[0], sm[-1] = pts[0], pts[-1]
    else:
        sm = pts
    hi = _rdp_indices(sm, cfg.straight_eps)  # грубое приближение: найти прямые участки
    out: list[np.ndarray] = [sm[hi[0]]]
    for a, b in itertools.pairwise(hi):
        length = float(np.hypot(*(sm[b] - sm[a])))
        if length >= cfg.straight_min_len:
            out.append(sm[b])  # прямой отрезок целиком
        else:
            sub = sm[a:b + 1]
            idx = _rdp_indices(sub, cfg.simplify_eps)
            out.extend(sub[idx[1:]])
    return np.array(out)


def extract_contours(gray: np.ndarray, cfg: StyleConfig) -> tuple[list[Polyline], list[Polyline]]:
    """Возвращает (contour, detail) в пикселях рабочего изображения."""
    g8 = np.clip(gray * 255, 0, 255).astype(np.uint8)
    if cfg.local_contrast:
        g8 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g8)
    blur = cv2.GaussianBlur(g8, (0, 0), cfg.edge_sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mx = float(np.percentile(mag, 99.5)) or 1.0
    # Canny OpenCV работает в единицах градиента Собеля
    edges = cv2.Canny(blur, cfg.canny_low * mx, cfg.canny_high * mx, L2gradient=True) > 0
    edges = cv2.morphologyEx(edges.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0
    sk = skeletonize(edges)
    chains = _trace_skeleton(sk)

    contour: list[Polyline] = []
    detail: list[Polyline] = []
    magn = mag / mx
    for ch in chains:
        if len(ch) < 3:
            continue
        pts = np.array([(x, y) for y, x in ch], dtype=np.float32)
        length = float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))
        if length < cfg.detail_min_len:
            continue
        strength = float(np.mean(magn[[p[0] for p in ch], [p[1] for p in ch]]))
        simp = smooth_chain(pts, cfg)
        if len(simp) < 2:
            continue
        poly = [(float(x), float(y)) for x, y in simp]
        if length >= cfg.contour_min_len and strength >= cfg.contour_strength:
            contour.append(poly)
        else:
            detail.append(poly)
    return contour, detail


def filter_by_scene(contour: list[Polyline], detail: list[Polyline], scene, keep_texture: bool,
                    min_contour_in_veg: float) -> tuple[list[Polyline], list[Polyline]]:
    """Правила по классам: в небе линий нет; текстура (detail) в зелени/земле/воде отбрасывается."""
    from . import scene as sc

    g = scene.groups
    h, w = g.shape
    sky = cv2.erode((g == sc.SKY).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # граница с небом остаётся

    def cls(pl: Polyline) -> tuple[int, bool, bool]:
        x, y = pl[len(pl) // 2]
        xi, yi = min(w - 1, max(0, int(x))), min(h - 1, max(0, int(y)))
        return int(g[yi, xi]), bool(sky[yi, xi]), scene.depth[yi, xi] < 0.2

    def length(pl: Polyline) -> float:
        a = np.array(pl)
        return float(np.sum(np.hypot(*np.diff(a, axis=0).T)))

    textured = (*sc.VEG_IDS, *sc.GROUND_IDS, sc.WATER)
    c2: list[Polyline] = []
    d2: list[Polyline] = []
    for pl in contour:
        gid, in_sky, far = cls(pl)
        if in_sky:
            continue
        if gid in (*sc.VEG_IDS, *sc.GROUND_IDS) and not keep_texture and length(pl) < min_contour_in_veg:
            d2.append(pl)  # короткий «контур» в зелени — это текстура
            continue
        c2.append(pl)
    for pl in detail:
        gid, in_sky, far = cls(pl)
        if in_sky or (far and not keep_texture) or (gid in textured and not keep_texture):
            continue
        d2.append(pl)
    return c2, d2
