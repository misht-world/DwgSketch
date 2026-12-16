"""Растения по правилам графики: главное — общий силуэт (кроны группами и по отдельности), стволы и разделение типов.
Заполнение внутри — скупое, чтобы не перебивать форму.
  лиственные — «облачный» (фестончатый) силуэт, хвойные — зубчатый (еловые лапы), кусты — мелкий фестон."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d

from . import scene as sc
from .config import Polyline, StyleConfig

CONIFER_TONE = 0.34   # локальный тон крон темнее — хвойные


def _clean(mask: np.ndarray, k: float, min_side: float) -> np.ndarray:
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((int(5 * k) | 1,) * 2, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((int(3 * k) | 1,) * 2, np.uint8))
    lab, n = ndimage.label(m)
    if n == 0:
        return m > 0
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], sizes >= (min_side * k) ** 2])
    return keep[lab]


def _resample_closed(pts: np.ndarray, step: float, rng: np.random.Generator | None = None) -> np.ndarray:
    seg = np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    if rng is None:
        n = max(8, int(total / step))
        t = np.linspace(0, total, n, endpoint=False)
    else:  # неравномерный шаг: крупные и мелкие «лепестки» вперемешку
        ts = [0.0]
        while ts[-1] < total:
            ts.append(ts[-1] + step * float(rng.choice([0.5, 0.75, 1.0, 1.4, 2.0], p=[0.15, 0.25, 0.3, 0.2, 0.1])))
        t = np.array(ts[:-1])
    full = np.vstack([pts, pts[:1]])
    return np.stack([np.interp(t, s, full[:, 0]), np.interp(t, s, full[:, 1])], axis=1)


def _curl(seg: list, p0: np.ndarray, p1: np.ndarray, nm: np.ndarray, hgt: float, rng: np.random.Generator) -> list:
    """Лепесток с завитком: дуга доходит до вершины и закручивается спиралью внутрь."""
    apex = np.array(seg[2])
    r = max(hgt * float(rng.uniform(0.45, 0.8)), 1.0)
    sgn = 1.0 if rng.random() < 0.5 else -1.0
    base = math.atan2(-nm[1], -nm[0])  # из вершины внутрь лепестка
    c = apex - nm * r * 0.1
    sweep = float(rng.uniform(1.2, 1.9)) * math.pi
    spiral = []
    for i in range(1, 8):
        f = i / 7
        ang = base + sgn * sweep * f
        rr = r * (1.0 - 0.55 * f)
        spiral.append((float(c[0] + rr * math.cos(ang)), float(c[1] + rr * math.sin(ang))))
    return [seg[0], seg[1], tuple(apex), *spiral, tuple(p1)]


def _leaf_group(x: float, y: float, sz: float, rng: np.random.Generator) -> list[tuple[float, float]]:
    """Группа листьев: незамкнутый треугольник неправильной формы (две-три стороны, зазор в углу)."""
    ang0 = float(rng.uniform(0, 2 * math.pi))
    angs = np.sort(rng.uniform(0, 2 * math.pi, 3))
    angs = angs + ang0
    rs = rng.uniform(0.5, 1.25, 3) * sz
    v = [(x + float(r * math.cos(a)), y + float(r * math.sin(a))) for a, r in zip(angs, rs, strict=True)]
    gap = float(rng.uniform(0.55, 0.8))
    end = (v[0][0] + (v[2][0] - v[0][0]) * (1 - gap), v[0][1] + (v[2][1] - v[0][1]) * (1 - gap))
    path = [v[0], v[1], v[2], end] if rng.random() < 0.7 else [v[0], v[1], v[2]]
    return path


def _outline(mask: np.ndarray, tone_local: np.ndarray, depth: np.ndarray, step0: float, amp: float, k: float,
             rng: np.random.Generator, force: str | None = None, border: int = 3) -> list[Polyline]:
    """Силуэт маски: фестоны (лиственные/кусты) или зубцы (хвойные) по локальному тону."""
    h, w = mask.shape
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out: list[Polyline] = []
    for c in cnts:
        pts = c.reshape(-1, 2).astype(float)
        if len(pts) < 40:
            continue
        sig = max(2.0, len(pts) * 0.004)
        pts = np.stack([gaussian_filter1d(pts[:, 0], sig, mode="wrap"), gaussian_filter1d(pts[:, 1], sig, mode="wrap")], 1)
        # размер элемента зависит от величины кроны и удалённости
        area = abs(cv2.contourArea(pts.astype(np.float32)))
        cx, cy = pts.mean(axis=0)
        dep = float(depth[min(h - 1, max(0, int(cy))), min(w - 1, max(0, int(cx)))])
        step = float(np.clip(math.sqrt(area) * 0.07, 14 * k, step0 * k)) * (0.7 + 0.6 * dep)
        rs = _resample_closed(pts, step, rng)
        n = len(rs)
        tang = np.roll(rs, -1, axis=0) - np.roll(rs, 1, axis=0)
        tn = np.hypot(tang[:, 0], tang[:, 1])[:, None] + 1e-9
        nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1) / tn
        # наружу = туда, где маска пуста
        probe = (rs + nrm * 3 * k).round().astype(int)
        inside = mask[np.clip(probe[:, 1], 0, h - 1), np.clip(probe[:, 0], 0, w - 1)]
        if inside.mean() > 0.5:
            nrm = -nrm
        path: list[tuple[float, float]] = []
        for i in range(n):
            p0, p1 = rs[i], rs[(i + 1) % n]
            if min(p0[0], p0[1], w - 1 - p0[0], h - 1 - p0[1]) < border * k:
                if path:
                    out.append(path)
                    path = []
                continue
            d = float(np.hypot(*(p1 - p0)))
            nm = (nrm[i] + nrm[(i + 1) % n]) / 2
            nm /= (np.hypot(*nm) + 1e-9)
            ix = min(w - 1, max(0, int(p0[0])))
            iy = min(h - 1, max(0, int(p0[1])))
            conifer = (force == "conifer") or (force is None and tone_local[iy, ix] < CONIFER_TONE)
            if rng.random() < 0.11:  # разрыв контура: линия «живая», не замкнутая
                if len(path) >= 2:
                    out.append(path)
                path = []
                continue
            if conifer:
                tip = (p0 + p1) / 2 + nm * d * float(rng.uniform(0.4, 1.3)) * amp + np.array([0.0, d * 0.2])
                seg = [tuple(p0), tuple(tip), tuple(p1)]
            else:
                # лепесток листвы: дуга разной высоты; часть лепестков завивается в кудрявый завиток
                hgt = d * float(rng.uniform(0.25, 0.9)) * amp
                sk = float(rng.uniform(0.3, 0.7))
                ts = (0.0, sk * 0.5, sk, sk + (1 - sk) * 0.5, 1.0)
                seg = [tuple(p0 + (p1 - p0) * t + nm * hgt * math.sin(math.pi * t ** (0.5 / max(sk, 0.2))) * float(rng.uniform(0.85, 1.1)))
                       for t in ts]
                if rng.random() < 0.5:
                    seg = _curl(seg, p0, p1, nm, hgt, rng)
            path = path + seg if not path else path + seg[1:]
        if len(path) >= 2:
            out.append(path)
    return out


def _split_jumps(polys: list[Polyline], max_seg: float) -> list[Polyline]:
    """Разрывает линии в местах скачков (артефакты обхода контура) и отбрасывает обрывки короче двух точек."""
    out: list[Polyline] = []
    for pl in polys:
        cur = [pl[0]]
        for a, b in zip(pl, pl[1:]):
            if math.hypot(b[0] - a[0], b[1] - a[1]) > max_seg:
                if len(cur) >= 2:
                    out.append(cur)
                cur = [b]
            else:
                cur.append(b)
        if len(cur) >= 2:
            out.append(cur)
    return out


def _chunk(polys: list[Polyline], lo: float, hi: float, rng: np.random.Generator, k: float) -> list[Polyline]:
    """Длинные силуэты режутся на штрихи разной длины (с лёгким перекрытием) — живая линия с нарастанием толщины."""
    out: list[Polyline] = []
    for pl in _split_jumps(polys, 90.0 * k):
        a = np.array(pl)
        seg = np.hypot(*np.diff(a, axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        total = s[-1]
        if total <= hi:
            out.append(pl)
            continue
        t = 0.0
        while t < total - lo * 0.3:
            e = min(total, t + rng.uniform(lo, hi))
            idx = np.nonzero((s >= t) & (s <= e))[0]
            if len(idx) >= 2:
                out.append([tuple(map(float, a[i])) for i in idx])
            t = e - rng.uniform(0, 4)
    return out


def _hatch_in(region: np.ndarray, angle_deg: float, spacing: float, min_run: float, rng: np.random.Generator,
              keep: float = 0.85) -> list[Polyline]:
    """Параллельная штриховка внутри области (маска): отрезки под углом, разрывы, лёгкая неровность."""
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return []
    h, w = region.shape
    th = math.radians(angle_deg)
    d = np.array([math.cos(th), math.sin(th)])
    n = np.array([-d[1], d[0]])
    cx, cy = float(xs.mean()), float(ys.mean())
    half = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())) / 2 + 2
    out: list[Polyline] = []
    ts = np.arange(-half, half, 1.5)
    for o in np.arange(-half, half, spacing):
        if rng.random() > keep:
            continue
        px = cx + n[0] * (o + rng.normal(0, spacing * 0.12)) + d[0] * ts
        py = cy + n[1] * (o + rng.normal(0, spacing * 0.12)) + d[1] * ts
        ix = np.round(px).astype(int)
        iy = np.round(py).astype(int)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        inside = np.zeros(len(ts), bool)
        inside[ok] = region[iy[ok], ix[ok]]
        i = 0
        while i < len(ts):
            if not inside[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(ts) and inside[j + 1]:
                j += 1
            if (j - i) * 1.5 >= min_run:
                a = float(rng.uniform(0, 0.12)) * (j - i)
                b = float(rng.uniform(0, 0.12)) * (j - i)
                i0, j0 = int(i + a), int(j - b)
                out.append([(float(px[i0]), float(py[i0])), (float(px[j0]), float(py[j0]))])
            i = j + 1
    return out


def _shadow_side(comp: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Тень в кроне: тёмное ядро в нижней и правой части кроны (свет сверху-слева)."""
    ys, xs = np.nonzero(comp)
    if len(xs) == 0:
        return comp
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    h, w = comp.shape
    yy = (np.arange(h)[:, None] - y0) / max(y1 - y0, 1)
    xx = (np.arange(w)[None, :] - x0) / max(x1 - x0, 1)
    return core & comp & ((yy * 0.65 + xx * 0.35) > 0.72)


def branches(trunks: list[Polyline], k: float, rng: np.random.Generator) -> list[Polyline]:
    """Ветви от вершин стволов: 2–3 ветви разной длины и угла, на каждой — веточка."""
    out: list[Polyline] = []
    for tr in trunks:
        a = np.array(tr)
        top = a[np.argmin(a[:, 1])]
        bot = a[np.argmax(a[:, 1])]
        length = float(np.hypot(*(top - bot)))
        if length < 60 * k:
            continue
        for _ in range(int(rng.integers(2, 4))):
            ang = math.radians(float(rng.uniform(20, 58))) * (1 if rng.random() < 0.5 else -1)
            ln = length * float(rng.uniform(0.2, 0.42))
            start = top + (bot - top) * float(rng.uniform(0.0, 0.18))
            d = np.array([math.sin(ang), -math.cos(ang)])
            mid = start + d * ln * 0.55 + np.array([rng.normal(0, 2 * k), rng.normal(0, 2 * k)])
            end = start + d * ln
            out.append([tuple(map(float, start)), tuple(map(float, mid)), tuple(map(float, end))])
            ang2 = ang + math.radians(float(rng.uniform(25, 50))) * (1 if rng.random() < 0.5 else -1)
            d2 = np.array([math.sin(ang2), -math.cos(ang2)])
            out.append([tuple(map(float, mid)), tuple(map(float, mid + d2 * ln * 0.4))])
    return out


def _drop_in_building(mask: np.ndarray, g: np.ndarray, k: float) -> np.ndarray:
    """Убрать мелкие растения, окружённые зданием (цветы и кусты в балконах): их силуэт — случайные клякс-многоугольники."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    wall = np.isin(g, (sc.BUILDING, sc.GLASS))
    ring = np.ones((int(9 * k) | 1,) * 2, np.uint8)
    out = mask.copy()
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        pad = int(10 * k)
        y0, x0 = max(sl[0].start - pad, 0), max(sl[1].start - pad, 0)
        y1, x1 = sl[0].stop + pad, sl[1].stop + pad
        comp = lab[y0:y1, x0:x1] == i
        if comp.sum() > (70 * k) ** 2:
            continue
        near = (cv2.dilate(comp.astype(np.uint8), ring) > 0) & ~comp
        if near.any() and wall[y0:y1, x0:x1][near].mean() > 0.6:
            out[y0:y1, x0:x1][comp] = False
    return out


def plant_layers(scn, tone: np.ndarray, cfg: StyleConfig, k: float, rng: np.random.Generator) -> dict[str, list[Polyline]]:
    """Возвращает {'contour': силуэты, 'veg': скупое заполнение}. tone — рабочий тон 0..1 (0 — тёмный)."""
    g = scn.groups
    depth = scn.depth
    h, w = g.shape
    out: dict[str, list[Polyline]] = {"contour": [], "veg": []}
    tone_local = cv2.GaussianBlur(tone, (0, 0), 6 * k)

    tree = _drop_in_building(_clean(g == sc.TREE, k, 14), g, k)
    shrub = _drop_in_building(_clean(g == sc.SHRUB, k, 10), g, k)
    # силуэт групп (весь лес/куст как единая масса)
    sil = _outline(tree, tone_local, depth, 26, 1.0, k, rng) + _outline(shrub, tone_local, depth, 14, 0.8, k, rng)
    out["contour"] += _chunk(sil, 90 * k, 230 * k, rng, k)

    # внутренние массы: тёмные ядра крон отдельными тонкими силуэтами (разделение крон внутри леса)
    heavy = cv2.GaussianBlur(tone, (0, 0), 9 * k)
    for mask_all, lvl, amp in ((tree, 0.42, 0.7), (shrub, 0.46, 0.6)):
        core = _clean((heavy < lvl) & mask_all, k, 16)
        inner = _outline(core, tone_local, depth, 18, amp, k, rng, border=2)
        out["veg"] += _chunk(inner, 70 * k, 200 * k, rng, k)

    # Приёмы по образцам (docs/staffage.md): просветы в кроне, штриховка тени, разрывы силуэта
    for mask_all, conifer_possible in ((tree, True), (shrub, False)):
        lab, n = ndimage.label(mask_all)
        for i in range(1, n + 1):
            comp = lab == i
            ys, xs = np.nonzero(comp)
            if len(xs) < (24 * k) ** 2:
                continue
            ch, cw = ys.max() - ys.min(), xs.max() - xs.min()
            conifer = conifer_possible and (float(tone_local[comp].mean()) < CONIFER_TONE or ch > 1.7 * max(cw, 1))
            core = (heavy < 0.34) & comp
            shade = _shadow_side(comp, core)
            shade = cv2.morphologyEx(shade.astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(5 * k) | 1,) * 2, np.uint8)) > 0
            dep = float(depth[comp].mean())
            sp = (4.6 if conifer else 6.5) * k * (0.7 + 0.6 * dep)
            out["veg"] += _hatch_in(shade, 90.0 if conifer else 64.0, sp, 9 * k, rng, keep=0.6)
            # просветы неба и светлые «окна» в кроне — контуры неправильной формы
            holes = comp & (tone_local > 0.72)
            holes = cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(3 * k) | 1,) * 2, np.uint8)) > 0
            hl, hn = ndimage.label(holes)
            keep = np.zeros(hn + 1, bool)
            if hn:
                sz = ndimage.sum(holes, hl, index=np.arange(1, hn + 1))
                keep[1:] = (sz > (5 * k) ** 2) & (sz < (70 * k) ** 2)
            out["veg"] += _chunk(_outline(keep[hl], tone_local, depth, 9, 0.6, k, rng, border=2), 40 * k, 120 * k, rng, k)

    # скупые группы листьев в тёмных зонах: незамкнутые треугольники неправильной формы
    dark = np.clip((0.36 - heavy) / 0.36, 0, 1) * np.isin(g, sc.VEG_IDS)
    cell = int(max(9, 12 * k))
    veg_mask = np.isin(g, sc.VEG_IDS)
    for y0 in range(0, h - cell, cell):
        for x0 in range(0, w - cell, cell):
            d = dark[y0:y0 + cell, x0:x0 + cell].mean()
            if d < 0.2 or rng.random() > d * 0.12:
                continue
            # скопление: центр и 3–7 групп листьев вокруг, плотнее к центру
            sx = x0 + rng.uniform(0, cell)
            sy = y0 + rng.uniform(0, cell)
            for _ in range(int(rng.integers(3, 8))):
                x = float(sx + rng.normal(0, 1.7 * cell))
                y = float(sy + rng.normal(0, 1.7 * cell))
                xi, yi = int(x), int(y)
                if not (0 <= xi < w and 0 <= yi < h) or not veg_mask[yi, xi] or dark[yi, xi] < 0.1:
                    continue
                sz = cell * rng.uniform(0.5, 1.0) * (0.6 + 0.6 * float(depth[yi, xi]))
                if rng.random() < 0.05:  # галочки — редкий акцент
                    out["veg"].append([(x - sz, y - sz * 0.25), (x, y + sz * 0.3), (x + sz, y - sz * 0.25)])
                else:
                    out["veg"].append(_leaf_group(x, y, sz * 2.0, rng))
    return out


def trunk_lines(polys: list[Polyline], tree_mask: np.ndarray, k: float) -> list[Polyline]:
    """Стволы и крупные ветви: длинные вертикальные линии внутри деревьев (выпрямляются)."""
    h, w = tree_mask.shape
    out: list[Polyline] = []
    for pl in polys:
        a = np.array(pl)
        x0, y0 = a.min(axis=0)
        x1, y1 = a.max(axis=0)
        length = float(np.sum(np.hypot(*np.diff(a, axis=0).T)))
        if length < 45 * k or (y1 - y0) < 2.4 * max(x1 - x0, 1e-6):
            continue
        chord = float(np.hypot(*(a[-1] - a[0])))
        if chord < 0.8 * length:
            continue  # ствол — почти прямая линия
        mx, my = a[len(a) // 2]
        if not tree_mask[min(h - 1, max(0, int(my))), min(w - 1, max(0, int(mx)))]:
            continue
        simp = cv2.approxPolyDP(a.astype(np.float32).reshape(-1, 1, 2), 1.5 * k, False).reshape(-1, 2)
        if len(simp) == 2 or (x1 - x0) < 3 * k:
            simp = np.array([a[np.argmin(a[:, 1])], a[np.argmax(a[:, 1])]])
        out.append([(float(x), float(y)) for x, y in simp])
    return out


def _ellipse(cx: float, cy: float, rx: float, ry: float, n: int, rng: np.random.Generator, wob: float = 0.0, a0: float = 0.0):
    t = np.linspace(a0, a0 + 2 * math.pi + 0.15, n)
    return [(cx + rx * math.cos(a) * (1 + wob * rng.normal()), cy + ry * math.sin(a) * (1 + wob * rng.normal())) for a in t]


def car_lines(groups: np.ndarray, gray: np.ndarray, k: float, rng: np.random.Generator) -> list[Polyline]:
    """Автомобили: форма берётся с самого изображения (контуры остаются в слоях), здесь — то, что даёт объём:
    настоящие колёса по тёмным пятнам, тень на земле под днищем и чуть выступающий нижний край кузова."""
    from . import scene as sc

    mask = _clean(groups == sc.VEHICLE, k, 10)
    lab, n = ndimage.label(mask)
    out: list[Polyline] = []
    H, W = mask.shape
    for i in range(1, n + 1):
        m = lab == i
        ys, xs = np.nonzero(m)
        if len(xs) < (14 * k) ** 2:
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        w, h = x1 - x0, y1 - y0
        if w < 1.3 * h:
            continue
        # колёса: тёмные компактные пятна в нижней трети кузова
        lo = y0 + int(0.5 * h)
        sub = m[lo:y1 + 1, x0:x1 + 1]
        g = gray[lo:y1 + 1, x0:x1 + 1]
        thr = min(0.30, float(np.percentile(g[sub], 25))) if sub.any() else 0.0
        dark = (g < max(thr, 0.12)) & sub
        dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        dl, dn = ndimage.label(dark)
        wheels = []
        for j in range(1, dn + 1):
            wy, wx = np.nonzero(dl == j)
            ww, wh = wx.max() - wx.min() + 1, wy.max() - wy.min() + 1
            if 0.10 * h < wh < 0.65 * h and 0.8 <= ww / wh <= 1.8 and len(wx) > 0.45 * ww * wh * 0.7:
                wheels.append((x0 + wx.min() + ww / 2, lo + wy.min() + wh / 2, ww / 2, wh / 2))
        wheels.sort(key=lambda t: t[0])
        if len(wheels) > 2:  # оставить крайние: передний и задний
            wheels = [wheels[0], wheels[-1]]
        if not wheels:  # колёс не нашли — по пропорциям
            r = 0.2 * h
            wheels = [(x0 + 0.2 * w, y1 - 0.9 * r, 1.1 * r, r), (x0 + 0.8 * w, y1 - 0.9 * r, 1.1 * r, r)]
        # силуэт кузова: детальнее прежнего, но без шума
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        ap = cv2.approxPolyDP(c, 0.010 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
        cut = y1 - 0.12 * h  # днище не обводим: там тень и колёса
        pts = [(float(x), float(y)) for x, y in ap if y < cut]
        if len(pts) > 3:
            out.append(pts)
        for cx, cy, rx, ry in wheels:
            rx, ry = rx * 1.25, ry * 1.2  # шина чуть больше тёмного ядра
            out.append(_ellipse(cx, cy, rx, ry, 26, rng, 0.012))
            out.append(_ellipse(cx, cy, 0.55 * rx, 0.55 * ry, 16, rng, 0.02))
            out.append(_ellipse(cx, cy, 0.2 * rx, 0.2 * ry, 8, rng))
            for fy in np.linspace(-0.8, 0.8, 5):  # частая штриховка шины между внешним и внутренним кругом
                half = rx * math.sqrt(max(1 - fy * fy, 0.0))
                if abs(fy) > 0.5:
                    out.append([(cx - half * 0.92, cy + fy * ry), (cx + half * 0.92, cy + fy * ry)])
        # тень на земле под кузовом: тонкие горизонтальные штрихи со сдвигом вправо-вниз
        sh_h = 0.16 * h
        step = max(2.0 * k, sh_h / 6)
        yy = y1 - 0.06 * h
        while yy < y1 + sh_h and yy < H - 1:
            t = (yy - y1) / sh_h
            xa = x0 + 0.02 * w + max(t, 0) * 0.06 * w
            xb = x1 + 0.10 * w * (0.5 + t) - rng.uniform(0, 0.08) * w
            if xb > xa:
                out.append([(xa, yy), (min(xb, W - 1.0), yy + float(rng.normal(0, 0.3)) * k)])
            yy += step * rng.uniform(0.8, 1.3)
    return out
