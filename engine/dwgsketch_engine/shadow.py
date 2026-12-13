"""Тени на стенах зданий: отличаем тень (темнее та же поверхность) от тёмных элементов (стекло, панели, проёмы).

Правило: внутри области SAM (одна стена/материал) тень — это пиксели заметно темнее светлой части этой же области.
Область, тёмная целиком по сравнению со светлыми стенами здания, — тёмный элемент или материал: не штрихуем.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import scene as sc

REL_SHADOW = 0.74   # тень: тон ниже REL_SHADOW от светлого уровня области
REL_DARK_ELEMENT = 0.50  # область, тёмная целиком (< доли светлого уровня стен здания), — не тень
REL_DEEP = 0.42     # темнее доли светлого уровня области — глубокий проём, не тень
MIN_SIDE = 12.0     # минимальный размер тени, в опорных пикселях (×k)


def shadow_maps(gray: np.ndarray, scn, k: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Возвращает (тень, тёмные элементы, глубина тени 0..1). Всё в рабочем разрешении."""
    g = scn.groups
    lum = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0 * k)
    lum = lum / max(float(np.percentile(lum, 99)), 1e-3)
    wall = (g == sc.BUILDING) | (g == sc.OTHER)
    empty = np.zeros(gray.shape, bool)
    if not wall.any() or scn.regions is None:
        return empty, np.zeros(gray.shape, bool), np.zeros(gray.shape, np.float32)

    # светлый уровень стен здания — по всем стенам, чтобы отличать «тёмный материал» от «стена в тени»
    wall_lit = float(np.percentile(lum[wall], 75))
    lab = scn.regions
    n = int(lab.max()) + 1
    shadow = np.zeros(gray.shape, bool)
    dark_el = np.zeros(gray.shape, bool)
    depth = np.zeros(gray.shape, np.float32)
    glass = (g == sc.GLASS) | (scn.glass if getattr(scn, "glass", None) is not None else False)
    for r in range(1, n):
        m = (lab == r) & (wall | glass)
        area = int(m.sum())
        if area < (16 * k) ** 2:
            continue
        glass_share = float(glass[m].mean())
        v = lum[m]
        lit = float(np.percentile(v, 80))
        if glass_share > 0.5 or lit < REL_DARK_ELEMENT * wall_lit:
            dark_el |= m  # стекло или тёмный материал: у него свой контур, штриховка тени тут не нужна
            continue
        deep = m & (lum < REL_DEEP * lit)
        dark_el |= cv2.morphologyEx(deep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((int(5 * k) | 1,) * 2, np.uint8)) > 0
        dm = m & ~glass & (lum < REL_SHADOW * lit) & (lum >= REL_DEEP * lit)
        shadow |= dm
        depth[dm] = np.clip(1.0 - lum[dm] / max(lit * REL_SHADOW, 1e-3), 0, 1)

    # зона вокруг тёмных элементов (рамы, откосы) — не тень: окно не превращаем в «тень вокруг окна»
    near = cv2.dilate(dark_el.astype(np.uint8), np.ones((int(7 * k) | 1,) * 2, np.uint8)) > 0
    shadow &= ~near
    shadow = cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(3 * k) | 1,) * 2, np.uint8))
    shadow = cv2.morphologyEx(shadow, cv2.MORPH_CLOSE, np.ones((int(7 * k) | 1,) * 2, np.uint8)) > 0
    lab_s, ns = ndimage.label(shadow)
    if ns:
        sizes = ndimage.sum(shadow, lab_s, index=np.arange(1, ns + 1))
        keep = np.zeros(ns + 1, bool)
        keep[1:] = sizes >= (MIN_SIDE * k) ** 2
        shadow = keep[lab_s]
    return shadow, dark_el, depth * shadow


def shadow_preview(gray: np.ndarray, shadow: np.ndarray, dark_el: np.ndarray) -> np.ndarray:
    """BGR: серый кадр, тень — красная, тёмные элементы — синие."""
    base = cv2.cvtColor(np.clip(gray * 255, 0, 255).astype(np.uint8) if gray.max() <= 1.5 else gray.astype(np.uint8),
                        cv2.COLOR_GRAY2BGR)
    out = base.copy()
    out[dark_el] = (0.5 * base[dark_el] + 0.5 * np.array([220, 90, 30])).astype(np.uint8)
    out[shadow] = (0.4 * base[shadow] + 0.6 * np.array([40, 40, 230])).astype(np.uint8)
    return out


def shadow_hatch(shadow: np.ndarray, depth: np.ndarray, cfg, k: float, rng: np.random.Generator):
    """Тонкая плотная штриховка тени: основное семейство под одним углом, перекрёстное — только в глубокой тени."""
    from .hatch import hatch_family
    from .perspective import family_lines

    out = []
    if not shadow.any():
        return out
    t = np.where(shadow, 0.0, 1.0).astype(np.float32)
    sp = max(3.0 * k, 2.0)
    out += hatch_family(t, family_lines(t.shape, sp, 0.0, np.zeros(2), None, -58.0), 0.5, cfg, rng)
    deep = np.where(depth > 0.38, 0.0, 1.0).astype(np.float32)
    if (deep < 1).any():
        out += hatch_family(deep, family_lines(deep.shape, sp * 1.1, 0.5, np.zeros(2), None, -20.0), 0.5, cfg, rng)
    return out
