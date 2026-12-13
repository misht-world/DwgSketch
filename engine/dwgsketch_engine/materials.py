"""Материалы поверхностей здания по правилам (без новых моделей): стекло, кладка/камень, гладкая стена.

Признаки области SAM (внутри здания): доля класса «стекло» сцены, тёмность относительно стен, энергия мелкой
текстуры и преобладание горизонтальных границ (кладка). Результат — карта классов для оформления.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import scene as sc

PLAIN, GLASS_M, MASONRY = 0, 1, 2
NAMES = ("гладкая стена", "стекло", "кладка/камень")


def material_map(gray: np.ndarray, scn, dark_el: np.ndarray, k: float) -> np.ndarray:
    """uint8 HxW: класс материала на пикселях здания (иначе 255)."""
    g = scn.groups
    out = np.full(gray.shape, 255, np.uint8)
    if scn.regions is None:
        return out
    wall = (g == sc.BUILDING) | (g == sc.OTHER) | (g == sc.GLASS)
    sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8 * k)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    lap = np.abs(cv2.Laplacian(sm, cv2.CV_32F, ksize=3))
    lab = scn.regions
    for r in range(1, int(lab.max()) + 1):
        m = (lab == r) & wall
        area = int(m.sum())
        if area < (14 * k) ** 2:
            continue
        glass_share = float(np.mean(g[m] == sc.GLASS))
        dark_share = float(dark_el[m].mean())
        tex = float(lap[m].mean())
        hv = float(np.abs(gy[m]).mean() / max(np.abs(gx[m]).mean(), 1e-4))
        if glass_share > 0.5 or dark_share > 0.5:
            cls = GLASS_M
        elif tex > 0.030 and hv > 0.9:
            cls = MASONRY
        else:
            cls = PLAIN
        out[m] = cls
    return out


def material_preview(gray: np.ndarray, mat: np.ndarray) -> np.ndarray:
    base = cv2.cvtColor((np.clip(gray, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    out = base.copy()
    for cls, col in ((GLASS_M, (230, 120, 20)), (MASONRY, (30, 120, 230)), (PLAIN, (60, 200, 60))):
        m = mat == cls
        out[m] = (0.45 * base[m] + 0.55 * np.array(col)).astype(np.uint8)
    return out
