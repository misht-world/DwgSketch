"""Загрузка оригинала с учётом EXIF и приведение к рабочему размеру."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps


@dataclass
class Loaded:
    gray: np.ndarray      # float32 0..1, рабочий размер
    rgb: np.ndarray       # uint8, рабочий размер
    scale: float          # рабочий px -> px оригинала
    width: int            # размер оригинала (после EXIF)
    height: int


def load_image(path: str, work_size: int) -> Loaded:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    rgb = img.convert("RGB")
    long_side = max(w, h)
    k = min(4.0, work_size / long_side)
    if abs(k - 1.0) > 1e-6:
        rgb = rgb.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return Loaded(gray=gray, rgb=(arr * 255).astype(np.uint8), scale=1.0 / k, width=w, height=h)
