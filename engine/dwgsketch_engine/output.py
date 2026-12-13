"""Вывод: result.json, PNG/SVG/DXF-превью."""

from __future__ import annotations

import json

import cv2
import ezdxf
import numpy as np

LAYER_COLOR_ORDER = ["contour", "detail"]


def write_json(result: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


def write_png(result: dict, path: str, supersample: int = 4) -> None:
    w, h = result["image"]["width"], result["image"]["height"]
    k = supersample
    canvas = np.full((h * k, w * k), 255, np.uint8)
    for layer in result["layers"]:
        thick = 1
        widths = layer.get("widths")
        for idx, pl in enumerate(layer["polylines"]):
            if widths:
                pts = (np.array(pl, dtype=np.float32) * k).round().astype(np.int32)
                for i in range(len(pts) - 1):
                    t = max(1, round((widths[idx][i] + widths[idx][i + 1]) / 2 * k))
                    cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), 0, t, cv2.LINE_AA)
                continue
            pts = (np.array(pl, dtype=np.float32) * k).round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, 0, thick, cv2.LINE_AA)
    small = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, small)


def write_svg(result: dict, path: str) -> None:
    w, h = result["image"]["width"], result["image"]["height"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
             f'<rect width="{w}" height="{h}" fill="white"/>']
    for layer in result["layers"]:
        sw = 1.0 if layer["id"] in ("contour", "detail") else 0.3
        d = " ".join("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pl) for pl in layer["polylines"])
        parts.append(f'<path id="{layer["id"]}" d="{d}" fill="none" stroke="black" stroke-width="{sw}"/>')
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def write_dxf(result: dict, path: str) -> None:
    h = result["image"]["height"]
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    for layer in result["layers"]:
        name = "SKETCH_" + layer["id"].upper()
        doc.layers.add(name, color=7)
        ws = layer.get("widths")
        for idx, pl in enumerate(layer["polylines"]):
            if ws:
                pts = [(x, h - y, ws[idx][i], ws[idx][i + 1] if i + 1 < len(pl) else 0, 0) for i, (x, y) in enumerate(pl)]
                msp.add_lwpolyline(pts, format="xyseb", dxfattribs={"layer": name})
            else:
                msp.add_lwpolyline([(x, h - y) for x, y in pl],
                                   dxfattribs={"layer": name})
    doc.saveas(path)
