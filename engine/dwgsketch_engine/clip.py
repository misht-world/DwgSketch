"""Подрезка полилиний по полигону клипа (пиксели оригинала)."""

from __future__ import annotations

from shapely.geometry import LineString, MultiLineString, Polygon

from .config import Layer, Polyline


def clip_layers(layers: list[Layer], clip: list[tuple[float, float]]) -> list[Layer]:
    poly = Polygon(clip)
    if not poly.is_valid:
        poly = poly.buffer(0)
    out: list[Layer] = []
    for layer in layers:
        res: list[Polyline] = []
        for pl in layer.polylines:
            if len(pl) < 2:
                continue
            inter = LineString(pl).intersection(poly)
            geoms = inter.geoms if isinstance(inter, MultiLineString) or hasattr(inter, "geoms") else [inter]
            for g in geoms:
                if g.geom_type == "LineString" and len(g.coords) >= 2:
                    res.append([(float(x), float(y)) for x, y in g.coords])
        out.append(Layer(layer.id, res))
    return out
