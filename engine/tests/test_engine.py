import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dwgsketch_engine import cli
from dwgsketch_engine.clip import clip_layers
from dwgsketch_engine.config import Layer
from dwgsketch_engine.hatch import hatch_mask
from dwgsketch_engine.pipeline import run

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _synthetic(tmp_path):
    a = np.full((200, 300, 3), 255, np.uint8)
    a[50:150, 80:220] = 40  # тёмный прямоугольник
    p = tmp_path / "rect.png"
    Image.fromarray(a).save(p)
    return str(p)


def test_pipeline_schema(tmp_path):
    res = run(_synthetic(tmp_path), scene_mode="off")
    assert res["schemaVersion"] == 1
    assert res["image"] == {"width": 300, "height": 200, "source": "rect.png"}
    ids = [layer["id"] for layer in res["layers"]]
    assert ids[:2] == ["contour", "detail"] and "hatch_1" in ids
    assert res["stats"]["polylines"] > 0
    contour = next(layer for layer in res["layers"] if layer["id"] == "contour")["polylines"]
    xs = [x for pl in contour for x, _ in pl]
    assert min(xs) > 70 and max(xs) < 230  # контур лежит у прямоугольника


def test_hatch_inside_mask():
    m = np.zeros((100, 100), bool)
    m[20:80, 20:80] = True
    lines = hatch_mask(m, 0, 10, 3)
    assert lines and all(20 <= y <= 80 for pl in lines for _, y in pl)


def test_clip():
    layers = [Layer("contour", [[(0, 5), (100, 5)]])]
    out = clip_layers(layers, [(10, 0), (50, 0), (50, 10), (10, 10)])
    assert out[0].polylines == [[(10.0, 5.0), (50.0, 5.0)]]


def test_cli(tmp_path):
    out = tmp_path / "r.json"
    code = cli.main(["run", "--input", _synthetic(tmp_path), "--output", str(out),
                     "--dxf", str(tmp_path / "r.dxf"), "--preview", str(tmp_path / "r.png"),
                     "--svg", str(tmp_path / "r.svg"), "--scene", "off", "--clip", "0,0;150,0;150,200;0,200"])
    assert code == 0 and json.loads(out.read_text("utf-8"))["schemaVersion"] == 1


def test_cli_missing_file(tmp_path):
    assert cli.main(["run", "--input", str(tmp_path / "no.png"), "--output", str(tmp_path / "x.json"), "--scene", "off"]) == 1


def test_example_runs():
    img = next(EXAMPLES.glob("*.jpg"), None)
    if img is None:
        pytest.skip("нет примеров в examples/ (картинки в репозиторий не входят)")
    assert run(str(img), scene_mode="off")["stats"]["polylines"] > 100


def test_detail_levels_monotonic(tmp_path):
    p = _synthetic(tmp_path)
    counts = [run(p, detail=d, scene_mode="off")["stats"]["vertices"] for d in (1, 3, 5)]
    assert counts[0] <= counts[1] <= counts[2]


def test_straight_edges_become_segments():
    import numpy as np

    from dwgsketch_engine.config import make_config
    from dwgsketch_engine.contours import smooth_chain
    pts = np.array([(float(x), 10.0 + (0.3 if x % 2 else 0.0)) for x in range(100)])
    out = smooth_chain(pts, make_config("engrave", "normal"))
    assert len(out) == 2


def test_group_lut_and_scene_rules():
    import numpy as np

    from dwgsketch_engine import scene as sc
    from dwgsketch_engine.config import make_config
    from dwgsketch_engine.contours import filter_by_scene
    from dwgsketch_engine.hatch import build_hatch_layers

    lut = sc._group_lut({0: "wall", 1: "sky", 2: "tree", 3: "swimming pool", 4: "windowpane, window"})
    assert list(lut) == [sc.BUILDING, sc.SKY, sc.TREE, sc.WATER, sc.GLASS]

    groups = np.full((100, 100), sc.BUILDING, np.uint8)
    groups[:40] = sc.SKY
    scene = sc.Scene(groups=groups, depth=np.ones((100, 100), np.float32))
    c, _d = filter_by_scene([[(10.0, 10.0), (50.0, 12.0)], [(10.0, 70.0), (60.0, 70.0)]], [], scene, False, 20)
    assert len(c) == 1 and c[0][0][1] == 70.0  # линия внутри неба убрана

    gray = np.full((100, 100), 0.1, np.float32)
    layers = build_hatch_layers(gray, make_config("engrave", "normal").scaled(100 / 1280), scene)
    ys = [y for layer in layers for pl in layer.polylines for _, y in pl]
    assert ys and min(ys) > 30  # в небе штриховки нет


def test_vanishing_point_found_and_snap():
    import cv2
    import numpy as np

    from dwgsketch_engine import perspective as ps

    img = np.full((600, 1000), 255, np.uint8)
    vp = np.array([2000.0, 250.0])
    rng = np.random.default_rng(0)
    for y in np.linspace(150, 450, 14):
        x0 = 100 + rng.uniform(0, 100)
        p0 = np.array([x0, y])
        d = (vp - p0) / np.linalg.norm(vp - p0)
        p1 = p0 + d * 500
        cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), 0, 2)
    res = ps.analyze(img.astype(np.float32) / 255.0, None, 1.0)
    assert res is not None and res.vps
    v = res.vps[0]
    assert abs(v[0] / v[2] - 2000) < 400 and abs(v[1] / v[2] - 250) < 100

    # почти вертикальный отрезок становится вертикальным
    out = ps.snap_polylines([[(100.0, 100.0), (103.0, 300.0)]], res, 30.0)
    assert abs(out[0][0][0] - out[0][1][0]) < 1e-6


def test_family_lines_cover_image():
    import numpy as np

    from dwgsketch_engine.perspective import family_lines

    lines = family_lines((100, 200), 10.0, 0.0, np.array([100.0, 50.0]), None, 90.0)
    assert 15 <= len(lines) <= 25


def test_hatch_runs_bridge_gaps_and_drop_short():
    import numpy as np

    from dwgsketch_engine.hatch import _runs

    row = np.zeros(200, bool)
    row[10:60] = True
    row[65:120] = True      # разрыв 5 — перекрывается
    row[150:155] = True     # короткий обрывок — отбрасывается
    assert _runs(row, gap=10, min_run=30) == [(10, 120)]


def test_merge_segments_joins_collinear():
    import numpy as np

    from dwgsketch_engine.perspective import merge_segments

    segs = np.array([[0, 10, 40, 10], [45, 10.5, 90, 10.5], [0, 50, 30, 50]], float)
    out = merge_segments(segs, min_len=20, gap=10)
    lengths = sorted(abs(p[1][0] - p[0][0]) for p in out)
    assert len(out) == 2 and lengths[0] < 40 and lengths[1] > 85


def test_sketch_overshoot_extends_lines():
    import numpy as np

    from dwgsketch_engine.handdrawn import hand_polylines

    out = hand_polylines([[(0.0, 0.0), (100.0, 0.0)]], 8.0, 0.0, 30.0, np.random.default_rng(1))
    assert abs(out[0][1][0] - out[0][0][0]) >= 99.0


def test_widths_taper_and_follow_tone():
    import numpy as np

    from dwgsketch_engine.config import Layer
    from dwgsketch_engine.widths import assign_widths

    tone = np.ones((100, 300), np.float32)
    tone[:, 150:] = 0.0  # правая половина чёрная
    layers = [Layer("hatch_1", [[(0.0, 50.0), (299.0, 50.0)]]), Layer("contour", [[(0.0, 5.0), (10.0, 5.0)]])]
    res = assign_widths(layers, tone, 1.0, 1.0)
    assert "contour" not in res
    w = res["hatch_1"][0]
    assert len(w) == len(layers[0].polylines[0]) > 5
    assert w[0] < w[len(w) // 2 - 3] and w[-1] < w[-5]      # сужение к концам
    assert max(w[len(w) // 2 + 2:]) > max(w[: len(w) // 2 - 2])  # в тёмном шире


def test_glass_openings_found():
    import numpy as np

    from dwgsketch_engine.config import make_config
    from dwgsketch_engine.hatch import _dark_openings

    tone = np.ones((200, 300), np.float32)
    tone[80:120, 120:150] = 0.1
    arch = np.ones_like(tone, bool)
    comp = _dark_openings(tone, arch, make_config("sketch", "normal").scaled(0.3))
    assert comp[100, 135] and not comp[10, 10]


def test_layer_width_scales_with_image_not_with_style():
    from dwgsketch_engine.widths import layer_width

    assert layer_width("contour", 1.0) > 4 * layer_width("hatch_1", 1.0)
    assert abs(layer_width("contour", 3.0) - 3 * layer_width("contour", 1.0)) < 1e-9
    assert abs(layer_width("contour", 1.0, 2.0) - 2 * layer_width("contour", 1.0)) < 1e-9


def test_ragged_edge_cuts_only_near_border():
    import numpy as np

    from dwgsketch_engine.config import Layer
    from dwgsketch_engine.ragged import ragged_edge

    far = [(500.0, 500.0), (600.0, 520.0)]
    edge = [(0.0, 500.0), (1000.0, 500.0)]
    out = ragged_edge([Layer("x", [far, edge])], 1000, 1000, 0.08, np.random.default_rng(1))[0].polylines
    assert far in out
    assert all(0 < p[0] < 1000 for pl in out for p in pl if pl is not far)
    assert ragged_edge([Layer("x", [edge])], 1000, 1000, 0, np.random.default_rng(1))[0].polylines == [edge]


def test_shadow_separates_shade_from_dark_element():
    from types import SimpleNamespace

    import numpy as np

    from dwgsketch_engine import scene as sc
    from dwgsketch_engine.shadow import shadow_maps

    h, w = 200, 300
    gray = np.full((h, w), 0.8, np.float32)
    gray[:, 150:] = 0.5   # затенённая часть той же стены
    gray[40:90, 30:80] = 0.1  # окно — тёмный элемент
    lab = np.ones((h, w), np.int32)
    scn = SimpleNamespace(groups=np.full((h, w), sc.BUILDING, np.uint8), regions=lab)
    shadow, dark, _ = shadow_maps(gray, scn, 1.0)
    assert shadow[100:190, 200:290].mean() > 0.8
    assert shadow[50:80, 40:70].mean() < 0.1
    assert dark[50:80, 40:70].mean() > 0.8


def test_vertical_edges_finds_corner():
    import numpy as np

    from dwgsketch_engine.verticals import vertical_edges

    g = np.full((300, 300), 0.85, np.float32)
    g[:, 150:] = 0.35  # две грани здания с вертикальным ребром на x=150
    g[0:40, :] = 0.9
    b = np.ones((300, 300), bool)
    thick, medium = vertical_edges(g, b, 1.0, 8)
    lines = thick + medium
    assert lines
    xs = [(a[0] + b2[0]) / 2 for a, b2 in lines]
    assert any(abs(x - 150) < 4 for x in xs)
