"""Конвейер этапа 1: загрузка -> контуры -> штриховка -> чистка."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from . import ENGINE_VERSION, SCHEMA_VERSION
from .config import Layer, Polyline, make_config
from .contours import extract_contours
from .hatch import build_hatch_layers
from .loader import load_image

Progress = Callable[[int, str], None]


def _scale(polys: list[Polyline], k: float) -> list[Polyline]:
    return [[(x * k, y * k) for x, y in p] for p in polys]


def run(
    path: str,
    style: str = "engrave",
    density: str = "normal",
    detail: int = 3,
    progress: Progress | None = None,
    clip: list[tuple[float, float]] | None = None,
    scene_mode: str = "auto",
    line_scale: float = 1.0,
    edge: float = 0.10,
    debug_dir: str | None = None,
) -> dict:
    t0 = time.time()
    p = progress or (lambda _v, _s: None)
    base = make_config(style, density, detail)
    warnings: list[str] = []

    p(2, "загрузка")
    img = load_image(path, base.work_size)
    cfg = base.scaled(max(img.gray.shape) / 1280.0)
    scene = None
    if scene_mode != "off":
        try:
            from . import scene as sc

            scene = sc.analyze(img.rgb, progress=p)
            if debug_dir:
                _debug_scene(scene, debug_dir)
        except Exception as e:
            if scene_mode == "on":
                raise
            warnings.append(f"Анализ сцены недоступен ({type(e).__name__}: {e}); использован классический режим.")
    p(45, "контуры")
    contour, details = extract_contours(img.gray, cfg)
    if scene is not None:
        from .contours import filter_by_scene

        contour, details = filter_by_scene(contour, details, scene, detail >= 4, cfg.contour_min_len * 2.5)
    plant_contour: list = []
    fine_lines: list = []
    plant_sil: list = []
    plant_veg: list = []
    plant_branches: list = []
    if scene is not None:
        from . import scene as sc
        from .hatch import _tone_map
        from .plants import plant_layers, trunk_lines

        kk = max(img.gray.shape) / 1280.0
        vegmask = np.isin(scene.groups, sc.VEG_IDS)
        treemask = scene.groups == sc.TREE
        trunks = trunk_lines(contour + details, cv2.dilate(treemask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, kk)
        pl = plant_layers(scene, _tone_map(img.gray, cfg), cfg, kk, np.random.default_rng(5))
        plant_contour = trunks

        plant_branches = []  # ветви отключены: на ложных стволах дают рогатки
        plant_sil = pl["contour"]
        plant_veg = pl["veg"]
        from .plants import car_lines

        cars = car_lines(scene.groups, kk, np.random.default_rng(9))
        plant_contour = plant_contour + [c for c in cars]
        vehmask = scene.groups == sc.VEHICLE

        def not_veg(line):
            x, y = line[len(line) // 2]
            return not vegmask[min(vegmask.shape[0] - 1, max(0, int(y))), min(vegmask.shape[1] - 1, max(0, int(x)))]

        def not_car(line):
            x, y = line[len(line) // 2]
            return not vehmask[min(vehmask.shape[0] - 1, max(0, int(y))), min(vehmask.shape[1] - 1, max(0, int(x)))]

        contour = [c for c in contour if not_veg(c) and not_car(c)]
        details = [c for c in details if not_veg(c) and not_car(c)]
    persp = None
    if scene is not None:
        p(55, "перспектива")
        from . import perspective as ps
        from . import scene as sc

        k = max(img.gray.shape) / 1280.0
        arch = np.isin(scene.groups, [sc.BUILDING, sc.GLASS])
        persp = ps.analyze(img.gray, arch, k)
        if persp is not None and cfg.arch_lines:
            contour, details = _architectural(contour, details, persp, arch, cfg, k, detail >= 5, img.gray, fine_lines)
        if persp is not None and persp.vps:
            contour = ps.snap_polylines(contour, persp, cfg.straight_min_len)
            details = ps.snap_polylines(details, persp, cfg.straight_min_len)
        if persp is not None and debug_dir:
            _debug_persp(img.gray, persp, debug_dir)
    if scene is not None and scene.regions is not None:
        from .regions import boundary_lines, region_groups

        rg = region_groups(scene.regions, scene.groups)
        thick, medium = boundary_lines(scene.regions, scene.groups, rg, cfg, max(img.gray.shape) / 1280.0)
        if persp is not None and persp.vps:
            thick = ps.snap_polylines(thick, persp, cfg.straight_min_len)
            medium = ps.snap_polylines(medium, persp, cfg.straight_min_len)
        contour = contour + thick
        details = details + medium
    if scene is not None:
        from . import scene as sc
        from .verticals import vertical_edges

        vk = max(img.gray.shape) / 1280.0
        vt, vm = vertical_edges(img.gray, np.isin(scene.groups, [sc.BUILDING, sc.GLASS]), vk, 6 + 2 * detail, scene.groups == sc.SKY)
        if persp is not None and persp.vps:
            vt = ps.snap_polylines(vt, persp, cfg.straight_min_len)
            vm = ps.snap_polylines(vm, persp, cfg.straight_min_len)
        contour = _drop_scribbles(contour, np.isin(scene.groups, [sc.BUILDING, sc.GLASS]), vk)
        details = _drop_scribbles(details, np.isin(scene.groups, [sc.BUILDING, sc.GLASS]), vk)
        contour = contour + vt
        details = details + vm
        if debug_dir:
            _log_vertical = len(vt), len(vm)
    if cfg.glass_sets and scene is not None and scene.regions is None:
        from . import scene as sc
        from .handdrawn import opening_frames
        from .hatch import _dark_openings, _tone_map

        t = np.clip(_tone_map(img.gray, cfg) + (1.0 - scene.depth) * 0.12, 0, 1)
        comp = _dark_openings(t, np.isin(scene.groups, [sc.BUILDING, sc.GLASS, sc.OTHER]), cfg)
        frames = opening_frames(comp, max(img.gray.shape) / 1280.0, np.random.default_rng(11))
        if persp is not None and persp.vps:
            frames = ps.snap_polylines(frames, persp, 12.0 * max(img.gray.shape) / 1280.0)
        details = details + frames
    if cfg.overshoot > 0:
        from .handdrawn import hand_polylines

        hrng = np.random.default_rng(7)
        contour = hand_polylines(contour, cfg.overshoot, cfg.double_line, cfg.straight_min_len, hrng)
        details = hand_polylines(details, cfg.overshoot * 0.6, 0.0, cfg.straight_min_len, hrng)
    p(60, "штриховка")
    hatches = build_hatch_layers(img.gray, cfg, scene, persp if persp is not None and persp.vps else None)
    shadow_lines: list = []
    if scene is not None and scene.regions is not None:
        from .shadow import shadow_hatch, shadow_maps, shadow_preview

        sm, dk, sd = shadow_maps(img.gray, scene, max(img.gray.shape) / 1280.0)
        shadow_lines = shadow_hatch(sm, sd, cfg, max(img.gray.shape) / 1280.0, np.random.default_rng(17))
        if debug_dir:
            cv2.imwrite(str(Path(debug_dir) / "shadow.png"), shadow_preview(img.gray, sm, dk))
    glass_lines: list = []
    if scene is not None and scene.glass is not None and scene.glass.any():
        from .glass import glints

        glass_lines = glints(scene.glass, cfg, max(img.gray.shape) / 1280.0, np.random.default_rng(19))
        if debug_dir:
            cv2.imwrite(str(Path(debug_dir) / "glass.png"), (scene.glass * 255).astype(np.uint8))
    p(90, "чистка")

    layers = [Layer("contour", _scale(contour + plant_contour, img.scale)), Layer("detail", _scale(details + plant_branches, img.scale))]
    layers += [Layer(h.id, _scale(h.polylines, img.scale)) for h in hatches if h.id != "veg"]
    if glass_lines:
        layers.append(Layer("glass", _scale(glass_lines, img.scale)))
    if shadow_lines:
        layers.append(Layer("shadow", _scale(shadow_lines, img.scale)))
    # основная масса — самые тонкие линии: мелкие прямые фасада, силуэты и заполнение растений
    thin = fine_lines
    if thin:
        layers.append(Layer("fine", _scale(thin, img.scale)))
    if plant_veg or plant_sil:
        layers.append(Layer("veg", _scale(plant_sil + plant_veg, img.scale)))

    if clip:
        from .clip import clip_layers

        layers = clip_layers(layers, clip)

    layers = _limit(layers, cfg.max_vertices, warnings)
    from .ragged import ragged_edge

    layers = ragged_edge(layers, img.width, img.height, edge, np.random.default_rng(31))
    from . import scene as sc
    from .widths import make_plan, taper_widths

    k_ref = max(img.width, img.height) / 1280.0
    plan = None
    if scene is not None:
        plan = make_plan(scene.depth, scene.groups == sc.SKY, img.scale, np.isin(scene.groups, [sc.BUILDING, sc.GLASS]))
    widths: dict[str, list[list[float]]] = taper_widths(layers, k_ref, line_scale, plan)
    if cfg.variable_width:
        from .hatch import _tone_map
        from .widths import assign_widths

        widths.update(assign_widths(layers, _tone_map(img.gray, cfg), img.scale, k_ref))
    n_poly = sum(len(layer.polylines) for layer in layers)
    n_vert = sum(len(pl) for layer in layers for pl in layer.polylines)
    p(100, "готово")
    return {
        "schemaVersion": SCHEMA_VERSION,
        "engineVersion": ENGINE_VERSION,
        "image": {"width": img.width, "height": img.height, "source": path.replace("\\", "/").split("/")[-1]},
        "style": style,
        "layers": [
            {
                "id": layer.id,
                "polylines": [[[round(x, 2), round(y, 2)] for x, y in pl] for pl in layer.polylines],
                **({"widths": widths[layer.id]} if layer.id in widths else {"width": 0.0}),
            }
            for layer in layers
        ],
        "stats": {"polylines": n_poly, "vertices": n_vert, "seconds": round(time.time() - t0, 2)},
        "warnings": warnings,
    }


def _drop_scribbles(lines, wall: np.ndarray, k: float):
    """Мелкие извилистые каракули внутри стены (силуэты цветов в балконах, пятна): на фасаде это мусор, не архитектура."""
    h, w = wall.shape
    near = cv2.blur(wall.astype(np.float32), (int(41 * k) | 1,) * 2) > 0.45  # окружена стеной, даже если центр — цветок в балконе
    wall = wall | near
    out = []
    for ln in lines:
        a = np.asarray(ln, float)
        if len(a) < 5:
            out.append(ln)
            continue
        ext = float(np.hypot(*(a.max(0) - a.min(0))))
        path = float(np.hypot(*np.diff(a, axis=0).T).sum())
        cx, cy = a.mean(0)
        inside = 0 <= int(cy) < h and 0 <= int(cx) < w and wall[int(cy), int(cx)]
        if inside and ext < 90 * k and path > 1.5 * max(ext, 1.0):
            continue
        out.append(ln)
    return out


def _architectural(contour, details, persp, arch, cfg, k, keep_texture=False, gray=None, fine_out=None):
    """Здание — чёткие прямые вместо волнистых контуров Canny; силуэт и всё вне здания остаётся."""
    from . import perspective as ps

    h, w = arch.shape

    def inside(pl):
        x, y = pl[len(pl) // 2]
        return bool(arch[min(h - 1, max(0, int(y))), min(w - 1, max(0, int(x)))])

    def length(pl):
        a = np.array(pl)
        return float(np.sum(np.hypot(*np.diff(a, axis=0).T)))

    keep_len = 70.0 * k
    contour = [pl for pl in contour if not inside(pl) or len(pl) == 2]  # на здании — только прямые
    details = [pl for pl in details if keep_texture or not inside(pl)]
    lines = ps.merge_segments(persp.segments, 26.0 * k, gap=16.0 * k)
    near = cv2.dilate(arch.astype(np.uint8), np.ones((int(15 * k) | 1,) * 2, np.uint8)) > 0

    def on_building(pl):
        # отрезки перспективы нужны только на здании: оба конца и середина рядом с его маской
        pts = (pl[0], pl[len(pl) // 2], pl[-1])
        return all(near[min(h - 1, max(0, int(y))), min(w - 1, max(0, int(x)))] for x, y in pts)

    inner = cv2.erode(arch.astype(np.uint8), np.ones((int(7 * k) | 1,) * 2, np.uint8)) > 0
    fine_out = fine_out if fine_out is not None else details
    fine = ps.fine_lines(gray, inner, k) if gray is not None else []
    fine = [pl for pl in fine if length(pl) < 90.0 * k]
    fine_out.extend(fine)
    for pl in filter(on_building, lines):
        (contour if length(pl) >= 90.0 * k else details).append(pl)
    return contour, details


def _debug_scene(scene, folder: str) -> None:
    import os

    import cv2
    import numpy as np

    os.makedirs(folder, exist_ok=True)
    pal = np.array([(235, 206, 135), (140, 140, 140), (255, 160, 60), (40, 130, 40), (110, 200, 110), (170, 220, 90),
                    (110, 150, 190), (160, 120, 90), (120, 120, 160), (230, 120, 60), (200, 60, 200), (60, 60, 220),
                    (0, 0, 0)], np.uint8)
    if scene.facade is not None:
        fp = np.array([(0, 0, 0), (255, 255, 255), (200, 200, 200), (255, 0, 0), (0, 160, 255), (0, 200, 0), (200, 0, 200),
                       (0, 200, 200), (120, 120, 0), (0, 120, 120), (255, 120, 0), (120, 0, 255), (255, 0, 120)], np.uint8)
        cv2.imwrite(os.path.join(folder, "facade.png"), fp[scene.facade][..., ::-1])
    cv2.imwrite(os.path.join(folder, "groups.png"), pal[scene.groups][..., ::-1])
    cv2.imwrite(os.path.join(folder, "depth.png"), (scene.depth * 255).astype(np.uint8))


def _debug_persp(gray, persp, folder: str) -> None:
    import os

    import cv2

    os.makedirs(folder, exist_ok=True)
    im = cv2.cvtColor((gray * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for s in persp.segments:
        cv2.line(im, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (0, 200, 0), 1)
    cols = [(0, 0, 255), (255, 0, 0)]
    h, w = gray.shape
    for i, vp in enumerate(persp.vps):
        if abs(vp[2]) > 1e-9:
            x, y = vp[0] / vp[2], vp[1] / vp[2]
            if abs(x) < 3 * w and abs(y) < 3 * h:
                cv2.circle(im, (int(x), int(y)), 12, cols[i], 3)
    cv2.imwrite(os.path.join(folder, "perspective.png"), im)
    if persp.planes is not None:
        cv2.imwrite(os.path.join(folder, "planes.png"), (persp.planes.astype(np.int16) * 120 + 60).clip(0, 255).astype(np.uint8))


def _limit(layers: list[Layer], max_vertices: int, warnings: list[str]) -> list[Layer]:
    total = sum(len(pl) for layer in layers for pl in layer.polylines)
    if total <= max_vertices:
        return layers
    warnings.append(f"Слишком много вершин ({total}); штриховка прорежена.")
    ratio = max_vertices / total
    out = []
    for layer in layers:
        if layer.id.startswith("hatch_"):
            step = max(2, round(1 / ratio))
            out.append(Layer(layer.id, layer.polylines[::step]))
        else:
            out.append(layer)
    return out


