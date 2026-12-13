"""CLI: python -m dwgsketch_engine run --input ... --output ..."""

from __future__ import annotations

import argparse
import sys

from . import output
from .config import DENSITY, STYLES
from .pipeline import run


def _parse_clip(s: str | None) -> list[tuple[float, float]] | None:
    if not s:
        return None
    return [(float(a), float(b)) for a, b in (p.split(",") for p in s.split(";") if p)]


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="dwgsketch_engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--input", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--style", default="engrave", choices=sorted(STYLES))
    r.add_argument("--density", default="normal", choices=sorted(DENSITY))
    r.add_argument("--detail", type=int, default=3, choices=range(1, 8))
    r.add_argument("--scene", default="auto", choices=["auto", "on", "off"], help="анализ сцены (модели)")
    r.add_argument("--line-scale", type=float, default=1.0, help="множитель толщины линий")
    r.add_argument("--edge", type=float, default=0.10, help="глубина неровной обрезки краёв, доля длинной стороны (0 — выкл.)")
    r.add_argument("--debug-dir")
    r.add_argument("--clip")
    r.add_argument("--preview")
    r.add_argument("--svg")
    r.add_argument("--dxf")
    sub.add_parser("setup", help="скачать модели заранее")
    a = ap.parse_args(argv)

    if a.cmd == "setup":
        from .scene import setup

        setup()
        print("Модели скачаны.")
        return 0

    def progress(v: int, stage: str) -> None:
        print(f"PROGRESS {v} {stage}", flush=True)

    try:
        res = run(a.input, a.style, a.density, a.detail, progress, _parse_clip(a.clip), a.scene, a.line_scale, a.edge, a.debug_dir)
        output.write_json(res, a.output)
        if a.preview:
            output.write_png(res, a.preview)
        if a.svg:
            output.write_svg(res, a.svg)
        if a.dxf:
            output.write_dxf(res, a.dxf)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR {e}", file=sys.stderr)
        return 1
    from . import scene

    if scene.STUCK:  # брошенный зависший этап (поток) не даст процессу завершиться штатно
        sys.stdout.flush()
        sys.stderr.flush()
        import os

        os._exit(0)
    return 0
