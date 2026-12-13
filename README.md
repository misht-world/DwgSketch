# DwgSketch

AutoCAD 2021 plug-in + local Python engine that turns a raster image in a drawing (a photo or render of a building or view) into a black-and-white hand-drawn style line art — engraving or architectural sketch. The result is plain polylines in DWG, meant for albums and presentations. Fully local and free.

## Features
- One command, `DWGSKETCH`: pick a raster, pick a style — a block appears on top of the raster (position, rotation, scale and clip respected).
- Styles: **Engrave** (dense cross-hatching), **Sketch** (lighter), **Outline** (almost no tone).
- Scene understanding (OneFormer + Depth Anything V2 Small): empty sky, scribbled foliage, horizontal strokes for ground and water, lighter background.
- Perspective: straight edges are straightened, facade hatching converges to vanishing points.
- Layers `SKETCH_CONTOUR`, `SKETCH_DETAIL`, `SKETCH_HATCH_1…N`, `SKETCH_VEG` with per-layer lineweights.

## Install (Windows, AutoCAD 2021)
1. Python 3.11+ required (python.org). An NVIDIA GPU is recommended (CUDA); CPU works but is slower.
2. Unpack the release, close AutoCAD and run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -NoBuild
   ```
   It creates the engine environment (`engine\.venv`, PyTorch ~3 GB), downloads the models (~0.9 GB to `%LOCALAPPDATA%\DwgSketch\models`), installs the plug-in to `%APPDATA%\Autodesk\ApplicationPlugins` and writes `%APPDATA%\DwgSketch\settings.json`.
3. In AutoCAD: `IMAGEATTACH`, then `DWGSKETCH`.

From source: `scripts\install.ps1` (builds the plug-in itself).

## Settings (`%APPDATA%\DwgSketch\settings.json`)
`style` (`engrave`/`sketch`/`outline`), `density` (`light`/`normal`/`dense`), `detail` (1–7; 5 very detailed, 6–7 maximum), `pythonPath`, `enginePath`. Device: env var `DWGSKETCH_DEVICE=cpu|cuda`.

## Limits (v1)
`RasterImage` only; raster must lie in the XY plane; output is line work, not editable smart geometry. See `docs/manual-tests.md` and `docs/models.md`. MIT license; model weight licenses are listed in `docs/models.md`.
