# Changelog

## 0.1.0-alpha.1 — 2026-12-09
- Engine: Canny + skeleton tracing, smoothing and straightening, tone hatching with density build-up and hand-drawn wobble.
- Scene understanding (OneFormer ADE20K Swin-L, Depth Anything V2 Small): class-based rules, aerial perspective.
- Perspective: LSD segments, vanishing points (RANSAC), facade-plane hatching, snapping to verticals/vanishing directions.
- Styles: engrave, sketch, outline; settings: density, detail 1–5.
- AutoCAD plug-in: `DWGSKETCH` (progress, Esc to cancel, one block with layers, replace previous, hide raster).
- Core: result schema v1, pixel→WCS transform, clipping, layer table, limits (xUnit).

### Added after the first internal build
- Engrave: long smooth hatch lines with hierarchical density, cross families, perspective rays on facades; per-vertex widths (taper to zero at the ends).
- Sketch: crisp merged straight lines snapped to vertical/vanishing directions, hand-drawn overshoot (longer for the longest lines, more so towards the sky), grouped hatch strokes, diagonal glass sets, ground lines converging to vanishing points.
- Regions: SAM 2 splits the frame into panels, glazing, slabs, shrubs and paving; building silhouette is a thick line, windows and panels are straightened rectangles.
- Plants: silhouettes (deciduous: curly scalloped; conifers: toothed; shrubs), trunks, sparse clusters of open irregular leaf groups; trees, shrubs, grass, earth, paving, rock and water are separate scene classes.
- Vehicles: schematic cars (body, belt line, window pillars, wheels).
- Three line weights: thin (hatching, plants, fine facade lines; width 0), medium (details), thick (contours; width grows smoothly from 0); weights come from polyline width in fractions of the picture, so blackness does not depend on the insertion scale; `lineScale` in settings.
- Lines of thick/medium layers narrow with distance from the building (depth map).
- Ragged edge: lines near the frame are cut by a random wavy border, 1-2 waves per side, depth up to 10% (`edge` in settings, 0 = off); thick line ends taper to zero.
- Detail levels 1–7 and in-command settings prompt.
- Experimental: facade-element model (SegFormer CMP Facade) disabled by default (`DWGSKETCH_FACADE=1`); results in docs/models.md.
- Shadows on walls: thin dense hatching (`SKETCH_SHADOW`, width 0) only where the same surface is darker; windows, frames and dark materials are told apart and left unhatched.
- Glass: Grounding DINO + SAM regions find glazing; glass gets its own treatment (sparse diagonal glints, no wall shadow). `DWGSKETCH_GLASS=0` disables.
- Vertical building edges (corners, accents) are found separately and drawn as long thick/medium lines (`verticals.py`); edges that protrude into the sky are the main accents (triple weight, shorter minimum length).
- Settings: `confirmReplace` (default false: the previous drawing is replaced without asking), `hideSource` (`yes` by default / `ask` / `no`), `regions` (false disables SAM, glass and shadows).
- Edge cut depth (`edge`) is now asked in the settings step of the command (percent, 0 = off) and remembered in settings.json.
- Facade clean-up: small plants enclosed by the building (balcony flowers) are not outlined, small winding scribbles on walls are dropped.
- Cars are drawn from the real image contours (3/4 silhouette, wheels found by dark blobs, ground shadow) instead of a flat schematic template.
