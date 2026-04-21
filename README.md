# qlsc_cubemap

Render the Earth as a **cube** using the Quadrilateralized Spherical Cube
(QLSC) projection, and overlay solar-eclipse paths onto the result.

![Example cubemap](example.png)


Each of the 6 cube faces is a square raster that can be re-assembled into a
classic unfolded "cross" layout, or consumed directly as a set of 6 images
for cube-map texture pipelines. Outputs are written as both `.png` and
`.svg` — the SVG is a raster-in-SVG wrapper (base64-encoded PNG inside an
`<image>` element) so it stays crisp at any display size while preserving
the pixel-exact sampling.

## Features

- QLSC forward and inverse projection via [`qlsc`](https://pypi.org/project/qlsc/)
- Natural-Earth background rendered with [Cartopy](https://scitools.org.uk/cartopy/)
  (land, coastlines, lakes, optional rivers, optional country borders)
- Configurable per-face resolution, feature detail, and colors
- Optional RA/Dec graticule with sub-pixel seam correction (bisected at
  face boundaries, so lines meet exactly at cube edges)
- Solar eclipse overlays from NASA/GSFC Espenak GeoJSON:
  - Default: only the filled "Path of totality"
  - `--eclipse-full`: all 12 features (magnitude lines, partial-eclipse
    limits, central path, totality)
- Overlay mode: composite eclipses onto an already-rendered cubemap
  without recomputing the base map
- Cross layout is position-correct (no per-face flips/rotations)

## Installation

Python 3.10+ is required.

```bash
pip install qlsc cartopy matplotlib numpy pillow scipy shapely
```

Cartopy pulls in Natural-Earth shapefiles on first use; the first render at
a new `--feature-res` will download the data.

## Input data

The tool expects an **eclipse folder** laid out like:

```
eclipse/
├── info.json     # metadata (optional)
└── path.json     # GeoJSON FeatureCollection
```

`path.json` is a GeoJSON `FeatureCollection` whose features have a
`properties.name` of either `Path of totality` (MultiPolygon) or one of the
line features — `Central path`, `Northern/Southern limit of partial
eclipse`, `Northern/Southern line of magnitude=0.2/0.4/0.6/0.8`
(MultiLineString). This is the shape served by NASA/GSFC Espenak's
eclipse predictions.

## CLI

The entry point exposes two subcommands.

### `render` — build a cubemap from scratch

```bash
python qlsc_cubemap.py render \
  -o ./map \
  -r 1024 \
  --feature-res 50m \
  --graticule --graticule-step 15 \
  --borders --rivers \
  --eclipse ./eclipse \
  --formats png,svg
```

Flags:

| flag | meaning |
| --- | --- |
| `-o, --out-dir` | Output directory (faces + cross go here) |
| `-r, --resolution` | Pixels per face edge (default 1024) |
| `--bg-width` | Equirectangular background width (default `max(4096, 4*r)`) |
| `--feature-res` | Natural Earth resolution: `10m`, `50m`, `110m` |
| `--graticule` | Draw RA/Dec graticule |
| `--graticule-step` | Graticule spacing in degrees (default 15) |
| `--borders` / `--rivers` / `--no-lakes` | Toggle feature layers |
| `--eclipse PATH` | Eclipse folder (repeatable) |
| `--eclipse-full` | Draw all 12 eclipse features, not just totality |
| `--land` / `--ocean` / `--coast` | Colors (`#rrggbb` or `#rrggbbaa`) |
| `--eclipse-fill` / `--eclipse-outline` | Eclipse colors |
| `--formats` | Comma-separated: `png`, `svg` (default `png`) |
| `--no-faces` | Skip individual face outputs |
| `--no-cross` | Skip combined cross output |
| `--depth` | QLSC depth (1–30, default 30) |

Output layout:

```
map/
├── faces/
│   ├── face_0.png   # +Z (north polar cap)
│   ├── face_1.png   # RA=0 side (prime meridian-ish)
│   ├── face_2.png   # RA=90 side
│   ├── face_3.png   # RA=180 side
│   ├── face_4.png   # RA=270 side
│   └── face_5.png   # −Z (south polar cap)
├── cubemap_cross.png
└── cubemap_cross.svg   # if svg requested
```

### `overlay` — composite eclipses onto an existing cubemap

```bash
python qlsc_cubemap.py overlay \
  --input ./map \
  -o ./map_with_eclipse \
  ./eclipse ./eclipse_2024 \
  --eclipse-full \
  --formats png,svg
```

The base map is not recomputed — face PNGs are loaded from
`./map/faces/face_*.png`, the eclipse features are rasterised into a single
equirectangular RGBA overlay, sampled through the same QLSC pipeline, and
alpha-composited face-by-face. Missing face PNGs are silently skipped
(the cross layout is only written if all 6 faces were present). Pass any
number of eclipse folders — their features are unioned into one overlay.

## Python API

```python
from pathlib import Path
from qlsc_cubemap import Style, build_cubemap, overlay_eclipses
import json

style = Style(
    graticule=True,
    graticule_step=15.0,
    borders=True,
    rivers=False,
)

# 1. Build a base cubemap (no eclipse yet).
build_cubemap(
    out_dir=Path("map"),
    resolution=1024,
    style=style,
    feature_resolution="50m",
    formats=("png", "svg"),
)

# 2. Later — overlay one or more eclipses.
overlay_eclipses(
    cubemap_dir="map",
    eclipse_dirs=["eclipse", "eclipse_2024"],
    out_dir="map_with_eclipse",
    style=style,
    eclipse_full=True,     # draw all 12 features
    formats=("png", "svg"),
)
```

Or render map + eclipse in one pass:

```python
with open("eclipse/path.json") as f:
    eclipse = json.load(f)

build_cubemap(
    out_dir=Path("map"),
    resolution=1024,
    style=style,
    eclipse_path=eclipse,
    eclipse_full=False,    # only the totality polygon
)
```

## Face orientation

All 6 faces are returned with `+y` up and `+x` east in face-local
coordinates (as produced by `qlsc.QLSC.xy2ang` with `x, y ∈ [-1, 1]`).
The cross layout

```
       [0]
  [4] [1] [2] [3]
       [5]
```

tiles seamlessly with no per-face flips or rotations. The sub-pixel gap
that QLSC rounding can leave at face seams is closed by bisecting each
line-segment face-transition until the crossing is known to ~2⁻³⁰ degrees,
and emitting a boundary-snapped endpoint on both sides of the seam.

## Notes

- SVG output embeds the PNG as base64, so file sizes roughly match the
  PNG plus an ~33% overhead.
- Eclipse features that cross cube seams are rasterised into the
  equirectangular background before cube sampling; this avoids the
  polygon-clipping artifacts that appear when a closed ring is split in
  face-local space.
- For the full 12-feature eclipse rendering, line widths are scaled:
  the central path is drawn 1.4× the base width; limit and magnitude
  lines at 0.7×.
