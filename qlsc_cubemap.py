"""QLSC Cubemap: render the Earth as a cube using the Quadrilateralized Spherical Cube projection.

Pipeline (raster-in-SVG):
  1. Render a global equirectangular (PlateCarree) background image using Cartopy /
     Natural Earth features at a chosen resolution and style.
  2. For each of the 6 QLSC cube faces, build an (R, R) grid of face-local (x, y)
     coordinates in [-1, 1], convert each to (ra, dec) via qlsc.xy2ang, and
     bilinearly sample the background image.
  3. Optionally overlay a graticule and the solar eclipse "Path of totality" by
     forward-projecting their lon/lat vertices through qlsc.ang2ipix_xy and
     rasterising the resulting per-face geometry.
  4. Write outputs as PNG (pure raster) and SVG (PNG embedded as base64).

Face orientation (empirically verified against qlsc 1.0.6):
  - For side faces 1-4: +x points east (increasing RA), +y points north (dec).
  - For face 0 (top, dec=+90): y=-1 edge faces RA=0 (adjacent to face 1).
  - For face 5 (bot, dec=-90): y=+1 edge faces RA=0 (adjacent to face 1).
  - The standard cross layout [0]/[4][1][2][3]/[5] tiles seamlessly with no
    per-face flips or rotations.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from qlsc import QLSC
from scipy.ndimage import map_coordinates
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.geometry import shape as shapely_shape

SIDE_FACES = (1, 2, 3, 4)
ALL_FACES = (0, 1, 2, 3, 4, 5)

# Cross layout positions in units of face-size (col, row)
CROSS_POSITIONS = {
    0: (1, 0),
    4: (0, 1),
    1: (1, 1),
    2: (2, 1),
    3: (3, 1),
    5: (1, 2),
}


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
@dataclass
class Style:
    land: str = "#c8b98e"
    ocean: str = "#a4c4dd"
    coast: str = "#5a4d2e"
    coast_width: float = 0.6
    borders: bool = False
    border_color: str = "#7a6a3a"
    border_width: float = 0.3
    rivers: bool = False
    river_color: str = "#4a8bb8"
    lakes: bool = True
    lake_color: str = "#a4c4dd"
    graticule: bool = False
    graticule_color: str = "#00000055"
    graticule_width: float = 0.8
    graticule_step: float = 15.0
    eclipse_fill: str = "#00000088"
    eclipse_outline: str = "#000000"
    eclipse_width: float = 1.0
    background_color: str = "#ffffff"  # cross-layout empty cells


# ---------------------------------------------------------------------------
# Global background
# ---------------------------------------------------------------------------
def render_background(
    width: int,
    style: Style,
    feature_resolution: str = "110m",
    eclipse_path: dict | None = None,
    eclipse_full: bool = False,
) -> np.ndarray:
    """Render a global PlateCarree RGB raster of width x (width/2) pixels.

    If ``eclipse_path`` is provided the "Path of totality" polygon is baked
    directly into the background. Letting the same bilinear sampler handle the
    overlay avoids the polygon-clipping artifacts that appear when splitting a
    closed ring across cube faces in face-local space. When ``eclipse_full`` is
    True, all 12 eclipse features (magnitude lines, partial limits, central
    path, totality) are drawn instead of only the totality polygon.
    """
    height = width // 2
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor(style.ocean)
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.PlateCarree())
    ax.set_global()
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_axis_off()
    ax.set_facecolor(style.ocean)

    land = cfeature.NaturalEarthFeature(
        "physical", "land", feature_resolution, facecolor=style.land, edgecolor="none"
    )
    ax.add_feature(land, zorder=1)

    coast = cfeature.NaturalEarthFeature(
        "physical",
        "coastline",
        feature_resolution,
        facecolor="none",
        edgecolor=style.coast,
        linewidth=style.coast_width,
    )
    ax.add_feature(coast, zorder=2)

    if style.lakes:
        lakes = cfeature.NaturalEarthFeature(
            "physical", "lakes", feature_resolution, facecolor=style.lake_color, edgecolor=style.coast, linewidth=style.coast_width * 0.6
        )
        ax.add_feature(lakes, zorder=3)
    if style.rivers:
        rivers = cfeature.NaturalEarthFeature(
            "physical", "rivers_lake_centerlines", feature_resolution, facecolor="none", edgecolor=style.river_color, linewidth=style.coast_width * 0.7
        )
        ax.add_feature(rivers, zorder=4)
    if style.borders:
        borders = cfeature.NaturalEarthFeature(
            "cultural", "admin_0_boundary_lines_land", feature_resolution, facecolor="none", edgecolor=style.border_color, linewidth=style.border_width
        )
        ax.add_feature(borders, zorder=5)

    if eclipse_path is not None:
        _add_eclipse_features(ax, eclipse_path, style, include_all=eclipse_full)

    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    arr = np.asarray(buf)[..., :3].copy()
    plt.close(fig)
    return arr


def _add_eclipse_features(
    ax, eclipse_path: dict, style: Style, include_all: bool = False
) -> None:
    """Add eclipse features onto a PlateCarree axes.

    By default only the ``Path of totality`` polygon is drawn (filled +
    outlined). With ``include_all=True`` every feature is drawn — polygons
    filled, LineStrings stroked — so magnitude lines, partial-eclipse limits,
    and the central path are also rendered.
    """
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    fill = _hex_to_mpl_rgba(style.eclipse_fill, default_alpha=0x88)
    outline = _hex_to_mpl_rgba(style.eclipse_outline, default_alpha=0xFF)

    for feat in eclipse_path.get("features", []):
        name = feat.get("properties", {}).get("name", "")
        is_totality = name == "Path of totality"
        if not include_all and not is_totality:
            continue

        try:
            geom = shapely_shape(feat["geometry"])
        except Exception:
            continue

        if isinstance(geom, (Polygon, MultiPolygon)):
            polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
            for poly in polys:
                verts: list[tuple[float, float]] = []
                codes: list[int] = []
                for ring in [poly.exterior, *poly.interiors]:
                    ring_coords = list(ring.coords)
                    if not ring_coords:
                        continue
                    verts.append(ring_coords[0])
                    codes.append(MplPath.MOVETO)
                    for pt in ring_coords[1:]:
                        verts.append(pt)
                        codes.append(MplPath.LINETO)
                    codes[-1] = MplPath.CLOSEPOLY
                if not verts:
                    continue
                path = MplPath(verts, codes)
                patch = PathPatch(
                    path,
                    facecolor=fill,
                    edgecolor=outline,
                    linewidth=style.eclipse_width,
                    transform=ccrs.PlateCarree(),
                    zorder=10,
                )
                ax.add_patch(patch)
        elif isinstance(geom, (LineString, MultiLineString)):
            lines = [geom] if isinstance(geom, LineString) else list(geom.geoms)
            # central path gets a bolder stroke; other lines slightly thinner
            is_central = name == "Central path"
            lw = style.eclipse_width * (1.4 if is_central else 0.7)
            for line in lines:
                xs, ys = zip(*line.coords)
                ax.plot(
                    xs,
                    ys,
                    color=outline,
                    linewidth=lw,
                    solid_capstyle="round",
                    solid_joinstyle="round",
                    transform=ccrs.PlateCarree(),
                    zorder=10,
                )


def _hex_to_mpl_rgba(value: str, default_alpha: int = 0xFF) -> tuple[float, float, float, float]:
    r, g, b, a = _rgba_from_hex(value, default_alpha=default_alpha)
    return (r / 255.0, g / 255.0, b / 255.0, a / 255.0)


# ---------------------------------------------------------------------------
# Per-face sampling
# ---------------------------------------------------------------------------
def face_xy_grid(face: int, resolution: int, q: QLSC) -> tuple[np.ndarray, np.ndarray]:
    """Return (ra, dec) arrays of shape (resolution, resolution) for the face.

    Pixel (row=0, col=0) corresponds to face-local (x=-1, y=+1), i.e. the
    image has +y pointing up in the QLSC face coordinates.
    """
    lin = np.linspace(-1.0, 1.0, resolution)
    X, Y = np.meshgrid(lin, lin[::-1], indexing="xy")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    radec = q.xy2ang(facenum=face, points=pts)
    ra = radec[:, 0].reshape(resolution, resolution)
    dec = radec[:, 1].reshape(resolution, resolution)
    return ra, dec


def sample_background(bg: np.ndarray, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Bilinearly sample the equirectangular background at the given ra/dec."""
    h, w = bg.shape[:2]
    lon = np.where(ra > 180.0, ra - 360.0, ra)
    lat = dec

    # Convert to fractional pixel coordinates.
    # The background covers lon in [-180, 180] across w pixels, lat in [90, -90]
    # across h pixels (top row = +90).
    px = (lon + 180.0) / 360.0 * (w - 1)
    py = (90.0 - lat) / 180.0 * (h - 1)

    out = np.zeros(ra.shape + (bg.shape[-1],), dtype=np.uint8)
    for c in range(bg.shape[-1]):
        out[..., c] = map_coordinates(
            bg[..., c].astype(np.float32), [py, px], order=1, mode="wrap"
        ).astype(np.uint8)
    return out


def render_face(face: int, resolution: int, q: QLSC, bg: np.ndarray) -> Image.Image:
    ra, dec = face_xy_grid(face, resolution, q)
    rgb = sample_background(bg, ra, dec)
    return Image.fromarray(rgb, mode="RGB")


# ---------------------------------------------------------------------------
# Vector overlays (forward-projected, rasterised per face)
# ---------------------------------------------------------------------------
def _pixel_from_face_xy(x: float, y: float, resolution: int) -> tuple[float, float]:
    """Convert face-local (x, y) in [-1, 1] to pixel (col, row).

    y=+1 maps to row 0 (top) so image orientation matches :func:`face_xy_grid`.
    """
    col = (x + 1.0) * 0.5 * (resolution - 1)
    row = (1.0 - y) * 0.5 * (resolution - 1)
    return col, row


def _project_one(q: QLSC, lon: float, lat: float) -> tuple[int, float, float]:
    """Project a single (lon, lat) to ``(face, x, y)`` with x, y in [-1, 1]."""
    ra = lon if lon >= 0 else lon + 360.0
    res = q.ang2ipix_xy(ra=float(ra), dec=float(lat))
    return int(res["facenum"]), float(res["x"]) * 2.0, float(res["y"]) * 2.0


def _bisect_face_boundary(
    q: QLSC,
    lon_a: float,
    lat_a: float,
    face_a: int,
    lon_b: float,
    lat_b: float,
    face_b: int,
    iterations: int = 30,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Bisect the (lon, lat) segment A->B to land close to the face boundary.

    Returns ``((x_a, y_a), (x_b, y_b))``: the face-local projections of a point
    just inside ``face_a`` and a point just inside ``face_b``, both lying within
    ~2^-30 degrees of the crossing. Closes the sub-pixel gap that would
    otherwise appear at cube seams.
    """
    for _ in range(iterations):
        lon_m = 0.5 * (lon_a + lon_b)
        lat_m = 0.5 * (lat_a + lat_b)
        f_m, _, _ = _project_one(q, lon_m, lat_m)
        if f_m == face_a:
            lon_a, lat_a = lon_m, lat_m
        elif f_m == face_b:
            lon_b, lat_b = lon_m, lat_m
        else:
            break  # hit a third (corner) face — stop bisection
    _, xa, ya = _project_one(q, lon_a, lat_a)
    _, xb, yb = _project_one(q, lon_b, lat_b)
    return (xa, ya), (xb, yb)


def _project_lonlat_to_faces(
    coords: np.ndarray, q: QLSC
) -> list[tuple[int, list[tuple[float, float]]]]:
    """Project a polyline in (lon, lat) to per-face local coordinates.

    Splits the polyline into segments whenever the face number changes and
    inserts a bisected boundary point on each side of the split, so rendered
    lines meet exactly at cube seams.

    Returns a list of ``(face, [(x, y), ...])`` runs with x, y in [-1, 1]
    (matching :meth:`qlsc.QLSC.xy2ang`).
    """
    runs: list[tuple[int, list[tuple[float, float]]]] = []
    current_face: int | None = None
    current_run: list[tuple[float, float]] = []
    prev_lon: float | None = None
    prev_lat: float | None = None

    for lon, lat in coords:
        lon = float(lon)
        lat = float(lat)
        f, x, y = _project_one(q, lon, lat)
        if current_face is None:
            current_face = f
            current_run = [(x, y)]
        elif f == current_face:
            current_run.append((x, y))
        else:
            # Face change — find boundary so both runs reach the seam.
            end_a, start_b = _bisect_face_boundary(
                q, prev_lon, prev_lat, current_face, lon, lat, f
            )
            current_run.append(end_a)
            runs.append((current_face, current_run))
            current_face = f
            current_run = [start_b, (x, y)]
        prev_lon, prev_lat = lon, lat

    if current_run:
        runs.append((current_face, current_run))
    return runs


def draw_graticule(
    face_images: dict[int, Image.Image],
    resolution: int,
    style: Style,
    q: QLSC,
) -> None:
    step = style.graticule_step
    draws = {f: ImageDraw.Draw(img, "RGBA") for f, img in face_images.items()}
    color = _rgba_from_hex(style.graticule_color, default_alpha=0x55)
    width = max(1, int(round(style.graticule_width)))

    # Parallels
    for lat in np.arange(-90 + step, 90, step):
        lons = np.linspace(-180, 180, int(360 / 0.5) + 1)
        coords = np.column_stack([lons, np.full_like(lons, lat)])
        _draw_polyline_on_faces(coords, q, draws, resolution, color, width)

    # Meridians
    for lon in np.arange(-180, 180, step):
        lats = np.linspace(-90, 90, int(180 / 0.5) + 1)
        coords = np.column_stack([np.full_like(lats, lon), lats])
        _draw_polyline_on_faces(coords, q, draws, resolution, color, width)


def _draw_polyline_on_faces(
    coords: np.ndarray,
    q: QLSC,
    draws: dict[int, ImageDraw.ImageDraw],
    resolution: int,
    color: tuple,
    width: int,
) -> None:
    runs = _project_lonlat_to_faces(coords, q)
    for face, run in runs:
        if face not in draws or len(run) < 2:
            continue
        pts = [_pixel_from_face_xy(x, y, resolution) for x, y in run]
        draws[face].line(pts, fill=color, width=width, joint="curve")


def _rgba_from_hex(value: str, default_alpha: int = 0xFF) -> tuple[int, int, int, int]:
    s = value.lstrip("#")
    if len(s) == 6:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        a = default_alpha
    elif len(s) == 8:
        r, g, b, a = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16)
    else:
        raise ValueError(f"Invalid hex color: {value}")
    return (r, g, b, a)


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------
def compose_cross(
    face_images: dict[int, Image.Image],
    resolution: int,
    background: str = "#ffffff",
) -> Image.Image:
    w = resolution * 4
    h = resolution * 3
    canvas = Image.new("RGB", (w, h), background)
    for face, (col, row) in CROSS_POSITIONS.items():
        canvas.paste(face_images[face], (col * resolution, row * resolution))
    return canvas


# ---------------------------------------------------------------------------
# SVG export (raster embedded as base64)
# ---------------------------------------------------------------------------
def save_raster_svg(image: Image.Image, path: Path, title: str | None = None) -> None:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    w, h = image.size
    title_tag = f"<title>{title}</title>" if title else ""
    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f"{title_tag}"
        f'<image x="0" y="0" width="{w}" height="{h}" '
        f'image-rendering="pixelated" '
        f'xlink:href="data:image/png;base64,{data}"/>'
        f"</svg>\n"
    )
    path.write_text(svg, encoding="utf-8")


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------
def build_cubemap(
    out_dir: Path,
    resolution: int = 1024,
    style: Style | None = None,
    feature_resolution: str = "110m",
    eclipse_path: dict | None = None,
    eclipse_full: bool = False,
    write_faces: bool = True,
    write_cross: bool = True,
    formats: Sequence[str] = ("png", "svg"),
    background_width: int | None = None,
    depth: int = 30,
) -> dict[str, Path]:
    """Render the full QLSC cubemap. Returns a dict of produced file paths."""
    style = style or Style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q = QLSC(depth=depth)

    bg_w = background_width or max(4096, resolution * 4)
    bg = render_background(
        bg_w,
        style,
        feature_resolution=feature_resolution,
        eclipse_path=eclipse_path,
        eclipse_full=eclipse_full,
    )

    face_images: dict[int, Image.Image] = {}
    for face in ALL_FACES:
        face_images[face] = render_face(face, resolution, q, bg)

    if style.graticule:
        draw_graticule(face_images, resolution, style, q)

    produced: dict[str, Path] = {}

    if write_faces:
        faces_dir = out_dir / "faces"
        faces_dir.mkdir(exist_ok=True)
        for face, img in face_images.items():
            if "png" in formats:
                p = faces_dir / f"face_{face}.png"
                img.save(p, optimize=True)
                produced[f"face_{face}.png"] = p
            if "svg" in formats:
                p = faces_dir / f"face_{face}.svg"
                save_raster_svg(img, p, title=f"QLSC face {face}")
                produced[f"face_{face}.svg"] = p

    if write_cross:
        cross = compose_cross(face_images, resolution, background=style.background_color)
        if "png" in formats:
            p = out_dir / "cubemap_cross.png"
            cross.save(p, optimize=True)
            produced["cubemap_cross.png"] = p
        if "svg" in formats:
            p = out_dir / "cubemap_cross.svg"
            save_raster_svg(cross, p, title="QLSC cubemap (cross layout)")
            produced["cubemap_cross.svg"] = p

    return produced


# ---------------------------------------------------------------------------
# Eclipse overlay on an already-rendered cubemap
# ---------------------------------------------------------------------------
def _render_eclipse_overlay(
    width: int,
    eclipse_paths: Sequence[dict],
    style: Style,
    eclipse_full: bool = False,
) -> np.ndarray:
    """Render a transparent RGBA equirectangular raster with all eclipse paths baked in."""
    height = width // 2
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.PlateCarree())
    ax.set_global()
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    for ep in eclipse_paths:
        _add_eclipse_features(ax, ep, style, include_all=eclipse_full)
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba()).copy()  # HxWx4
    plt.close(fig)
    return arr


def _sample_background_rgba(bg: np.ndarray, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    h, w = bg.shape[:2]
    lon = np.where(ra > 180.0, ra - 360.0, ra)
    px = (lon + 180.0) / 360.0 * (w - 1)
    py = (90.0 - dec) / 180.0 * (h - 1)
    out = np.zeros(ra.shape + (bg.shape[-1],), dtype=np.uint8)
    for c in range(bg.shape[-1]):
        out[..., c] = map_coordinates(
            bg[..., c].astype(np.float32), [py, px], order=1, mode="wrap"
        ).astype(np.uint8)
    return out


def _load_eclipse_dirs(eclipse_dirs: Sequence[str | Path]) -> list[dict]:
    out: list[dict] = []
    for ed in eclipse_dirs:
        ed = Path(ed)
        pj = ed / "path.json"
        if not pj.exists():
            raise FileNotFoundError(f"No path.json in {ed}")
        with open(pj) as f:
            out.append(json.load(f))
    return out


def overlay_eclipses(
    cubemap_dir: str | Path,
    eclipse_dirs: Sequence[str | Path],
    out_dir: str | Path,
    style: Style | None = None,
    background_width: int = 4096,
    depth: int = 30,
    write_faces: bool = True,
    write_cross: bool = True,
    formats: Sequence[str] = ("png", "svg"),
    eclipse_full: bool = False,
) -> dict[str, Path]:
    """Composite one or more eclipse paths onto an already-rendered cubemap.

    Loads whichever face PNGs exist under ``cubemap_dir/faces/face_{0..5}.png``
    (missing faces are silently skipped), rasterises a single equirectangular
    RGBA overlay containing every eclipse's features, samples it per face using
    the same QLSC sampling pipeline that produced the map, alpha-composites it
    onto the loaded face, and writes updated faces plus a re-composed cross
    layout to ``out_dir``. The base map is not recomputed. Setting
    ``eclipse_full=True`` draws all 12 features instead of only totality. The
    cross layout is only written if all 6 faces were present.
    """
    style = style or Style()
    cubemap_dir = Path(cubemap_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    face_paths = {f: cubemap_dir / "faces" / f"face_{f}.png" for f in ALL_FACES}
    face_paths = {f: p for f, p in face_paths.items() if p.exists()}
    if not face_paths:
        raise FileNotFoundError(
            f"No face PNGs found under {cubemap_dir / 'faces'} (expected face_0.png .. face_5.png)"
        )

    face_images: dict[int, Image.Image] = {
        f: Image.open(p).convert("RGBA") for f, p in face_paths.items()
    }
    first = next(iter(face_images.values()))
    size = first.size
    if size[0] != size[1] or any(img.size != size for img in face_images.values()):
        raise ValueError(
            f"All face images must be square and same size; got {[img.size for img in face_images.values()]}"
        )
    resolution = size[0]

    eclipse_paths = _load_eclipse_dirs(eclipse_dirs)
    if not eclipse_paths:
        raise ValueError("No eclipse directories provided")

    q = QLSC(depth=depth)
    overlay = _render_eclipse_overlay(
        background_width, eclipse_paths, style, eclipse_full=eclipse_full
    )

    for face in face_images:
        ra, dec = face_xy_grid(face, resolution, q)
        overlay_face = _sample_background_rgba(overlay, ra, dec)
        overlay_img = Image.fromarray(overlay_face, mode="RGBA")
        face_images[face].alpha_composite(overlay_img)

    final: dict[int, Image.Image] = {f: img.convert("RGB") for f, img in face_images.items()}

    produced: dict[str, Path] = {}

    if write_faces:
        faces_dir = out_dir / "faces"
        faces_dir.mkdir(exist_ok=True)
        for face, img in final.items():
            if "png" in formats:
                p = faces_dir / f"face_{face}.png"
                img.save(p, optimize=True)
                produced[f"face_{face}.png"] = p
            if "svg" in formats:
                p = faces_dir / f"face_{face}.svg"
                save_raster_svg(img, p, title=f"QLSC face {face}")
                produced[f"face_{face}.svg"] = p

    have_all = set(final) == set(ALL_FACES)
    if write_cross and have_all:
        cross = compose_cross(final, resolution, background=style.background_color)
        if "png" in formats:
            p = out_dir / "cubemap_cross.png"
            cross.save(p, optimize=True)
            produced["cubemap_cross.png"] = p
        if "svg" in formats:
            p = out_dir / "cubemap_cross.svg"
            save_raster_svg(cross, p, title="QLSC cubemap (cross layout)")
            produced["cubemap_cross.svg"] = p

    return produced


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_style_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--land", default="#c8b98e", help="Land color (#rrggbb)")
    p.add_argument("--ocean", default="#a4c4dd", help="Ocean color (#rrggbb)")
    p.add_argument("--coast", default="#5a4d2e", help="Coastline color")
    p.add_argument("--eclipse-fill", default="#00000088", help="Eclipse fill color")
    p.add_argument("--eclipse-outline", default="#000000", help="Eclipse outline color")
    p.add_argument(
        "--formats", default="png", help="Comma-separated output formats (png,svg)"
    )
    p.add_argument("--no-faces", action="store_true", help="Skip individual face outputs")
    p.add_argument("--no-cross", action="store_true", help="Skip combined cross output")
    p.add_argument("--depth", type=int, default=30, help="QLSC depth (1-30)")


def _style_from_args(args) -> Style:
    return Style(
        land=args.land,
        ocean=args.ocean,
        coast=args.coast,
        borders=getattr(args, "borders", False),
        rivers=getattr(args, "rivers", False),
        lakes=not getattr(args, "no_lakes", False),
        graticule=getattr(args, "graticule", False),
        graticule_step=getattr(args, "graticule_step", 15.0),
        eclipse_fill=args.eclipse_fill,
        eclipse_outline=args.eclipse_outline,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render the Earth as a QLSC cubemap (PNG + raster-in-SVG)."
    )
    sub = p.add_subparsers(dest="command")

    r = sub.add_parser("render", help="Render a cubemap from scratch (default command)")
    r.add_argument("-o", "--out-dir", default="./out", help="Output directory")
    r.add_argument("-r", "--resolution", type=int, default=1024, help="Pixels per face edge")
    r.add_argument(
        "--bg-width",
        type=int,
        default=None,
        help="Background equirectangular width (default: max(4096, 4*resolution))",
    )
    r.add_argument(
        "--feature-res",
        choices=("10m", "50m", "110m"),
        default="110m",
        help="Natural Earth feature resolution",
    )
    r.add_argument("--graticule", action="store_true", help="Draw RA/Dec graticule")
    r.add_argument(
        "--graticule-step", type=float, default=15.0, help="Graticule step (degrees)"
    )
    r.add_argument("--borders", action="store_true", help="Draw country borders")
    r.add_argument("--rivers", action="store_true", help="Draw rivers")
    r.add_argument("--no-lakes", action="store_true", help="Omit lakes")
    r.add_argument(
        "--eclipse",
        action="append",
        default=None,
        help="Eclipse folder (containing path.json) to overlay. May be given multiple times.",
    )
    r.add_argument(
        "--eclipse-full",
        action="store_true",
        help="Draw all 12 eclipse features (magnitude lines, partial limits, central path) instead of only totality.",
    )
    _add_style_args(r)

    o = sub.add_parser(
        "overlay", help="Overlay one or more eclipses onto an existing cubemap"
    )
    o.add_argument("--input", required=True, help="Existing cubemap directory (with faces/)")
    o.add_argument(
        "eclipses",
        nargs="+",
        help="One or more eclipse folders (each containing path.json)",
    )
    o.add_argument("-o", "--out-dir", required=True, help="Output directory")
    o.add_argument(
        "--bg-width", type=int, default=4096, help="Eclipse overlay equirectangular width"
    )
    o.add_argument(
        "--eclipse-full",
        action="store_true",
        help="Draw all 12 eclipse features instead of only totality.",
    )
    _add_style_args(o)

    args = p.parse_args(argv)
    if args.command is None:
        # Backwards-compat: default to 'render' with no args → show help
        p.print_help()
        raise SystemExit(0)
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    formats = tuple(s.strip() for s in args.formats.split(",") if s.strip())
    style = _style_from_args(args)

    if args.command == "render":
        eclipse_path = None
        if args.eclipse:
            # accept either a folder containing path.json or a path.json file directly
            paths = [Path(e) for e in args.eclipse]
            json_files = [p / "path.json" if p.is_dir() else p for p in paths]
            # render pipeline accepts one dict; if multiple, merge their features
            merged = {"type": "FeatureCollection", "features": []}
            for jf in json_files:
                with open(jf) as f:
                    d = json.load(f)
                merged["features"].extend(d.get("features", []))
            eclipse_path = merged
        produced = build_cubemap(
            out_dir=Path(args.out_dir),
            resolution=args.resolution,
            style=style,
            feature_resolution=args.feature_res,
            eclipse_path=eclipse_path,
            eclipse_full=args.eclipse_full,
            write_faces=not args.no_faces,
            write_cross=not args.no_cross,
            formats=formats,
            background_width=args.bg_width,
            depth=args.depth,
        )
    else:  # overlay
        produced = overlay_eclipses(
            cubemap_dir=Path(args.input),
            eclipse_dirs=[Path(e) for e in args.eclipses],
            out_dir=Path(args.out_dir),
            style=style,
            background_width=args.bg_width,
            depth=args.depth,
            write_faces=not args.no_faces,
            write_cross=not args.no_cross,
            formats=formats,
            eclipse_full=args.eclipse_full,
        )

    for name, path in produced.items():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
