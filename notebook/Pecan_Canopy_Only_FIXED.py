# ============================================================
# PECAN CANOPY + EVEN / ODD THINNING DIAGONALS — ANY ORCHARD IMAGE
# Canopy only (no grass/weeds, no soil, no shadow), one crown per planting
# position, EVEN / ODD diagonals, canopy per diagonal, thinning START.
#
# SAME RESULTS AS THE DASHBOARD: with ENGINE = "dashboard" (default) this
# notebook runs the Emmanuel Dashboard's own analysis engine (js/analyze.js,
# embedded at the end, run with Node.js). The same image + DSM give exactly
# the same crowns, canopy (to the m2) and diagonals here and on
# https://emmanueldashboard.github.io. Kaggle without Node.js: switch
# Internet on (notebook settings) so it can be installed (nodejs-bin).
# ENGINE = "python" runs the older full-resolution Python analysis (steps
# 1-10 below), whose numbers differ from the dashboard by about 1-2 %.
#
# INPUT: attach one or more drone orthomosaics (GeoTIFF, RGB) and, if you
# have them, the matching elevation rasters (DSM/DEM). Every orthomosaic is
# analysed and gets its own results ZIP; each one uses the elevation raster
# that covers it. Any file name, any projected or lat/long CRS, 8- or 16-bit,
# clipped to the field or not: the image is converted as needed.
#
# WHY A GREENNESS MASK FAILS
#   The old mask was "ExG = 2G-R-B >= 8" + Gaussian support. Every green
#   pixel passes that test: inter-row grass, weeds and the field-edge lawn
#   became "crowns", while self-shaded crown halves (dark, low ExG) were
#   dropped. Colour indices separate vegetation from soil; they cannot
#   separate tree canopy from ground vegetation.
#
# WHAT THIS VERSION DOES (RGB only; optional DSM/height upgrade)
#   1. Per-pixel colour + texture features at native resolution.
#      Texture = local std of log-luminance at 0.25/0.5/1.0 m: pecan crowns
#      are rough (leaf clusters + self-shadow); grass and soil are smooth.
#   2. Training pixels are harvested automatically from the image itself with
#      adaptive (histogram-valley) thresholds:
#         canopy      = interior of large textured green blobs, own pixel green
#         ground veg  = green but smooth, >= 1 m from textured blobs
#         soil/road   = bright, not green
#         shadow      = dark and colour-neutral (skylight-lit)
#   3. A gradient-boosted classifier learns P(canopy) from those pixels.
#   4. P(canopy) >= 0.5, light morphology, enclosed gaps < 4 m2 filled.
#   5. DSM (auto-detected): terrain is modelled from RGB ground
#      pixels; canopy height = DSM - terrain. Height decides WHAT is a
#      tree (patch 90th pct >= 1 m; nothing > 0.5 m beyond height-
#      confirmed canopy). RGB decides WHERE the crown edge is, because
#      photogrammetric DSMs smear crown edges.
#   6. Clear cast shadow is trimmed from crown edges: dark AND not
#      leaf-green AND at ground level (DSM). Shaded leaves stay canopy.
#   7. Crowns are split by marker-controlled watershed: treetops from
#      the canopy height model (or distance maxima if RGB only).
#
# EVEN / ODD DIAGONALS (measured from the trees, not fixed lines)
#   8. The planting grid (in-row spacing, row spacing, row direction) is
#      measured from the treetops. Diagonal thinning removes "alternate
#      trees in each row and column", a checkerboard on that grid, so each
#      crown's diagonal comes from its grid position.
#   9. Along every row neighbouring crowns always alternate (1 blue,
#      2 red, 3 blue ...), also across a missing tree.
#  10. Each diagonal is a smooth curve through the treetops on it, so it
#      crosses the top of every crown on it, also where rows bend.
#
# Raw detections are preserved separately. START + arrow: first diagonal of the family with the smaller canopy (D01 or D02).
# ============================================================

from pathlib import Path
import sys
import importlib.util
import subprocess

# ==================== SETTINGS ====================

# ---------- Engine ----------
# "dashboard": the analysis engine of the Emmanuel Dashboard website
#   (https://emmanueldashboard.github.io, js/analyze.js, run here with
#   Node.js). The results are IDENTICAL to analysing the same image and DSM
#   in the dashboard (same crowns, same canopy to the m2, same diagonals).
# "python": the full-resolution Python analysis below (finer crown edges;
#   its numbers differ from the dashboard by about 1-2 %).
ENGINE = "dashboard"
# Detail of the dashboard engine, as in the dashboard's Analyse window:
# "fast", "standard" (the dashboard's default) or "fine".
DASHBOARD_DETAIL = "standard"
# Diagonals, as in the dashboard's Analyse window: "auto" (the pattern of an
# earlier thinning where the image shows one, else the true diagonal),
# "true" (next tree in the next row, about 63 deg to the rows; trees straight
# across a row always differ) or "oblique" (two trees along in the next
# row, about 45 deg; the same trees are removed in every row).
DIAGONAL_STYLE = "auto"
# Diagonal lines, as in the dashboard: "straight" (as the grower drew it: one
# straight line along the planting places from field edge to field edge, over
# the crowns; nudged at most half a metre to reach a crown standing a little
# off its place; it never steps over, also not in a row planted shifted or a
# block thinned before), "bent" (straight, but bending wherever a crown stands
# off the line, stepping into shifted rows and blocks thinned before) or
# "centre" (through the centre of every tree's crown, a wavy line). None ever
# crosses another line.
LINE_STYLE = "straight"

# Where the drone images are (all sub-folders are searched). On Kaggle:
# the attached datasets. Elsewhere: the current folder.
DATASET_DIR = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path.cwd()

# The orthomosaic to analyse. A file name alone is searched for in
# DATASET_DIR and all its sub-folders (here: the Hahira field, clipped to
# the orchard). None = analyse EVERY orthomosaic found in DATASET_DIR (one
# results ZIP each). Or a full path, or a list of names / paths.
TIFF_PATH = "Pecan_Inside_Red_Boundary.tif"
OUTPUT_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd() / "pecan_results"

# ---------- Canopy-only detection (RGB) ----------
# Texture scales (Gaussian sigma, metres) for local std of log-luminance.
TEXTURE_SCALES_M = (0.25, 0.50, 1.00)

# Crown cores used as canopy training pixels: textured green blobs of at
# least MIN_CORE_BLOB_M2, eroded by CORE_EROSION_M.
MIN_CORE_BLOB_M2 = 4.0
CORE_EROSION_M = 0.60

# Ground-vegetation training pixels must be this far from textured blobs.
GROUND_VEG_MIN_DISTANCE_M = 1.0

TRAIN_PIXELS_PER_CLASS = 60000
RANDOM_SEED = 0

# Decision boundary on P(canopy). 0.50 is the unbiased choice. Raising it
# moves every crown edge inward (see canopy_probability_sensitivity.csv).
BOUNDARY_PROBABILITY = 0.50

PROBABILITY_SMOOTHING_M = 0.20
CLOSING_RADIUS_M = 0.25
OPENING_RADIUS_M = 0.20
MAX_FILLED_GAP_M2 = 4.0
MIN_CANOPY_PATCH_M2 = 2.0

# ---------- Elevation: DSM (strongly recommended) ----------
# "auto": for each orthomosaic, the single-band elevation raster in
#         DATASET_DIR that covers it (file name contains dem/dsm/elev/
#         height/chm/surface; finest resolution wins). A raster that shows
#         no tree heights (e.g. a terrain-only DTM) is ignored.
# None:   RGB only.   Or give an explicit path to the GeoTIFF.
ELEVATION_PATH = "auto"
ELEVATION_IS_HEIGHT = "auto"   # True = raster is already height above ground
MIN_TREE_HEIGHT_M = 1.0        # a canopy patch must reach this (90th pct.)
# Photogrammetric DSMs smear crown edges, so the crown EDGE comes from RGB:
# RGB canopy is kept up to this distance beyond height-confirmed canopy.
RGB_EDGE_TOLERANCE_M = 0.5
# Terrain model = DSM on pixels the RGB classifier calls ground.
GROUND_PROBABILITY_MAX = 0.2
GROUND_CLEARANCE_M = 0.6
# Crown splitting with height: treetops = local maxima of the smoothed CHM.
TREETOP_SMOOTHING_M = 0.5
TREETOP_SEPARATION_M = 2.5     # keep below half the in-row tree spacing

# ---------- Cast shadow (trimmed from the crown edges) ----------
# Shadow that the trees cast on the ground is dark, like the shaded side of
# a crown, but it lies at ground level and is less green. Only clear
# shadow is trimmed: a canopy pixel is removed when it is darker than
# SHADOW_LUMA ("auto" = the field's 30th brightness percentile) AND at
# ground level in the DSM (below SHADOW_MAX_HEIGHT_M) AND less green than
# halfway between ground shadow and shaded leaves. Without a DSM: darker
# than the field's typical ground shadow AND less green. Shaded leaves
# (high and green) stay canopy. This changes canopy area by about 2 %.
REMOVE_CAST_SHADOW = True
SHADOW_LUMA = "auto"
SHADOW_MAX_HEIGHT_M = 0.5
SHADOW_SMOOTHING_M = 0.25
# Gaps between leaves fully inside a crown, smaller than this, stay crown.
SHADOW_HOLE_FILL_M2 = 1.0

# ---------- Crown splitting ----------
SEED_SEPARATION_M = 3.0
SEED_HEIGHT_M = 0.35

MAX_CANDIDATES = 200000
# Larger images are resampled to this many pixels (about 0.06 m per pixel
# for 20 ha); finer detail does not improve crown outlines.
MAX_NATIVE_PIXELS = 60000000

# ---------- EVEN / ODD diagonals (measured from the treetops) ----------
# Planting design (ft): (between trees in the row, between rows). The grid
# steps are searched near these lengths, then fitted to the trees. If the
# trees do not match (another design), or with None, the spacing is
# measured from the trees alone.
DESIGN_SPACING_FT = (20.0, 40.0)
# Only part of the field (ENGINE = "dashboard", as the dashboard's Analyse
# window). ROWS_TO_ANALYSE: None = all rows, or (side, count), e.g.
# ("east", 25) = only the 25 planted rows counted from the east side.
# AREA_TO_ANALYSE: None, or an outline [(x, y), ...] in the image's
# coordinate system (e.g. UTM metres); everything outside it is left out.
ROWS_TO_ANALYSE = None
AREA_TO_ANALYSE = None
# Fields whose layout the grower gave, recognised from the file name (as in
# the dashboard): their planting design and the part of the field to be
# thinned replace the settings above (only that part is segmented and
# coloured; the diagonals run on to the end of the field). False = always use
# the settings above.
USE_FIELD_PRESETS = True
FIELD_PRESETS = [
    # (file-name pattern, planting design ft, rows (side, count) or None, area outline or None)
    (r"barber", (20.0, 40.0), ("east", 25), None),
    (r"bennett", (20.0, 40.0), ("east", 36), None),
    (r"folkert.*north|north.*folkert", (25.0, 50.0), None, None),
    # the older block north of the cross alley, west of the two long young rows (UTM 17N)
    (r"folkert.*south|south.*folkert", (25.0, 50.0), None,
     [(288222.0, 3440885.3), (288414.4, 3440885.3), (288414.4, 3441010.0), (288222.0, 3441010.0)]),
    (r"harpe", (17.5, 35.0), None, None),
    (r"peters", (20.0, 40.0), None, None),
    (r"register", (20.0, 40.0), ("north", 13), None),
]# Row direction and diagonal angle are measured from the trees.
# This only picks WHICH of the two diagonal directions to draw: the one
# closest to this image angle (90-180 = upper-right to lower-left).
DIAGONAL_DIRECTION_HINT_DEG = 114.0
# A treetop joins the grid if it lies within this share of a grid step of
# where its neighbours place it (it may move up to 0.4 before it is OFF_GRID).
GRID_TOLERANCE_FRACTION = 0.30
# A separately planted block (shifted grid) needs this many trees.
MIN_BLOCK_TREES = 25
# One crown per planting position: canopy covering a position with no
# detected treetop becomes that position's crown, so touching crowns along
# a row alternate EVEN / ODD (flag INFERRED_FROM_SPACING).
SPLIT_COVERED_POSITIONS = True
# False (growers' rule): the colour comes from the planting position only,
# so a diagonal runs on straight through a missing tree and the two
# neighbours of a missing tree share a colour. True: along every row, crowns
# next to each other always have opposite colours, also across a missing
# tree (the crowns on one side of the gap move to the neighbouring diagonal,
# flag MOVED_ACROSS_GAP). (ENGINE = "python" only; the dashboard engine
# always uses the planting position.)
ALTERNATE_ALONG_ROWS = False
# True: young (replanted) pecan trees are counted. Their crowns are too small
# for MIN_CROWN_AREA_M2 and too low for the DSM height rule, so a small,
# round, sunlit crown as green as the pecan leaves, standing on an EMPTY
# planting position of a row on bare ground, is counted as a young tree (flag
# YOUNG_TREE). Grass, weeds and shadow are not on a planting position, or
# not round, sunlit and standing out from bare ground, and are not counted.
# (ENGINE = "dashboard", as in the dashboard.)
YOUNG_TREES = True

# Combined EVEN + ODD limit (safety cap; reported if it binds).
MAX_RETAINED_CROWNS = 100000

# Provisional minimum region area.
# This is not a validated tree-size threshold.
MIN_CROWN_AREA_M2 = 2.0

MAX_ANNOTATED_CROWNS = MAX_RETAINED_CROWNS

MAP_DPI = 300
DISPLAY_MAPS = True

# Where thinning starts. "auto": the family (EVEN or ODD) with the SMALLER
# total canopy is removed and thinning starts on its first diagonal (D01
# when ODD is smaller, D02 when EVEN is smaller), as in the dashboard.
# Or a diagonal number, e.g. 2 for D02 (EVEN) or 1 for D01 (ODD).
START_DIAGONAL = "auto"

MAKE_ZIP = True
INSTALL_MISSING = True


# ==================== DEPENDENCIES ====================

packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "rasterio": "rasterio",
    "shapely": "shapely",
    "scipy": "scipy",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python-headless",
    "pyproj": "pyproj",
    "matplotlib": "matplotlib",
    "openpyxl": "openpyxl",
}

missing = [
    package
    for module, package in packages.items()
    if importlib.util.find_spec(module) is None
]

if missing:
    if not INSTALL_MISSING:
        raise ImportError(
            "Missing packages: " + ", ".join(missing)
        )

    print("Installing:", ", ".join(missing), flush=True)

    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        *missing,
    ])

import json
import math
import time
import shutil
import traceback

from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
import cv2

from rasterio.crs import CRS as RasterCRS
from rasterio.enums import ColorInterp, MaskFlags, Resampling
from rasterio.features import shapes
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    breadth_first_order,
    connected_components,
    minimum_spanning_tree,
)
from scipy.spatial import cKDTree

from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

from sklearn.ensemble import HistGradientBoostingClassifier

from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    Point,
    Polygon,
    mapping,
    shape,
)
from shapely.affinity import affine_transform
from shapely.ops import unary_union
from shapely.ops import transform as geom_transform
from shapely.prepared import prep

from pyproj import CRS, Transformer

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import patheffects as pe

START_TIME = time.time()


# ==================== HELPERS ====================

def log(message):
    elapsed = (time.time() - START_TIME) / 60
    print(f"[{elapsed:6.1f} min] {message}", flush=True)


# Areas are measured in m2 and reported in square feet (1 m2 = 10.764 ft2).
FT2_PER_M2 = 1 / 0.3048 ** 2


def save_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def parts(geometry, kind):
    if geometry.is_empty:
        return []

    if geometry.geom_type == kind:
        return [geometry]

    return [
        part
        for child in getattr(geometry, "geoms", [])
        for part in parts(child, kind)
    ]


def show_file(path):
    try:
        from IPython.display import display, Image
        display(Image(filename=str(path), width=1200))
    except ImportError:
        print(path)


def is_output(path):
    """Files written by this notebook (never analysed as inputs)."""
    try:
        return Path(OUTPUT_ROOT).resolve() in Path(path).resolve().parents
    except OSError:
        return False


def raster_kind(path):
    """'image' (RGB orthomosaic), 'elevation' (one band) or None."""
    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                return None
            if src.count >= 3 and src.dtypes[0] in ("uint8", "uint16"):
                return "image"
            if src.count == 1:
                return "elevation"
    except Exception:
        return None
    return None


def find_images():
    """Orthomosaics to analyse: TIFF_PATH (one path or a list), otherwise
    every RGB GeoTIFF in DATASET_DIR and its sub-folders."""
    if TIFF_PATH is not None:
        given = TIFF_PATH if isinstance(TIFF_PATH, (list, tuple)) else [TIFF_PATH]
        paths = []
        for path in map(Path, given):
            if not path.is_file() and path.name == str(path):  # name only
                found = sorted(
                    candidate for candidate in Path(DATASET_DIR).rglob(path.name)
                    if candidate.is_file() and not is_output(candidate)
                )
                if found:
                    path = found[0]
            if not path.is_file():
                attached = sorted(
                    candidate.name for candidate in Path(DATASET_DIR).rglob("*")
                    if candidate.is_file()
                    and candidate.suffix.lower() in (".tif", ".tiff")
                    and not is_output(candidate)
                )
                raise FileNotFoundError(
                    f"{path} not found in {DATASET_DIR}. GeoTIFFs attached: "
                    + (", ".join(attached) or "none")
                    + ". Set TIFF_PATH to one of them (or None for all)."
                )
            paths.append(path)
    else:
        paths = [
            path for path in sorted(Path(DATASET_DIR).rglob("*"))
            if path.is_file()
            and path.suffix.lower() in (".tif", ".tiff")
            and not is_output(path)
            and raster_kind(path) == "image"
        ]
        if not paths:
            raise RuntimeError(
                f"No RGB orthomosaic (GeoTIFF with 3 or more bands) found in "
                f"{DATASET_DIR}. Attach one, or set TIFF_PATH."
            )

    if (
        ELEVATION_PATH is not None
        and str(ELEVATION_PATH).lower() != "auto"
        and not Path(ELEVATION_PATH).is_file()
    ):
        raise FileNotFoundError(ELEVATION_PATH)

    return paths


WEB_MERCATOR = {3857, 3785, 900913, 102100, 102113}


def utm_crs_for(src):
    """WGS 84 / UTM zone of the image centre."""
    left, bottom, right, top = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    lon, lat = (left + right) / 2, (bottom + top) / 2
    zone = int((lon + 180) // 6) % 60 + 1
    return RasterCRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def prepare_image(path, work):
    """The orthomosaic as the analysis needs it: 8-bit RGB with a mask, in
    metres (UTM if it was lat/long, Web Mercator or feet), square pixels, at
    most MAX_NATIVE_PIXELS. Returns (path to use, list of notes, whether the
    file had its own field mask: alpha band or nodata)."""
    notes = []

    with rasterio.open(path) as src:
        has_mask = any(
            flag in (MaskFlags.per_dataset, MaskFlags.alpha, MaskFlags.nodata)
            for flag in src.mask_flag_enums[0]
        )
        crs = CRS(src.crs)
        in_metres = crs.is_projected and all(
            abs(axis.unit_conversion_factor - 1) < 1e-8 for axis in crs.axis_info[:2]
        )
        target_crs = src.crs
        if not in_metres or crs.to_epsg() in WEB_MERCATOR:
            target_crs = utm_crs_for(src)
            notes.append(f"reprojected from {crs.to_string()} to {target_crs.to_string()} (true metres)")

        interp = list(src.colorinterp)
        rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        bands = [interp.index(c) + 1 for c in rgb] if all(c in interp for c in rgb) else [1, 2, 3]
        eight_bit = all(src.dtypes[b - 1] == "uint8" for b in bands)
        t = src.transform
        px, py = math.hypot(t.a, t.d), math.hypot(t.b, t.e)
        square = (
            abs(px - py) <= 0.01 * max(px, py)
            and abs(t.a * t.b + t.d * t.e) <= 0.01 * px * py
        )

        if (
            target_crs == src.crs and eight_bit and square
            and bands == [1, 2, 3] and tuple(interp[:3]) == rgb
            and src.width * src.height <= MAX_NATIVE_PIXELS
        ):
            return Path(path), notes, has_mask  # already fine: used as it is

        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds
        )
        resolution = abs(transform.a)
        if width * height > MAX_NATIVE_PIXELS:
            resolution *= math.sqrt(width * height / MAX_NATIVE_PIXELS) * 1.01
            transform, width, height = calculate_default_transform(
                src.crs, target_crs, src.width, src.height, *src.bounds,
                resolution=resolution,
            )
            notes.append(f"resampled to {resolution:.3f} m per pixel (MAX_NATIVE_PIXELS)")
        if not eight_bit:
            notes.append(f"converted from {src.dtypes[bands[0] - 1]} to 8-bit")

        with WarpedVRT(
            src, crs=target_crs, transform=transform, width=width, height=height,
            resampling=Resampling.average if resolution > 1.2 * px else Resampling.bilinear,
            add_alpha=True,
        ) as vrt:
            data = vrt.read(bands)
            mask = vrt.dataset_mask() > 0

    if not eight_bit:
        stretched = np.zeros(data.shape, dtype="uint8")
        for k in range(data.shape[0]):
            values = data[k][mask]
            low, high = (np.percentile(values[:: max(1, values.size // 2_000_000)], [1, 99]) if values.size else (0, 1))
            stretched[k] = np.clip((data[k] - low) / max(high - low, 1e-9) * 255, 0, 255)
        data = stretched

    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{Path(path).stem}_prepared.tif"
    profile = {
        "driver": "GTiff", "dtype": "uint8", "count": 4, "crs": target_crs,
        "transform": transform, "width": width, "height": height,
        "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
    }
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(data.astype("uint8"), [1, 2, 3])
        dst.write(np.where(mask, 255, 0).astype("uint8"), 4)
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]

    notes.append(f"working copy {width} x {height} pixels")
    return out, notes, has_mask


def field_without_mask(src):
    """No mask in the original file: the field is the image minus uniform
    black or white areas connected to the image edge (fill around a field
    that was clipped without transparency)."""
    rgb = src.read([1, 2, 3])
    empty = np.zeros(rgb.shape[1:], dtype=bool)

    for flat in ((rgb <= 3).all(axis=0), (rgb >= 252).all(axis=0)):
        labels, count = ndi.label(flat)
        if count:
            edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
            empty |= np.isin(labels, edge[edge > 0])

    return ~empty


def validate(src):
    if src.count < 3 or any(
        dtype != "uint8" for dtype in src.dtypes[:3]
    ):
        raise ValueError("An 8-bit RGB GeoTIFF is required.")

    if tuple(src.colorinterp[:3]) != (
        ColorInterp.red,
        ColorInterp.green,
        ColorInterp.blue,
    ):
        raise ValueError("Bands 1, 2 and 3 must be RGB.")

    if src.crs is None or not CRS(src.crs).is_projected:
        raise ValueError("Use a projected CRS in metres.")

    if any(
        abs(axis.unit_conversion_factor - 1) > 1e-8
        for axis in CRS(src.crs).axis_info[:2]
    ):
        raise ValueError("CRS units must be metres.")

    transform = src.transform
    px = math.hypot(transform.a, transform.d)
    py = math.hypot(transform.b, transform.e)

    if (
        abs(px - py) > 0.01 * max(px, py)
        or abs(
            transform.a * transform.b
            + transform.d * transform.e
        ) > 0.01 * px * py
    ):
        raise ValueError("Use square orthogonal pixels.")

    if src.width * src.height > MAX_NATIVE_PIXELS:
        raise MemoryError(
            "Raster exceeds MAX_NATIVE_PIXELS."
        )

    if not 0.05 <= BOUNDARY_PROBABILITY <= 0.95:
        raise ValueError(
            "BOUNDARY_PROBABILITY must be between 0.05 and 0.95."
        )


# ==================== CANOPY-ONLY MASK ====================

CLASS_NAMES = {
    0: "pecan_canopy",
    1: "ground_vegetation",
    2: "soil_road_dry_grass",
    3: "shadow",
}

FEATURE_NAMES = [
    "r", "g", "b", "Y", "exg", "Lstar", "astar", "bstar",
    "t025", "t050", "t100", "ll_m1", "ll_m3", "reldark",
    "exg_s05", "exg_s15", "bstar_s05", "astar_s05",
]


def gaussian(image, sigma_px):
    if sigma_px <= 0:
        return image

    size = int(2 * math.ceil(3 * sigma_px) + 1)

    return cv2.GaussianBlur(
        image,
        (size, size),
        sigma_px,
        borderType=cv2.BORDER_REFLECT,
    )


def masked_gaussian(image, weight, sigma_px, weight_blur=None):
    """Normalized convolution: average only inside the field."""
    if weight_blur is None:
        weight_blur = gaussian(weight, sigma_px)

    return gaussian(image * weight, sigma_px) / np.maximum(
        weight_blur, 1e-3
    )


def disk(radius_px):
    radius = max(1, int(round(radius_px)))

    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1),
    )


def drop_small(mask, min_pixels):
    components, count = ndi.label(mask)

    if count == 0:
        return mask

    sizes = np.bincount(components.ravel())
    keep = sizes >= min_pixels
    keep[0] = False

    return keep[components]


def histogram_valley(values, low, high, bins=60):
    """Lowest point of the smoothed histogram between its two main modes."""
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    smooth = np.convolve(counts, np.ones(5) / 5, mode="same")
    centres = 0.5 * (edges[1:] + edges[:-1])

    peaks = [
        i for i in range(1, bins - 1)
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]
    ]

    if len(peaks) < 2:
        return None

    first, second = sorted(
        sorted(peaks, key=lambda i: smooth[i])[-2:]
    )

    if second - first < 3:
        return None

    return float(
        centres[first + int(np.argmin(smooth[first:second + 1]))]
    )


def canopy_features(rgb, valid, pixel_m):
    """Colour and multi-scale texture features (float32, native grid)."""
    weight = valid.astype("float32")

    red, green, blue = [
        rgb[..., i].astype("float32") for i in range(3)
    ]

    total = red + green + blue + 1.0
    r, g, b = red / total, green / total, blue / total
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    log_luma = np.log1p(luma).astype("float32")

    del red, green, blue, total

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32")

    features = {
        "r": r.astype("float32"),
        "g": g.astype("float32"),
        "b": b.astype("float32"),
        "Y": luma.astype("float32"),
        "exg": (2 * g - r - b).astype("float32"),
        "Lstar": lab[..., 0] * (100.0 / 255.0),
        "astar": lab[..., 1] - 128.0,
        "bstar": lab[..., 2] - 128.0,
    }

    del lab, r, g, b, luma

    for name, sigma_m in zip(
        ("t025", "t050", "t100"),
        TEXTURE_SCALES_M,
    ):
        sigma = sigma_m / pixel_m
        weight_blur = gaussian(weight, sigma)
        mean = masked_gaussian(log_luma, weight, sigma, weight_blur)
        mean_sq = masked_gaussian(
            log_luma * log_luma, weight, sigma, weight_blur
        )
        features[name] = np.sqrt(
            np.maximum(mean_sq - mean * mean, 0)
        ).astype("float32")

        if name == "t100":
            features["ll_m1"] = mean.astype("float32")

    features["ll_m3"] = masked_gaussian(
        log_luma, weight, 3.0 / pixel_m
    ).astype("float32")

    features["reldark"] = (
        features["ll_m3"] - log_luma
    ).astype("float32")

    for name, source, sigma_m in (
        ("exg_s05", "exg", 0.5),
        ("exg_s15", "exg", 1.5),
        ("bstar_s05", "bstar", 0.5),
        ("astar_s05", "astar", 0.5),
    ):
        features[name] = masked_gaussian(
            features[source], weight, sigma_m / pixel_m
        ).astype("float32")

    return features


def harvest_training_pixels(features, valid, pixel_m):
    """High-confidence class samples taken from the image itself."""
    pixel_area = pixel_m * pixel_m

    texture = features["t050"]
    texture_wide = features["t100"]
    luma = features["Y"]
    own_exg = gaussian(features["exg"], 1.0)
    own_astar = gaussian(features["astar"], 1.0)
    exg_local = features["exg_s05"]

    green_loose = valid & (exg_local > 0.05)
    texture_sample = texture[green_loose][::7]

    if texture_sample.size < 1000:
        raise RuntimeError(
            "Too few green pixels to learn pecan canopy."
        )

    texture_otsu = float(threshold_otsu(texture_sample))
    texture_valley = histogram_valley(texture_sample, 0.0, 0.8)

    if texture_valley is None or not (
        0.05 < texture_valley < texture_otsu
    ):
        texture_valley = 0.5 * texture_otsu

    field_luma = luma[valid]
    dark_luma = float(np.percentile(field_luma, 30))
    bright_luma = float(np.percentile(field_luma, 50))

    dark = valid & (luma < dark_luma)
    dark_exg_valley = histogram_valley(own_exg[dark][::5], -0.1, 0.4)

    if dark_exg_valley is None or not (
        0.03 < dark_exg_valley < 0.25
    ):
        dark_exg_valley = 0.12

    textured_green = (
        green_loose & (texture > texture_valley)
    ).astype("uint8")

    textured_green = cv2.morphologyEx(
        textured_green, cv2.MORPH_OPEN, disk(0.3 / pixel_m)
    ).astype(bool)

    textured_green = drop_small(
        textured_green,
        int(MIN_CORE_BLOB_M2 / pixel_area),
    )

    core = cv2.erode(
        textured_green.astype("uint8"),
        disk(CORE_EROSION_M / pixel_m),
    ).astype(bool)

    distance_to_texture = ndi.distance_transform_edt(
        ~textured_green
    ) * pixel_m

    own_green = (
        (own_exg > dark_exg_valley + 0.01)
        & (own_astar < -5.0)
    )

    own_neutral = (
        (own_exg < dark_exg_valley - 0.04)
        & (own_astar > -4.5)
    )

    seeds = np.full(luma.shape, -1, dtype="int8")

    # 1 ground vegetation: green, smooth, away from any textured blob.
    seeds[
        valid
        & (own_exg > 0.08)
        & (exg_local > 0.06)
        & (texture < 0.85 * texture_valley)
        & (texture_wide < texture_otsu)
        & (luma > dark_luma)
        & (distance_to_texture > GROUND_VEG_MIN_DISTANCE_M)
    ] = 1

    # 2 soil, road, dry grass: bright and not green (also next to crowns).
    seeds[
        valid & (own_exg < 0.03) & (luma > bright_luma) & ~core
    ] = 2

    # 3 shadow: dark and colour-neutral (also next to crowns).
    seeds[
        valid & (luma < dark_luma) & own_neutral & ~core
    ] = 3

    # 0 canopy: crown core AND the pixel itself is green and textured.
    seeds[
        core & valid & own_green & (texture > texture_valley)
    ] = 0

    thresholds = {
        "texture_otsu": texture_otsu,
        "texture_valley": float(texture_valley),
        "dark_luma_p30": dark_luma,
        "bright_luma_p50": bright_luma,
        "dark_exg_valley": float(dark_exg_valley),
    }

    counts = {
        CLASS_NAMES[k]: int(np.count_nonzero(seeds == k))
        for k in CLASS_NAMES
    }

    return seeds, thresholds, counts


def train_canopy_classifier(features, seeds):
    rng = np.random.default_rng(RANDOM_SEED)
    rows, labels = [], []

    for class_id in CLASS_NAMES:
        index = np.flatnonzero(seeds.ravel() == class_id)

        if index.size == 0:
            continue

        pick = rng.choice(
            index,
            size=min(TRAIN_PIXELS_PER_CLASS, index.size),
            replace=False,
        )

        rows.append(np.stack(
            [features[name].ravel()[pick] for name in FEATURE_NAMES],
            axis=1,
        ))
        labels.append(np.full(pick.size, class_id))

    if not any((label == 0).any() for label in labels):
        raise RuntimeError(
            "No pecan-canopy training pixels were found. "
            "Check that the TIFF is the RGB orchard ortho."
        )

    if len(labels) < 2:
        raise RuntimeError("Need at least two classes to train.")

    x = np.concatenate(rows)
    y = np.concatenate(labels)

    classifier = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.1,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_SEED,
    )

    classifier.fit(x, y)

    return classifier, float(classifier.score(x, y))


def predict_canopy_probability(classifier, features, valid, seeds_info):
    """P(canopy) for every field pixel; obvious bright soil is skipped."""
    canopy_column = int(
        np.flatnonzero(classifier.classes_ == 0)[0]
    )

    # Same rule as the soil training class: bright and not green.
    obvious_soil = (
        (gaussian(features["exg"], 1.0) < 0.03)
        & (features["Y"] > seeds_info["bright_luma_p50"])
        & (features["t050"] < seeds_info["texture_valley"])
    )

    todo = np.flatnonzero((valid & ~obvious_soil).ravel())
    probability = np.zeros(valid.size, dtype="float32")

    chunk = 2_000_000

    for start in range(0, todo.size, chunk):
        index = todo[start:start + chunk]

        block = np.stack(
            [features[name].ravel()[index] for name in FEATURE_NAMES],
            axis=1,
        )

        probability[index] = classifier.predict_proba(
            block
        )[:, canopy_column]

    return probability.reshape(valid.shape), int(todo.size)


def regularize_canopy(probability, valid, pixel_m):
    pixel_area = pixel_m * pixel_m

    smooth = gaussian(
        probability, PROBABILITY_SMOOTHING_M / pixel_m
    )

    sensitivity = [
        {
            "boundary_probability": t,
            "canopy_area_m2_before_morphology": float(
                np.count_nonzero((smooth >= t) & valid) * pixel_area
            ),
            "used": bool(abs(t - BOUNDARY_PROBABILITY) < 1e-9),
        }
        for t in sorted(set([
            0.40, 0.50, 0.60, 0.70, float(BOUNDARY_PROBABILITY)
        ]))
    ]

    mask = ((smooth >= BOUNDARY_PROBABILITY) & valid).astype("uint8")

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, disk(CLOSING_RADIUS_M / pixel_m)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, disk(OPENING_RADIUS_M / pixel_m)
    ).astype(bool)

    holes = ndi.binary_fill_holes(mask) & ~mask
    holes &= ~drop_small(holes, int(MAX_FILLED_GAP_M2 / pixel_area))
    mask |= holes

    mask = drop_small(
        mask, int(MIN_CANOPY_PATCH_M2 / pixel_area)
    ) & valid

    return mask, sensitivity


def resolve_elevation(src):
    """Path of the DSM/CHM to use, or None for RGB only."""
    if ELEVATION_PATH is None:
        return None

    if str(ELEVATION_PATH).lower() != "auto":
        return Path(ELEVATION_PATH)

    ortho = Path(src.name).resolve()
    keys = ("dem", "dsm", "elev", "height", "chm", "surface")
    found = set()

    for root in (Path("/kaggle/input"), Path(DATASET_DIR)):
        if not root.exists():
            continue

        for path in root.rglob("*"):
            name = path.name.lower()
            if (
                path.is_file()
                and path.suffix.lower() in (".tif", ".tiff")
                and any(key in name for key in keys)
                and path.resolve() != ortho
                and not is_output(path)
            ):
                found.add(path.resolve())

    box = src.bounds
    field_box_area = (box.right - box.left) * (box.top - box.bottom)
    usable = []

    for path in sorted(found):
        try:
            with rasterio.open(path) as elevation:
                if elevation.crs is None or elevation.count != 1:
                    continue

                left, bottom, right, top = transform_bounds(
                    elevation.crs, src.crs, *elevation.bounds
                )
                overlap = (
                    max(0.0, min(right, box.right) - max(left, box.left))
                    * max(0.0, min(top, box.top) - max(bottom, box.bottom))
                )

                # Must cover this field (rejects DEMs of other farms).
                if overlap < 0.5 * field_box_area:
                    continue

                density = elevation.width * elevation.height / max(
                    (right - left) * (top - bottom), 1e-9
                )
                usable.append((density, str(path)))
        except Exception:
            continue

    if not usable:
        return None

    # Finest resolution first.
    return Path(sorted(usable, reverse=True)[0][1])


def rgb_guided_terrain(surface, known, probability, rgb_mask, pixel_m):
    """Ground elevation under the trees.

    The DSM is sampled only where the RGB classifier sees ground
    (P(canopy) low, away from crowns); a robust 1 m median is then
    inpainted under the crowns by multi-scale normalized convolution.
    """
    import warnings

    clearance = ndi.distance_transform_edt(~rgb_mask) * pixel_m
    ground = (
        known
        & (probability < GROUND_PROBABILITY_MAX)
        & (clearance >= GROUND_CLEARANCE_M)
    )
    del clearance

    if np.count_nonzero(ground) < 1000:
        raise RuntimeError("Too few ground pixels to model the terrain.")

    height, width = surface.shape
    step = max(1, int(round(1.0 / pixel_m)))
    rows = math.ceil(height / step) * step
    cols = math.ceil(width / step) * step

    cells = np.pad(
        np.where(ground, surface, np.nan),
        ((0, rows - height), (0, cols - width)),
        constant_values=np.nan,
    ).reshape(
        rows // step, step, cols // step, step
    ).transpose(0, 2, 1, 3).reshape(
        rows // step, cols // step, step * step
    )

    usable = np.isfinite(cells).sum(axis=2) >= 0.25 * step * step
    level = np.zeros(usable.shape, dtype="float32")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        level[usable] = np.nanmedian(cells[usable], axis=1)

    del cells

    weight = usable.astype("float32")
    terrain = np.full(usable.shape, np.nan, dtype="float32")

    for sigma_m in (1.5, 3.0, 6.0, 12.0, 24.0, 48.0):
        sigma = sigma_m / (step * pixel_m)
        support = gaussian(weight, sigma)
        estimate = gaussian(level * weight, sigma) / np.maximum(
            support, 1e-6
        )
        todo = ~np.isfinite(terrain) & (support > 0.15)
        terrain[todo] = estimate[todo]

    terrain[~np.isfinite(terrain)] = float(np.median(level[usable]))
    terrain = gaussian(terrain, 1.0 / (step * pixel_m))

    terrain = cv2.resize(
        terrain, (cols, rows), interpolation=cv2.INTER_LINEAR
    )[:height, :width]

    return terrain, float(ground.mean())


def label_percentiles(labels, count, values, percentiles):
    """Per-label percentiles of finite values. Returns {q: array[count+1]}."""
    finite = np.isfinite(values) & (labels > 0)
    flat_labels = labels[finite]
    flat_values = values[finite]
    order = np.argsort(flat_labels, kind="stable")
    flat_labels = flat_labels[order]
    flat_values = flat_values[order]
    bounds = np.searchsorted(flat_labels, np.arange(count + 2))

    result = {q: np.full(count + 1, np.nan) for q in percentiles}

    for label_id in range(1, count + 1):
        chunk = flat_values[bounds[label_id]:bounds[label_id + 1]]
        if chunk.size:
            for q, value in zip(
                percentiles, np.percentile(chunk, percentiles)
            ):
                result[q][label_id] = value

    return result


def elevation_refine(src, rgb_mask, probability, valid, pixel_m):
    """Use the DSM where it is reliable; keep RGB where it is reliable.

    * Height decides WHAT is a tree: canopy must be within
      RGB_EDGE_TOLERANCE_M of height-confirmed canopy (CHM >=
      MIN_TREE_HEIGHT_M), and every patch must reach MIN_TREE_HEIGHT_M.
    * RGB decides WHERE the crown edge is (DSMs smear crown edges).

    Returns (mask, info, chm or None, removed_by_height or None).
    """
    path = resolve_elevation(src)

    if path is None:
        return rgb_mask, {
            "used": False,
            "reason": "No DSM/CHM found (or ELEVATION_PATH = None).",
        }, None, None

    log(f"Elevation raster: {path}")

    surface = np.full(rgb_mask.shape, np.nan, dtype="float32")

    with rasterio.open(path) as elevation:
        reproject(
            source=rasterio.band(elevation, 1),
            destination=surface,
            dst_transform=src.transform,
            dst_crs=src.crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    known = np.isfinite(surface) & valid
    coverage = float(known.sum() / max(valid.sum(), 1))

    if coverage < 0.5:
        log(
            f"WARNING: {path.name} covers only {100 * coverage:.0f}% of this "
            "field. It is ignored: RGB only."
        )
        return rgb_mask, {
            "used": False,
            "path": str(path),
            "reason": f"covers only {100 * coverage:.0f}% of the field",
        }, None, None

    is_height = ELEVATION_IS_HEIGHT

    if str(is_height).lower() == "auto":
        is_height = bool(
            -1.0 <= float(np.percentile(surface[known], 5)) <= 1.0
        )

    if is_height:
        chm = surface
        ground_share = None
    else:
        log("Building the terrain model from RGB ground pixels.")
        terrain, ground_share = rgb_guided_terrain(
            surface, known, probability, rgb_mask, pixel_m
        )
        chm = surface - terrain
        del terrain

    del surface
    chm[~known] = np.nan

    # A raster with no tree heights under the canopy (a terrain-only DTM,
    # or one that is not aligned with the image) would delete every crown.
    under = chm[rgb_mask & np.isfinite(chm)]
    if under.size and float(np.percentile(under, 90)) < MIN_TREE_HEIGHT_M:
        log(
            f"WARNING: {path.name} shows no tree heights under the canopy "
            "(terrain-only DTM, or not aligned with the image?). It is "
            "ignored: RGB only."
        )
        return rgb_mask, {
            "used": False,
            "path": str(path),
            "reason": "no tree heights under the RGB canopy",
        }, None, None

    pixel_area = pixel_m * pixel_m

    # 1. RGB canopy near height-confirmed canopy (NaN compares False).
    confirmed = rgb_mask & (chm >= MIN_TREE_HEIGHT_M)
    near = cv2.dilate(
        confirmed.astype("uint8"),
        disk(RGB_EDGE_TOLERANCE_M / pixel_m),
    ).astype(bool)
    del confirmed

    mask = rgb_mask & (near | ~known)
    del near

    holes = ndi.binary_fill_holes(mask) & ~mask
    holes &= ~drop_small(holes, int(MAX_FILLED_GAP_M2 / pixel_area))
    mask |= holes

    mask = cv2.morphologyEx(
        mask.astype("uint8"),
        cv2.MORPH_OPEN,
        disk(OPENING_RADIUS_M / pixel_m),
    ).astype(bool)

    after_edge_rule = float(mask.sum() * pixel_area)

    # 2. Every canopy patch must be a tree (90th-percentile height).
    components, count = ndi.label(mask)
    p90 = label_percentiles(components, count, chm, [90])[90]
    keep = ~(p90 < MIN_TREE_HEIGHT_M)          # unknown height: keep
    keep[0] = False
    low_patches = int(count - keep[1:].sum())
    mask = keep[components]
    del components

    mask = drop_small(
        mask, int(MIN_CANOPY_PATCH_M2 / pixel_area)
    ) & valid

    removed = rgb_mask & ~mask

    info = {
        "used": True,
        "path": str(path),
        "field_coverage": coverage,
        "is_height_raster": bool(is_height),
        "terrain_model": (
            None if is_height else
            "DSM median on RGB-ground pixels (1 m cells), inpainted"
        ),
        "ground_pixel_share": ground_share,
        "min_tree_height_m": MIN_TREE_HEIGHT_M,
        "rgb_edge_tolerance_m": RGB_EDGE_TOLERANCE_M,
        "rgb_canopy_m2": float(rgb_mask.sum() * pixel_area),
        "after_edge_rule_m2": after_edge_rule,
        "low_patches_removed": low_patches,
        "final_canopy_m2": float(mask.sum() * pixel_area),
        "removed_by_height_m2": float(removed.sum() * pixel_area),
    }

    return mask, info, chm, removed


def remove_cast_shadow(rgb, mask, valid, chm, pixel_m, dark_luma):
    """Trim clear cast shadow (shadow on the ground) from the canopy.

    Cast shadow and the shaded side of a crown are both dark. They differ in
    height (shadow lies on the ground) and colour (shadow on soil or dry
    grass is less green than shaded leaves). A dark canopy pixel is removed
    only when it is BOTH at ground level in the DSM AND less green than
    halfway between the field's ground shadow and its dark canopy. Without
    a DSM it must be darker than the field's typical ground shadow and less
    green. This is deliberately gentle: only thin shadow slivers at crown
    edges go.

    Returns (mask, removed, info).
    """
    sigma = SHADOW_SMOOTHING_M / pixel_m
    red, green, blue = [rgb[..., i].astype("float32") for i in range(3)]
    luma = gaussian(0.299 * red + 0.587 * green + 0.114 * blue, sigma)
    exg = gaussian((2 * green - red - blue) / (red + green + blue + 1.0), sigma)
    del red, green, blue

    cut_luma = (
        float(dark_luma) if str(SHADOW_LUMA).lower() == "auto"
        else float(SHADOW_LUMA)
    )
    dark = luma < cut_luma

    ground_shadow = valid & ~mask & dark
    dark_canopy = mask & dark

    enough = (
        np.count_nonzero(ground_shadow) > 1000
        and np.count_nonzero(dark_canopy) > 1000
    )
    cut_exg = (
        0.5 * (
            float(np.median(exg[ground_shadow])) + float(np.median(exg[dark_canopy]))
        )
        if enough else 0.12
    )
    shadow = dark_canopy & (exg < cut_exg)
    del exg

    very_dark = None

    if chm is not None:
        with np.errstate(invalid="ignore"):
            shadow &= chm < SHADOW_MAX_HEIGHT_M  # unknown height (NaN): kept
    else:
        # RGB only: no height, so only pixels darker than the field's
        # typical ground shadow count.
        very_dark = (
            float(np.median(luma[ground_shadow])) if enough else 0.6 * cut_luma
        )
        shadow &= luma < very_dark
    del dark_canopy, dark, ground_shadow, luma

    pixel_area = pixel_m * pixel_m
    cleaned = cv2.morphologyEx(
        (mask & ~shadow).astype("uint8"),
        cv2.MORPH_OPEN,
        disk(OPENING_RADIUS_M / pixel_m),
    ).astype(bool)
    holes = ndi.binary_fill_holes(cleaned) & ~cleaned  # small leaf gaps
    holes &= ~drop_small(holes, int(SHADOW_HOLE_FILL_M2 / pixel_area))
    cleaned |= holes & mask
    del holes
    cleaned = drop_small(cleaned, int(MIN_CANOPY_PATCH_M2 / pixel_area)) & valid
    removed = mask & ~cleaned

    info = {
        "used": True,
        "dark_luma_cut": cut_luma,
        "very_dark_luma_cut_rgb_only": very_dark,
        "greenness_cut_exg": cut_exg,
        "max_height_m": SHADOW_MAX_HEIGHT_M if chm is not None else None,
        "canopy_before_m2": float(mask.sum() * pixel_area),
        "shadow_removed_m2": float(removed.sum() * pixel_area),
        "canopy_after_m2": float(cleaned.sum() * pixel_area),
        "rule": (
            "dark AND less green than the cut AND at ground level in the DSM "
            "(RGB only: darker than typical ground shadow); shaded leaves are "
            "high and green and stay canopy"
        ),
    }

    return cleaned, removed, info


def save_review_tiles(rgb, valid, mask, pixel_m, out, removed=None, shadow=None):
    """Four zoomed tiles: RGB with the canopy outline (visual check).

    Orange = RGB canopy removed by the height check (when a DSM is used).
    Purple = cast shadow taken out of the canopy.
    """
    height, width = mask.shape
    size = int(round(45.0 / pixel_m))
    step = max(size, 1)
    best = []

    for row in range(0, height - size, step):
        for col in range(0, width - size, step):
            window = (slice(row, row + size), slice(col, col + size))
            if valid[window].mean() > 0.95:
                best.append((mask[window].mean(), row, col))

    if not best:
        return None

    best.sort()
    picks = [best[int(q * (len(best) - 1))] for q in (0.2, 0.45, 0.7, 0.95)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), layout="constrained")

    for ax, (fraction, row, col) in zip(axes.ravel(), picks):
        tile = rgb[row:row + size, col:col + size].copy()

        if removed is not None:
            gone = removed[row:row + size, col:col + size]
            tile[gone] = (
                0.45 * tile[gone] + 0.55 * np.array([255, 150, 0])
            ).astype("uint8")

        if shadow is not None:
            gone = shadow[row:row + size, col:col + size]
            tile[gone] = (
                0.45 * tile[gone] + 0.55 * np.array([200, 0, 255])
            ).astype("uint8")

        outline = mask[row:row + size, col:col + size].astype("uint8")
        contours, _ = cv2.findContours(
            outline, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(tile, contours, -1, (255, 40, 40), 2)
        ax.imshow(tile)
        ax.set_title(
            f"rows {row}-{row + size}, cols {col}-{col + size} | "
            f"canopy {100 * fraction:.0f}%",
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle(
        "Pecan canopy (red outline), 45 m detail\n"
        + "; ".join(
            text for text, show in (
                ("orange = removed by height check", removed is not None),
                ("purple = shadow removed", shadow is not None),
            ) if show
        ),
        fontsize=14,
        weight="bold",
    )

    path = out / "canopy_review_tiles.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)

    return path


def write_band(path, array, src, dtype, nodata):
    profile = src.profile.copy()
    profile.update(
        count=1,
        dtype=dtype,
        nodata=nodata,
        compress="deflate",
        tiled=True,
        blockxsize=512,
        blockysize=512,
    )
    profile.pop("photometric", None)

    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array.astype(dtype), 1)


# ==================== DETECT RAW CANDIDATES ====================

def detect(src, valid_native, out):
    pixel_m = math.hypot(src.transform.a, src.transform.d)
    pixel_area = pixel_m * pixel_m
    valid = valid_native

    log(
        f"Reading native RGB at {pixel_m:.3f} m/pixel "
        f"({src.width} x {src.height})."
    )

    rgb = np.ascontiguousarray(
        src.read([1, 2, 3]).transpose(1, 2, 0)
    )

    log("Computing colour + texture features.")
    features = canopy_features(rgb, valid, pixel_m)

    log("Harvesting training pixels from the image (adaptive thresholds).")
    seeds, thresholds, seed_counts = harvest_training_pixels(
        features, valid, pixel_m
    )

    for name, count in seed_counts.items():
        log(f"  {name}: {count * pixel_area:,.0f} m2 of training pixels")

    log(
        f"  texture valley {thresholds['texture_valley']:.3f} | "
        f"shadow/shaded-leaf greenness valley "
        f"{thresholds['dark_exg_valley']:.3f}"
    )

    write_band(
        out / "canopy_training_pixels.tif",
        np.where(valid, (seeds + 1).astype("uint8"), np.uint8(255)),
        src, "uint8", 255,
    )

    log("Training the canopy classifier.")
    classifier, train_accuracy = train_canopy_classifier(features, seeds)
    del seeds

    log("Predicting P(canopy) for every field pixel.")
    probability, predicted_pixels = predict_canopy_probability(
        classifier, features, valid, thresholds
    )
    del features

    write_band(
        out / "canopy_probability.tif",
        np.where(valid, np.round(probability * 100), 255),
        src, "uint8", 255,
    )

    mask, sensitivity = regularize_canopy(probability, valid, pixel_m)

    pd.DataFrame(sensitivity).to_csv(
        out / "canopy_probability_sensitivity.csv",
        index=False,
    )

    log(f"RGB canopy (grass, soil and shadow excluded): "
        f"{mask.sum() * pixel_area:,.1f} m2")

    mask, elevation_info, chm, removed = elevation_refine(
        src, mask, probability, valid, pixel_m
    )
    del probability

    if chm is not None:
        log(
            f"Height check: removed {elevation_info['removed_by_height_m2']:,.0f} m2 "
            f"that is not tree ({elevation_info['low_patches_removed']} "
            f"low patches + ground beyond the crown edge)."
        )

        write_band(
            out / "canopy_height_model_cm.tif",
            np.where(
                valid & np.isfinite(chm),
                np.clip(np.round(np.nan_to_num(chm) * 100), -32000, 32000),
                -32768,
            ),
            src, "int16", -32768,
        )
    else:
        log("No elevation raster: RGB-only canopy and crown splitting.")

    shadow_removed = None
    shadow_info = {"used": False}

    if REMOVE_CAST_SHADOW:
        mask, shadow_removed, shadow_info = remove_cast_shadow(
            rgb, mask, valid, chm, pixel_m, thresholds["dark_luma_p30"]
        )
        log(
            f"Cast shadow trimmed from the crown edges: "
            f"{shadow_info['shadow_removed_m2']:,.0f} m2 (dark AND not "
            f"leaf-green AND at ground level)."
        )

    canopy_m2 = float(mask.sum() * pixel_area)

    log(f"Pecan canopy (final): {canopy_m2:,.1f} m2")

    write_band(
        out / "canopy_mask.tif",
        np.where(valid, mask.astype("uint8"), np.uint8(255)),
        src, "uint8", 255,
    )

    review = save_review_tiles(
        rgb, valid, mask, pixel_m, out, removed, shadow_removed
    )
    del removed, shadow_removed

    if DISPLAY_MAPS and review is not None:
        show_file(review)

    del rgb

    # ---------------- crown splitting (watershed) ----------------
    log("Splitting canopy into crowns (marker-controlled watershed).")

    components, component_count = ndi.label(mask)

    if chm is not None:
        # Treetops = local maxima of the smoothed canopy height model.
        score = gaussian(
            np.where(mask, np.nan_to_num(chm, nan=0.0), 0.0)
            .astype("float32"),
            TREETOP_SMOOTHING_M / pixel_m,
        )
        separation_m = TREETOP_SEPARATION_M
        peak_threshold = MIN_TREE_HEIGHT_M
    else:
        # RGB only: crown centres = maxima of distance to canopy edge.
        distance = ndi.distance_transform_edt(
            mask,
            sampling=pixel_m,
        ).astype("float32")
        score = gaussian(distance, 0.35 / pixel_m)
        separation_m = SEED_SEPARATION_M
        peak_threshold = SEED_HEIGHT_M
        del distance

    peaks = peak_local_max(
        score,
        min_distance=max(1, round(separation_m / pixel_m)),
        threshold_abs=peak_threshold,
        labels=mask.astype("uint8"),
        exclude_border=False,
    )

    markers = np.zeros(mask.shape, dtype="int32")
    markers[peaks[:, 0], peaks[:, 1]] = np.arange(1, len(peaks) + 1)

    unseeded = np.setdiff1d(
        np.arange(1, component_count + 1),
        np.unique(components[markers > 0]),
    )

    if len(unseeded):
        positions = ndi.maximum_position(
            score,
            labels=components,
            index=unseeded,
        )

        for marker_id, (row, col) in enumerate(
            positions,
            start=len(peaks) + 1,
        ):
            markers[row, col] = marker_id

    total_candidates = int(markers.max())

    # Treetop of every crown = its watershed seed (row, col, seed score).
    # With the DSM this is the highest point of the crown; RGB only, it is
    # the crown centre. The EVEN/ODD diagonals pass through these points.
    seeds_rc = np.concatenate([
        peaks.reshape(-1, 2),
        np.asarray(positions if len(unseeded) else [], dtype=float).reshape(-1, 2),
    ]).astype(int)
    tops = np.column_stack([
        seeds_rc,
        score[seeds_rc[:, 0], seeds_rc[:, 1]] if len(seeds_rc) else [],
    ]).astype(float).reshape(-1, 3)

    log(
        f"Seeds: {len(peaks):,} peak-based + "
        f"{len(unseeded):,} small separate canopy patches."
    )

    if total_candidates > MAX_CANDIDATES:
        raise RuntimeError(
            f"{total_candidates:,} raw candidates exceed "
            "the safety limit. Review detection settings."
        )

    if total_candidates:
        labels = watershed(-score, markers, mask=mask).astype("int32")
    else:
        labels = markers

    assert np.array_equal(labels > 0, mask)

    del components, score, markers

    native_labels = labels
    native_labels[~valid] = 0

    # Per-crown tree height (same table later joins the inventory).
    if chm is not None and total_candidates:
        stats = label_percentiles(
            native_labels, total_candidates, chm, [50, 90, 99]
        )
        heights = pd.DataFrame({
            "label_id": np.arange(1, total_candidates + 1),
            "height_median_m": stats[50][1:],
            "height_p90_m": stats[90][1:],
            "height_top_m": stats[99][1:],
        })
        sums = np.bincount(
            native_labels.ravel(),
            weights=np.nan_to_num(chm).ravel(),
            minlength=total_candidates + 1,
        )
        counts = np.bincount(
            (native_labels * np.isfinite(chm)).ravel(),
            minlength=total_candidates + 1,
        )
        heights["height_mean_m"] = (
            sums[1:] / np.maximum(counts[1:], 1)
        )
        heights.to_csv(out / "crown_heights.csv", index=False)
        del stats, sums, counts

    del chm

    profile = src.profile.copy()
    profile.update(
        count=1,
        dtype="int32",
        nodata=0,
        compress="deflate",
    )
    profile.pop("photometric", None)

    with rasterio.open(
        out / "candidate_labels.tif",
        "w",
        **profile,
    ) as destination:
        destination.write(native_labels, 1)

    diagnostics = {
        "method": (
            "RGB colour + multi-scale texture, self-trained "
            "gradient-boosted pixel classifier (canopy vs ground "
            "vegetation vs soil vs shadow), native resolution."
        ),
        "pixel_m": pixel_m,
        "canopy_area_m2": canopy_m2,
        "boundary_probability": BOUNDARY_PROBABILITY,
        "adaptive_thresholds": thresholds,
        "training_pixels_m2": {
            k: v * pixel_area for k, v in seed_counts.items()
        },
        "training_accuracy_on_seed_pixels": train_accuracy,
        "classifier_iterations": int(classifier.n_iter_),
        "pixels_classified": predicted_pixels,
        "elevation": elevation_info,
        "cast_shadow": shadow_info,
        "crown_markers": (
            f"canopy-height treetops (smoothing {TREETOP_SMOOTHING_M} m, "
            f"min spacing {TREETOP_SEPARATION_M} m)"
            if elevation_info.get("used")
            else f"distance-to-canopy-edge maxima (min spacing "
                 f"{SEED_SEPARATION_M} m)"
        ),
        "peak_seed_count": len(peaks),
        "patch_seed_count": len(unseeded),
        "note": (
            "Training pixels are high-confidence automatic labels, so "
            "training accuracy is not an accuracy estimate. Inspect "
            "canopy_review_tiles.png and canopy_mask.tif."
        ),
    }

    save_json(
        out / "segmentation_diagnostics.json",
        diagnostics,
    )

    return native_labels, len(peaks), diagnostics, tops


# ==================== GEOMETRY ====================

def create_geometry(src, labels, valid):
    log(
        "Converting coherent candidate regions "
        "to crown polygons."
    )

    groups = {}

    for geometry, label_id in shapes(
        labels,
        mask=labels > 0,
        transform=src.transform,
    ):
        groups.setdefault(
            int(label_id), []
        ).append(shape(geometry))

    crowns = [
        (label_id, unary_union(polygons))
        for label_id, polygons in sorted(groups.items())
    ]

    field = unary_union([
        shape(geometry)
        for geometry, value in shapes(
            valid.astype("uint8"),
            mask=valid,
            transform=src.transform,
        )
        if value == 1
    ])

    return crowns, field


# ==================== PLANTING GRID + EVEN/ODD DIAGONALS ====================
#
# Pecan orchards are planted on a grid, and diagonal thinning removes
# "alternate trees in each row and column" (UGA Extension B1314): a
# checkerboard on that grid. So each crown's diagonal is read from its grid
# position (not from a fixed straight line), and each diagonal is drawn as
# a smooth curve through the treetops on it.

UNPLACED = np.iinfo(np.int64).min


def measure_planting_grid(points):
    """Two grid steps (2x2, metres; columns = in-row step, row-to-row step).

    Peaks of the neighbour-displacement histogram give the two planting
    directions; a least-squares fit over all neighbour pairs refines them.
    """
    tree = cKDTree(points)
    nearest = float(np.median(tree.query(points, k=2)[0][:, 1]))
    radius = 3.2 * nearest
    pairs = tree.query_pairs(radius, output_type="ndarray")

    if len(points) < 20 or len(pairs) < 50:
        raise RuntimeError("Too few crowns to measure the planting grid.")

    shifts = points[pairs[:, 1]] - points[pairs[:, 0]]
    shifts = np.concatenate([shifts, -shifts])
    width = nearest / 24
    edges = np.arange(-radius, radius + width, width)
    counts = ndi.gaussian_filter(
        np.histogram2d(shifts[:, 0], shifts[:, 1], bins=[edges, edges])[0],
        1.2,
    )
    window = max(3, int(round(nearest / 3 / width)) | 1)
    peaks = np.argwhere(
        (counts == ndi.maximum_filter(counts, window))
        & (counts > 0.15 * counts.max())
    )
    centres = (edges[:-1] + edges[1:]) / 2
    found = [
        (np.array([centres[i], centres[j]]), counts[i, j])
        for i, j in peaks
        if math.hypot(centres[i], centres[j]) > 0.4 * nearest
    ]

    if not found:
        raise RuntimeError("No regular planting grid found in the treetops.")

    strongest = max(strength for _, strength in found)
    strong = [(v, s) for v, s in found if s >= 0.35 * strongest]

    def crossing(u, v):
        return abs(u[0] * v[1] - u[1] * v[0]) / (math.hypot(*u) * math.hypot(*v))

    a = b = None

    if DESIGN_SPACING_FT:
        # Known design (20 x 40 ft): strongest peaks within 10 % of those
        # lengths, the row-to-row step nearly square (> 75 deg) to the row.
        in_row_m, between_m = (0.3048 * value for value in DESIGN_SPACING_FT)
        near = [
            (v, s) for v, s in strong
            if abs(math.hypot(*v) - in_row_m) < 0.10 * in_row_m
        ]
        if near:
            a = max(near, key=lambda item: item[1])[0]
            near = [
                (v, s) for v, s in strong
                if abs(math.hypot(*v) - between_m) < 0.10 * between_m
                and crossing(a, v) > math.sin(math.radians(75))
            ]
            b = max(near, key=lambda item: item[1])[0] if near else None

    if a is None or b is None:
        ordered = sorted((v for v, _ in strong), key=lambda v: math.hypot(*v))
        a = ordered[0]
        b = next(
            (v for v in ordered[1:] if crossing(a, v) > math.sin(math.radians(20))),
            None,
        )

        if b is None:
            raise RuntimeError("Only one planting direction found in the treetops.")

    for _ in range(20):  # shortest (reduced) pair of grid steps
        if math.hypot(*b) < math.hypot(*a):
            a, b = b, a
        multiple = round(float(a @ b) / float(a @ a))
        if multiple == 0:
            break
        b = b - multiple * a

    basis = np.column_stack([a, b])
    pairs = tree.query_pairs(
        1.3 * max(math.hypot(*a), math.hypot(*b)), output_type="ndarray"
    )
    shifts = points[pairs[:, 1]] - points[pairs[:, 0]]

    for _ in range(4):
        steps = np.round(shifts @ np.linalg.inv(basis).T)
        error = np.hypot(*(shifts - steps @ basis.T).T)
        good = (
            (error < 0.25 * math.hypot(*basis[:, 0]))
            & (np.abs(steps).max(axis=1) <= 2)
            & (np.abs(steps).sum(axis=1) > 0)
        )
        basis = np.linalg.lstsq(steps[good], shifts[good], rcond=None)[0].T

    return basis, nearest


def orient_grid(basis, transform):
    """In-row step points down the image, row step points right."""
    linear = np.array([[transform.a, transform.b], [transform.d, transform.e]])
    pixel = np.linalg.solve(linear, basis)
    basis = basis.copy()

    if pixel[1, 0] < 0:
        basis[:, 0] *= -1
    if pixel[0, 1] < 0:
        basis[:, 1] *= -1

    return basis


def grid_positions(points, basis):
    """Planting block and integer grid position (tree, row) of each treetop.

    Neighbour links that match one grid step (within GRID_TOLERANCE_FRACTION
    of a step in each grid direction) are joined into a minimum spanning
    tree, best-fitting links first, and positions are passed along it, so
    gently curving rows are followed. A group separated by a gap joins a
    block only when nearby trees agree on its position; a large group that
    agrees with no block (planted separately, shifted grid) starts its own
    block. Off-grid treetops get block -1.
    """
    count = len(points)
    inverse = np.linalg.inv(basis)
    in_row = math.hypot(*basis[:, 0])
    link = 1.25 * max(in_row, math.hypot(*basis[:, 1]))
    tree = cKDTree(points)

    def fits(shift):
        units = shift @ inverse.T
        steps = np.round(units)
        return steps, np.abs(units - steps).max(axis=-1)

    pairs = tree.query_pairs(link, output_type="ndarray")
    steps, error = fits(points[pairs[:, 1]] - points[pairs[:, 0]])
    good = (
        (error < GRID_TOLERANCE_FRACTION)
        & (np.abs(steps).max(axis=1) <= 2)
        & (np.abs(steps).sum(axis=1) > 0)
    )
    graph = coo_matrix(
        (
            error[good] + 0.01 * np.abs(steps[good]).sum(axis=1) + 1e-6,
            (pairs[good, 0], pairs[good, 1]),
        ),
        shape=(count, count),
    ).tocsr()
    spanning = minimum_spanning_tree(graph)
    spanning = (spanning + spanning.T).tocsr()
    group_count, group = connected_components(spanning, directed=False)

    local = np.zeros((count, 2), dtype=np.int64)

    for g in range(group_count):
        nodes = np.flatnonzero(group == g)
        order, parent = breadth_first_order(
            spanning, nodes[0], directed=False, return_predecessors=True
        )
        for node in order[1:]:
            local[node] = local[parent[node]] + np.round(
                inverse @ (points[node] - points[parent[node]])
            ).astype(np.int64)

    sizes = np.bincount(group)
    positions = np.full((count, 2), UNPLACED, dtype=np.int64)
    block = np.full(count, -1)
    pending = [int(g) for g in np.argsort(-sizes, kind="stable")]
    blocks = 0

    while pending:
        changed = True

        while changed and blocks:
            changed = False
            placed = np.flatnonzero(block >= 0)
            placed_tree = cKDTree(points[placed])

            for g in list(pending):
                nodes = np.flatnonzero(group == g)
                votes = {}

                for u in nodes:
                    near = placed[
                        placed_tree.query_ball_point(points[u], 2.5 * link)
                    ]
                    if not len(near):
                        continue
                    shift = points[u] - points[near]
                    step, err = fits(shift)
                    for v, s, e, d in zip(near, step, err, np.hypot(*shift.T)):
                        if e < GRID_TOLERANCE_FRACTION:
                            key = (
                                int(block[v]),
                                *(positions[v] + s.astype(np.int64) - local[u]).tolist(),
                            )
                            votes[key] = votes.get(key, 0.0) + 1.0 / (1.0 + d / in_row)

                if not votes:
                    continue

                key = max(votes, key=votes.get)
                same_block = sum(w for k, w in votes.items() if k[0] == key[0])

                if votes[key] >= 0.6 * same_block:
                    positions[nodes] = local[nodes] + np.array(key[1:])
                    block[nodes] = key[0]
                    pending.remove(g)
                    changed = True

        if not pending or (blocks and sizes[pending[0]] < MIN_BLOCK_TREES):
            break

        nodes = np.flatnonzero(group == pending.pop(0))  # new planting block
        positions[nodes] = local[nodes]
        block[nodes] = blocks
        blocks += 1

    # Each treetop vs where the placed neighbours of its block put it.
    offset = np.full((count, 2), np.nan)

    for t in np.flatnonzero(block >= 0):
        near = [
            v for v in tree.query_ball_point(points[t], link)
            if v != t and block[v] == block[t]
        ]
        if near:
            predicted = np.median(
                [points[v] + basis @ (positions[t] - positions[v]) for v in near],
                axis=0,
            )
            offset[t] = inverse @ (points[t] - predicted)

    fit_m = np.hypot(*(offset @ basis.T).T)
    off = (block >= 0) & (np.nan_to_num(np.abs(offset)).max(axis=1) > 0.4)
    block[off] = -1
    positions[block < 0] = UNPLACED

    both = good & (block[pairs[:, 0]] >= 0) & (block[pairs[:, 0]] == block[pairs[:, 1]])
    agree = (
        positions[pairs[both, 1]] - positions[pairs[both, 0]]
        == steps[both].astype(np.int64)
    ).all(axis=1)

    info = {
        "planting_blocks": int(blocks),
        "trees_per_block": [int((block == b).sum()) for b in range(blocks)],
        "off_grid": int((block < 0).sum()),
        "grid_fit_median_m": float(np.nanmedian(fit_m)),
        "grid_fit_p90_m": float(np.nanpercentile(fit_m, 90)),
        "neighbour_links_consistent": float(agree.mean()) if len(agree) else 1.0,
    }

    return block, positions, fit_m, info


def curve_through(along, offset, half, direction, normal, merge=0.5):
    """Wavy line through the crowns of one diagonal: crowns closer than
    `merge` metres along the diagonal (two crowns of one tree) share one
    point at their mean; a shape-preserving cubic (PCHIP) joins the points
    and the line runs on half a tree step beyond the end crowns."""
    order = np.argsort(along, kind="stable")
    along, offset = along[order], offset[order]
    groups = np.split(
        np.arange(len(along)),
        np.flatnonzero(np.diff(along) > max(merge, 0.5)) + 1,
    )
    along = np.array([along[g].mean() for g in groups])
    offset = np.array([offset[g].mean() for g in groups])

    if len(along) == 1:
        s = np.array([along[0] - half, along[0] + half])
        c = np.array([offset[0], offset[0]])
    else:
        inner = np.union1d(np.arange(along[0], along[-1], 1.0), along)
        s = np.r_[along[0] - half, inner, along[-1] + half]
        c = np.r_[offset[0], PchipInterpolator(along, offset)(inner), offset[-1]]

    return LineString(s[:, None] * direction + c[:, None] * normal)


def ease(t):
    """0 -> 1 with very flat ends (7th-order smooth step): the line stays
    square to the row through each crown and makes its turn in the alley."""
    t = np.clip(t, 0.0, 1.0)
    return t ** 4 * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)))


def crown_extent(outline_uv, u):
    """Across-row extent (v) of a crown on the across-row line at u."""
    _, low, _, high = outline_uv.bounds
    cut = LineString([(u, low - 1.0), (u, high + 1.0)]).intersection(outline_uv)

    if cut.is_empty:
        return low, high

    return cut.bounds[1], cut.bounds[3]


def wavy_diagonal(
    members, top_u, top_v, extents, row_spacing, slope, crossing,
    separate=(), run_on=1.5,
):
    """One diagonal as u(v) in grid coordinates (u along rows, v across).

    One connected S-wave from its first crown to its last crown. It passes
    every crown of the diagonal at its treetop, square to the row, and makes
    its one-tree shift along the row in the open alley. In a row where the
    diagonal has no tree (missing tree) it crosses the row at the best gap
    between the other trees (`crossing`). Crowns of one tree share one
    point; crowns in `separate` get their own point. The line ends `run_on`
    metres beyond the outer edge of its end crowns: no line over open
    ground outside the orchard.
    """
    groups = []

    def separate_group(group):
        return any(t in separate for t in group["members"])

    for t in sorted(members, key=lambda t: top_v[t]):
        low, high = extents[t]
        last = groups[-1] if groups else None

        if (
            last is not None
            and t not in separate
            and not separate_group(last)
            and low <= last["hi"]
            and abs(top_v[t] - last["v"]) < 0.3 * row_spacing
        ):
            last["members"].append(t)
            last["u"] = float(np.mean(top_u[last["members"]]))
            last["v"] = float(np.mean(top_v[last["members"]]))
            last["lo"] = min(last["lo"], low)
            last["hi"] = max(last["hi"], high)
        else:
            groups.append({
                "members": [t], "u": float(top_u[t]), "v": float(top_v[t]),
                "lo": low, "hi": high,
            })

    knots = [groups[0]]

    for group in groups[1:]:
        previous = knots[-1]
        missing = int(round((group["v"] - previous["v"]) / row_spacing)) - 1

        for q in range(1, missing + 1):  # missing trees inside the diagonal
            f = q / (missing + 1)
            v = previous["v"] + f * (group["v"] - previous["v"])
            u = previous["u"] + f * (group["u"] - previous["u"])
            knots.append({"u": crossing(u, v), "v": v})

        knots.append(group)

    # Two points of the diagonal inside one row (no shared point): the line
    # crosses that row slanting from one to the other, never a sideways jump.
    gap = 0.45 * row_spacing
    clusters = [[knots[0]]]

    for knot in knots[1:]:
        if knot["v"] - clusters[-1][-1]["v"] < gap:
            clusters[-1].append(knot)
        else:
            clusters.append([knot])

    knots = []

    for cluster in clusters:
        if len(cluster) > 1:
            middle = float(np.mean([knot["v"] for knot in cluster]))
            cluster.sort(key=lambda knot: knot["u"] * (1.0 if slope >= 0 else -1.0))
            spread = np.linspace(middle - gap / 2, middle + gap / 2, len(cluster))
            cluster = [{**knot, "v": float(v)} for knot, v in zip(cluster, spread)]
        knots.extend(cluster)

    # Straight run-on (square to the row) just past the end crowns.
    begin = min(min(group["lo"] for group in groups), knots[0]["v"]) - run_on
    end = max(max(group["hi"] for group in groups), knots[-1]["v"]) + run_on
    u_knots = np.array(
        [knots[0]["u"]] + [knot["u"] for knot in knots] + [knots[-1]["u"]]
    )
    v_knots = np.array(
        [begin] + [knot["v"] for knot in knots] + [end]
    )

    for q in range(1, len(v_knots)):  # strictly increasing across the rows
        v_knots[q] = max(v_knots[q], v_knots[q - 1] + 0.05)

    u_parts, v_parts = [], []

    for q in range(len(v_knots) - 1):
        v0, v1 = v_knots[q], v_knots[q + 1]
        v = np.linspace(v0, v1, max(4, int((v1 - v0) / 0.25) + 1))
        if q > 0:
            v = v[1:]
        v_parts.append(v)
        u_parts.append(
            u_knots[q] + (u_knots[q + 1] - u_knots[q]) * ease((v - v0) / (v1 - v0))
        )

    return np.concatenate(u_parts), np.concatenate(v_parts)


def choose_diagonal(transform, basis):
    """The diagonal direction closest to DIAGONAL_DIRECTION_HINT_DEG.

    Returns (vector of one diagonal step, grid step (1, +-1), other vector).
    """
    linear = np.array([[transform.a, transform.b], [transform.d, transform.e]])

    def angle_gap(vector):
        col, row = np.linalg.solve(linear, vector)
        gap = abs(math.degrees(math.atan2(row, col)) % 180 - DIAGONAL_DIRECTION_HINT_DEG) % 180
        return min(gap, 180 - gap)

    a, b = basis[:, 0], basis[:, 1]
    options = [(a + b, (1, 1)), (a - b, (1, -1))]
    options.sort(key=lambda option: angle_gap(option[0]))
    (vector, step), (other, _) = options

    return vector, step, other


def diagonal_guides(
    src, field, points, scores, block, positions, basis, use, outlines,
    knot_points=None, number_positions=None,
):
    """`positions` decide each crown's diagonal; `number_positions` (the
    planting grid before alternate_along_rows) fix the numbering, so D01 and
    D02 stay at the same corner."""
    transform = src.transform
    linear = np.array([[transform.a, transform.b], [transform.d, transform.e]])

    def image_angle(vector):
        col, row = np.linalg.solve(linear, vector)
        return math.degrees(math.atan2(row, col)) % 180

    def bearing(vector):
        return math.degrees(math.atan2(vector[0], vector[1])) % 180

    a, b = basis[:, 0], basis[:, 1]
    vector, step, other = choose_diagonal(transform, basis)

    step_m = float(np.hypot(*vector))
    pitch = abs(float(np.linalg.det(basis))) / step_m
    direction = vector / step_m
    normal = np.array([-direction[1], direction[0]])

    if normal @ np.array([transform.a, transform.d]) < 0:
        normal = -normal

    # Diagonal index: constant along one in-row step + one row step.
    index = np.where(
        block >= 0,
        positions[:, 0] * step[1] - positions[:, 1] * step[0],
        UNPLACED,
    )
    base_positions = positions if number_positions is None else number_positions
    base_index = np.where(
        block >= 0,
        base_positions[:, 0] * step[1] - base_positions[:, 1] * step[0],
        UNPLACED,
    )
    along = points @ direction
    offset = points @ normal
    guides = []

    for part in range(int(block.max()) + 1):
        keys = np.unique(index[block == part])
        base_keys = np.unique(base_index[block == part])
        trend = (
            np.polyfit(
                base_keys,
                [
                    offset[(block == part) & (base_index == k)].mean()
                    for k in base_keys
                ],
                1,
            )[0]
            if len(base_keys) >= 2 else 1.0
        )
        sign = 1 if trend > 0 else -1
        first = base_keys.max() if sign > 0 else base_keys.min()
        numbered = len(guides)
        low_key = int(min(keys.min(), base_keys.min()))
        high_key = int(max(keys.max(), base_keys.max()))

        # D01 = outermost diagonal on the side the normal points to (as before).
        for k in range(low_key, high_key + 1):
            number = numbered + int((first - k) * sign) + 1
            members = np.flatnonzero((block == part) & (index == k))
            knots = {}

            for t in members:  # one treetop per grid site: the highest
                site = int(positions[t, 0])
                if site not in knots or scores[t] > scores[knots[site]]:
                    knots[site] = t

            chosen = np.array(list(knots.values()), dtype=int)
            geometry = (
                curve_through(
                    along[chosen], offset[chosen], step_m / 2,
                    direction, normal,
                ).intersection(field)
                if len(chosen) else GeometryCollection()
            )
            guides.append({
                "diagonal": number,
                "family": "ODD" if number % 2 else "EVEN",
                "block": part + 1,
                "index": int(k),
                "geometry": geometry,
                "tree_sites": len(knots),
                "mean_offset": (
                    float(offset[list(knots.values())].mean())
                    if knots else float("nan")
                ),
            })

    guides.sort(key=lambda guide: guide["diagonal"])
    by_index = {(guide["block"] - 1, guide["index"]): guide for guide in guides}
    drawn = [guide for guide in guides if not guide["geometry"].is_empty]
    assigned = []

    for t in range(len(points)):
        point = Point(points[t])
        own = by_index.get((int(block[t]), int(index[t])))

        if own is not None and not own["geometry"].is_empty:
            guide = own
        else:  # off-grid crown: nearest drawn diagonal
            near = [
                g for g in drawn
                if abs(g["mean_offset"] - offset[t]) < 3 * pitch
            ] or drawn
            guide = min(near, key=lambda g: g["geometry"].distance(point))

        assigned.append((guide["diagonal"], guide["family"]))

    # Final wavy lines (wavy_diagonal): one connected S-wave per diagonal,
    # from its first crown to its last crown, through every crown of the
    # diagonal, crossing rows without its own tree at the best gap.
    diagonal_of = np.array([entry[0] for entry in assigned])
    row_hat = a / math.hypot(*a)
    across_hat = np.array([-row_hat[1], row_hat[0]])

    if across_hat @ b < 0:
        across_hat = -across_hat

    in_row = math.hypot(*a)
    row_spacing = abs(float(np.linalg.det(basis))) / in_row
    slope = float(vector @ row_hat) / float(vector @ across_hat)
    knots_xy = points if knot_points is None else knot_points
    top_u, top_v = knots_xy @ row_hat, knots_xy @ across_hat
    to_grid = [row_hat[0], row_hat[1], across_hat[0], across_hat[1], 0.0, 0.0]
    to_map = np.array([row_hat, across_hat])
    outlines_uv = {
        t: affine_transform(outlines[t], to_grid) for t in np.flatnonzero(use)
    }
    extents = {t: crown_extent(outlines_uv[t], top_u[t]) for t in outlines_uv}
    boxes_uv = np.array([
        outlines_uv[t].bounds if t in outlines_uv else (np.inf, np.inf, -np.inf, -np.inf)
        for t in range(len(points))
    ])

    def crossing_for(number):
        """Where to cross a row with no tree of this diagonal: the spot near
        the planting position with the least canopy of other trees."""
        half, reach = 0.35 * row_spacing, 0.7 * in_row

        def crossing(u_guess, v):
            near = np.flatnonzero(
                use & (diagonal_of != number)
                & (boxes_uv[:, 0] <= u_guess + reach)
                & (boxes_uv[:, 2] >= u_guess - reach)
                & (boxes_uv[:, 1] <= v + half) & (boxes_uv[:, 3] >= v - half)
            )
            if not len(near):
                return u_guess
            blocker = unary_union([outlines_uv[t] for t in near])
            best_key, best_u = None, u_guess
            for u in u_guess + np.arange(-reach, reach + 1e-9, 0.15):
                inside = LineString([(u, v - half), (u, v + half)]).intersection(blocker).length
                key = (round(inside, 1), abs(u - u_guess))
                if best_key is None or key < best_key:
                    best_key, best_u = key, float(u)
            return best_u

        return crossing

    def field_pieces(u, v, members, run_on=1.5):
        """The line inside the field; each piece runs from its first to its
        last crown of this diagonal (no line over open ground)."""
        kept_pieces = []
        for piece in parts(
            LineString(np.column_stack([u, v]) @ to_map).intersection(field),
            "LineString",
        ):
            xy = np.asarray(piece.coords)
            piece_v = xy @ across_hat
            own = [t for t in members if piece_v.min() <= top_v[t] <= piece_v.max()]
            if not own:
                continue
            low = min(extents[t][0] for t in own) - run_on
            high = max(extents[t][1] for t in own) + run_on
            xy = xy[(piece_v >= low) & (piece_v <= high)]
            if len(xy) >= 2 and LineString(xy).length >= 1.0:
                kept_pieces.append(LineString(xy))
        return kept_pieces

    # Lines through the crowns on planting positions.
    for guide in guides:
        members = np.flatnonzero(
            use & (block >= 0) & (diagonal_of == guide["diagonal"])
        )
        guide["geometry"] = GeometryCollection()

        if not len(members):
            continue

        crossing = crossing_for(guide["diagonal"])
        separate = set()

        for attempt in range(2):
            u, v = wavy_diagonal(
                members, top_u, top_v, extents, row_spacing, slope,
                crossing, separate,
            )
            inside = field_pieces(u, v, members)
            guide["geometry"] = (
                MultiLineString(inside) if len(inside) > 1
                else inside[0] if inside else GeometryCollection()
            )
            # A crown of this diagonal missed: give it its own point.
            separate = {
                t for t in members
                if not guide["geometry"].intersects(outlines[t])
            }
            if not separate:
                break

    # A crown off the planting grid takes the diagonal whose line runs
    # through it (longest stretch), else the nearest line: the lines never
    # bend to reach it.
    drawn = [guide for guide in guides if not guide["geometry"].is_empty]

    for t in np.flatnonzero(use & (block < 0)) if drawn else []:
        through = [
            (guide["geometry"].intersection(outlines[t]).length, guide)
            for guide in drawn
            if guide["geometry"].intersects(outlines[t])
        ]
        guide = (
            max(through, key=lambda item: item[0])[1] if through
            else min(drawn, key=lambda g: g["geometry"].distance(Point(points[t])))
        )
        assigned[t] = (guide["diagonal"], guide["family"])

    by_number = {guide["diagonal"]: guide for guide in guides}
    assigned = [
        (
            number, family,
            by_number[number]["geometry"].distance(Point(points[t]))
            if not by_number[number]["geometry"].is_empty else float("nan"),
        )
        for t, (number, family) in enumerate(assigned)
    ]

    settings = {
        "method": (
            "Planting grid (design 20 x 40 ft) measured from crown treetops; "
            "each crown's diagonal comes from its grid position; each "
            "diagonal is one connected S-wave from its first to its last "
            "crown through every crown on it (cut where it leaves the "
            "field); one crown per planting position (20 ft spacing); "
            "neighbouring crowns along a row alternate EVEN / ODD, also "
            "across a missing tree (ALTERNATE_ALONG_ROWS)."
        ),
        "in_row_spacing_m": float(math.hypot(*a)),
        "row_spacing_m": float(abs(np.linalg.det(basis)) / math.hypot(*a)),
        "grid_angle_deg": float(math.degrees(math.acos(min(
            1.0, abs(a @ b) / math.hypot(*a) / math.hypot(*b)
        )))),
        "row_bearing_deg": bearing(a),
        "diagonal_image_angle_deg": image_angle(vector),
        "diagonal_bearing_deg": bearing(vector),
        "other_diagonal_image_angle_deg": image_angle(other),
        "diagonal_spacing_m": pitch,
        "tree_step_along_diagonal_m": step_m,
        "diagonal_grid_step": [int(step[0]), int(step[1])],
        "direction_hint_deg": DIAGONAL_DIRECTION_HINT_DEG,
        "diagonal_count": len(guides),
    }

    return guides, assigned, along, settings, index


def empty_grid_sites(points, block, positions, basis, max_missing=3):
    """Grid sites inside a row (trees on both sides) with no treetop."""
    sites = {}

    for t in np.flatnonzero(block >= 0):
        sites.setdefault(
            (int(block[t]), int(positions[t, 0]), int(positions[t, 1])), t
        )

    empty = set()

    for (part, i, j) in sites:
        for gap in range(1, max_missing + 1):
            if (part, i + gap + 1, j) in sites and all(
                (part, i + q, j) not in sites for q in range(1, gap + 1)
            ):
                empty.update((part, i + q, j) for q in range(1, gap + 1))

    found = []

    for (part, i, j) in sorted(empty):
        near = [
            points[sites[(part, i + di, j + dj)]] + basis @ np.array([-di, -dj])
            for di in range(-2, 3) for dj in (-1, 0, 1)
            if (part, i + di, j + dj) in sites
        ]
        found.append(((part, i, j), np.median(near, axis=0)))

    return found


def fill_positions(
    src, labels, label_ids, points, seeds, block, positions, fit, eligible,
    outlines, basis,
):
    """One crown per planting position along every row (20 ft spacing).

    A planting position inside a row with no treetop gets its crown: an
    off-grid crown sitting on it is snapped to it; otherwise the canopy
    covering it (pixels of its two row neighbours that are closer to it
    than to their own treetop) becomes its crown. Bare positions stay empty
    (missing tree). `labels` is updated in place.
    """
    transform = src.transform
    inverse = ~transform
    pixel_m = math.hypot(transform.a, transform.d)
    in_row = math.hypot(*basis[:, 0])
    radius = int(math.ceil(in_row / pixel_m))
    min_area = 0.2 * float(np.median([outlines[t].area for t in np.flatnonzero(eligible)]))
    site_crowns = {}

    for t in np.flatnonzero(eligible & (block >= 0)):
        site_crowns.setdefault(
            (int(block[t]), int(positions[t, 0]), int(positions[t, 1])), []
        ).append(t)

    off_grid = np.flatnonzero(eligible & (block < 0))
    off_tree = cKDTree(points[off_grid]) if len(off_grid) else None
    off_label = {int(label_ids[t]): t for t in off_grid}
    crossing_points = {}
    snapped, new, changed = 0, [], set()
    next_label = int(labels.max()) + 1

    for site, spot in empty_grid_sites(points, block, positions, basis):
        if site in site_crowns:
            continue

        if off_tree is not None:
            distance, k = off_tree.query(spot)
            t = off_grid[k]
            if distance < 0.5 * in_row and block[t] < 0:
                block[t], positions[t], fit[t] = site[0], site[1:], distance
                site_crowns[site] = [t]
                snapped += 1
                continue

        # An off-grid crown covering the position is that position's crown
        # (its diagonal line then crosses it at the position).
        sc, sr = inverse * tuple(spot)
        row_px, col_px = int(math.floor(sr)), int(math.floor(sc))
        t = (
            off_label.get(int(labels[row_px, col_px]))
            if 0 <= row_px < labels.shape[0] and 0 <= col_px < labels.shape[1]
            else None
        )
        if t is not None and block[t] < 0:
            block[t], positions[t] = site[0], site[1:]
            fit[t] = float(math.hypot(*(points[t] - spot)))
            site_crowns[site] = [t]
            crossing_points[t] = np.asarray(spot, dtype=float)
            snapped += 1
            continue

        part, i, j = site
        neighbours = (
            site_crowns.get((part, i - 1, j), []) + site_crowns.get((part, i + 1, j), [])
        )
        if not neighbours:
            continue

        r0, r1 = max(0, int(sr) - radius), min(labels.shape[0], int(sr) + radius + 1)
        c0, c1 = max(0, int(sc) - radius), min(labels.shape[1], int(sc) + radius + 1)
        window = labels[r0:r1, c0:c1]  # view: edits go into labels
        spot_r, spot_c = int(sr) - r0, int(sc) - c0

        if not (
            0 <= spot_r < window.shape[0] and 0 <= spot_c < window.shape[1]
        ) or window[spot_r, spot_c] not in label_ids[neighbours]:
            continue  # bare planting position: missing tree

        rows, cols = np.mgrid[r0:r1, c0:c1] + 0.5
        to_spot = (cols - sc) ** 2 + (rows - sr) ** 2
        take = np.zeros(window.shape, dtype=bool)

        # Each neighbour keeps the canopy closer to its own position: its
        # planting position if it was placed there by covering it (its
        # treetop may be far away), otherwise its treetop.
        reference = {
            t: crossing_points.get(t, points[t]) for t in neighbours
        }

        for t in neighbours:
            tc, tr = inverse * tuple(reference[t])
            take |= (window == label_ids[t]) & (to_spot < (cols - tc) ** 2 + (rows - tr) ** 2)

        pieces_found, _ = ndi.label(take)
        take = pieces_found == pieces_found[spot_r, spot_c]  # one piece, on the spot

        if not take[spot_r, spot_c] or take.sum() * pixel_m ** 2 < min_area:
            continue

        window[take] = next_label

        # A neighbour must stay in one piece: canopy of it cut off on the far
        # side of the new crown joins the new crown (never red-blue-red for
        # one tree along the row).
        R0, R1 = max(0, int(sr) - 2 * radius), min(labels.shape[0], int(sr) + 2 * radius + 1)
        C0, C1 = max(0, int(sc) - 2 * radius), min(labels.shape[1], int(sc) + 2 * radius + 1)
        wide = labels[R0:R1, C0:C1]  # view
        grown = cv2.dilate((wide == next_label).astype("uint8"), disk(1)).astype(bool)

        for t in neighbours:
            pieces_left, count = ndi.label(wide == label_ids[t])
            if count < 2:
                continue
            ref_c, ref_r = inverse * tuple(reference[t])
            ref_r, ref_c = int(ref_r) - R0, int(ref_c) - C0
            inside = 0 <= ref_r < wide.shape[0] and 0 <= ref_c < wide.shape[1]
            main = pieces_left[ref_r, ref_c] if inside else 0
            if not main:
                main = int(np.argmax(np.bincount(pieces_left.ravel())[1:])) + 1
            for piece in range(1, count + 1):
                if piece != main and (grown & (pieces_left == piece)).any():
                    wide[pieces_left == piece] = next_label

        new.append((site, spot, next_label, (R0, R1, C0, C1), (sr, sc)))
        changed.update(neighbours)
        site_crowns[site] = [-1]
        next_label += 1

    def geometry_of(label, box):
        r0, r1, c0, c1 = box
        sub = labels[r0:r1, c0:c1]
        polygons = [
            shape(geometry) for geometry, _ in shapes(
                sub, mask=sub == label,
                transform=transform * Affine.translation(c0, r0),
            )
        ]
        return unary_union(polygons)

    for t in changed:  # neighbours that gave canopy to a planting position
        corners = np.array([
            inverse * corner for corner in [
                outlines[t].bounds[:2], outlines[t].bounds[2:],
                (outlines[t].bounds[0], outlines[t].bounds[3]),
                (outlines[t].bounds[2], outlines[t].bounds[1]),
            ]
        ])
        box = (
            max(0, int(corners[:, 1].min()) - 2), min(labels.shape[0], int(corners[:, 1].max()) + 3),
            max(0, int(corners[:, 0].min()) - 2), min(labels.shape[1], int(corners[:, 0].max()) + 3),
        )
        outlines[t] = geometry_of(int(label_ids[t]), box)

    inferred = np.zeros(len(points) + len(new), dtype=bool)
    inferred[len(points):] = True

    if new:
        label_ids = np.r_[label_ids, [entry[2] for entry in new]]
        points = np.vstack([points, [entry[1] for entry in new]])
        seeds = np.vstack([seeds, [[entry[4][0], entry[4][1], 0.0] for entry in new]])
        block = np.r_[block, [entry[0][0] for entry in new]]
        positions = np.vstack([positions, [entry[0][1:] for entry in new]]).astype(np.int64)
        fit = np.r_[fit, np.zeros(len(new))]
        outlines = outlines + [geometry_of(entry[2], entry[3]) for entry in new]
        eligible = np.r_[eligible, [outlines[-len(new) + q].area >= MIN_CROWN_AREA_M2 for q in range(len(new))]]

    return (
        label_ids, points, seeds, block, positions, fit, eligible, outlines,
        inferred, snapped, crossing_points,
    )


def alternate_along_rows(block, positions, use, step):
    """Crowns next to each other in a row always get opposite colours.

    On the grid the colour comes from the planting position, so where a
    position in a row has no crown (missing tree, or only shadow) the two
    crowns on either side of it share a colour. Each row is cut into runs of
    crowns on consecutive positions. Across a gap that would give the same
    colour, one of the two runs moves one position toward the gap: it then
    takes the neighbouring diagonal and the other colour. Runs only move
    into a gap, never past their neighbours or beyond the ends of the row.

    Each row has two ways to do this (move one set of runs or the other).
    Where a moved run in one row lines up with a moved run in the next row,
    the diagonals between them stay smooth; elsewhere they make an extra
    one-tree step. The choice for all rows together that gives the fewest
    extra steps (then the fewest moved crowns) is found exactly by dynamic
    programming over the rows of each planting block.

    Returns (positions used for the diagonals, moved flag per crown,
    number of extra steps in the diagonals).
    """
    shifted = positions.copy()
    moved = np.zeros(len(positions), dtype=bool)
    extra_steps = 0
    rows = {}

    for t in np.flatnonzero(use & (block >= 0)):
        rows.setdefault((int(block[t]), int(positions[t, 1])), []).append(t)

    def row_options(members, row):
        """The ways to make this row alternate: [(shift per crown, diagonal
        index -> shift, crowns moved)]."""
        members = np.array(sorted(members, key=lambda t: positions[t, 0]))
        runs = np.split(
            members, np.flatnonzero(np.diff(positions[members, 0]) > 1) + 1
        )
        gaps = [
            int(positions[runs[r + 1][0], 0] - positions[runs[r][-1], 0])
            for r in range(len(runs) - 1)
        ]
        # An even step (odd number of empty positions) keeps the colour:
        # the run after it must take the other colour.
        flip = [0]
        for gap in gaps:
            flip.append(flip[-1] ^ int(gap % 2 == 0))
        flip = np.array(flip)
        patterns = [flip] if len(runs) < 2 else [flip, 1 - flip]
        options = []

        for pattern in patterns:
            shift = {}
            for r, run in enumerate(runs):
                if not pattern[r]:
                    s = 0
                else:
                    into_left = r > 0 and not pattern[r - 1] and gaps[r - 1] % 2 == 0
                    into_right = (
                        r < len(runs) - 1 and not pattern[r + 1] and gaps[r] % 2 == 0
                    )
                    s = -1 if into_left else 1 if into_right else (-1 if r > 0 else 1)
                for t in run:
                    shift[int(t)] = s
            diagonal = {
                int((positions[t, 0] + s) * step[1] - row * step[0]): s
                for t, s in shift.items()
            }
            options.append((shift, diagonal, sum(1 for s in shift.values() if s)))

        return options

    for part in sorted({part for part, _ in rows}):
        row_ids = sorted(row for p, row in rows if p == part)
        choices = [row_options(rows[(part, row)], row) for row in row_ids]

        def steps_between(earlier, later):
            return sum(
                1 for k, s in later[1].items()
                if k in earlier[1] and earlier[1][k] != s
            )

        # Viterbi: cost = extra diagonal steps + 0.01 per moved crown.
        cost = [[0.01 * option[2] for option in choices[0]]]
        back = [[0] * len(choices[0])]

        for n in range(1, len(row_ids)):
            adjacent = row_ids[n] - row_ids[n - 1] == 1
            here, previous = [], []
            for option in choices[n]:
                best = min(
                    range(len(choices[n - 1])),
                    key=lambda p: cost[n - 1][p] + (
                        steps_between(choices[n - 1][p], option) if adjacent else 0
                    ),
                )
                here.append(
                    cost[n - 1][best] + 0.01 * option[2]
                    + (steps_between(choices[n - 1][best], option) if adjacent else 0)
                )
                previous.append(best)
            cost.append(here)
            back.append(previous)

        pick = int(np.argmin(cost[-1]))
        picked = [0] * len(row_ids)
        for n in range(len(row_ids) - 1, -1, -1):
            picked[n] = pick
            pick = back[n][pick]

        for n, row in enumerate(row_ids):
            shift = choices[n][picked[n]][0]
            for t, s in shift.items():
                if s:
                    shifted[t, 0] += s
                    moved[t] = True
            if n and row_ids[n] - row_ids[n - 1] == 1:
                extra_steps += steps_between(
                    choices[n - 1][picked[n - 1]], choices[n][picked[n]]
                )

    return shifted, moved, extra_steps


def planting_diagonals(src, field, crowns, tops, labels):
    log("Measuring the planting grid from the treetops.")

    label_ids = np.array([label_id for label_id, _ in crowns])
    areas = np.array([geometry.area for _, geometry in crowns])
    seeds = tops[label_ids - 1]
    xs, ys = src.transform * (seeds[:, 1] + 0.5, seeds[:, 0] + 0.5)
    points = np.column_stack([xs, ys]).astype(float)

    eligible = areas >= MIN_CROWN_AREA_M2
    basis, nearest = measure_planting_grid(points[eligible])
    basis = orient_grid(basis, src.transform)

    block = np.full(len(points), -1)
    positions = np.full((len(points), 2), UNPLACED, dtype=np.int64)
    fit = np.full(len(points), np.nan)
    (
        block[eligible], positions[eligible], fit[eligible], grid_info,
    ) = grid_positions(points[eligible], basis)

    # Every planting position along the rows gets its crown (20 ft spacing):
    # touching crowns in a row then alternate EVEN / ODD.
    outlines = [geometry for _, geometry in crowns]
    inferred = np.zeros(len(points), dtype=bool)
    snapped = 0
    crossing_points = {}

    if SPLIT_COVERED_POSITIONS:
        (
            label_ids, points, seeds, block, positions, fit, eligible,
            outlines, inferred, snapped, crossing_points,
        ) = fill_positions(
            src, labels, label_ids, points, seeds, block, positions, fit,
            eligible, outlines, basis,
        )

    # Where each diagonal line crosses a crown: its treetop, or the planting
    # position for a crown whose treetop lies far from its position.
    knot_points = points.copy()

    for t, spot in crossing_points.items():
        knot_points[t] = spot

    updated_crowns = list(zip(label_ids.tolist(), list(outlines)))

    # One planting position = one crown: crowns on the same grid site are
    # pieces of one tree (split by the watershed) and are merged.
    pieces = np.ones(len(points), dtype=int)
    merged_into = {}
    site_members = {}

    for t in np.flatnonzero(eligible & (block >= 0)):
        site_members.setdefault(
            (int(block[t]), int(positions[t, 0]), int(positions[t, 1])), []
        ).append(t)

    for members in site_members.values():
        if len(members) > 1:
            keep = max(members, key=lambda t: seeds[t, 2])
            outlines[keep] = unary_union([outlines[t] for t in members])
            pieces[keep] = len(members)
            for t in members:
                if t != keep:
                    merged_into[t] = keep

    kept = eligible.copy()
    kept[list(merged_into)] = False
    split_merged = len(merged_into)

    # An off-grid crown touching a tree of the grid within one tree spacing
    # is a piece of that tree (one planting position = one crown): it joins
    # the touching tree with the nearest treetop.
    in_row = math.hypot(*basis[:, 0])
    anchors = np.flatnonzero(kept & (block >= 0))
    pieces_joined = 0

    if len(anchors):
        anchor_tree = cKDTree(points[anchors])

        for t in np.flatnonzero(kept & (block < 0)):
            touching = [
                anchors[k]
                for k in anchor_tree.query_ball_point(points[t], in_row)
                if outlines[anchors[k]].distance(outlines[t]) < 0.3
            ]
            if not touching:
                continue
            keep = min(touching, key=lambda s: math.hypot(*(points[s] - points[t])))
            outlines[keep] = unary_union([outlines[keep], outlines[t]])
            pieces[keep] += 1
            merged_into[t] = keep
            kept[t] = False
            pieces_joined += 1

    # Along every row, neighbouring crowns alternate EVEN / ODD, also across
    # a missing tree (the crowns on one side move to the next diagonal).
    if ALTERNATE_ALONG_ROWS:
        diagonal_positions, moved, extra_steps = alternate_along_rows(
            block, positions, kept, choose_diagonal(src.transform, basis)[1]
        )
        for t, keep in merged_into.items():  # pieces follow their tree
            if block[t] >= 0 and block[keep] >= 0:
                diagonal_positions[t] = diagonal_positions[keep]
    else:
        diagonal_positions, moved = positions, np.zeros(len(points), dtype=bool)
        extra_steps = 0

    guides, assigned, along, settings, index = diagonal_guides(
        src, field, points, seeds[:, 2], block, diagonal_positions, basis, kept,
        outlines, knot_points, number_positions=positions,
    )
    # A crown off the planting grid (no row position) takes the colour
    # opposite to the crowns next to it along the row (nearest crown on each
    # side within 1.5 tree spacings), on the nearest line of that colour.
    off_grid_recoloured = 0

    if ALTERNATE_ALONG_ROWS:
        row_hat = basis[:, 0] / math.hypot(*basis[:, 0])
        across_hat = np.array([-row_hat[1], row_hat[0]])
        row_spacing = abs(float(np.linalg.det(basis))) / math.hypot(*basis[:, 0])
        where = knot_points
        on_u, on_v = where @ row_hat, where @ across_hat
        placed = np.flatnonzero(kept)
        placed_tree = cKDTree(where[placed])
        drawn_guides = [g for g in guides if not g["geometry"].is_empty]

        for t in np.flatnonzero(kept & (block < 0)):
            sides = {}
            for k in placed_tree.query_ball_point(where[t], 1.5 * in_row):
                s = placed[k]
                du, dv = on_u[s] - on_u[t], on_v[s] - on_v[t]
                if s == t or abs(dv) >= 0.4 * row_spacing or du == 0:
                    continue
                side = du > 0
                if side not in sides or abs(du) < abs(on_u[sides[side]] - on_u[t]):
                    sides[side] = s
            colours = {assigned[s][1] for s in sides.values()}
            if len(colours) != 1 or assigned[t][1] not in colours:
                continue
            wanted = "EVEN" if assigned[t][1] == "ODD" else "ODD"
            options = [g for g in drawn_guides if g["family"] == wanted]
            if not options:
                continue
            point = Point(points[t])
            guide = min(options, key=lambda g: g["geometry"].distance(point))
            assigned[t] = (
                guide["diagonal"], guide["family"],
                guide["geometry"].distance(point),
            )
            off_grid_recoloured += 1

    settings.update(grid_info)
    settings["off_grid_crowns_recoloured_to_alternate"] = off_grid_recoloured
    settings["alternate_along_rows"] = bool(ALTERNATE_ALONG_ROWS)
    settings["crowns_moved_across_gap"] = int((moved & kept).sum())
    settings["diagonal_extra_steps_from_moves"] = int(extra_steps)
    settings["nearest_treetop_spacing_m"] = nearest
    settings["split_crowns_merged"] = split_merged
    settings["off_grid_pieces_joined_to_their_tree"] = pieces_joined
    settings["positions_given_crown_from_spacing"] = int(inferred.sum())
    settings["off_grid_crowns_snapped_to_position"] = int(snapped)
    step = settings["diagonal_grid_step"]

    # Check (the planting rule): crowns next to each other in a row (no other
    # crown between them, touching or not) must have opposite colours.
    family_of = np.array([entry[1] for entry in assigned])
    rows_of = {}
    for t in np.flatnonzero(kept & (block >= 0)):
        rows_of.setdefault((int(block[t]), int(positions[t, 1])), []).append(t)
    row_pairs = same_colour = touching_pairs = touching_same = 0
    for members in rows_of.values():
        members.sort(key=lambda t: positions[t, 0])
        for t, s in zip(members, members[1:]):
            same = bool(family_of[t] == family_of[s])
            row_pairs += 1
            same_colour += same
            if outlines[t].distance(outlines[s]) < 0.3:
                touching_pairs += 1
                touching_same += same
    settings["row_neighbours"] = row_pairs
    settings["row_neighbours_same_colour"] = int(same_colour)

    # The same check as the eye sees it on the map, for every crown (on the
    # grid or not): crowns grouped into rows by position across the rows,
    # neighbours along the row within 1.5 tree spacings.
    map_row_hat = basis[:, 0] / math.hypot(*basis[:, 0])
    map_across = np.array([-map_row_hat[1], map_row_hat[0]])
    map_spacing = abs(float(np.linalg.det(basis))) / math.hypot(*basis[:, 0])
    shown_crowns = np.flatnonzero(kept)
    map_u = knot_points[shown_crowns] @ map_row_hat
    map_v = knot_points[shown_crowns] @ map_across
    order = np.argsort(map_v, kind="stable")
    map_rows = np.zeros(len(shown_crowns), dtype=int)
    map_rows[order] = np.cumsum(np.r_[0, np.diff(map_v[order]) > 0.4 * map_spacing])
    map_pairs = map_same = 0
    for r in np.unique(map_rows):
        members = np.flatnonzero(map_rows == r)
        members = members[np.argsort(map_u[members], kind="stable")]
        for a_, b_ in zip(members, members[1:]):
            if map_u[b_] - map_u[a_] <= 1.5 * in_row:
                map_pairs += 1
                map_same += family_of[shown_crowns[a_]] == family_of[shown_crowns[b_]]
    settings["map_row_neighbours"] = int(map_pairs)
    settings["map_row_neighbours_same_colour"] = int(map_same)
    settings["touching_row_neighbours"] = touching_pairs
    settings["touching_row_neighbours_same_colour"] = int(touching_same)

    # Checks: each crown is crossed by its own line; does another line reach
    # into it (passing along the edge between two crowns is not counted)?
    lines = {guide["diagonal"]: guide["geometry"] for guide in guides}
    numbers = np.array([entry[0] for entry in assigned])
    crossed = np.array([
        bool(kept[t]) and lines[numbers[t]].intersects(outlines[t])
        for t in range(len(points))
    ])
    boxes = np.array([geometry.bounds for geometry in outlines])
    touched = np.zeros(len(points), dtype=bool)
    entered = np.zeros(len(points), dtype=bool)
    cores = {}

    for guide in guides:
        guide["bridge"] = GeometryCollection()
        guide["solid"] = guide["geometry"]
        if guide["geometry"].is_empty:
            continue
        left, bottom, right, top = guide["geometry"].bounds
        test = prep(guide["geometry"])
        crossed_other = []
        for t in np.flatnonzero(
            kept & (numbers != guide["diagonal"])
            & (boxes[:, 0] <= right) & (boxes[:, 2] >= left)
            & (boxes[:, 1] <= top) & (boxes[:, 3] >= bottom)
        ):
            if test.intersects(outlines[t]):
                touched[t] = True
                if t not in cores:
                    cores[t] = outlines[t].buffer(-0.5)
                if not cores[t].is_empty and test.intersects(cores[t]):
                    entered[t] = True
                    crossed_other.append(outlines[t])
        # Where the line passes canopy of another tree (its own tree is
        # missing there) it is drawn dotted: connected, but clearly not
        # running through a crown of its own.
        if crossed_other:
            other_canopy = unary_union(crossed_other)
            guide["bridge"] = guide["geometry"].intersection(other_canopy)
            guide["solid"] = guide["geometry"].difference(other_canopy)

    settings["crowns_crossed_by_their_diagonal"] = float(crossed[kept].mean())
    settings["crowns_entered_by_another_diagonal"] = int(entered[kept].sum())
    settings["crowns_touched_at_edge_by_another_diagonal"] = int(
        (touched & ~entered)[kept].sum()
    )

    # Canopy 1, 2, 3 ... along each diagonal, from its upper (START) end.
    tree_on_diagonal = np.full(len(points), -1)

    for number in np.unique(numbers[kept]):
        members = np.flatnonzero(kept & (numbers == number))
        members = members[np.argsort(seeds[members, 0], kind="stable")]
        tree_on_diagonal[members] = np.arange(1, len(members) + 1)

    # 1-based grid row / tree numbers per planting block.
    row_no = np.full(len(points), -1)
    tree_no = np.full(len(points), -1)

    for part in range(grid_info["planting_blocks"]):
        inside = block == part
        tree_no[inside] = positions[inside, 0] - positions[inside, 0].min() + 1
        row_no[inside] = positions[inside, 1] - positions[inside, 1].min() + 1

    merged = {
        int(label_ids[t]): int(label_ids[keep]) for t, keep in merged_into.items()
    }

    # Grid sites inside rows with no treetop: missing tree, or a gap that a
    # neighbour's canopy has grown into.
    to_wgs84 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    by_index = {(guide["block"] - 1, guide["index"]): guide for guide in guides}
    first_i = {
        part: positions[block == part, 0].min()
        for part in range(grid_info["planting_blocks"])
    }
    first_j = {
        part: positions[block == part, 1].min()
        for part in range(grid_info["planting_blocks"])
    }
    empty_rows = []

    for (part, i, j), point in empty_grid_sites(points, block, positions, basis):
        guide = by_index.get((part, i * step[1] - j * step[0]))
        col, row = ~src.transform * tuple(point)
        col, row = int(math.floor(col)), int(math.floor(row))
        label = (
            int(labels[row, col])
            if 0 <= row < labels.shape[0] and 0 <= col < labels.shape[1]
            else 0
        )
        label = merged.get(label, label)
        lon, lat = to_wgs84.transform(*point)
        empty_rows.append({
            "planting_block": part + 1,
            "grid_row": int(j - first_j[part] + 1),
            "grid_tree": int(i - first_i[part] + 1),
            "diagonal": guide["diagonal"] if guide else None,
            "family": guide["family"] if guide else None,
            "x": float(point[0]),
            "y": float(point[1]),
            "longitude": lon,
            "latitude": lat,
            "canopy_here": f"C{label:05d}" if label else "none",
        })

    flags = []

    for t in range(len(label_ids)):
        crown_flags = []
        if block[t] < 0:
            crown_flags.append("OFF_GRID")
        if pieces[t] > 1:
            crown_flags.append("MERGED_SPLIT_CROWN")
        if inferred[t]:
            crown_flags.append("INFERRED_FROM_SPACING")
        if moved[t]:
            crown_flags.append("MOVED_ACROSS_GAP")
        if kept[t] and not crossed[t]:
            crown_flags.append("LINE_MISSES_CROWN")
        flags.append(";".join(crown_flags))

    table = pd.DataFrame({
        "label_id": label_ids,
        "diagonal": [entry[0] for entry in assigned],
        "family": [entry[1] for entry in assigned],
        "tree_on_diagonal": pd.array(tree_on_diagonal, dtype="Int64"),
        "guide_distance_m": [entry[2] for entry in assigned],
        "along_m": along - along.mean(),
        "top_x": points[:, 0],
        "top_y": points[:, 1],
        "planting_block": pd.array(
            np.where(block >= 0, block + 1, 0), dtype="Int64"
        ),
        "grid_row": pd.array(row_no, dtype="Int64"),
        "grid_tree": pd.array(tree_no, dtype="Int64"),
        "grid_fit_m": fit,
        "crown_pieces": pieces,
        "grid_flags": flags,
    })

    for column in ["planting_block", "grid_row", "grid_tree"]:
        table.loc[block < 0, column] = pd.NA

    table.loc[tree_on_diagonal < 1, "tree_on_diagonal"] = pd.NA
    table = table[
        [t not in merged_into for t in range(len(points))]
    ].reset_index(drop=True)

    log(
        f"Planting grid: {settings['in_row_spacing_m']:.2f} m in the row x "
        f"{settings['row_spacing_m']:.2f} m between rows (rows at bearing "
        f"{settings['row_bearing_deg']:.1f} deg); "
        f"{grid_info['planting_blocks']} planting block(s); "
        f"{int((block >= 0).sum()):,} of {len(points):,} crowns on the grid; "
        f"{split_merged} split crowns merged into their tree; "
        f"{pieces_joined} off-grid pieces joined the tree they touch."
    )
    log(
        f"Diagonals: {len(guides)} wavy lines at image angle "
        f"{settings['diagonal_image_angle_deg']:.1f} deg, "
        f"{settings['diagonal_spacing_m']:.3f} m apart; "
        f"{100 * settings['crowns_crossed_by_their_diagonal']:.1f} % of crowns "
        f"crossed by their own line; "
        f"{len(empty_rows):,} grid sites inside rows have no treetop."
    )
    log(
        f"Planting rule: {int(inferred.sum())} positions got their crown from "
        f"the 20 ft spacing; {settings['crowns_moved_across_gap']} crowns moved "
        f"to the next diagonal across a gap ({extra_steps} extra steps in the "
        f"diagonals); neighbours in a row with the same colour: "
        f"{same_colour} of {row_pairs} (on the map, all crowns: "
        f"{settings['map_row_neighbours_same_colour']} of "
        f"{settings['map_row_neighbours']}); "
        f"{off_grid_recoloured} off-grid crowns recoloured to alternate."
    )

    return guides, table, settings, pd.DataFrame(empty_rows), merged, updated_crowns


def inventory(crowns, peak_count, grid_table, src):
    rows = []

    typical_area = float(np.median([
        geometry.area
        for _, geometry in crowns
        if geometry.area >= MIN_CROWN_AREA_M2
    ] or [0.0]))

    for label_id, geometry in crowns:
        centroid = geometry.centroid

        col, row = (
            ~src.transform
        ) * (centroid.x, centroid.y)

        status = (
            "PEAK_BASED_CANDIDATE"
            if label_id <= peak_count
            else "SEPARATE_PATCH_CANDIDATE"
        )

        flags = []

        if geometry.area < 0.7:
            flags.append("SMALL")

        if geometry.area > max(182.536, 4 * typical_area):
            flags.append("LARGE_OR_MERGED")

        # Two touching trees in a row with no visible neck between them.
        if typical_area and geometry.area >= 2 * typical_area:
            box = np.asarray(
                geometry.minimum_rotated_rectangle.exterior.coords
            )
            sides = np.hypot(*np.diff(box[:3], axis=0).T)
            if sides.min() > 0 and sides.max() / sides.min() >= 1.8:
                flags.append("POSSIBLE_MERGED_TREES")

        if geometry.geom_type == "MultiPolygon":
            flags.append("MULTIPART")

        rows.append({
            "crown_id": f"C{label_id:05d}",
            "label_id": label_id,
            "status": status,
            "area_m2": geometry.area,
            "area_ft2": geometry.area / 0.3048**2,
            "x": centroid.x,
            "y": centroid.y,
            "pixel_col": col,
            "pixel_row": row,
            "shape_flags": ";".join(flags),
        })

    df = pd.DataFrame(rows).merge(grid_table, on="label_id", how="left")
    df["review_flags"] = [
        ";".join(filter(None, [shape_flags, grid_flags]))
        for shape_flags, grid_flags in zip(
            df.pop("shape_flags"), df.pop("grid_flags")
        )
    ]
    df.loc[
        df["review_flags"].str.contains("INFERRED_FROM_SPACING"), "status"
    ] = "SPACING_INFERRED_CANDIDATE"

    columns = [
        "crown_id", "label_id", "status",
        "area_m2", "area_ft2", "x", "y",
        "pixel_col", "pixel_row", "diagonal",
        "family", "tree_on_diagonal", "guide_distance_m", "along_m",
        "top_x", "top_y", "planting_block",
        "grid_row", "grid_tree", "grid_fit_m",
        "crown_pieces", "review_flags",
    ]

    return df[columns]


# ==================== REPORTS ====================

def save_diagonal_chart(df, diagonal_summary, out):
    """Canopy area of every diagonal, with the EVEN / ODD totals at the end."""
    table = diagonal_summary.sort_values("diagonal")
    table = table[table["candidate_count"] > 0]

    if table.empty:
        return None

    totals = (
        df.assign(area_ft2=df["area_m2"] * FT2_PER_M2)
        .groupby("family")
        .agg(crowns=("crown_id", "size"), area=("area_ft2", "sum"))
        .reindex(["EVEN", "ODD"], fill_value=0)
    )
    area_ft2 = table["area_m2"] * FT2_PER_M2

    fig, (ax, end) = plt.subplots(
        1, 2,
        figsize=(17, 6.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [7.5, 1.0]},
    )

    bars = ax.bar(
        table["diagonal"],
        area_ft2,
        color=[FAMILY_COLOURS[family] for family in table["family"]],
        width=0.78,
    )
    ax.bar_label(
        bars,
        labels=[f"{value:,.0f}" for value in area_ft2],
        rotation=90,
        padding=2,
        fontsize=5.5,
    )
    ax.set_xticks(table["diagonal"])
    ax.set_xticklabels(
        [f"D{number:02d}" for number in table["diagonal"]],
        rotation=90,
        fontsize=5.5,
    )
    ax.set(
        xlim=(table["diagonal"].min() - 0.8, table["diagonal"].max() + 0.8),
        ylim=(0, max(float(area_ft2.max()), 1.0) * 1.16),
        ylabel="Canopy area (ft²)",
        title="Each diagonal",
    )
    ax.legend(
        handles=[
            Patch(facecolor=FAMILY_COLOURS[family], label=family)
            for family in ("EVEN", "ODD")
        ],
        loc="upper left",
        fontsize=10,
    )

    end_bars = end.bar(
        ["EVEN", "ODD"],
        totals["area"],
        color=[FAMILY_COLOURS["EVEN"], FAMILY_COLOURS["ODD"]],
        width=0.62,
    )
    end.bar_label(
        end_bars,
        labels=[
            f"{area:,.0f} ft²\n{int(count):,} crowns"
            for area, count in zip(totals["area"], totals["crowns"])
        ],
        padding=4,
        fontsize=9,
    )
    end.set(
        ylim=(0, max(float(totals["area"].max()), 1.0) * 1.28),
        ylabel="Canopy area (ft²)",
        title=f"Total\n{totals['area'].sum():,.0f} ft²",
    )

    for axis in (ax, end):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)

    fig.suptitle("Canopy area per diagonal", fontsize=16, weight="bold")

    path = out / "canopy_area_per_diagonal.png"
    fig.savefig(path, dpi=MAP_DPI, facecolor="white")
    plt.close(fig)

    return path


def make_even_odd_report(df, diagonal_summary, out):
    table = (
        df.groupby("family")
        .agg(
            candidate_count=("crown_id", "size"),
            area_m2=("area_m2", "sum"),
        )
        .reindex(["EVEN", "ODD"], fill_value=0)
        .reset_index()
    )
    table.insert(2, "area_ft2", table["area_m2"] * FT2_PER_M2)
    if "area_ft2" not in diagonal_summary.columns and "area_m2" in diagonal_summary.columns:
        diagonal_summary = diagonal_summary.copy()
        diagonal_summary.insert(diagonal_summary.columns.get_loc("area_m2"), "area_ft2", diagonal_summary["area_m2"] * FT2_PER_M2)

    assert table.candidate_count.sum() <= MAX_RETAINED_CROWNS

    table.to_csv(
        out / "odd_even_summary.csv",
        index=False,
    )

    total = float(table.area_m2.sum())

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5.3),
        layout="constrained",
    )

    for ax, column, title, unit in zip(
        axes,
        ["candidate_count", "area_ft2"],
        ["Trees (crowns)", "Total canopy area"],
        ["Number of trees", "Area (ft²)"],
    ):
        values = table[column].to_numpy()

        bars = ax.bar(
            table.family,
            values,
            color=["#168bd2", "#e45756"],
            width=0.52,
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:,.0f}"
                if column == "candidate_count"
                else f"{value:,.0f} ft²\n{100 * value / max(values.sum(), 1e-9):.1f} %"
                for value in values
            ],
            padding=6,
            fontsize=12,
        )

        ax.set(
            title=title,
            ylabel=unit,
            ylim=(
                0,
                max(float(values.max()), 1) * 1.18,
            ),
        )

        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)

    fig.suptitle(
        f"EVEN vs ODD in total (all: {table.area_ft2.sum():,.0f} ft², "
        f"{int(table.candidate_count.sum()):,} trees)",
        fontsize=17,
        weight="bold",
    )

    chart = out / "bar_chart_even_odd_totals.png"

    fig.savefig(
        chart,
        dpi=MAP_DPI,
        facecolor="white",
    )
    plt.close(fig)

    per_diagonal = save_diagonal_chart(df, diagonal_summary, out)

    with pd.ExcelWriter(
        out / "EVEN_ODD_Totals.xlsx",
        engine="openpyxl",
    ) as writer:
        table.to_excel(
            writer,
            sheet_name="Even_Odd_Totals",
            index=False,
        )

        diagonal_summary.to_excel(
            writer,
            sheet_name="Diagonal_Summary",
            index=False,
        )

        # Each diagonal above, then the total of each family at the end.
        sheet = writer.sheets["Diagonal_Summary"]
        columns = list(diagonal_summary.columns)
        sheet.append([])

        for name, family, count, area in [
            *[
                (f"{row.family} total", row.family, row.candidate_count, row.area_m2)
                for row in table.itertuples()
            ],
            ("ALL total", "EVEN + ODD", table.candidate_count.sum(), table.area_m2.sum()),
        ]:
            values = [None] * len(columns)
            values[columns.index("diagonal")] = name
            values[columns.index("family")] = family
            values[columns.index("candidate_count")] = int(count)
            values[columns.index("area_m2")] = float(area)
            if "area_ft2" in columns:
                values[columns.index("area_ft2")] = float(area) * FT2_PER_M2
            sheet.append(values)

        df.drop(
            columns=["status", "review_flags"],
            errors="ignore",
        ).to_excel(
            writer,
            sheet_name="Crown_Inventory",
            index=False,
        )

        from openpyxl.drawing.image import Image as XLImage

        image = XLImage(str(chart))
        image.width = 840
        image.height = 371

        writer.sheets["Even_Odd_Totals"].add_image(
            image, "A6"
        )

        if per_diagonal is not None:
            image = XLImage(str(per_diagonal))
            image.width = 1150
            image.height = 447
            sheet.add_image(image, "J2")

        for worksheet in writer.sheets.values():
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = (
                f"A1:{worksheet.cell(1, worksheet.max_column).column_letter}"
                f"{len(diagonal_summary) + 1}"
                if worksheet is sheet else worksheet.dimensions
            )

            for cells in worksheet.columns:
                worksheet.column_dimensions[
                    cells[0].column_letter
                ].width = min(
                    46,
                    max(
                        16,
                        len(str(cells[0].value)) + 3,
                    ),
                )

    print(table.to_string(index=False), flush=True)

    log(
        f"Combined EVEN + ODD: "
        f"{int(table.candidate_count.sum()):,}"
    )

    log(f"Retained pecan canopy: {total * FT2_PER_M2:,.0f} ft² ({total:,.2f} m²)")

    if DISPLAY_MAPS:
        show_file(chart)
        if per_diagonal is not None:
            show_file(per_diagonal)

    return table


def export_geojson(path, geometries, properties, crs):
    transformer = Transformer.from_crs(
        crs,
        "EPSG:4326",
        always_xy=True,
    )

    def project(geometry):
        try:  # shapely >= 2
            import shapely
            return shapely.transform(
                geometry,
                lambda xy: np.column_stack(
                    transformer.transform(xy[:, 0], xy[:, 1])
                ),
            )
        except AttributeError:  # shapely 1.x
            return geom_transform(transformer.transform, geometry)

    features = [
        {
            "type": "Feature",
            "geometry": mapping(
                project(geometry)
            ),
            "properties": attributes,
        }
        for geometry, attributes in zip(
            geometries,
            properties,
        )
        if not geometry.is_empty
    ]

    save_json(
        path,
        {
            "type": "FeatureCollection",
            "features": features,
        },
    )


# ==================== MAPS + START ARROW ====================

FAMILY_COLOURS = {
    "EVEN": "#1e9be9",
    "ODD": "#ef4b3f",
}

# Darker shade for the lines drawn over the coloured crowns.
LINE_COLOURS = {
    "EVEN": "#0a4f9e",
    "ODD": "#b01e16",
}


def to_pixels(src, coords):
    inverse = ~src.transform
    coords = np.asarray(coords, dtype=float).reshape(-1, 2)

    return np.column_stack([
        inverse.a * coords[:, 0] + inverse.b * coords[:, 1] + inverse.c,
        inverse.d * coords[:, 0] + inverse.e * coords[:, 1] + inverse.f,
    ])


def guide_parts(geometry):
    return [
        line for line in parts(geometry, "LineString")
        if line.length > 0
    ]


def label_point(src, guide):
    """Upper end of the longest part of a diagonal (pixel col, row)."""
    lines = guide_parts(guide["geometry"])
    if not lines:
        return None
    points = to_pixels(src, max(lines, key=lambda line: line.length).coords)
    return points[np.argmin(points[:, 1])]


def emptiest_corner(valid):
    """Map corner with the least field in it: (left?, top?)."""
    step = max(1, int(max(valid.shape) / 800))
    small = valid[::step, ::step]
    h, w = small.shape
    bh, bw = max(1, int(h * 0.17)), max(1, int(w * 0.30))
    corners = {
        (False, False): small[h - bh:, w - bw:],
        (True, False): small[h - bh:, :bw],
        (False, True): small[:bh, w - bw:],
        (True, True): small[:bh, :bw],
    }
    return min(corners, key=lambda corner: float(corners[corner].mean()))


def legend_below(ax, entries, totals=None):
    """Legend [(handle, label)] and canopy totals under the map, never
    over the field."""
    if entries:
        ax.legend(
            handles=[handle for handle, _ in entries],
            labels=[label for _, label in entries],
            loc="upper right" if totals else "upper center",
            bbox_to_anchor=(0.49 if totals else 0.5, -0.006),
            fontsize=10,
            framealpha=1.0,
            edgecolor="#bbbbbb",
            handlelength=2.6,
        )
    if totals:
        ax.text(
            0.51 if entries else 0.5, -0.006, totals,
            transform=ax.transAxes,
            ha="left" if entries else "center",
            va="top",
            fontsize=10,
            linespacing=1.55,
            family="DejaVu Sans Mono",
            bbox={"boxstyle": "round,pad=0.5", "fc": "white",
                  "ec": "#bbbbbb", "lw": 0.8},
        )


def line_end(points):
    """Lower (far) end of a line in pixels and its direction of travel."""
    if points[0, 1] > points[-1, 1]:
        points = points[::-1]
    back = points[max(0, len(points) - 12)]
    direction = points[-1] - back
    norm = np.hypot(*direction)
    return points[-1], (direction / norm if norm else direction)


def label_line_end(
    ax, src, points, text, colour, size, placed, px_per_pt, axis=None,
    gap_m=1.2, owner=None,
):
    """Text at the far (lower) end of a line, along the diagonal direction
    (`axis`, pixels), reading outward; moved further out while it (or its
    leader) would overlap a label, leader or arrow head already placed.
    `placed`: list of (owner, shape in pixels)."""
    if points[0, 1] > points[-1, 1]:
        points = points[::-1]
    pixel_m = math.hypot(src.transform.a, src.transform.d)
    travelled = np.r_[0.0, np.cumsum(
        np.hypot(*np.diff(points, axis=0).T)
    )] * pixel_m
    back = points[max(0, int(np.searchsorted(
        travelled, travelled[-1] - 13.5, side="right"
    )) - 1)]
    direction = points[-1] - back
    if axis is not None:  # all labels parallel: the diagonal direction
        axis = np.asarray(axis, dtype=float)
        direction = axis if direction @ axis >= 0 else -axis
    if not np.hypot(*direction):
        return
    direction = direction / np.hypot(*direction)
    normal = np.array([-direction[1], direction[0]])
    length = (0.62 * len(text) + 0.6) * size * px_per_pt
    half = 0.45 * size * px_per_pt

    reach = (gap_m + 45.0) / pixel_m + length
    tip = Point(points[-1])
    others = [
        shape_ for who, shape_ in placed
        if (who != owner or owner is None) and shape_.distance(tip) < reach
    ]
    best = None

    # Along the line first, then beside it; the first free spot wins, else
    # the spot with the least overlap.
    for offset in (0, 1, -1, 2, -2):
        for shift_m in np.arange(gap_m, gap_m + 40.0, 2.5):
            start = (
                points[-1] + direction * (shift_m / pixel_m)
                + normal * (offset * 2.4 * half)
            )
            box = Polygon([
                start + normal * half, start - normal * half,
                start - normal * half + direction * length,
                start + normal * half + direction * length,
            ])
            moved = shift_m > gap_m or offset != 0
            leader = LineString([points[-1], start]) if moved else None
            clash = sum(
                box.intersection(other).area
                + (1e9 if leader is not None and leader.intersects(other) else 0.0)
                for other in others
                if box.intersects(other)
                or (leader is not None and leader.intersects(other))
            )
            if best is None or clash < best[0]:
                best = (clash, start, box, leader, moved)
            if clash == 0:
                break
        if best[0] == 0:
            break

    _, start, box, leader, moved = best
    placed.append((owner, box))

    if moved:  # thin leader from the arrow tip to the moved label
        placed.append((owner, leader.buffer(0.3 / pixel_m)))
        ax.plot(
            [points[-1][0], start[0]], [points[-1][1], start[1]],
            color=colour, lw=0.4, alpha=0.8, zorder=8,
        )

    angle = math.degrees(math.atan2(-direction[1], direction[0]))
    ha = "left"
    if abs(angle) > 90:  # keep the text upright, still reading outward
        angle -= math.copysign(180.0, angle)
        ha = "right"
    ax.text(
        *start, text, rotation=angle, rotation_mode="anchor",
        ha=ha, va="center", fontsize=size, color=colour, weight="bold",
        zorder=9, clip_on=True,
        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")],
    ).set_in_layout(False)


def add_scale_and_north(ax, src, valid=None):
    """Scale bar and north arrow together, in the emptiest map corner."""
    left, top = emptiest_corner(valid) if valid is not None else (False, False)
    x0 = 0.03 if left else 0.72
    y0 = 0.12 if top else 0.955
    metres_per_pixel = math.hypot(src.transform.a, src.transform.d)
    maximum = src.width * metres_per_pixel * 0.18
    scale = 10 ** math.floor(math.log10(maximum))
    scale *= max(value for value in [1, 2, 5] if value <= maximum / scale)
    x, y = src.width * x0, src.height * y0
    stroke = [pe.withStroke(linewidth=2.5, foreground="black")]

    ax.plot(
        [x, x + scale / metres_per_pixel], [y, y],
        color="black", lw=5, solid_capstyle="butt",
        path_effects=[pe.Stroke(linewidth=8, foreground="white"), pe.Normal()],
    )
    ax.text(
        x + scale / metres_per_pixel / 2, y - src.height * 0.02,
        f"{scale:g} m", ha="center", va="bottom", color="black",
        fontsize=11, weight="bold",
        path_effects=[pe.withStroke(linewidth=3, foreground="white")],
    )

    linear = np.array([[src.transform.a, src.transform.b],
                       [src.transform.d, src.transform.e]])
    north = np.linalg.solve(linear, [0.0, 1.0])
    north = north / np.hypot(*north) * src.height * 0.09
    base = np.array([src.width * (0.26 if left else 0.965), y])
    ax.annotate(
        "", xy=tuple(base + north), xytext=tuple(base),
        arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.4,
                    "mutation_scale": 18},
    ).arrow_patch.set_path_effects(
        [pe.Stroke(linewidth=4.5, foreground="black"), pe.Normal()]
    )
    ax.text(
        *(base + north * 1.22), "N", ha="center", va="center",
        color="white", fontsize=13, weight="bold", path_effects=stroke,
    )


def arrow_at_end(ax, src, points, colour, size=8, lw=1.0, back_m=6.0):
    """Arrow head at the lower (far) end of a line, along the line."""
    if points[0, 1] > points[-1, 1]:
        points = points[::-1]
    travelled = np.r_[0.0, np.cumsum(
        np.hypot(*np.diff(points, axis=0).T)
    )] * math.hypot(src.transform.a, src.transform.d)
    tail = points[max(0, int(np.searchsorted(
        travelled, travelled[-1] - back_m, side="right"
    )) - 1)]
    ax.annotate(
        "", xy=tuple(points[-1]), xytext=tuple(tail),
        arrowprops={"arrowstyle": "-|>", "color": colour, "lw": lw,
                    "mutation_scale": size, "shrinkA": 0, "shrinkB": 0},
        zorder=6,
    )


def draw_start_arrow(ax, src, pieces, colour, solid=None, bridge=()):
    """The START diagonal (its own colour), arrow head at its far end;
    dotted where it passes canopy of another tree."""
    outline = [pe.Stroke(linewidth=5.4, foreground="white"), pe.Normal()]

    for points in (pieces if solid is None else solid):
        ax.plot(
            points[:, 0], points[:, 1],
            color=colour, lw=3.0, solid_capstyle="round", zorder=19,
            path_effects=outline,
        )

    for points in bridge:
        ax.plot(
            points[:, 0], points[:, 1],
            color=colour, lw=3.0, linestyle=(0, (1.2, 1.2)), zorder=19,
        )

    last = pieces[-1]
    travelled = np.r_[0.0, np.cumsum(
        np.hypot(*np.diff(last, axis=0).T)
    )] * math.hypot(src.transform.a, src.transform.d)
    tail = last[max(0, int(np.searchsorted(
        travelled, travelled[-1] - 8.0, side="right"
    )) - 1)]

    ax.annotate(
        "", xy=tuple(last[-1]), xytext=tuple(tail),
        arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 3.0,
                    "mutation_scale": 30, "shrinkA": 0, "shrinkB": 0},
        zorder=20,
    ).arrow_patch.set_path_effects(
        [pe.Stroke(linewidth=5.0, foreground="white"), pe.Normal()]
    )


def save_diagonal_tiles(src, rgb, crowns, df, guides, out):
    """Zoomed view (60 m tiles): each wavy diagonal crosses every pecan
    crown on it; crown outlines in the colour of their diagonal."""
    pixel_m = math.hypot(src.transform.a, src.transform.d)
    size = int(round(60.0 / pixel_m))

    if size >= min(src.width, src.height):
        return None

    tops = to_pixels(src, df[["top_x", "top_y"]].to_numpy())
    on_grid = df["planting_block"].notna().to_numpy()
    centres = []

    for band in np.array_split(np.argsort(tops[:, 0]), 4):
        band = band[on_grid[band]]
        if len(band):
            pick = band[np.argsort(tops[band, 1])[len(band) // 2]]
            centres.append(tops[pick])

    if not centres:
        return None

    families = dict(zip(df.label_id, df.family))
    rings = {"EVEN": [], "ODD": []}
    fills = {"EVEN": [], "ODD": []}

    for label_id, geometry in crowns:
        if label_id in families:
            for polygon in parts(geometry, "Polygon"):
                ring = to_pixels(src, polygon.exterior.coords)
                fills[families[label_id]].append(ring)
                rings[families[label_id]].append(ring)
                for hole in polygon.interiors:
                    rings[families[label_id]].append(to_pixels(src, hole.coords))

    lines = [
        (
            guide,
            to_pixels(src, line.coords),
            [to_pixels(src, part.coords) for part in guide_parts(guide.get("solid", line))],
            [to_pixels(src, part.coords) for part in guide_parts(guide.get("bridge", GeometryCollection()))],
        )
        for guide in guides
        for line in guide_parts(guide["geometry"])
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 13.6), layout="constrained")

    for ax, (cx, cy) in zip(axes.ravel(), centres):
        c0 = int(np.clip(cx - size / 2, 0, src.width - size))
        r0 = int(np.clip(cy - size / 2, 0, src.height - size))
        box = (c0 - 60, c0 + size + 60, r0 - 60, r0 + size + 60)

        def visible(points):
            return (
                (points[:, 0] > box[0]) & (points[:, 0] < box[1])
                & (points[:, 1] > box[2]) & (points[:, 1] < box[3])
            )

        ax.imshow(
            rgb[r0:r0 + size, c0:c0 + size],
            extent=(c0, c0 + size, r0 + size, r0),
            interpolation="nearest",
        )

        # Each crown tinted in its own colour, white borders between crowns.
        for family in ("EVEN", "ODD"):
            ax.add_collection(PolyCollection(
                [ring for ring in fills[family] if visible(ring).any()],
                facecolors=FAMILY_COLOURS[family], edgecolors="none", alpha=0.38,
            ))
            ax.add_collection(LineCollection(
                [ring for ring in rings[family] if visible(ring).any()],
                colors="white", linewidths=0.9, alpha=0.95,
            ))

        for guide, points, solid, bridge in lines:
            if not visible(points).any():
                continue
            ax.plot(
                points[:, 0], points[:, 1],
                color=LINE_COLOURS[guide["family"]], lw=2.4,
                path_effects=[pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()],
            )
            end = points[np.argmax(points[:, 1])]
            if c0 < end[0] < c0 + size and r0 < end[1] < r0 + size:
                arrow_at_end(
                    ax, src, points, LINE_COLOURS[guide["family"]],
                    size=18, lw=2.4, back_m=3.0,
                )

        ax.set(xlim=(c0, c0 + size), ylim=(r0 + size, r0), aspect="equal")
        ax.set_title(f"({'abcd'[list(axes.ravel()).index(ax)]}) 60 m x 60 m", fontsize=11)
        ax.axis("off")

    axes.ravel()[0].legend(
        handles=[
            (
                Patch(facecolor=FAMILY_COLOURS[f], alpha=0.38, edgecolor="white"),
                Line2D([0], [0], color=LINE_COLOURS[f], lw=2.4),
            )
            for f in ("EVEN", "ODD")
        ],
        labels=["EVEN diagonal and crowns", "ODD diagonal and crowns"],
        loc="lower left", fontsize=10, framealpha=0.92,
    )
    fig.suptitle(
        "EVEN and ODD diagonals (60 m detail)",
        fontsize=15, weight="bold",
    )

    path = out / "diagonal_check_tiles.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)

    return path


def save_web_preview(src, rgb, valid, out, max_side=4096):
    """Downsampled orthomosaic (JPEG) + its bounds, for the web dashboard
    (Emmanuel Dashboard for Pecan Thinning: open the results ZIP there)."""
    if src.transform.b or src.transform.d:  # rotated raster: no simple overlay
        return None

    step = max(1, math.ceil(max(src.width, src.height) / max_side))
    preview = rgb[::step, ::step]

    if preview.dtype != np.uint8:  # e.g. 16-bit: stretch to 0-255
        low, high = np.percentile(preview[valid[::step, ::step]], [1, 99])
        preview = np.clip((preview - low) / max(high - low, 1e-9) * 255, 0, 255)

    preview = preview.astype(np.uint8)
    preview[~valid[::step, ::step]] = 255
    path = out / "web_preview.jpg"
    cv2.imwrite(
        str(path),
        np.ascontiguousarray(preview[:, :, ::-1]),
        [cv2.IMWRITE_JPEG_QUALITY, 88],
    )
    left, bottom, right, top = src.bounds
    save_json(
        out / "web_preview.json",
        {
            "crs": str(src.crs),
            "bounds": [left, bottom, right, top],
            "width": int(preview.shape[1]),
            "height": int(preview.shape[0]),
        },
    )
    return path


def draw_maps(
    src, rgb, valid, crowns, df,
    guides, settings, out,
):
    step = max(
        1,
        math.ceil(max(valid.shape) / 4000),
    )

    preview = rgb[::step, ::step].copy()
    preview[~valid[::step, ::step]] = 255

    colors = FAMILY_COLOURS

    # Thinning removes the family with the smaller total canopy and starts on
    # its first drawn diagonal (D01 for ODD, D02 for EVEN), as the dashboard.
    drawn_numbers = sorted(g["diagonal"] for g in guides if guide_parts(g["geometry"]))
    if str(START_DIAGONAL).lower() == "auto":
        area_by_family = df.groupby("family")["area_m2"].sum()
        smaller = (
            "ODD" if float(area_by_family.get("ODD", 0.0)) <= float(area_by_family.get("EVEN", 0.0))
            else "EVEN"
        )
        # an earlier thinning that took out one family is continued
        established = (settings or {}).get("established_thinning") or {}
        if established.get("family") in ("EVEN", "ODD"):
            smaller = established["family"]
        # A real first line: at least 2 trees, or 1 tree of normal size (the
        # corner tree of a block), not a lone small crown at the field edge.
        per_diag = df.groupby("diagonal")["area_m2"].agg(["count", "max"])
        median_area = float(df["area_m2"].median()) if len(df) else 0.0
        def real_line(d):
            if d not in per_diag.index:
                return False
            row = per_diag.loc[d]
            return int(row["count"]) >= 2 or float(row["max"]) >= 0.5 * median_area
        same_family = [d for d in drawn_numbers if ("ODD" if d % 2 else "EVEN") == smaller]
        start_number = next(
            (d for d in same_family if real_line(d)),
            same_family[0] if same_family else (drawn_numbers[0] if drawn_numbers else None),
        )
    else:
        start_number = int(START_DIAGONAL)

    requested = next(
        (guide for guide in guides if guide["diagonal"] == start_number),
        None,
    )

    if requested is None:
        raise ValueError(
            f"START_DIAGONAL = {START_DIAGONAL}: no such diagonal. "
            'Use START_DIAGONAL = "auto".'
        )

    start_family = requested["family"]
    segments = guide_parts(requested["geometry"])

    if not segments:
        raise ValueError(
            f"D{start_number:02d} has no line in the field. "
            'Use START_DIAGONAL = "auto" or another diagonal.'
        )

    # START at the upper end; the arrow follows the wavy diagonal down.
    oriented = []

    for line in segments:
        coords = np.asarray(line.coords)
        pixels = to_pixels(src, coords)
        if pixels[0, 1] > pixels[-1, 1]:
            coords, pixels = coords[::-1], pixels[::-1]
        oriented.append((pixels, coords))

    oriented.sort(key=lambda item: item[0][0, 1])
    start_pieces = [pixels for pixels, _ in oriented]
    line_length = float(sum(line.length for line in segments))

    col, row = map(float, start_pieces[0][0])
    x, y = oriented[0][1][0]

    lon, lat = Transformer.from_crs(
        src.crs,
        "EPSG:4326",
        always_xy=True,
    ).transform(x, y)

    start_name = f"D{start_number:02d}"

    start = {
        "diagonal": start_number,
        "family": start_family,
        "pixel_col": col,
        "pixel_row": row,
        "longitude": lon,
        "latitude": lat,
        "arrow_length_m": line_length,
        "rule": (
            ("family an earlier thinning took out, its first diagonal"
             if ((settings or {}).get("established_thinning") or {}).get("family") in ("EVEN", "ODD")
             else "family with the smaller total canopy, its first diagonal")
            if str(START_DIAGONAL).lower() == "auto" else "START_DIAGONAL setting"
        ),
        "note": (
            f"Thinning starts at the upper end of {start_name} ({start_family}); the "
            "arrow follows its wavy line through every crown on it."
        ),
    }

    export_geojson(
        out / "start_arrow_wgs84.geojson",
        [MultiLineString([LineString(coords) for _, coords in oriented])],
        [start],
        src.crs,
    )

    save_json(
        out / "suggested_start.json",
        start,
    )

    log(
        f"START: {start_name}, {start_family} ({start['rule']}) | "
        f"arrow along the wavy line: {line_length:.2f} m"
    )

    # Every retained candidate is annotated.
    assert len(df) <= MAX_RETAINED_CROWNS

    df.to_csv(
        out / "annotated_crowns.csv",
        index=False,
    )

    save_json(
        out / "annotation_summary.json",
        {
            "retained_candidates": len(df),
            "annotated_candidates": len(df),
            "selection": (
                "All retained canopy-only crown candidates."
            ),
            "note": (
                "Map, chart, inventory and area totals use "
                "the same retained candidates."
            ),
        },
    )

    families = dict(
        zip(df.label_id, df.family)
    )

    outlines = {
        "EVEN": [],
        "ODD": [],
    }
    fills = {
        "EVEN": [],
        "ODD": [],
    }

    for label_id, geometry in crowns:
        for polygon in parts(
            geometry,
            "Polygon",
        ):
            fills[families[label_id]].append(
                to_pixels(src, polygon.exterior.coords)
            )
            for ring in [
                polygon.exterior,
                *polygon.interiors,
            ]:
                outlines[families[label_id]].append(
                    to_pixels(src, ring.coords)
                )

    def pixel_parts(geometry):
        return [to_pixels(src, line.coords) for line in guide_parts(geometry)]

    guide_pixels = [
        (guide, pixel_parts(guide["geometry"])) for guide in guides
    ]

    # Canopy totals (square feet): each diagonal (written at the end of its
    # line) and each family (under the map).
    area_of = (df.groupby("diagonal")["area_m2"].sum() * FT2_PER_M2).to_dict()
    crowns_of = df.groupby("diagonal").size().to_dict()
    family_table = (
        df.assign(area_ft2=df["area_m2"] * FT2_PER_M2)
        .groupby("family")
        .agg(
            crowns=("crown_id", "size"),
            area=("area_ft2", "sum"),
            diagonals=("diagonal", "nunique"),
        )
        .reindex(["EVEN", "ODD"], fill_value=0)
    )

    def totals_text(shown):
        lines = ["Total canopy"]
        for family in shown:
            row = family_table.loc[family]
            lines.append(
                f"{family:<4} {row['area']:>10,.0f} ft² · "
                f"{int(row['crowns']):>5,} crowns · "
                f"{int(row['diagonals']):>3} diagonals"
            )
        if len(shown) > 1:
            lines.append(
                f"{'All':<4} {family_table['area'].sum():>10,.0f} ft² · "
                f"{int(family_table['crowns'].sum()):>5,} crowns · "
                f"{int(family_table['diagonals'].sum()):>3} diagonals"
            )
        return "\n".join(lines)

    # Area labels sized to fit between neighbouring diagonals.
    pixel_m = math.hypot(src.transform.a, src.transform.d)
    points_per_m = 13 * 72 / (src.width * pixel_m)
    px_per_pt = 1.1 / (points_per_m * pixel_m)
    label_size = float(np.clip(
        0.72 * settings.get("diagonal_spacing_m", 5.4) * points_per_m, 3.0, 8.0
    ))
    theta = math.radians(settings.get("diagonal_image_angle_deg", 135.0))
    label_axis = np.array([math.cos(theta), math.sin(theta)])
    margin = 40.0 / pixel_m  # white margin: labels outside the field fit

    modes = [
        ("overview", "Pecan field"),
        ("both", "EVEN and ODD diagonals"),
        ("odd", "ODD diagonals"),
        ("even", "EVEN diagonals"),
        ("crowns", "EVEN and ODD crowns"),
        ("final_thinning_start", f"Thinning start: {start_name} ({start_family})"),
    ]

    for mode, title in modes:
        # Room for the title above and the legend + totals under the map.
        fig, ax = plt.subplots(
            figsize=(
                13,
                13 * src.height / src.width + (1.3 if mode == "overview" else 2.9),
            ),
            layout="constrained",
        )

        ax.imshow(
            preview,
            extent=(0, src.width, src.height, 0),
            interpolation="nearest",
        )

        shown = (
            ["EVEN", "ODD"] if mode in ("both", "crowns")
            else [mode.upper()] if mode in ("even", "odd")
            else []
        )

        # Crown segmentation, each crown in the colour of its diagonal.
        # Crowns map: solid fill, white borders (1 blue, 2 red ... along
        # every row). Diagonal maps: light fill + coloured outline, so the
        # line is seen running through each of its crowns.
        for family in shown:
            ax.add_collection(
                PolyCollection(
                    fills[family],
                    facecolors=colors[family],
                    edgecolors="none",
                    alpha=0.75 if mode == "crowns" else 0.40,
                )
            )
            ax.add_collection(
                LineCollection(
                    outlines[family],
                    colors="white",
                    linewidths=0.35,
                    alpha=0.9,
                )
            )

        if mode in ("both", "odd", "even"):
            # Arrow heads first, so no area label is written over one.
            placed = []

            for guide, full in guide_pixels:
                if guide["family"] in shown and full:
                    tip, heading = line_end(max(full, key=lambda p: p[:, 1].max()))
                    placed.append((
                        guide["diagonal"],
                        LineString([tip, tip - heading * (3.5 / pixel_m)]).buffer(1.0 / pixel_m),
                    ))

            for guide, full in guide_pixels:
                if guide["family"] not in shown or not full:
                    continue

                colour = LINE_COLOURS[guide["family"]]

                for points in full:
                    ax.plot(
                        points[:, 0],
                        points[:, 1],
                        color=colour,
                        lw=0.9,
                        solid_capstyle="round",
                        path_effects=[
                            pe.Stroke(linewidth=1.9, foreground="white"),
                            pe.Normal(),
                        ],
                    )

                # Arrow and total canopy of the diagonal at its far end.
                end_piece = max(full, key=lambda p: p[:, 1].max())
                arrow_at_end(ax, src, end_piece, colour, size=8, lw=0.9)
                label_line_end(
                    ax, src, end_piece,
                    f"{area_of.get(guide['diagonal'], 0.0):,.0f} ft²",
                    colour, label_size, placed, px_per_pt, label_axis,
                    owner=guide["diagonal"],
                )

        entries = []
        totals = totals_text(shown) if shown else None

        if mode == "crowns":
            entries = [
                (
                    Patch(facecolor=colors[family], alpha=0.75, edgecolor="white"),
                    f"{family} crowns",
                )
                for family in shown
            ]
        elif mode in ("both", "odd", "even"):
            entries = [
                (
                    (
                        Patch(facecolor=colors[family], alpha=0.40,
                              edgecolor="white"),
                        Line2D([0], [0], color=LINE_COLOURS[family], lw=2.0,
                               marker=">", markersize=6),
                    ),
                    f"{family} diagonals and crowns",
                )
                for family in shown
            ]
            totals += "\n(ft² at the end of each line = canopy of that diagonal)"

        # Final thinning map: ONLY the START diagonal, with its arrow.
        if mode == "final_thinning_start":
            draw_start_arrow(ax, src, start_pieces, colors[start_family])

            ax.annotate(
                f"START\n{start_name} ({start_family})",
                xy=tuple(start_pieces[0][0]),
                xytext=(-16, 10),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=13,
                weight="bold",
                zorder=21,
                bbox={
                    "boxstyle": "round,pad=.35",
                    "fc": "white",
                    "ec": "#263747",
                    "lw": 1.2,
                },
                arrowprops={"arrowstyle": "-", "color": "#263747", "lw": 1.2},
            )

            entries.append(
                (
                    Line2D([0], [0], color=colors[start_family], lw=3.0,
                           marker=">", markersize=10),
                    f"{start_name} ({start_family}): start, arrow shows direction",
                )
            )
            start_count = int(crowns_of.get(start_number, 0))
            totals = (
                f"{start_name} canopy\n"
                f"{area_of.get(start_number, 0.0):,.0f} ft² · "
                f"{start_count} crown{'' if start_count == 1 else 's'}"
            )

        legend_below(ax, entries, totals)

        ax.set(
            xlim=(-margin, src.width + margin),
            ylim=(src.height + margin, -margin),
            aspect="equal",
        )

        ax.axis("off")

        ax.set_title(
            title,
            fontsize=17,
            weight="bold",
            pad=10,
        )

        add_scale_and_north(ax, src, valid)

        path = out / f"{mode}_map.png"

        fig.savefig(
            path,
            dpi=MAP_DPI,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.15,
        )

        plt.close(fig)

        if DISPLAY_MAPS:
            show_file(path)

    return start


# ==================== DASHBOARD ENGINE (identical to the website) ====================
#
# The image is analysed by the dashboard's own engine (js/analyze.js,
# embedded at the end of this file) with Node.js. The image and DSM are read
# here at full resolution and handed over unchanged; the engine averages
# them onto its analysis grid exactly as the website does. The maps,
# tables, Excel file, GeoJSON and ZIP are then made from its result.

DASHBOARD_NODE_RUNNER = r"""
const fs = require("fs");
const path = require("path");
globalThis.window = globalThis;
require(process.argv[2]);
const P = window.PecanAnalysis;
const meta = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
function load(file, type) {
  const buf = fs.readFileSync(file);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  if (type === "uint16") return new Uint16Array(ab);
  if (type === "float32") return new Float32Array(ab);
  return new Uint8Array(ab);
}
function save(name, arr) {
  fs.writeFileSync(path.join(meta.out, name), Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));
}
(async () => {
  const bands = meta.bands.map((b) => load(b.file, b.dtype));
  const { px, py } = P.groundPixelSize({ kind: meta.kind, rx: meta.rx, ry: meta.ry, miny: meta.miny, maxy: meta.maxy, unitFactor: meta.unitFactor });
  const fraction = meta.hasAlpha ? P.countField(bands[3]) / (meta.width * meta.height) : 1;
  const { W, H, pixel } = P.gridSize(meta.width, meta.height, px, py, fraction, meta.budget);
  console.log("  analysis grid " + W + " x " + H + " at " + (pixel * 100).toFixed(1) + " cm");
  const grid = P.createGrid(meta.width, meta.height, W, H, { hasAlpha: meta.hasAlpha, nodata: meta.nodata, bits: meta.bits });
  grid.addRows(0, meta.height, bands);
  const rgba = grid.finish();
  bands.length = 0;
  let surface = null, dsmProblem = "";
  if (meta.dsm) {
    const data = load(meta.dsm.file, "float32");
    const sampled = P.sampleSurface(
      { data, width: meta.dsm.width, height: meta.dsm.height, left: meta.dsm.left, top: meta.dsm.top, resX: meta.dsm.resX, resY: meta.dsm.resY, nodata: meta.dsm.nodata },
      meta.img, meta.width, meta.height, W, H);
    if (sampled.inside < 0.2 * W * H) dsmProblem = "it does not cover this image (another field?)";
    else surface = sampled.surface;
  }
  // full-resolution windows for the young-tree look (8-bit images, as the website)
  let chip = null;
  if (meta.bits <= 8) {
    const fds = meta.bands.map((b) => fs.openSync(b.file, "r"));
    chip = {
      width: meta.width, height: meta.height, hasAlpha: meta.hasAlpha, nodata: meta.nodata,
      read: async (x0, y0, x1, y1) => fds.map((fd) => {
        const ww = x1 - x0, out = new Uint8Array(ww * (y1 - y0));
        for (let y = y0; y < y1; y++) fs.readSync(fd, out, (y - y0) * ww, ww, y * meta.width + x0);
        return out;
      }),
    };
  }
  const result = await P.analyze({ rgba, width: W, height: H, pixel, surface },
    { designFt: meta.designFt, directionHintDeg: meta.hint, youngTrees: meta.youngTrees !== false, returnRasters: true, chip, diagonalStyle: meta.diagonalStyle || "auto", lineStyle: meta.lineStyle || "straight", rows: meta.rows || undefined, area: meta.area || undefined },
    (text) => console.log("  " + text));
  save("mask.bin", result.mask);
  save("labels.bin", result.labels);
  if (result.heights) save("heights.bin", result.heights);
  fs.writeFileSync(path.join(meta.out, "result.json"), JSON.stringify({
    crowns: result.crowns, diagonals: result.diagonals, settings: result.settings,
    segmentation: result.segmentation, field_area_m2: result.field_area_m2,
    canopy_area_m2: result.canopy_area_m2, W, H, pixel, px, py, fraction,
    dsm_problem: dsmProblem, version: P.VERSION,
  }));
})().catch((error) => { console.error((error && error.stack) || error); process.exit(1); });
"""


def dashboard_engine_source():
    import base64
    import zlib
    return zlib.decompress(base64.b64decode("".join(DASHBOARD_ENGINE_B64))).decode("utf-8")


def node_command():
    """How to run Node.js: `node` if installed, else the nodejs-bin package
    (pip; needs Internet on in the Kaggle notebook settings)."""
    import os
    override = os.environ.get("PECAN_NODE")
    if override:
        return [override]
    node = shutil.which("node")
    if node:
        return [node]
    if importlib.util.find_spec("nodejs") is None and INSTALL_MISSING:
        print("Installing Node.js (nodejs-bin) ...", flush=True)
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "nodejs-bin"])
    if importlib.util.find_spec("nodejs") is not None:
        return [sys.executable, "-m", "nodejs"]
    raise RuntimeError(
        "Node.js is needed for ENGINE = 'dashboard' and could not be installed. "
        "In Kaggle: Settings (right panel) > Internet: On, then run again. "
        "Or set ENGINE = 'python'."
    )


def georef_kind(src):
    """Coordinate kind and unit factor, as the dashboard reads them."""
    crs = CRS(src.crs)
    if crs.is_geographic:
        return "geographic", 1.0
    if crs.to_epsg() in WEB_MERCATOR:
        return "webmercator", 1.0
    factor = float(crs.axis_info[0].unit_conversion_factor or 1.0)
    if abs(factor - 0.3048) < 1e-9:
        return "projected", 0.3048
    if abs(factor - 1200 / 3937) < 1e-9:
        return "projected", 1200 / 3937
    return "projected", 1.0


def has_alpha_band(path, src):
    """Alpha band as the dashboard decides it (TIFF ExtraSamples)."""
    if src.count < 4:
        return False
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            tag = tf.pages[0].tags.get("ExtraSamples")
            extra = [] if tag is None else list(np.atleast_1d(tag.value))
        return 1 in extra or 2 in extra or (not extra and src.count == 4)
    except Exception:
        return src.colorinterp[3] == ColorInterp.alpha or src.count == 4


def run_dashboard(tif):
    """Analyse one orthomosaic with the dashboard engine; returns its folder."""
    tif = Path(tif)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tif.stem)[:60]
    out = OUTPUT_ROOT / f"Pecan_Canopy_Results_{name}_{timestamp}"
    out.mkdir()
    work = OUTPUT_ROOT / "_engine" / out.name
    work.mkdir(parents=True, exist_ok=True)

    log(f"Image: {tif}")
    log("Engine: dashboard (same analysis as https://emmanueldashboard.github.io).")
    log(f"Output: {out}")

    with rasterio.open(tif) as src:
        if src.count < 3:
            raise ValueError(f"{tif.name} has {src.count} band(s): an RGB orthomosaic is needed.")
        kind, unit_factor = georef_kind(src)
        t = src.transform
        alpha = has_alpha_band(tif, src)
        dtype = "uint16" if src.dtypes[0] in ("uint16", "int16") else "uint8"
        bands = []
        for k, b in enumerate([1, 2, 3] + ([4] if alpha else [])):
            data = src.read(b)
            file = work / f"band{k}.bin"
            data.astype("<u2" if dtype == "uint16" else "uint8").tofile(file)
            bands.append({"file": str(file), "dtype": dtype})
            del data
        top, left = t.f, t.c
        bottom = top + src.height * t.e
        # planting design and the part of the field to analyse (a field the
        # grower described is recognised from its file name)
        design, rows, area, blocks = DESIGN_SPACING_FT, ROWS_TO_ANALYSE, AREA_TO_ANALYSE, None
        if USE_FIELD_PRESETS:
            import re
            for pattern, p_design, p_rows, p_area in FIELD_PRESETS:
                if re.search(pattern, tif.name, re.IGNORECASE):
                    design, rows, area = p_design, p_rows, p_area
                    log(f"Field preset ({pattern}): design {p_design[0]} x {p_design[1]} ft"
                        + (f", thinning the {p_rows[1]} rows on the {p_rows[0]} side" if p_rows else "")
                        + (", thinning only the outlined block" if p_area else "")
                        + ("" if p_rows or p_area else ", the whole field"))
                    break
        miny = min(top, bottom)
        meta = {
            "width": src.width, "height": src.height, "bands": bands,
            "hasAlpha": bool(alpha), "nodata": None if src.nodata is None else float(src.nodata),
            "bits": 16 if dtype == "uint16" else 8,
            "kind": kind, "rx": abs(t.a), "ry": abs(t.e), "miny": min(top, bottom), "maxy": max(top, bottom),
            "unitFactor": unit_factor,
            "budget": {"fast": 3e6, "standard": 5e6, "fine": 9e6}[DASHBOARD_DETAIL],
            "designFt": list(design) if design else None,
            "rows": {"side": str(rows[0]), "count": int(rows[1])} if rows else None,
            "area": {"ring": [[(float(x) - left) * unit_factor, (float(y) - miny) * unit_factor] for x, y in area]} if area else None,
            "hint": DIAGONAL_DIRECTION_HINT_DEG,
            "youngTrees": bool(YOUNG_TREES),
            "diagonalStyle": globals().get("DIAGONAL_STYLE", "auto"),
            "lineStyle": globals().get("LINE_STYLE", "straight"),
            "img": {"left": left, "top": top, "resX": t.a, "resY": t.e},
            "dsm": None, "out": str(work),
        }

        # Elevation (DSM): read at full resolution, handed over unchanged.
        dsm_path = resolve_elevation(src)
        dsm_note = "no elevation file"
        if dsm_path is not None:
            log(f"Elevation raster: {dsm_path}")
            with rasterio.open(dsm_path) as dem:
                if CRS(dem.crs) == CRS(src.crs):
                    values = dem.read(1).astype("float32")
                    dt = dem.transform
                    nodata = dem.nodata
                else:  # other CRS: onto this image's CRS first
                    dt, w2, h2 = calculate_default_transform(dem.crs, src.crs, dem.width, dem.height, *dem.bounds)
                    values = np.full((h2, w2), np.nan, dtype="float32")
                    reproject(rasterio.band(dem, 1), values, dst_transform=dt, dst_crs=src.crs,
                              dst_nodata=np.nan, resampling=Resampling.nearest)
                    nodata = None
                file = work / "dsm.bin"
                values.astype("<f4").tofile(file)
                meta["dsm"] = {
                    "file": str(file), "width": int(values.shape[1]), "height": int(values.shape[0]),
                    "left": dt.c, "top": dt.f, "resX": dt.a, "resY": dt.e,
                    "nodata": None if nodata is None else float(nodata),
                }
                del values

        engine = work / "analyze.js"
        engine.write_text(dashboard_engine_source(), encoding="utf-8")
        runner = work / "run_engine.js"
        runner.write_text(DASHBOARD_NODE_RUNNER, encoding="utf-8")
        # one engine run, or one per planting block (each with its own grid)
        runs = [(meta, work, None)]
        if blocks:
            ring = [[(float(x) - left) * unit_factor, (float(y) - miny) * unit_factor] for x, y in blocks["outline"]]
            runs = []
            for k, (key, exclude) in enumerate((("inside", False), ("outside", True))):
                name, b_design = blocks[key]
                wdir = work / f"block{k + 1}"
                wdir.mkdir(exist_ok=True)
                m = dict(meta, designFt=list(b_design) if b_design else None, rows=None,
                         area={"ring": ring, "exclude": exclude, "name": name}, out=str(wdir))
                runs.append((m, wdir, name))
        results = []
        for m, wdir, name in runs:
            (wdir / "meta.json").write_text(json.dumps(m), encoding="utf-8")
            log("Running the dashboard engine (Node.js) ..." + (f" [{name}]" if name else ""))
            command = node_command() + ["--max-old-space-size=8192", str(runner), str(engine), str(wdir / "meta.json")]
            if command[:3] == [sys.executable, "-m", "nodejs"]:
                command = command[:3] + command[4:]  # nodejs-bin: no V8 flags
            process = subprocess.run(command, capture_output=True, text=True)
            for line in (process.stdout or "").splitlines():
                log(line.strip())
            if process.returncode:
                if name:
                    log(f"WARNING: {name} not analysed: " + (process.stderr or process.stdout).strip().splitlines()[-1][-300:])
                    continue
                raise RuntimeError("Dashboard engine failed:\n" + (process.stderr or process.stdout)[-3000:])
            results.append((json.loads((wdir / "result.json").read_text(encoding="utf-8")), wdir, name))
        if not results:
            raise RuntimeError("Dashboard engine failed on every planting block.")
        if blocks:
            # joined as the dashboard does: crown IDs and diagonal numbers of
            # the later blocks follow on (diagonals shifted by an even number,
            # so each keeps its family); label rasters combined
            result = dict(results[0][0], crowns=[], diagonals=[])
            Wb, Hb = result["W"], result["H"]
            labels_all = np.zeros(Wb * Hb, dtype="<i4")
            mask_all = np.zeros(Wb * Hb, dtype="u1")
            id_shift = num_shift = 0
            info, field_area, canopy = [], 0.0, 0.0
            for bi, (r, wdir, name) in enumerate(results, start=1):
                lab = np.fromfile(wdir / "labels.bin", dtype="<i4")
                labels_all = np.where(lab > 0, lab + id_shift, labels_all)
                mask_all |= np.fromfile(wdir / "mask.bin", dtype="u1")
                max_id = max([int(c["id"][1:]) for c in r["crowns"]] + [0])
                max_num = max([abs(int(c["diagonal"])) for c in r["crowns"]] + [int(d["number"]) for d in r["diagonals"]] + [0])
                for c in r["crowns"]:
                    result["crowns"].append(dict(c, id="C%05d" % (int(c["id"][1:]) + id_shift),
                                                 diagonal=int(c["diagonal"]) + num_shift if c["diagonal"] else c["diagonal"], block=bi))
                for d in r["diagonals"]:
                    result["diagonals"].append(dict(d, number=int(d["number"]) + num_shift))
                s = r.get("settings") or {}
                info.append({"name": name, "crowns": len(r["crowns"]), "in_row_spacing_m": s.get("in_row_spacing_m"),
                             "row_spacing_m": s.get("row_spacing_m"), "first": num_shift + 1, "last": num_shift + max_num})
                field_area += r.get("field_area_m2") or 0
                canopy += r.get("canopy_area_m2") or 0
                id_shift += max_id
                num_shift += max_num + (max_num % 2)
            result["settings"] = dict(results[0][0]["settings"], blocks=info)
            result["field_area_m2"], result["canopy_area_m2"] = field_area, canopy
            labels_all.tofile(work / "labels.bin")
            mask_all.tofile(work / "mask.bin")
            if (results[0][1] / "heights.bin").exists():
                shutil.copyfile(results[0][1] / "heights.bin", work / "heights.bin")
            for b in info:
                log(f"  block {b['name']}: {b['crowns']} crowns, grid {b['in_row_spacing_m']:.2f} x {b['row_spacing_m']:.2f} m, D{b['first']:02d}-D{b['last']:02d}")
        else:
            result = results[0][0]

        W, H, pixel = result["W"], result["H"], result["pixel"]
        seg = result["segmentation"]
        elevation = seg.get("elevation", {})
        if dsm_path is not None:
            elevation["path"] = str(dsm_path)
            if result.get("dsm_problem"):
                elevation = {"used": False, "path": str(dsm_path), "reason": result["dsm_problem"]}
                seg["elevation"] = elevation
        if dsm_path is not None and not elevation.get("used"):
            log(f"WARNING: {Path(dsm_path).name} not used: {elevation.get('reason')}.")
        log(
            f"Analysis grid {W} x {H} at {pixel * 100:.1f} cm; elevation (DSM) "
            f"{'used' if elevation.get('used') else 'not used'}; cast shadow trimmed "
            f"{seg.get('cast_shadow', {}).get('shadow_removed_m2', 0):,.0f} m2."
        )
        # Equal spacing, measured on the trees (as planted).
        rs = result.get("settings") or {}
        pc = rs.get("planting_check") or {}
        if pc.get("in_row_ft") and rs.get("in_row_spacing_m"):
            design_txt = f" (design {rs['design_ft'][0]} x {rs['design_ft'][1]} ft)" if rs.get("design_ft") else ""
            log(
                f"Equal spacing (as planted): trees {rs['in_row_spacing_m'] / 0.3048:.1f} ft apart in the row, "
                f"rows {rs['row_spacing_m'] / 0.3048:.1f} ft apart{design_txt}; row by row "
                f"{pc['in_row_ft']['min']:.1f}-{pc['in_row_ft']['max']:.1f} ft in {pc['rows_checked']} rows."
            )
            for r in pc.get("rows_shifted_along") or []:
                log(f"  row {r['row']} was planted {abs(r['shift_ft']):.1f} ft along from its neighbours "
                    f"({r['trees']} trees, same spacing): its planting places follow its own trees.")

        # Local metres of the engine (origin lower-left) -> image CRS.
        sx = (src.width * t.a) / (W * pixel)
        sy = (src.height * abs(t.e)) / (H * pixel)

        def to_crs(points):
            return [(left + x * sx, bottom + y * sy) for x, y in points]

        crowns, records = [], []
        for c in result["crowns"]:
            polygons = []
            for poly in c["polys"]:
                rings = [to_crs(ring) for ring in poly if len(ring) >= 4]
                if rings:
                    polygons.append(Polygon(rings[0], rings[1:]))
            geometry = unary_union([p if p.is_valid else p.buffer(0) for p in polygons])
            label_id = int(c["id"][1:])
            crowns.append((label_id, geometry))
            top_x, top_y = to_crs([c["top"]])[0]
            family = "ODD" if abs(int(c["diagonal"])) % 2 else "EVEN"
            centroid = geometry.centroid
            records.append({
                "crown_id": c["id"], "label_id": label_id, "status": "DASHBOARD_ENGINE",
                "area_m2": float(c["area"]), "area_ft2": float(c["area"]) / 0.3048 ** 2,
                "x": centroid.x, "y": centroid.y, "diagonal": int(c["diagonal"]), "family": family,
                "top_x": top_x, "top_y": top_y,
                "planting_block": int(c.get("block", 1)) if c.get("grid_row") is not None else None,
                "grid_row": c.get("grid_row"), "grid_tree": c.get("grid_tree"),
                "review_flags": c.get("flags", ""),
                "height_median_m": c.get("height_median_m"), "height_p90_m": c.get("height_p90_m"),
                "height_top_m": c.get("height_top_m"), "height_mean_m": c.get("height_mean_m"),
            })

        guides = []
        for d in result["diagonals"]:
            # (a guide line: no tree in the rows analysed; the dashboard draws
            # it only so the lines cover the whole field)
            if d.get("guide"):
                continue
            lines = [LineString(to_crs(piece)) for piece in d["pieces"] if len(piece) > 1]
            geometry = (MultiLineString(lines) if len(lines) > 1 else lines[0] if lines else GeometryCollection())
            guides.append({
                "diagonal": int(d["number"]), "family": "ODD" if int(d["number"]) % 2 else "EVEN",
                "block": 1, "index": None, "geometry": geometry, "tree_sites": 0,
            })
        guides.sort(key=lambda g: g["diagonal"])
        by_number = {g["diagonal"]: g for g in guides}

        df = pd.DataFrame(records)
        for column in ["planting_block", "grid_row", "grid_tree"]:
            df[column] = pd.array(df[column], dtype="Int64")
        df["guide_distance_m"] = [
            by_number[r.diagonal]["geometry"].distance(Point(r.top_x, r.top_y))
            if r.diagonal in by_number and not by_number[r.diagonal]["geometry"].is_empty else np.nan
            for r in df.itertuples()
        ]
        order = df.sort_values(["diagonal", "top_y"], ascending=[True, False]).groupby("diagonal").cumcount() + 1
        df["tree_on_diagonal"] = pd.array(order.reindex(df.index), dtype="Int64")
        for g in guides:
            g["tree_sites"] = int((df["diagonal"] == g["diagonal"]).sum())
        df = df.sort_values("label_id").reset_index(drop=True)

        # Rasters at the engine's resolution.
        grid_transform = Affine(src.width * t.a / W, 0.0, left, 0.0, src.height * t.e / H, top)
        profile = {"driver": "GTiff", "width": W, "height": H, "count": 1, "crs": src.crs,
                   "transform": grid_transform, "compress": "deflate"}
        mask = np.fromfile(work / "mask.bin", dtype="uint8").reshape(H, W)
        labels = np.fromfile(work / "labels.bin", dtype="<i4").reshape(H, W)
        keep = np.isin(labels, df["label_id"].to_numpy())
        with rasterio.open(out / "canopy_mask.tif", "w", dtype="uint8", nodata=255, **profile) as dst:
            dst.write(mask, 1)
        with rasterio.open(out / "candidate_labels.tif", "w", dtype="int32", nodata=0, **profile) as dst:
            dst.write(np.where(keep, labels, 0).astype("int32"), 1)
        if (work / "heights.bin").is_file():
            heights = np.fromfile(work / "heights.bin", dtype="<f4").reshape(H, W)
            with rasterio.open(out / "canopy_height_model_cm.tif", "w", dtype="int16", nodata=-32768, **profile) as dst:
                dst.write(np.where(np.isfinite(heights), np.clip(np.round(heights * 100), -32000, 32000), -32768).astype("int16"), 1)
            del heights
        del mask, labels, keep

        settings = dict(result["settings"])
        settings["engine"] = f"dashboard js/analyze.js {result.get('version')}"
        settings["analysis_pixel_m"] = pixel
        settings["analysis_grid"] = [W, H]

        df.to_csv(out / "all_candidates.csv", index=False)
        df.to_csv(out / "raw_candidates.csv", index=False)
        grouped = (
            df.groupby(["diagonal", "family"])
            .agg(candidate_count=("crown_id", "size"), area_m2=("area_m2", "sum"))
            .reset_index()
        )
        base = pd.DataFrame([
            {"diagonal": g["diagonal"], "family": g["family"], "planting_block": g["block"],
             "grid_sites_with_tree": g["tree_sites"], "line_length_m": float(g["geometry"].length)}
            for g in guides
        ])
        grouped = base.merge(grouped, how="left", on=["diagonal", "family"])
        for column in ["candidate_count", "area_m2"]:
            grouped[column] = pd.to_numeric(grouped[column], errors="coerce").fillna(0)
        grouped["candidate_count"] = grouped["candidate_count"].astype(int)
        grouped.insert(grouped.columns.get_loc("area_m2"), "area_ft2", grouped["area_m2"] * FT2_PER_M2)
        grouped.to_csv(out / "diagonal_summary.csv", index=False)
        family_summary = (
            df.groupby("family").agg(candidate_count=("crown_id", "size"), area_m2=("area_m2", "sum")).reset_index()
        )
        family_summary.insert(2, "area_ft2", family_summary["area_m2"] * FT2_PER_M2)
        family_summary.to_csv(out / "odd_even_summary.csv", index=False)

        young = int(df["review_flags"].fillna("").str.contains("YOUNG_TREE").sum())
        log(f"Young trees counted on empty planting positions (flag YOUNG_TREE): {young}")
        log(f"Pecan canopy (final): {result['canopy_area_m2'] * FT2_PER_M2:,.0f} ft2 ({result['canopy_area_m2']:,.1f} m2)")
        make_even_odd_report(df, grouped, out)

        export_geojson(out / "crowns_wgs84.geojson", [g for _, g in crowns],
                       json.loads(df.to_json(orient="records")), src.crs)
        export_geojson(out / "guides_wgs84.geojson", [g["geometry"] for g in guides],
                       base.to_dict("records"), src.crs)

        log(
            f"Planting rule: neighbours in a row with the same colour: "
            f"{settings.get('row_neighbours_same_colour')} of {settings.get('row_neighbours')}; "
            f"{settings.get('crowns_moved_across_gap')} crowns moved across a gap."
        )
        print("\nODD / EVEN\n" + family_summary.to_string(index=False), flush=True)

        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb / max(float(np.percentile(rgb, 99)), 1.0) * 255, 0, 255).astype(np.uint8)
        valid = src.dataset_mask() > 0
        log("Rendering maps, crown annotations and the START arrow.")
        save_web_preview(src, rgb, valid, out)
        start = draw_maps(src, rgb, valid, crowns, df, guides, settings, out)
        tiles = save_diagonal_tiles(src, rgb, crowns, df, guides, out)
        if DISPLAY_MAPS and tiles is not None:
            show_file(tiles)

        save_json(out / "summary.json", {
            "input": str(tif),
            "engine": settings["engine"],
            "image_preparation": [f"analysed on a {W} x {H} grid at {pixel * 100:.1f} cm (dashboard engine, Detail = {DASHBOARD_DETAIL})"],
            "crs": str(src.crs),
            "candidate_count": len(df),
            "young_tree_count": young,
            "candidate_area_m2": float(df["area_m2"].sum()),
            "candidate_area_ft2": float(df["area_m2"].sum() * FT2_PER_M2),
            "field_area_m2": float(result["field_area_m2"]),
            "field_area_acres": float(result["field_area_m2"]) / 4046.8564224,
            "canopy_area_m2": float(result["canopy_area_m2"]),
            "canopy_area_ft2": float(result["canopy_area_m2"] * FT2_PER_M2),
            "diagonal_settings": settings,
            "segmentation": seg,
            "start": start,
            "checks": "Same engine as the Emmanuel Dashboard: identical results for the same image and DSM.",
        })

    (out / "READ_ME.txt").write_text(
        "PECAN CANOPY + EVEN / ODD THINNING DIAGONALS\n"
        f"Image: {tif.name}\n"
        "Engine: the Emmanuel Dashboard's analysis (js/analyze.js), run with\n"
        "Node.js: results are identical to the dashboard for the same image and\n"
        f"DSM (Detail = {DASHBOARD_DETAIL}; analysis grid {W} x {H} at {pixel * 100:.1f} cm).\n"
        "Canopy: colour + texture classifier trained on this image; with the\n"
        "DSM only canopy at least 1 m (3 ft) tall counts as a tree; clear cast\n"
        "shadow is trimmed from the crown edges. One crown per planting position.\n"
        "Young (replanted) trees on empty planting positions are counted too\n"
        f"(flag YOUNG_TREE): {young} in this field.\n"
        "Along every row neighbouring crowns alternate EVEN / ODD (1 blue,\n"
        "2 red ...), also across a missing tree (flag MOVED_ACROSS_GAP).\n"
        "Areas: area_ft2 columns in square feet (area_m2 also given).\n"
        "Open this ZIP in the dashboard to check, correct and export the\n"
        "thinning plan (trees to remove with GPS positions).\n",
        encoding="utf-8",
    )
    shutil.rmtree(work, ignore_errors=True)

    if MAKE_ZIP:
        log("Creating result ZIP.")
        zip_path = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        log(f"ZIP: {zip_path}")

    log(f"FINISHED {tif.name}.")
    return out


# ==================== MAIN WORKFLOW ====================

def run(tif):
    """Analyse one orthomosaic; returns its results folder."""
    if (
        not isinstance(MAX_RETAINED_CROWNS, int)
        or not 1 <= MAX_RETAINED_CROWNS <= 1000000
    ):
        raise ValueError(
            "MAX_RETAINED_CROWNS must be between 1 and 1,000,000."
        )

    tif = Path(tif)

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tif.stem)[:60]
    out = OUTPUT_ROOT / f"Pecan_Canopy_Results_{name}_{timestamp}"
    out.mkdir()

    log(f"Image: {tif}")
    log(f"Elevation setting: {ELEVATION_PATH}")
    log(f"Output: {out}")

    working, preparation, has_mask = prepare_image(tif, OUTPUT_ROOT / "_prepared")

    for note in preparation:
        log(f"Image {note}.")

    with rasterio.open(working) as src:
        validate(src)

        valid = src.dataset_mask() > 0

        if not has_mask:
            valid &= field_without_mask(src)
            preparation.append("no field mask: black / white borders removed")
            log(
                "No field mask in the image: the whole image is analysed "
                f"({100 * valid.mean():.0f}% after removing empty borders). "
                "Clipping the orthomosaic to the orchard gives cleaner results."
            )

        if not valid.any():
            raise ValueError("The image has no valid pixels.")

        log(
            f"Image: {src.width} x {src.height}; "
            f"CRS: {src.crs}."
        )

        labels, peak_count, diagnostics, tops = detect(
            src, valid, out
        )

        pixel_area = abs(
            src.transform.a * src.transform.e
            - src.transform.b * src.transform.d
        )

        label_counts = np.bincount(labels.ravel())

        crowns, field = create_geometry(
            src, labels, valid
        )

        for label_id, geometry in crowns:
            assert math.isclose(
                geometry.area,
                label_counts[label_id] * pixel_area,
                rel_tol=1e-7,
                abs_tol=1e-5,
            )

        del label_counts

        # EVEN / ODD diagonals from the measured planting grid.
        (
            guides, grid_table, settings, empty_sites, merged, crowns,
        ) = planting_diagonals(src, field, crowns, tops, labels)

        # Planting positions that got their crown from the spacing changed
        # the label raster: save it again so every output agrees.
        profile = src.profile.copy()
        profile.update(count=1, dtype="int32", nodata=0, compress="deflate")
        profile.pop("photometric", None)

        with rasterio.open(out / "candidate_labels.tif", "w", **profile) as destination:
            destination.write(labels, 1)

        # Tree height (DSM) of every final crown: also the crowns made for
        # planting positions from the spacing, with split-tree pieces joined
        # to their tree. Replaces the first crown_heights.csv.
        chm_path = out / "canopy_height_model_cm.tif"

        if chm_path.is_file():
            with rasterio.open(chm_path) as height_src:
                raw_height = height_src.read(1)
            chm = np.where(
                raw_height == -32768, np.nan, raw_height / 100.0
            ).astype("float32")
            del raw_height

            remap = np.arange(
                int(max([labels.max(), *merged.keys(), *merged.values()])) + 1,
                dtype="int32",
            )
            for source, target in merged.items():
                remap[source] = target
            final_labels = remap[labels]
            count = int(final_labels.max())

            stats = label_percentiles(final_labels, count, chm, [50, 90, 99])
            finite = np.isfinite(chm)
            sums = np.bincount(
                final_labels[finite], weights=chm[finite], minlength=count + 1
            )
            counts = np.bincount(final_labels[finite], minlength=count + 1)
            present = np.flatnonzero(np.bincount(final_labels.ravel(), minlength=count + 1))
            present = present[present > 0]

            pd.DataFrame({
                "label_id": present,
                "height_median_m": stats[50][present],
                "height_p90_m": stats[90][present],
                "height_top_m": stats[99][present],
                "height_mean_m": sums[present] / np.maximum(counts[present], 1),
            }).to_csv(out / "crown_heights.csv", index=False)

            del chm, finite, final_labels, remap, stats, sums, counts

        del labels

        # One planting position = one crown: merge the pieces of split trees.
        grouped = {}

        for label_id, geometry in crowns:
            grouped.setdefault(merged.get(label_id, label_id), []).append(geometry)

        crowns = [
            (label_id, geoms[0] if len(geoms) == 1 else unary_union(geoms))
            for label_id, geoms in sorted(grouped.items())
        ]

        raw_df = inventory(
            crowns,
            peak_count,
            grid_table,
            src,
        )

        heights_path = out / "crown_heights.csv"

        if heights_path.is_file():
            raw_df = raw_df.merge(
                pd.read_csv(heights_path),
                how="left",
                on="label_id",
            )

            # Far taller than the orchard: possibly a non-pecan tree
            # (e.g. woodland at the field edge). Review, not removed.
            q25, q75 = raw_df["height_top_m"].quantile([0.25, 0.75])
            tall = raw_df["height_top_m"] > q75 + 3 * (q75 - q25)
            raw_df.loc[tall, "review_flags"] = [
                ";".join(filter(None, [str(flags or ""), "TALLER_THAN_ORCHARD"]))
                for flags in raw_df.loc[tall, "review_flags"]
            ]

        # ----------------------------------------------------
        # Preserve raw detections.
        # ----------------------------------------------------

        raw_df.to_csv(
            out / "raw_candidates.csv",
            index=False,
        )

        export_geojson(
            out / "raw_crowns_wgs84.geojson",
            [geometry for _, geometry in crowns],
            json.loads(
                raw_df.to_json(orient="records")
            ),
            src.crs,
        )

        # ----------------------------------------------------
        # Filter small regions, then cap the COMBINED total.
        # ----------------------------------------------------

        eligible = raw_df[
            raw_df["area_m2"] >= MIN_CROWN_AREA_M2
        ]

        selected = (
            eligible.sort_values(
                ["area_m2", "label_id"],
                ascending=[False, True],
            )
            .head(MAX_RETAINED_CROWNS)
        )

        accepted_ids = set(
            selected["label_id"].astype(int)
        )

        df = (
            selected.sort_values("label_id")
            .reset_index(drop=True)
        )

        if df.empty:
            raise RuntimeError(
                "No crowns remain after filtering. "
                "Review MIN_CROWN_AREA_M2."
            )

        excluded = raw_df[
            ~raw_df["label_id"].isin(accepted_ids)
        ].copy()

        excluded["exclusion_reason"] = np.where(
            excluded["area_m2"] < MIN_CROWN_AREA_M2,
            "BELOW_MINIMUM_AREA",
            "COUNT_CAP_AREA_RANK",
        )

        excluded.to_csv(
            out / "excluded_candidates.csv",
            index=False,
        )

        crowns = [
            (label_id, geometry)
            for label_id, geometry in crowns
            if label_id in accepted_ids
        ]

        cap_exclusions = int(
            (
                excluded["exclusion_reason"]
                == "COUNT_CAP_AREA_RANK"
            ).sum()
        )

        selection = {
            "raw_candidate_count": len(raw_df),
            "retained_candidate_count": len(df),
            "excluded_candidate_count": len(excluded),
            "minimum_crown_area_m2": MIN_CROWN_AREA_M2,
            "count_cap": MAX_RETAINED_CROWNS,
            "below_minimum_count": int(
                (raw_df["area_m2"] < MIN_CROWN_AREA_M2).sum()
            ),
            "count_cap_exclusions": cap_exclusions,
            "note": (
                "Canopy-only crown candidates. "
                "The cap is not evidence of true tree count "
                "or detection accuracy."
            ),
        }

        save_json(
            out / "candidate_selection.json",
            selection,
        )

        log(
            f"Raw candidates: {len(raw_df):,} | "
            f"retained: {len(df):,} | "
            f"excluded: {len(excluded):,}."
        )

        if cap_exclusions:
            log(
                f"WARNING: the {MAX_RETAINED_CROWNS:,} cap removed "
                f"{cap_exclusions:,} canopy crowns. Review before use."
            )

        # ----------------------------------------------------
        # Filter the label TIFF so every output agrees.
        # ----------------------------------------------------

        raw_label_path = out / "raw_candidate_labels.tif"

        (out / "candidate_labels.tif").rename(
            raw_label_path
        )

        size = int(max([raw_df["label_id"].max(), *merged.keys()])) + 1
        remap = np.arange(size, dtype="int32")  # split-tree pieces -> tree

        for source, target in merged.items():
            remap[source] = target

        lookup = np.zeros(size, dtype=bool)

        lookup[list(accepted_ids)] = True
        retained_pixel_count = 0

        with rasterio.open(raw_label_path) as raw_src:
            with rasterio.open(
                out / "candidate_labels.tif",
                "w",
                **raw_src.profile,
            ) as destination:
                for _, window in raw_src.block_windows(1):
                    tile = remap[raw_src.read(
                        1,
                        window=window,
                    )]

                    tile[~lookup[tile]] = 0

                    retained_pixel_count += int(
                        np.count_nonzero(tile)
                    )

                    destination.write(
                        tile,
                        1,
                        window=window,
                    )

        assert len(df) <= MAX_RETAINED_CROWNS

        df.to_csv(
            out / "all_candidates.csv",
            index=False,
        )

        grouped = (
            df.groupby(["diagonal", "family"])
            .agg(
                candidate_count=("crown_id", "size"),
                area_m2=("area_m2", "sum"),
            )
            .reset_index()
        )

        base = pd.DataFrame([
            {
                "diagonal": guide["diagonal"],
                "family": guide["family"],
                "planting_block": guide["block"],
                "grid_sites_with_tree": guide["tree_sites"],
                "line_length_m": float(guide["geometry"].length),
            }
            for guide in guides
        ])

        grouped = base.merge(
            grouped,
            how="left",
            on=["diagonal", "family"],
        )

        for column in ["candidate_count", "area_m2"]:
            grouped[column] = pd.to_numeric(
                grouped[column],
                errors="coerce",
            ).fillna(0)

        grouped["candidate_count"] = (
            grouped["candidate_count"].astype(int)
        )

        grouped.to_csv(
            out / "diagonal_summary.csv",
            index=False,
        )

        family_summary = (
            df.groupby("family")
            .agg(
                candidate_count=("crown_id", "size"),
                area_m2=("area_m2", "sum"),
            )
            .reset_index()
        )

        family_summary.to_csv(
            out / "odd_even_summary.csv",
            index=False,
        )

        make_even_odd_report(
            df, grouped, out
        )

        assert grouped["candidate_count"].sum() == len(df)

        assert family_summary["candidate_count"].sum() <= MAX_RETAINED_CROWNS

        assert math.isclose(
            df["area_m2"].sum(),
            retained_pixel_count * pixel_area,
            rel_tol=1e-7,
            abs_tol=1e-5,
        )

        # Grid sites inside rows with no treetop (missing tree, or a gap
        # a neighbour's canopy grew into). The diagonals pass over them.
        empty_sites.to_csv(
            out / "empty_grid_sites.csv",
            index=False,
        )

        export_geojson(
            out / "crowns_wgs84.geojson",
            [geometry for _, geometry in crowns],
            json.loads(
                df.to_json(orient="records")
            ),
            src.crs,
        )

        export_geojson(
            out / "guides_wgs84.geojson",
            [guide["geometry"] for guide in guides],
            base.to_dict("records"),
            src.crs,
        )

        log(
            "NUMERIC RESULTS READY — "
            "canopy-only crown candidates, not confirmed trees."
        )

        print(
            "\nODD / EVEN\n"
            + family_summary.to_string(index=False),
            flush=True,
        )

        print(
            "\nPLANTING GRID + DIAGONALS\n"
            + json.dumps(settings, indent=2),
            flush=True,
        )

        print(
            "\nP(canopy) BOUNDARY SENSITIVITY\n"
            + pd.read_csv(
                out / "canopy_probability_sensitivity.csv"
            ).to_string(index=False),
            flush=True,
        )

        rgb = src.read(
            [1, 2, 3]
        ).transpose(1, 2, 0)

        log(
            "Rendering diagonal maps, retained crown "
            "annotations and START arrow."
        )

        save_web_preview(src, rgb, valid, out)

        start = draw_maps(
            src, rgb, valid, crowns, df,
            guides, settings, out,
        )

        tiles = save_diagonal_tiles(
            src, rgb, crowns, df, guides, out,
        )

        if DISPLAY_MAPS and tiles is not None:
            show_file(tiles)

        save_json(
            out / "summary.json",
            {
                "input": str(tif),
                "image_preparation": preparation or ["used as it is"],
                "crs": str(src.crs),
                "candidate_count": len(df),
                "candidate_area_m2": float(
                    df["area_m2"].sum()
                ),
                "field_area_m2": (
                    int(valid.sum()) * pixel_area
                ),
                "diagonal_settings": settings,
                "empty_grid_sites": len(empty_sites),
                "segmentation": diagnostics,
                "candidate_selection": selection,
                "start": start,
                "checks": (
                    "Retained polygon areas match retained label pixels. "
                    "Each retained candidate is assigned once. "
                    "Combined EVEN + ODD does not exceed MAX_RETAINED_CROWNS. "
                    "On-grid treetops lie on their own diagonal line."
                ),
                "missed_tree_count": (
                    "Unknown. Inspect against imagery; "
                    "no zero-miss guarantee."
                ),
            },
        )

    readme = (
        "PECAN CANOPY + EVEN / ODD THINNING DIAGONALS\n"
        f"Image: {tif.name}\n"
        f"Image preparation: {'; '.join(preparation) or 'used as it is'}.\n"
        "Canopy = RGB colour + texture classifier trained on pixels\n"
        "harvested automatically from this image (canopy, ground\n"
        "vegetation, soil/road, shadow). Grass, weeds, soil and cast\n"
        "shadows are excluded; self-shaded crown sides are kept.\n"
        "With a DSM: canopy height = DSM - terrain (terrain from\n"
        "RGB ground pixels). Patches below 1 m and anything more than\n"
        "0.5 m beyond height-confirmed canopy are removed; crown edges\n"
        "come from RGB. Crowns are split at canopy-height treetops.\n"
        "Clear cast shadow is trimmed from the crown edges: a pixel goes\n"
        "only when it is dark AND less green than leaves AND at ground\n"
        "level in the DSM (below 0.5 m); shaded leaves stay canopy.\n"
        "canopy_mask.tif: 1 = pecan canopy, 0 = not canopy, 255 = outside.\n"
        "canopy_height_model_cm.tif: height above ground in centimetres.\n"
        "crown_heights.csv: median / p90 / top / mean height per crown.\n"
        "canopy_probability.tif: RGB P(canopy) in percent.\n"
        "canopy_training_pixels.tif: 1 canopy, 2 ground vegetation,\n"
        "  3 soil/road, 4 shadow, 0 unlabelled (automatic labels).\n"
        "canopy_review_tiles.png: zoomed visual check (orange = removed\n"
        "  by the height check, purple = shadow removed).\n"
        "canopy_probability_sensitivity.csv: RGB area vs boundary threshold.\n"
        "\n"
        "EVEN / ODD DIAGONALS\n"
        "The planting grid (in-row spacing, row spacing, row direction) is\n"
        "measured from the treetops (crown centres if RGB only). Each crown's\n"
        "diagonal comes from its grid position, so EVEN and ODD alternate\n"
        "tree by tree along every row and across rows (diagonal thinning =\n"
        "alternate trees in each row and column). Planting design 20 x 40 ft.\n"
        "Each diagonal is a smooth S-wave from its first to its last crown\n"
        "(nothing over open ground; cut where it leaves the field). It crosses\n"
        "each of its crowns at the treetop, square to the row, and makes its\n"
        "one-tree shift in the alley between rows. In a row where its own\n"
        "tree is missing it crosses at the best gap between the other trees.\n"
        "Maps: each crown tinted in the colour of its diagonal (white borders\n"
        "between crowns); the arrow and the total canopy (m2) of each\n"
        "diagonal are at the end of its line; the EVEN / ODD totals are\n"
        "under the map.\n"
        "canopy_area_per_diagonal.png: canopy area of every diagonal, with\n"
        "  the EVEN and ODD totals at the end (EVEN_ODD_Totals.xlsx, sheet\n"
        "  Diagonal_Summary: the same, totals in the last rows).\n"
        "One crown per planting position: canopy that covers a position with\n"
        "no detected treetop becomes that position's crown (flag\n"
        "INFERRED_FROM_SPACING), so touching crowns in a row alternate.\n"
        "Along each planted row neighbouring crowns always alternate\n"
        "EVEN / ODD (1 blue, 2 red, 3 blue ...), also across a missing\n"
        "tree: the crowns on one side of the gap (the side with fewer\n"
        "crowns) move to the neighbouring diagonal (flag MOVED_ACROSS_GAP).\n"
        "Check in summary.json: row_neighbours_same_colour (0 = no two\n"
        "neighbours in a row with the same colour). Two crowns on one planting\n"
        "position (one tree split in two) are merged into one crown; an\n"
        "off-grid crown piece touching a tree within one tree spacing joins\n"
        "that tree.\n"
        "tree_on_diagonal: canopy 1, 2, 3 ... along each diagonal from its\n"
        "  upper (START) end.\n"
        "guides_wgs84.geojson: the wavy diagonals (D01 = outermost on the\n"
        "  east/south-east side; numbering continues block by block).\n"
        "final_thinning_start_map.png: the START diagonal only (first line of\n"
        "  its arrow (direction of travel).\n"
        "diagonal_check_tiles.png: 60 m zoom; each crown tinted in the\n"
        "  colour of its diagonal, white borders between crowns.\n"
        "Inventory columns: top_x/top_y = treetop; guide_distance_m = treetop\n"
        "  to its diagonal (0 = on the line); planting_block, grid_row,\n"
        "  grid_tree = position in the planting grid; grid_fit_m = treetop\n"
        "  offset from its grid site.\n"
        "Flags: OFF_GRID = crown not on the planting grid (assigned to the\n"
        "  nearest diagonal); MERGED_SPLIT_CROWN = pieces of one tree merged\n"
        "  (crown_pieces = how many); LINE_MISSES_CROWN = its own line does\n"
        "  not cross it; OTHER_LINE_ENTERS = a line of another diagonal runs\n"
        "  more than 0.5 m inside it.\n"
        "empty_grid_sites.csv: grid sites inside rows with no treetop\n"
        "  (canopy_here = neighbouring crown grown over it, or none =\n"
        "  bare, likely a missing tree).\n"
        "web_preview.jpg + web_preview.json: small copy of the orthomosaic and\n"
        "  its bounds, so the web dashboard can show it under the crowns\n"
        "  (open this results ZIP in Emmanuel Dashboard for Pecan Thinning).\n"
        "Combined retained EVEN + ODD candidates do not exceed MAX_RETAINED_CROWNS.\n"
        "raw_candidates.csv preserves every raw detection.\n"
        "excluded_candidates.csv records every exclusion and reason.\n"
        "START: first diagonal of the family (EVEN or ODD) with the smaller\n"
        "Crown boundaries and diagonals still deserve a visual check.\n"
    )

    (out / "READ_ME.txt").write_text(
        readme,
        encoding="utf-8",
    )

    if MAKE_ZIP:
        log("Creating result ZIP.")

        zip_path = shutil.make_archive(
            str(out),
            "zip",
            root_dir=out.parent,
            base_dir=out.name,
        )

        log(f"ZIP: {zip_path}")

    log(f"FINISHED {tif.name}.")

    return out


def run_all():
    """Analyse every orthomosaic (one results folder + ZIP each)."""
    images = find_images()
    log(
        f"{len(images)} orthomosaic(s) to analyse: "
        + ", ".join(path.name for path in images)
    )

    analyse = run_dashboard if ENGINE == "dashboard" else run
    log(f"Engine: {ENGINE}.")

    if len(images) == 1:
        try:
            return [analyse(images[0])]
        finally:  # working copies are not results
            shutil.rmtree(OUTPUT_ROOT / "_prepared", ignore_errors=True)
            shutil.rmtree(OUTPUT_ROOT / "_engine", ignore_errors=True)

    done, rows = [], []

    for number, tif in enumerate(images, 1):
        log(f"========== {number} of {len(images)}: {tif.name} ==========")
        try:
            out = analyse(tif)
            done.append(out)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            family = pd.read_csv(out / "odd_even_summary.csv").set_index("family")
            rows.append({
                "image": tif.name,
                "status": "done",
                "crowns": summary["candidate_count"],
                "EVEN_canopy_m2": round(float(family["area_m2"].get("EVEN", 0.0)), 1),
                "ODD_canopy_m2": round(float(family["area_m2"].get("ODD", 0.0)), 1),
                "elevation": "DSM" if summary["segmentation"]["elevation"].get("used") else "RGB only",
                "results": out.name + (".zip" if MAKE_ZIP else ""),
            })
        except Exception as error:  # keep going with the other images
            traceback.print_exc()
            log(f"FAILED {tif.name}: {error}")
            rows.append({"image": tif.name, "status": f"failed: {error}"})
        finally:  # working copies are not results
            shutil.rmtree(OUTPUT_ROOT / "_prepared", ignore_errors=True)
            shutil.rmtree(OUTPUT_ROOT / "_engine", ignore_errors=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_ROOT / "all_images_summary.csv", index=False)
    print("\nALL IMAGES\n" + table.to_string(index=False), flush=True)

    return done


# ==================== EMBEDDED DASHBOARD ENGINE ====================
# js/analyze.js of the Emmanuel Dashboard (zlib + base64), unchanged.
# ---- BEGIN EMBEDDED DASHBOARD ENGINE ----
DASHBOARD_ENGINE_B64 = (
    "eNrcvetyG8eyLvjfT9FS7LV3twRAAKmbSVEOyZZsx5ZtbclrefkgcOwG0CCbxI3oBglYSxPzNPN74jzCeZR5kskvM+vW3QAp2Sfm"
    "xKxYFhvdVVlVWVVZmVl5eXDvi+he9Go2S+frbBp9kxZnw0W6GkeTxSp6m43SefTzWT6f5/PToyifpadZlM7T6bbIiyifR+VZFg1X"
    "i+siW3UIEGC9T2dZNMvKs8U4SgsusWQ49N9iuY3mizIbLhYXRygcRb1ONFpMF+tVdD+aradl3i5G6TSLymxTrldZNMlS/C2OpfhB"
    "JypXaY7+RMt8k02L6CxdXWVFmVGfV4sZNygdzcsim06iWBpuRaerxXo+Fjj0v6vsNCvTMl/MW1GxyKfRg2i1SMf04ywdL64TGiiN"
    "IBpN06LIJ3m2EpwouEQ7dNiJrvPyjApH2TS7YnjRJKcRxN+8/yE5MsM+y/LTszI6ieht1KbhrTCM42gxn25tl7RsWkbTLC3KqBfR"
    "eNLpNCJspzTwjKCerqg/3LfrLBsX0ekiaUUjmgPqwPg0KyywEBva3YeEboK9oqYIvoyUAOezmY8/Dxw1mM3LaWbG+6gjX4uoWE7z"
    "MhpSd6NZurrIVu3RYl6uFtMpgbpOaYTFGT3F6Ha5WBYOPKGgZbtJOJXmRtQOTbSg080iEGQaf9yJltN0XmL2T1f5mNZZWtDq8Lpu"
    "WjuWAstFkfOULCZRdpWtPFyjUeDfDHdJM2yh23pxqp9pCuaAEI3WJS/964Xp1pNOtKWldRrFq4whZOOEO1IcEXKKGc1gK+LFR4tr"
    "PQfaBCbtj1MqNteNYvsmG4bmiRY2VSlpttEp6g69fvXD259/begp/X+Y0o6RZe4QPMxGi1mGBSSNxpNpehr9+tPff/z2t5/fvXpF"
    "C31Ku3V9ekY7BsOk2jTMg2j2P/8H7Qlag8cWFnVyLniMstmy3Ab4BfofdqNNdNCNJqXgn8AVtNxGWAnYPqkFVaS0foCzFLidYkET"
    "DBkzxmImk4a/ypdY4zQs7HIsiOiaOuL3yq0EWRdpSU0K9RlnRX465x2DnwXok/SJ9umcdtAkXblNk13T2KdYFcVyUYK6TCfX6Zaw"
    "WF5jpsyAaWPoVJuR0EwRbbOQeHcmx4T21ZrRI0uEl8UeqLzTaZ7cWtBWUAWraZmOeC1MJjwkKm8QUy4WxzxDLaCHVoK/pBar/DQn"
    "ym1oI628/IpajhfLsuiMzhjFTKxtV4oyJ9Ij80wLy4KaEvWm5lLeBpM1laFtu5iuUQsLXgYqi43GbalZt3PIawob3AIjIh2h4JhI"
    "iM63EKUhTdsYRDyKhdBhtEL8pjmdC9O0NPvvaSd69Y9XP9Ji/embb6Jxnp4uaKQFdtV1erWl8nNeCyte5JbA0YRhntdzOsEuvOWE"
    "4kwNDCRao9NiEaVUi1q/PsvLDAhJC0JZJltTz8JxvspGwIPD+0Q/CKiWISIAhYpZSutwQUVWregiy5ZmbvUokOoOGgqaA5MnGcBK"
    "nm1eORNgcJmWZ7TwaBWf6mb1F9QcJ9GQAORmlqjilFYj/hDVnhPpjuJeNJyusxaRAWyqTqdDY/WwYKER8c9lJJg8MAHR9/PlujyK"
    "3n378oU5o0G5ouJyLfQp563+O3/7HbwCyH48X6yI8K+xDlM5pmlp5kAa7fffaXNP0lH2+xEfoO6oVUrBu5ohxz+mP9IxO1/QkirT"
    "BD168EUcJ9HJ8+jDF1F0d10ITRmVd4+/oBcPHkTtP/2/iBYmTjyCN1nPeQlEw8UmK14vVt+m66KIiQjNUpp+6tthwj2hM4i2Ge2i"
    "cUZr7CT6gaatU1yuyjjuHdDwuYb5m9DqnhOP1MOixyLNyuja1prQnlzFDEi/58T40Pe/0QSenJxE3YRKt9vHXrPXa6pNRe5HB/7r"
    "mYHJx0hTV4h9mdMzVeV/2tFDepibH4f4gd7G7Ye2QJL4TRT5HzThJ1F/IG9xMMQYUE4vu8f051lER3N+/34iZTvLdXEW4/Us+gog"
    "j6j3CnKVEX84l3J48/GLyhy8TYH91agVjYuSSGMrOqPTmP4lkvgHcSyEMp0O4GwVPWNsfUDpTpGVqEpkXJo5JvBuHLRiga0eBgss"
    "rbz5Aax6C95YtzLWLQ2KNusWYzVlDPwFFdkCh8f2A2qmoxHXtS8tzAt6314d018aBP4CKorfP4loGP0FdZDndpbP42uamF5Lf6eb"
    "uEsEKEkGDWA30tUNdfWa/oRdjYAohrwZUDm0do8xc+wVuaEPG3onyBvQi7CU9GxD71d+5z5+4f/9SBSBtrXplaBP8DTPrqPX00Va"
    "Pn74gnjubXydHH9xG7w1zYbt+Fkj8sK52oc/6luf8OXhZGMH9/GvWSqKhPG4od9bi3DUAVc6tKVkNFtG+O0HtG9BYKSNa8JDAfrJ"
    "NWT+0SEfJ7UJr+30U6Gy2OeyxZVs+pR2sYYExqvh8IBXQweCg2xxu23vCK2Onp+AZXlE06o0hqr7ZKycLf31pRABrDPN5qflWeKR"
    "N0f5cPY1HA1JUlm+KwIec4U25un586hnsGGoGnWohW54VK1crbOkWo6LcGFbbkKHuSn40SekOsgQubO0IJZPenuVEmNAvNM1S7QB"
    "ts3Ll9P1KsQ8jj2pqLjxEblcLcZNmJwnN58PqNvPBxY8nu9pN+jZb2a+BrWWdYJq4ULxS44z9NeNJfrXv7Rew6Bv0UlqWfpIgPFA"
    "U5m1H9NRph8emA9HhqzrZNB3OxnEp7zapKMyerUeTXHUE9OcQzYcEbsmfFYicjDzlPxGhGnM3kmP5APhJQFpTgJQBtRXSnWj+HU2"
    "/SObF39cp9Nh9O/Rd+uyzObTBclTK3BTblFk4zJGJcFGON/f//gaJ2N20PXxetpIj2m+zvYgkb8rIk8FjWgVT19xOxZpbqlZSsY9"
    "879OmrowJ55zvOvDlX74fu4tzFb0R2N5jwPQtQ2B5QSDmlsW1BzkF/4xftXvDmTQf8hTm8aGHz38wHP1WLgEho/pzzOCRkvtMqTD"
    "KMJNx5P+JdFZKngvukyImtCLq/7FAO/wl17jT5IYPuaSyhyYt44Ck+ADtVaBQ/IPfCIm6YJ4yr+kFUvfI5y+x1LlJLo85qboqeAn"
    "4LeCD1MxwGaApO5uJOmYLORn6Ds6YEuMMSwaH7rLXaUuez/uRzrMsDsfK+t5z4m575if9Ldo/LTPZ3twImJhxWd1XqYBil8dRIiA"
    "+oTfPxtrNLhxd+5hSHawI/sQMelvZJCL+gAbmLUGCNR3x3A4MWpMgG864gwnj8HHM9mi3iCAj7/n8/KpYGNmT/ZGUmU+K7VaKLUS"
    "UtUlQtU7tn04ljXiqCmdSJlHT1vRqiKXEDfyyPIirlPCwqBieIZRyxUK3WocEn1v4FcqI1s0j0zp8L//ezSWc21FA+3VjrGFoNsb"
    "7TifpuX/iuHSTMrH/9VjJpaAxwyJYf+gdTUtM761wDLzhkzrTXGhC8B9c0/HFspouiiaoUh1g9dmKHL2P4Sifp6NoDMcLWbLxTyb"
    "l0Unesf9Lmj9T9MhcRNH3pGn6tfoY8ABcLmdPIBAqZ+ePkkxh+SKugCNQDfg2KCfxVBT3ZdKraV4Px1Ed05IwMA55F6dmGf7agAl"
    "7IkrQjvPzFF6XKPUe2jb7eQfVeoYCgiy5E4Tli90CSUoWubzdVYV2tZLrv2VorCf03Fzzdxhi06xCTC1Cb/2PN7RtkNgaGfeQQ2H"
    "I9Gl6LOlZgaUw59+A2z/cGY5G9AFuML2xDoVOwkOZi9mfd7Q/OLivhDot2uFVJIjhkEptJfyZA8TM4+WxePS++qrcsBvijpP+xe9"
    "Oa6JlVb+ymbpsr56K5izyjjZH5YFCXQLPVYthIg1WgZP2mMUEVmT2eP2+6tBEpknKnL/PrdzrO+YMzKfzTQ10TIZfEjQ0IpFShLg"
    "R0DaN4OAsBn6YGlCXV4crxbL97j3Cig8zc1blVN8OlGDRx2oUZaq/rA+MVLZ8d+3RQOgeUM1vN9uHuBPHB4Ox7R3Kg1D32AxtO9E"
    "ESr+3WKKizK5XkCf5KKRrwNSSOwbhQSd+yTHrWxAu/GKp4gBhfNk6t52nqqH7qdMVovvmeto3jmdTWzyLQiznkluEuosNW+7aZ0s"
    "y0QNnFTABTcgIXe2+HfDOnZWZuLnln+eid4Go6PKTAXqTDe93sPa3GJhfagPLB8IBZky9Tft2wUHIcebYV2ZlsjX1ppdMUU6W04z"
    "q//hm6VWVGZF2aRl26fcDzVB9Or+iYATonQHMIFI/I3zhBl8ObeskifU/luO3uvuMlvBpIA4hniaQ/O/9BnMO3hntrEBE+gRCqMq"
    "VOFeZgfVkk6xIPEiWOYX/gFUeIdnqCT2b1aWuF3vdlmg9GskSVK52yA6XxveoizW0hsdFXA8xYL6fk4HSV7S3JzlrEfQ3zVt5BXf"
    "uAsIRsoVSOQiETBXx/ruOcFJBNaVWSWiJ6V3z1HBInC68HEyzOdA4sGjx+hKUTZpTFAm2dczVOxbzDJIh1W594qpk23u+IMIfWpL"
    "n+5xB5LEblxgqFyUfNnmTT/U37OGk9tbsABkjgsqS8s1BxOLrhkdI1/IvUQVhqdPw4yHTU9peesmDMkicNRS0Ipi/vplnUrprR70"
    "bjJI4hlfhrVeJ9FwlaUXlrChn02DsZeBGAaXekDA6GR4zUppQkGbXwPj16/DOsam4QT9v4cO0fomCG2qnfjPft9MpeeMMaxHxZx+"
    "OBb85ccBo2ZXHZHxOE5xXLDQ+EBmHo2Z5WD2D52cbxbXrPpcEOE1B2gxW+BufcxoWJyu0pkdBywUyusF0cycjlUSsorgHLUV/oHT"
    "d6u0ZrrAQZif0uLSXfC4G1JJPt+Kz9oSui1P0Aro+hWEUDSWKNRb7pdr3TCnZ/qzYc8oLWT03Kaze1a11Uh2jytXbwd69XZQYYrP"
    "MeU0qRdCis75SgYjPlfQtB2xfnXU5yzaSV/lVCtogI/CS9slrf+dl88912sRfCyj7KBSH8wPEbxwsjZ+hUYxkQb1Btu7ZZLXSvWf"
    "RQeJ0/lPp8E10wJSiBTnc0fkG0jE2lLKt2byPBzQ6TTNR1ncPkiq5XF1P/T6QKChXm6jDSidn8E0odYNvnMumawsrYAeoE0/AHfy"
    "ozdoRN0z2+OSEKM7OtzJ1/u2sl2oPiP8FxhviLGNVbK8fvXi57+/e/Ueq+Tur3db0d1sc4o/aVGmKzwMzUPZPXgkfx91+S8d6Pg7"
    "nf4265mHQzyssilsnBTab0X3kX3sPbIwzfvU/hgcB0yYsYeNV6dDmlfih3J7kcWXOfV7N7lA8RUz+bxJ1Uvn9J6dTF8rLOeId+cD"
    "+kJbjGDKlhuxAUWn+7D78BFJMSMwOQedLw9ImmEStFxcx/GIp7f7iCe4h4dWdNB5mIRbFYfNh481SngBSrh3YmhxvRbZeOedomJi"
    "cfprcylzlXkzjAnYibjkDRaXdILRwLpPnz7C/R6PeDSkTUjfj6InnSdPn9BssFzzGEPvPb7F9WEowryDfE6T34d5TT5oRd8GL5jq"
    "tKKX1ZcHlaO9ZJX3O/ryLf33EtVMgdcdQqvMJt/UfEu77h39x8c91QsBAYHdzsGXX1LJd7JteZDf8nOvhw68dKB/FcC/mjeYAk//"
    "Qz97y/hXyxzYm1y54c3HNR5lxdzcvP+ORn2qz98OROmE55eV8v/EsLqdh72Dh2qzg1v+J4/px6l0+Wn3EQ5CjLbb+fJR9+GTyoh1"
    "yL2DxxbCk96jAwuh++QAP4Zhtf8mDXd7Xx7aar3el64aNWUbpk3x9OnTwxDCBPLtZBr/k5bnZCvPv/6KH3/Ij/+WOETznhDEPep2"
    "QUAnsKKZbL0yQ1fmQMvA8GPyR3BtQkT2ZzHHP6LpGhFrWSyJjRSD3cVpe7jCHM0z2KWXsLOEFSes+Isottaf/0ev8yhabvgK2bKK"
    "aZEFdiedAyIEKHhPiVnAhFx+rpFAcanqF11r98xTjbb05+ks04v9HwZMaPqGyKO3tK76htjzFNt3QvgfmneD6rYFzyFgaXZ5cBXG"
    "fWiNEypGBkmFJ8fN/0lgkoHR1Awy6GHYUPX9ZaVycXmbqnsJ4X7sl9725ns5O9/SH3xuc99kbvSpFXUTt1R5YgCm9MUGvGRli+Cf"
    "yH6HT14MkaD4i1i+HN4Cc4edrpkibf91R0/vz12AFoCgQvsiAw+WIpNenPuVfvL7akeJ0tY6qgzFbar3GqpbJqQGgL/cpgfpThDp"
    "7UAoL/i6roFSV5/49ScwPi021QYHzaYu9/y9p0tbXY0wL9jaBBWW5/yTVlWLTzg6uFoRIfEN078TN1GBtvh6/mpzavexwbpiu4vL"
    "yOv5C++7wYgtEVjLwDXkzWJRNGhHb7PoXP3w+ITAYkYit7ZgxUKNs2LmPav8QLlE96eoakVPWhFJM2B5glZ82ULqOgnnEKouGOFf"
    "82BerVYkit79ebGA04X6wai5eLnAobGa17zHOtH3MOSHqfscBubGRwieEVJusRrRKhl/dTdAZflTWcDcmZVm2jPv7qYU2T06qUnz"
    "WrYFDU6389Qfn6lD1AeyEmuD7VvFKWHavHkmnSAZ27XW5ZOO34fXnkQsfnVYp5V3aPFtZjG8/SbS8itLiVbnKUCoJpadnNA7Sjzq"
    "eqgApJ3Y0P7IMqeKtU5hwL+KpMddoqbbxOQAdw893PmNBOjzPjAGD9m0wL2EUcABLDKDblILBywl6Wyeft5+KZXnDfcNplBWvewV"
    "M3vBduEm9YY/Lk8dbTus0DYu6G7HXFFPMfyQzx9QrdBsfrRgIiUX/X4jjyuNGAb/Z0vYjGVEeequaHzOih1s7CWNxVkHl0Rxu/cJ"
    "MgorGu0a3aGkpAX07Up0hLKWBLXepDIX3QPyQTFlRbUf1aD8mK3LFdNjB+eZD6fNoqgP53nUfth55DMRfheo9NNG+vi4shCwEp/y"
    "7tWW6DOODfkm9MZshue6PwHBTIqwOnImPWfSL7NgbmMa+/fM7gmFa/Y1LnqwPBjnHpwDH46/MRUjBn+76h/69bWAVpUJ3LE7AiDd"
    "BhOsD1KgFRlaAqmhOFtMx8URfWT8tQy0lvTZkrGWP8MfvftnElT+a52OV2mZj2AcO1rls3yezktC4jyLmA/JU3H1ZL9eOPuu1vML"
    "WlFX6SqHLW1o48rOxv81TsFyaI+p8tdTseo8IMGqotYFi2j0Rw2mzqMFW8TYErN0GTMXy2RUudxw16OtwF2G1ajUF6yTg8OHAQey"
    "SsViRg1mtFjMf+9FvV738BEJqg8fQdxH3ST696i7eTKR/1nrNC7/IPjyMTDYyUeiRO1D+LH/7bnyY+TV7Q/sMnnOXjcMt29eDhq0"
    "plygO3BsxaMmruLHhbo5K/MgXm7XcJObgMY6DgOXep3o67NsdIGL81K4C8dgKD9hfd/FiVT2LV9tU1FelZ2Q44DXdoOSWTx3oCSL"
    "HtIfn3Ly/Z3ckskoR8Gdj3dhxcxUnbZWSz23S9W30LFdOQ9vwUTffQ5qR3/a7dA0xbs9wBKLWSF7ztfzyXHUB5z+Oa0BflgNsO37"
    "+qwvzwcD345IR8odEH11122tpGrbq5tA1gP1qxXl482RAPloSxPOpUSn0+GbEp/wMAVTML7WvbZ2vl6sp2O2CC2yZbqCN6Q6Y1on"
    "c3GxFqdPrBasjcr8q5Reuy+BjURRjps/1dQRObO206ln4jDRCxTq/QX9wQpigXkykJuQaUGPoWrjhmoPThhzPrH65C7QkLQHseuC"
    "keonMJq+Zw6jW4DxlQX66oHXxwTMYi/kdeRWtzoOnQtimJjsmvlnqmuWES0g3zBfq6x3TR6dFI2faEPg82bfzNYRS+3fMLfr/Xh9"
    "oDirKWJ2wqLpplYDNO3oVwPRaIC6kRm7oX94t/b66cFMBWYqMNPAoGco34a4VEjpLz7SDPThjAqT/SHjZoMrsHv0Z7jbie5TW/lQ"
    "bSfEG38d6lc2Ow2LO1pnjGFnIqkcf17H8K1p9LCOZSFqiMsW71sKx4te1j4kKSXuQc+UzkC1w/oVLd+b3Uv7mNmrr89gLXaxvcUg"
    "GlZPI559a1C9IK6g0isRnF44qHBbS3+YeETtk+iNrXiOJfHGztF5AOdNiEOHwgYtJfF8hMcvE9zg4ELZwRzu9E805jin46xs9Etp"
    "QJiWpvUMzbK5DYnfeFNqp8uy0UTDZsQpv4GdQUq8c1t0CgaWA+PWrlziwClZebqPScW+Uwhmi3cxH1ctPlha1IsGY8/lKhvno/Jr"
    "PiRjrmv1c8VFvmzBHzw0JNzXANSG+OxT8Lc3X8P9sYtgb3cewypQ1z5K70IbT2XGhRHQHhYdWOx+Px9nm1h9R2adkfrbf6bIjKMN"
    "SGuUnveR4T9uRYaPvdWpFjYV+zCvFTGKoj/PogAl9KrJ5P2DvxLdPBb92SB0YL/c4b6+l4g46vCHGDzQcZIGe1q5VeLmsKFpy9xE"
    "ONKQcKzY+IDJxrYfkouteBbI7pdyYduX2LZbOYa2Qb8cy8vrjZABqyZgqK36v8vQbN8WM7ZQOk/m/XEDoQkM2G4/g2rLxjQi2yxd"
    "021p2sB7693guHKyGWxhrLH1rEHWf/tXW2uwNBe6J29e54hd4vt/VzyQb/bWbu3ygat5dOtKW4PDj0+zEroBGH1VfDxpuEXOCvRx"
    "drnOIpJzOFgMdTc4dS/r9tEA5e/VM1y3sh1hmebTxrn2zdwzOKKuKnRGlpd+D7eWOtYw7OfS2L//e0Qjiy/7/LLNpkx0bOMdLHLx"
    "1sQT0S3AJe/fHzirnnD9+1Yjbepd0K2RagAaenXZR4eguhpJUAL89F00I6A/pomXDnPpJNkZOuAWDj81N0ZMdqzKbhOxAVeUcU5H"
    "nSpbaIXpe7WUpZWY1JwyGkzUPdiAkVvD9BA+vBxz35FT2jjbYQrtbxAbjk22bksjtuEE3uG81Ww4ZDy63Eo1NusMzrtHoDW+3951"
    "7mmBPD/CwmgZnwNEonDM26Az2ZV0ptc9eFj7gJ0pKLW2kFqh2SbbWEaivbZtjw0k8QoCJ5tHelCcnbZaM6xHFxmbdHqYgdUjKMeR"
    "6S/NmGjn+oPkdtjxfHS0iT7DovFVNGRNcoM0W2G2/Q7jOFKww7oYKdwr/XmmpewJUu5ye5Ny/XIg0nAe/Q3rK3RQqFSbo8P9DZRP"
    "xIOzXSUx220ODfNMHSu+Etsmfc8ucS1+dV0VKo3xKMmx82FIUsSM9Bk1QzPK9qRzvnniFXjO3Jd28rzRPy9ynzEe/4NBol1aw5Yg"
    "Pz5PzESdJ7sFBjcJ0YlnfRlaOnPj/nn605p2djSEPipdbRFNbxyxjJZg+NB6c50on2s4tQJRQVqIjbZcTLenHHNuLrBYq9mmpT/n"
    "IGOLFZ1WRDiKKN6IjhPM9JgO35qOfJS9VWCx8RHClKeEAmotpCz9DcLLIKYPAtGwNz+V8TfSL/BvhMi66TqzNPkkMSnluPwhXYY+"
    "GLhML31NuR8CJ04x6i11iP4Otw06nwu+TExB8ONfYDEH7/50E0rIEBg+RCGsVrQusvGRxFQx54vy9dzhzllaxAQ+EXegguNKXeBi"
    "o+9EOvlyKl8SWS8ulIuMLXwbqOTZmjam/sjQNljbGzaW3uDc3vBl2hZvt115pLdbfltziGIRht42nJRbOSpRdZ937EaOOLRbc5D1"
    "aJrX5B1pcrdT7Ijh8qogaZH7Qj+2VafXtGQkCIHG3MejDcq3AOA+aP9omzTUkW9bW8eU9et57mi19u577fnlUX9fXQ3IFPTVr5fs"
    "9lClI2tZM2U3JgSrgp0bZN2EwiZ/7GDN7rqgXQbbSE70jD1UqaY1zRT2LBM3M4XnplnewGJr5U/m0qziftbBNqJ/t36UETVowGRn"
    "nSHQI+XGW3mzlTfbag0JFsihSNxO4vL+dgZIVh/TxsPtNmSGeME75s5ChlCZI4VrVc+BA41e0AZFePP0wERmbBTA39g83uK6xhQv"
    "V9mEr9PaY9x2gvPrj3nQ/ETv2vRyIDo4JcUF7ib5iV3CYyXNDv/BMVK1c1wSdAhvtETQeJMP91leugGwqsOgaiETs+ik4vm43PCl"
    "sEwOvRWzjuW25sRNIA1i6PFYkemh42OI/CypIrFyaPKdYOnd6DysL2lCGSwuoGFCaE/cCsL1pwhWPK4L58Gab2LLXFM12cr5vVOh"
    "fiw8zH2vRkJ8kPulBsooCzli5OpxVLagaLja4iFcNdpRSn+YIx2JD8ewDxGtHcVD+Z3yb/7ele8of0eCQfJwdR8yvPtMVrnqfSKq"
    "g6QJ01LLXULWcc1qHLG32yuh+pAqbgV9OVxZpT41pqB9OWndS4coHxRCPaD1+3SOb2CKiwU5xBMRDKcxAd00d4mE5yOBIZaCRwLh"
    "QXRg9aKVMDkk6LAtMYAYEjLlfTHtcN3nUWjIx/zY/irPKlXAm6GKNCcXVrL3+osOdXlQvytEK9jOyv2FvI3d7yf8HSC83WTtabKV"
    "a9PTbUrLwkLG3H4Le55t/QFWnXWSqGK2QuD0Xh/D6fMb5YRNL5ri83DpuhCr7SNuLTGPzOg4z1dsIOa/mmSqFmv9UDG47MZC9F4e"
    "i79ZXU7qb0gK30pgBCouC3JzTu/O7bvz4LI+3sIzdivbLd6eyw/hxejr5hxsTM67k5mYXMJibc/lB3Yj/Ysx3Rk1IGjU4JwNRVM+"
    "2b6DBZrQt1ZULoLYpvLa7t8TEEuLcnyqhlELKgTezlm23G1kh68Sw4yf5uImdxJy8sSYjC74zOsiKi6KBFx7ecCOZbDYpX8DY0d8"
    "iZe0XY1fWzhdzDt4RFJ5B48s0pEJGGMQhjHW8RhcwnjrUzG2TjggqTOOlyHB5RrxMqSy4y1mcHrgh2EpKzE1rSaCmLsyqd7lxKnQ"
    "4VKaaEdLae8eUaL7+NqzX7f8tRdcq6swYIK0Abv24KksZ+CN1dlcaLmwYlRwL2B8ltu9RkKesmgm7pIVCg6mb3ygy413iz6m7hFX"
    "j2ILWvf5HXvevsH5w9+f09Lg0HNYW2mpwQt0LHygpeg59mhatviOs4F3FlWvLnBDkn9rRaIzYtgNQQasac1JdEhLA0COvL3zFyq5"
    "Ecs6uGRLifX+JS/PaPmY7b1Kx/m6EqRjlLHhkXxqSUjsHeKyyLsqcvCwR9gQTw6fPnrc/fIw+u+QRO5FvS8PH375+LGaAhqMLVav"
    "0tFZHPdBiAcGbxWBminANvYUbBvaJOhiEqjdtuZt4BN+B50X0TlJeCQiNwdSM79moTkJdWEfKxGm8pWINIS2A4sg+GHxw6cPjsXR"
    "5pGxcNo0vNpGYlJFGwwPz3gdjzeBAQBTLi6wNQUa4/+qOZXDBqGd5dCxESiJQFVFG/Emr8vbVSWaH2UiUKOdADNNSjLVlWzsFqPz"
    "UYgoJL5t8JrJ6LYqKWRYihlGkGERZjz81UEiM6kbnY7l88FuRX+4fbli/eDUSKjfaCjVQneXz1uAKXpY4SvSskRmBL2x1B/Posf2"
    "x/37tNKieyeQOytq16w5FEZw2qrttbmbbTIgkuGzBNdEHJL6KrGhoM+2y0UZV6bG0ms+MysT5D72BpV1NMYRkHH0iMQ8MBVvLnVu"
    "Sp0HpUJzGR51FqrS+ZQwtPrH9WyYrTp58ZpLBoRDKjszyG7nKWytA/TaVeH7Q6Ca5w8R8FyPKyEjp2y+Hl+5OwZB6hVj78qgSYkF"
    "Z46g4mtzncM10mERr4H8e1yB0LzGn3scDJY5QmolXoO/wMNV4oHM51fMBzkmyAYvxupKBezQyIb8K2XHfB1Qv88fEXuYjsk2F+Ef"
    "ODnbqfctdZ8GbAgsp5zZMjZSBhJBHdkMPAjNfC5RBjVzBkwnUeZYbGhXC+RJElirbJmlZeHSVfjhCN/iPIeBxccjtgSRgB0w/8Zw"
    "TS9gvRsCYxPg6dak7yCe7jrXgrZaYmBDMLqGUmUxP6U6qYCy0GcWatztdHpJh3UrR0i6wv5LGBdHWCY6H2jH6cPbbJUvxnZnCjbo"
    "VJm/QwiOD2Ek7HPHlrDUJ2eQ6nTvaWXhFLfud29Q8Wv3wxF1Oh0ATjQgkGVJ3fshRwSAb00gAgzDc8wGU5GoDIlTzrMvJm6bHnZ3"
    "BJCoxv+xRjzDHaFOuGde9B/twlXQAxumRMGLX90Zh2CZD1tRz7jHoLB3OSm6nm5zy2d83HGZ+7hk5UL88wENYBgo3Ufv0msO75ye"
    "6iZsCnJiFR/3I+ReegYo6pnMpp0ae0cNdjTYBV5JBfvB2eeDNhDCYdV3mlSM89NRl+PuU9fibhDXHl+gnNgZa4RWxZv01F873EgY"
    "PuZpVxEaLLmrdFo0TbCCbAjkNuWWuseCkxNtnH8CNQDY59GbwTCSH2B89YuPGUu7kYSeqEXaNqZOdVFmWkl3MgPyexwSZZqYZUZ9"
    "Qgcbyt2vlrOXtjZWzdSNzdryuDvCDEtVhlqz7sPHQLhDh98Gat36OEZZPo3jXgc2hEphvEG4iZUeBRP70E2sDCSwUIu1lyYvAkce"
    "cq/k0UbEqX/haDi7LhyEMovlo4cwkrGIOstLDk3UYg8tWGJqA/65L0BM2gYcHJDhpWJF11xxRuITJnQk+o5OA3OA+InlgPKZkPvV"
    "mhMjompKhwbcQ5ADjgSKdF4kR3qpuusUxMM2WkJcXy/dwWczfGG5c2R+cz3b7TzBCdPrPIzKfBZmN/OPs7l4L1CvOGcYrLlLQo49"
    "Hq/ZwWGY2WEV2oxkHqODqZNxVsb1jIZRPczewzTCnWXQxen5Hx5lqeF5+m2xqUVg1vmpEfxGi4J/DnYdPn/+KPzMgHhy8HxqQLy/"
    "4sT8IHYnEuY3PaW//sb//+sJ+r/r8XnT2bl/tpTQ20JttwjDwjtPImz3e25v1U+i2vFsMnZ1HtYrVkm6mS0e6VSP1ZZQDH7nQURq"
    "1IMkOHqtFhfThxXl6zkBJBDIqJQo+TqMjaSGnWKkaFFqbS3Tv2g4DjWM389+vj0Tx09FkLPMUOQSGtHR2Q4SLpBmC70AZGGh23n0"
    "P/9vEgSyZdGShJerjKYuG4ekEL2h0/Ub0wNLEivU8IbFkM4bF8NYljyE5t5Tfrgvl8q10Ec1khyPjffA2+85ktDTruuUPysrmY0b"
    "pkZLaU8bgfPMrTrYm8G8BaNhJZbRYWE07MlfTdnFoe25O3i839xe47CDk+jPDXP3iLyVaKHCYo2hHVm+rJI8SVKTfrvKnQwox/Zr"
    "IrLIv9nlQGcVA0zN0HOyU0MV+v2yOvMkOmTGT6s0aUD3KJKPd90UIaPrv/6lqrf9nrcmnoe63BK/osMXmd/P3lvxmLzOxxpiUgZO"
    "NOdhszQqLO6BVd5yFFLUTqrmYrvPTCCp4eCs6NQq1k0mkhPCQhHRbfcGDTo2tlfFGbRHvZbonVSl3D5Nm+oOK1rnmC+jqmjAVXm1"
    "3LahXKihG26szDLcuscNH7j69hlbVPLpytfqc6RpG2692Nj1qxYbPLTKWzB/0TmorIIgf9NhcLS5pXHopvxflYxLsw0HHrIeAdy6"
    "axANIJeaH/6FI2zusVUWGA3e6y7sJ4AkCsm+DoK6sMtwg0v4UC3CFdF4CH0A1UBdsY+H+kHOdrfehASnrwuIekKY2RhLa6/z3U6P"
    "Y1kslvUFfcU8vBKY+7xMNDbnPZkC2gje123la8V6RfSY3ORDR6gSQY+xybhqRXSKuw5+bDSCY75M6hmlblMggFV2up6mq0rm8Inz"
    "4DbpgCv0SFSBFXm90+lIiyyQTJhpnXSKpKEmDBK4qLldtKWtBH3PNeItx1QlfLEQcrI+a9H13Kjd6bKobw9AyTUnRf2uUqvdh1CG"
    "TyqOn2wWdaLdqfTYqqoxd5POFYyMVLOAgCQ9q2gIIrMRwNr9cyRjw6dVNl6PshjX+JcSOvMSiImWHeQ+uMS1apJ0rmqG4lT35ad0"
    "1HJjpqtGWU07gOVFKNC5rNaHnBo/eVRjO/zbs6GO4qU5DL/Sn7cclccqNC7qlG3Sh7WsWqtxtmKTSh1+sAivTLhf2zjQsAQS8HDp"
    "BoBJUFieEdDQvdWIDL1Erf7kysKiq4Ksg24DsjACf4w8rmHDDv0J6dxhp273p2Pq921SF5rS6FNma3XKstnPHce/yjiNtGX8O9FP"
    "07EJ7lEYUJwHsVysR2debuyz9CpDOmkJKAKI7XLR5lTlRuvSMoFBDCBIDxzFA2qf4eKKQ0iIMDEkoSSiZnGp4EZavSExgHxl0azI"
    "plewxkdUiuk0m2picyDPVxyl9J0IRCo4mPugaPHDXeB0nY9dp4Ug5tQG8bacR55b67jzUd4HBlY+MWLjT7CxnRHiqLxDf2H4JDlG"
    "a7efJjy8qS5XXkKajptuSm8UtY4rNiINdpnz0xeGjqc0Zwex2AGxTU/onTrOJxNbdMhaqhfq4wihBCaHuti9JIFeHYjl+N0yxagy"
    "ftd4OaS9bxZkXtSHZi2NCcvjbLimfng/YrGd+SaDiGbFp3u8FWlHakckHcF7EXicDCOv30Dk4ZdTqIWpcwKNh1+HRN8VED0ZOPTI"
    "YPCKZSdEDeC1R3A5sz1tdjsgeh/jBRYcr3EsZNVnBmu5ZYVzXb+c4cZsN2Pia/eSv++S8A4a00RE+WGNYGlQKxXqnrHO654v59F3"
    "uyIMlqBa0dXMqV448HWPFeO+hFgVdcNwC6DNaWAoDfLcf2O6CEWpXXutyL4H6bXvA19ku11Dw/uPDaeNIZ9IQD9uus5tGfGNiOU8"
    "JKmxVR8bUByGEZTIKLXT0lB2AlshcUkn+sXSaZl1Sz118okkQZF9jfvaazgs4YTIxi1JeeT6xUGYYLsvJKuiUoDk0dcrbEF2K9Lb"
    "bfk5aPnK6vRMCMMZ1ahGml7Kft1xnyvQKowVriBWnCpttey8rXhZZAwxrlgEXOllvafevhIaWdVwy6p+C+ixzjodu7GFhAZiDif9"
    "VpNIc6xE7U1amgLCHUHdKK/fwrWxRkMnOXuFNDG1YYvMTtk2ZVcc7Ge4GnmIkPaheeeFwc4o9OKT+cggUbx/XOsa0NP0mM0BJjjx"
    "abHNs41EFqCFVpzlE77OmYLJ96mQGB/g3miB6xkbLop5BdG/mLOa6VoUj/LViIUT1k/X6ENxOjemrOF6GFbWA3s0fhW1e5xjtAYn"
    "TxsJDdtNF5qyZh4GZfgES6NeB/HM3yYhhdPDtMEELLQzGjdYg/kqkOMazOXS2O76KBkHV0BhLVZpLdnIPvqgRnfjzbFa1423xwKz"
    "vVz6viimplvcy8pOetRs/eZiwIkYKH098/upREYyeR64tY9vqIU9kKcVoIUN1mBuz44xb+aluWHza32sryks39AObIQ4iPNEdZmx"
    "xyQVczp7C5uy2WxQCPe0po7CBcM+vFiy90CTwtmRVhULiL1SK9arFCMi1xRdxyWgVIIH57O3dWK1n81s/emt5Q3WNOXBMQOsferV"
    "EkXXs0V2JVvkQddkw/kiVJ8MEwnhgMPGGXP3hy0vJomqwipXStYojEeaykjFb+hBZL6mwVe2bw+Om5kGuAk94RgfanQ/UygtY342"
    "U0ANaadV8bCbrljVizm7BQVJzXlebTHzUmIr5mVdS/Y9jMrnVwdhhlC+cux2lQ52e/rQ04ex+TQ2n8Y980bKVK7ESvaNCMltIzHF"
    "2HcokP8ikql8RrgMvicgMtWsPOafPNfjLaH3slq4FxbuucLVdtjel10X4qVbSJe64hK1/GXvBS3QcwVqZqUegcrYajgxrDTrzTJO"
    "4WpXhyPSxsIAPy4TULUDCS7tFTGBsbRMExnHiiDKin7SqYBlob8uj3lt0K/LMHjP2NXgw8VVwQmDRaN1+KsD4fxOQhtYMeQsOC8H"
    "WmxzL+7hX38/2oFQeVAGjlUWbk6WKGLAuMe9NJCoT4kx8rSfe97nnn4OlET9uK3fMWDtYADKfu953yuwrADy/bzN2gtWmfAqZkdW"
    "5pwk6mpcLNblWTsvcLNRLSvBV61OgtcU7ull0G2hQ22P+rCSQLJddYWR7LPxK9vA9mq5bkEqWvZSKjAR+rl6oxWRxCkM4y/f/fTm"
    "lQRyl+voa2iRLMso8q5TGkH3xAWsjDQLr65ZFxXBUpm6wXofyFfhxbUFhVxh5kL84Jvo9WK9ytGvVTovWAOm3wKgiGGUrkbIgcc0"
    "2ULjgVlpS7RZbGOkpSoiO8l1P80zo2SXEtfw9hNojBJowyDZjVd03B/RTDGH/LgrkmKheEotx13m06kkeRM5NC/15h79F+kyDhRz"
    "o7M0Z9OsYpqTqDrcIj8Al2PdIGaJQ2Pk8wtqQCcAKlWnFBvn6eliTnIxa+3O1zOCIx1NnG2y1Z5dZaNyQfy9mg3HwUwnDHSIfGuB"
    "NKHGWmL6xcv5PwozHJZnBJiE9BBhhE63XCULGHXlc2merRWSSn7f8k1altDjWkGVl7JMVz3az05nvyaDcss7hAnbV9koX7JT32fZ"
    "lgeBsiG3xxc1U86RHs83eRjPK05py7PIC6zInHZ8IWPyT1dkG5Sxhfew1K7PfC+RNL0IWG9+9TG04Oz7XDZS+dBQ5y1fDYlsyjX+"
    "etAQ38MoRRBYWTmhkPJbdUaYSqIss7E6PuXzyaLpBvL6StB2DXO3A/yts04XXU4LTtPbv74iWLOu8jgXXV7Gp91QvXrRZQmH/ngK"
    "VuwMpnNz9t7AUu5FVt9z1EBNOBI3zBtoTUerpGb9oqW/MuXROWBT3vMvw/MnPgOv2HkT2Mn3OGgcyn/5pBVNvguM5c3HXqdbycol"
    "BsgTRKUPHDHAfc9w9k2AIGwhYIkkwNT5YMx8NV+KtHMzX8FHbwbHLqJMYEs0kkBIkyPYf41TtkNbnnnGRG7/WotuWvasW2kMKEnY"
    "4JCSJzx0Dh77JV6wrU63e+C7peFwbYM9J+DH+PkMHpH8U2r2Dvj1fcux0Zc6r9sfoc8SPfcsTkvFYlKLDScK1ZFnt0M1uTAAuBGH"
    "HBRb8jkr6sp4R93ORBJEdA904PzqvryqY6COAio/ThmGGaNBhny5732p46X7/wFihCDIRTuB5doTuQHo+A2AVthw6wscmvORuTUA"
    "JUNYmSPuHBEAcRg7SwtTAi03BE/oX6yJJFwNRHlH/QiOGXYXVXeoC/WHulCHqIurykmD25y+lKLT44IOGS7CPzT9Yb8tteW7QObP"
    "9nbtBQKDzA2bmcOwp8xgBj2l3k3BtK2WRD1j5rPSkqNncXCZ5Mge/QbWLN1GBZ3JxJbRMZ9Gl2vCEPgMKMWZYV1MJrjLZI04tH/K"
    "hTFH1AEzaUAB7H+gM5NCUq+mc+UP+JYO6nCfgyMKqfHoPY2i7RYHtrCZLyT3ViGMKvFy65JzG3tMBM3twvE1k8V0KnaS9g5RkHVK"
    "XCMxneJujiEtxmPDUApzNwOjmJd+vj/Of+cfw0aufxGcZhecXEfOs4sr0G08vSQ5rWX8mwGBoTUH4Kv4O3+q03KTWy9t37utu0Zw"
    "3OHYK7fc0g3ruWx+152XzZeb/Zfp6Pj7bmv4KlujmwgCu9lA26QK7x+3h3flwbtqhMeb/4UNQQZhgg2J270GFA93u04Pb3KdZhZw"
    "bdKsy9/Rlf7Wv9e7wuF+trt11SPanzgxiEK8fLNCxAgKDtcaaaoS/OycNWjA0O5oZxrkouI87cJBVP2n/VAQ9rrzgM4H3jD3dA3v"
    "au269MP7tqmicqSyY/Wvf/zQHNAZdl2G/Mvp3+Hee4yZCb6qalq+OhhXjTD+oTCuGmH8I4RxrTGMr8vqSQdmswytUYVOtiKaTWvQ"
    "IVT2yJFiUF6IlVjRibevuaVnxOUYtZOy9WssRLUvwnmOctZJoI9zFPlqGJyw4DRj8rOirV2uQxYaGZBG65pwQCftVUV/D3u5q0oX"
    "EC/Tb8zkX1bYV9g2Ndgeo240HiqzGtQIrJjQB5FYTjcW7/n4SJqMyiDLLrtMB5ZdTu8dL6Gx7MKUosc2u7AXpGcJiV3xgusDTLxc"
    "K/IMLhNRysTLqwpWG6UnlqpfcrwLKcS9qVG/5iOhvzz7O/ibf4Bx4epK5PLKZe9k7bEwAfXFeAFkgqlrpKdc4h+VFRHqYifrun52"
    "clXPCQDdAXGA6yN0qI2f46sjNN2m2h8bw2MAPa9ZNXNicBUrTU8su/TK+qjl9jIegUTBFmHLmIh0op+ipZEREwSzKwhnMCyCsUDL"
    "QFMlhqkKjognhBkQs6j4NjWdM2eV8laeZJm5WQMEAw2A5mBuiKdZFVH8MpvPs5L29SS/UnXbk/bTaKJ1E2a4DItlDBc8NmeVTWC8"
    "UbnJVTpC5X/+7sXP3LvY8lYeT4VGDbBAp5Uj7ylr9dgnXdkrcIhTYA4clfCcmm9KFGEGFP+C4kg86L3eQz8W8oIFs7GYjeUqX6y0"
    "WQNpTJL8GI5/bIIhmjaabo9Y+nzbe+Qcf9SKfum6nHLqt/lC7zh3cBLNrEigMqLx/zRp4NnsknR823Ja3aDh/ey0M14b22JDpc0H"
    "NTo+NKQ5YNmkE8yxUVncGugb8Gx4E7Bt+u1Uv+1g3DyegaOz0DRpxat0us6KmFqR9FdstYlbIQkBzigVfzZ9Pg+9+/8UXbVYf/sp"
    "LFt/uYZ64aprSeCL0qtWpYN7qdxVdx8VC+LZeJi+DJlsiUljjgjbu3rS6sYVeBwkaRGukf05vYRolTCnVOwZ+3366h28vc9v4VIg"
    "/qE6Z5z0bDbgbJA0aihH3r9TT9KZxM7iq2xudnYcpHNgBveXrs8XhSw5jTdR/tcVA4NULxYwzlc3wb1iuFc3wb3q1mMZXXCEQ7m7"
    "9tEYXmKbqTHZ5/qQ1seYKLvWse4rjCyifhkMNgRgvQ1DXWVxOZBaaRggonAM/X87DvdjnUVktudWfKI3/XwpwbdLR9AoiEaDzqlJ"
    "eeb5Tkan6dKddpYd5nOGLysctEnKuSyI6i+geCgX10iTyJ6XkrNT1QijdRlYFOKo3xbRLB9fp9vEW5yOq4VWgJaY6NW8sHl4d1/e"
    "1XDQzM8yUUiqNnmTitLX9111p4nwS4lq9wCaLX4sLO4v/aPxIiYguOjhvWhS5WDBvC6vdvKlHs/l6LLHdtHZB9T9R+GzSVF6muZM"
    "5MxMicYmFn6Dhs7zCM5gMfG5JDnej2QyDBcXGrUVuG4CZ9AJj4z3ajvUEHC6fyl5HgfunKtYrgT5Kx83h47deblTj0ZWuZDxdmbV"
    "IErff/yi0bZArmWeaS4er5f1HhoMGL0oDZlZ2iO/WktweVRfok03PVWhhl1rvBcVNSprZb2JMI/H7qtM/w/EjI5fbtkUX1eXNZWc"
    "02K0jNSclQnTzpIt9h3TRfxHhy0swOE0fLs0CbBpCN1q/rD0KIIJ+1H0siXVWl5tGXLLcBFHXtB6t/r1XUO2MSzytwuSBxARunK1"
    "WZLIsGIb5hNh9W59x9lkGWTibL3jjFK+PY/hUeY483qi4d9lp1S5jQPTIJG9G7gsUPc91jkt9sXbY5GzV3psEB53yo7ZanXUYFvD"
    "0qSvqhUS6RLJNaVqaCIWe+1Jgdekev84kTuDPx+zjk2JOzRAMGZ2vRjz/mC4k04w2AkLBs+gfPa9AVDKtydCMbFA8WLhc0R6JRsY"
    "PIljJJpyNzTV+b0o3gsSZxmqYILw93KHV6QmmGCZwmWD6CCHyrZzXQmKucrmZUM6H5e0Zs75amxc1LyynCXZ9EavPZVTFrB9zemA"
    "7B+Re3Vinu2rwTFnjLC/EfRVl+OmGppjfL4ru858V2Idk7YD6gi+uqnGUEh5ZdFuyDo57IuG7vd5GEhAskSuGnJUaOdXnCVuNbR2"
    "V+PzPkEd2IQH58h3sMQ/l25FSqlzV4oWSJuLtb1yYeKHEae7vRETdJZ2Q9kRqYuX9Xxjc4032fb9ormsdxabS5w/6vvaC9tSiPFF"
    "UTVdZWj9wqT6bo4DdbnO1hmb1g5chFetd6IdCuw2kYLbYxZMyjCAaXA/dWRWSgSxjyOG5icW80kWMZjYeky1MGPrQT0kqnT1atcQ"
    "3Wiu6qORwPQ0r/KxL89rtUmhpu0LMZoM0w/KaLB+rvakGOKpk2J4TAIUF2bkgWvQNF2xD7Ssm7wIwzgMqVMXx9ECCjOzXM6J6kIi"
    "uPZ8D8ELDbfCBKgekPhXWGqJV1GOnAxypvssJ7ujwgaS+826JcQ05rV9mlSJHJfqc0JCedwMKjH1i1vsGTit1nWj493Rzk2+b1i0"
    "7GxAcfNpyb8UZl/WTD5oyvbl5Ww2xRlr8F5iyrsoJByrLB+iReLbSwyxDEy+9gx/zJJYNh+LqRGDst7AjjLAf/W04mOmW898oiNS"
    "4dTDkNvankNpiO63pYnWLL+/56u7/ck5/JxpdmyMAwNS8GfZAosDgm5RG2aOVqLJrIqORvHXEChhUTblpqrAWvtTdVohIk1+AK6L"
    "OxQqYagGW7x/MWhySvHNy9chF3VVNy9fh6zUVd0jpzGysHK4dS8cRHs/UEmLuLy97jOG5dsJTPin5yeOj9sPUAOeY0tcKV0lforD"
    "oVla693iarmelLv0ywXG6vgfz71L6xXLb5PMC3JUlxWykP9gFD2Gfw8HTdjhrlNJhKPwQbQbhmjswv6TB6ixI2wUf0723JBy19jk"
    "EC/Kpxq3gf0iFaCaEo3mdT1EP31xDV74cfr9SP0n6ker6abrDrD9BfE6Cw4EreA6xXJKc05TkDDBlzjPyQ7HtPpmYoK3bjhB0VJ4"
    "hFK7lgiuAyKoTJ0lg2brG6fHjcYgBH8b+ls1EcY9zrc/TSYs0B6xcS8rbORGBooaPXi8W63luqxY1ND++KEplrjh535Mf2y6Otgp"
    "doUBl1afyW3XXFwAq5+7JIj8+3xQJbpNWSfnlUyTvB101srBzgRmG3N8bOvnhhepEP0oawYaBv7VYI+BRs5UsqDqhog6CnruvvW8"
    "bz7tXG6C08gQpHHuPGcIjLrOeNW21Wo9r1rPq9ZrzuF0Z7nZqeCqh+23g3Nh0pFJ6FE3CeP424F65bZeKPVmDUcWajiymoYjCzUc"
    "mctRTuu+Xw7CU0fdhGrOMaEOI9BfJHpd6NgEgUqLT+bPROBpjhtLZQyH0pK9+PEvzgOSTbOrlBVf8Tfvf1CPgG/ljtd9o1/qeKIK"
    "STxSeaKNCEaLM2fGJkBICzqXRJ/q9oCS7759GY2maVHkEziKEJGcFsyyznlY02nGUVhcK3rXPNxqAMX1tMzbBdVDpJTVLJ3SQTXG"
    "lF8tpmvpfZHOMhgLsAMEnTTDxeKikkeUTvM0n/+AROVxsV5NWHFouiFJvbnnoV5P/e18Q21PxdXrIKixVEuqSUZdNLnrSLzAaXF8"
    "F3w4Mx+aMgzX4sr9Qov0uwT5QNPhNNtdIrRanNRSltrcxjUhe6TRwEaIBvYd/gYGbCMNJjZCMLFf8NenndSUTVLYYB4H0JzyBQOW"
    "jNj2moRwH2sSSy2QVPJ/VjKAci4ZAbTxAV0D0KYCaFPlaF1UM5si9LhB2J6PNS3yRKVaWTUudU+TFMz8icNExalQ++T1BmUrkZWW"
    "rPf0GTCarz7jDqkmR6zoonp9v53nkU//ZYlU6/QqMFVkqcPfGRFNq9mbll53Z7R3kr6mQ8nC5dFtAeDRbr1Ll925e003MxxicGzl"
    "5517oUmg4+8q1Bk4KswyPnKcCYrHvK5lZpvFHyRYI/LUHbaix62od9CKDh62oodPB1VVYMGqBq70ACm0eDUI6ai4+K6XS1oQNqSh"
    "9KEV/ULUA9dJdAwVZT5LOYOJFDH9d4X2ibL+yDGpNtsJoTfWmeCVjzh+0hkXyC+JXAnkTNWu4NcDRyZdtRb8Eh4njZFbP6NPlebN"
    "IrPXmRL1BXG3kGZjvo2GiFQlu5lvHgtqmhY9TXk2LmCrebqio0nc5Jg7Tlq+PbpZmO6cYj4aDHV6nW7ZfGyaI2AM+06KA2OpUW+c"
    "yT03HyMUV1RMF0u21aTnM7bQCjz12MOQTcQ0lPqUjjLbo8WCfl+LeRlOYOLkYVcjAxO7ejR1xCz+FM6sQrM0+JjzAhAtWZleZHN2"
    "HYhni9WSurM4zaH9pS6yhyNbnT2NZmrRZrAxR1+t3VjuDTwtoR5ZF7ghQ7WGmDnUra/Fzn7vXm9OTvSnT6ld59RfeFL9pWdVQD70"
    "AHKJretqi0rqorhI/BPsVvqAWxxfe44tM783H1gHg+Pa8SmDfbeb5XrKLFdIP6smGMtU8iEVqxHxdYtV/geJIum0xeu9RQziPAvu"
    "R8O0fXtPkjC8loMdfUVDPQLt/aH6/jt6/0vDMhMvgghm3z/Qn2ANTzV3CX17U4mtXnHVw2COdyn5fNsTZM94l7DWzzNQeSMR3pFA"
    "gz/uU/4ROvvByGY6wRc0wgt9nt1iTUIw0u5jRkyekp2xZWhemhueRhLUXRquuOP5MFySRcvZVMTSFQkGbJ9Mayfmf3Qdt1jZ4gyF"
    "WjbjA6xgoGJu/FbJfkv0tAJeWgyhIzlxexf48ONnHfCKf+mNOeKrX83+1c+2MN8lH+Ji22MRgtO4UvT4pmDNWtlwLb2mrX38xY37"
    "85pKn1U5PT0jQLzPKhRa+dOtb6j1nZfpwBhr2WDDGsOrLXmIW9G2G/oRTTBX214DvG2X6TvNMlqbcDreumikBxZOh+vaEaC93fjQ"
    "f2no7WZXbzfV3m7wstcAb2N7i9YmiLWy8Q5IbEN39IDAciqjLefEkOcNH2USWnnb1Z25kcyzm6ZPPdaJl9sdIHq7QfQ8EE3iSrjl"
    "/agaYJyMifovsLTPTfAFOpDT+WK5hRHjNEsJ71BtEM2B95jRZbDx/BeBofsv371698qLegFbAECNU26smGXpqvC+VaIpWFXLO84F"
    "4dQTs7S4aCF/0FU6zfepKSA58TZomQTpXMhsoyAx61xCg+64cOSjA0W+RkQM0fFz6/b3zVeLvjaV6zKpcFDcLbhfookWeSI3Z+VF"
    "x+ydousmAWwIDT8C9wpHhxN/RJ6U4nrUsiHb2fPZVHwmO8pq5GQ+RmezI70HgbHZEX1AfMgjQ65pAorF/Cj6HQvCqdGQj1D6VHCo"
    "0ujfPviqJA5kY1pOPv4t8OD9HXcgnBrR46JDybpIZ8upt3aeEE3QfMOKNVrDj0Lrs+I7Fhz5AvcazF67x0nF6Mczqy6QK9mZQ4+p"
    "5t+5gpnxibLo9LUzRvoLwyPqJMFPTq3qsnEZzxdlDDQnstor56hKUjtX7/51aZU6ZkXoqnuLv5hriSNpeiQqANlIetukZokVRwCr"
    "vLi9kjFwN9Bqn73Q7hpPREWPaGA5PQZ64guyd2Uh+dNWz19xK2RSZcGk26Mg35YfuEni9y/U79gl6sCS4B8seNEPU3OyzqkcK110"
    "jQNhO2iIQEy8/c2gjCDCpgR2F/GnVvRll4NddTw7u8+dm/lCjpYzdY739Nxy1hg2qM1EAVRCfUjF+ppV20wEEm/yPvqoGYo72Ql3"
    "zVriFiYbLFInXDlDWkMciZNczfbZnuydfVNdJstDv07g8xPm54INE9wSjvNpitkxgMz+gKn0g2CXoAuO9fvEjoJpqXaR8wfgGZHb"
    "3NIL+ioNQhPxHslgv1tMsyKml6abHul+yHwrzl2zyKSyKlH8WiAxbnCh66Muh2Vajs4k3DxHc8fiEX3Ol93yrO3Wqq4oxnQ08+9t"
    "P0TTdMhqVg5rRavmRN64rlSza66zndZFAgPmBZ9mYMT6Yu7HDRtT2+/bwnp1q9/DrPLZsr4ObA+D3HzXb4HJrGjgWabCQHC2M65c"
    "kbHRDPJLnkR3TN8Ghl7Aat3RC/tZaEbTqlcirzATr2ehTdytVnGAUAFpsda0gMerxZIX8I61e1BbuzfSasfR2V6FKVMnJRNq+noj"
    "LTJEVRGFPXoUcU9B371oMUeeRCR0VuRmJoy/GbbpyDJQRJWL32SD/LYiRj5bHVl2p+WpBRBHZPzbcGvKzg44xj3T07YMBfIIEAQL"
    "j+vfljJ1v2nVI286DdyPLWevbuSOrzkcwCjlGLnpmBiscpXPQH5D9181bI85AgqyKBSaoULA2LvNo2icri6iFz9+Q6u9wH0qXKA4"
    "dD21hEQO+JRajkkuFX1QJJgcs1oYC4XllBbD9CLgWx+tcrtktbDVo2ME4fUqjeY9v45Xp8PUiC4qt/Bh7bE/0tKvny3D/NrMtrSi"
    "V/v4mduILE7/iGH0EcsfdxjfBi8426yEAQpeHljd16+6LzoHX35JH9+JbP4UQdC/5edeD5VemvKvpDx773wLRR3995L9eVAVVV56"
    "9M0XcraFVaf86p0y7gzFdZEt8qqxSNWEez5+tTl1rBbCNzpOyxfX7niH6rYQLlpmNmA1+GDbA/JWULL5Yn16ppbN3EOrSo4Ou5xj"
    "wTYUfAm6wkRRQX2lblmxR88tcL6ihG20+2bB8zdEDkLo+eAgpXP8G+zLE+atv2IGkcrFtsW6wLb9DOxK547UAK6OKyUxe4V8Gs04"
    "H6dl4wG5Z4cYY/xdncOLTF+MnL6Vc4UlXFNQo3yi+MYdWRgGhcdMpEgIUDbniE67ZRkC+6ADtRoBN6aqRoBPLjQsy0RLuVEhVCwH"
    "RQATfmTporJYqVBboqwTufEjEhxN84tMO8D+qF76Eb089JRBsJFJ2MJdyL5c+RlfWQ5NCNpLz4eREf0dMFl5nTAp27zIx0ZqFmob"
    "CMw6x1Tv7aYeRxqtzbOiuLXdc2jDppOf2BZ8xwaeHTsxhHDpaiBOi2zlT193B4DE9lW4wm3hG2BUQvKly1DX2e104dltehmI3Ras"
    "JRZUva55neYzdqwDbIlh7+1hA4P2rypwAOJBVIGNvVpJDH0bVitA4p1Yt8iJdCnZgb66HgxsIq+BzxCfpG5Ngrrjmg6YTieqGeFH"
    "ADTLP76lKV+v31Lg6n0y0yrwtfN28Vr+tffnWGY0rPzgLWnpHk7a31+MavmWmBYcZQs0Eso2G44WfKzpkrCvf7nxIGcagcnynPWb"
    "yueK7R4HIS4XUQbvcnHgMRngqc41fPRPsVSW7JgDtegUNsgtDlyjgYklWnUazfKigC2CCMJ+oBwJd8hkUJWliDDAoQHpg4arVs8f"
    "E0MAYQy5dyYEc0v7J11IOtFb+oF+ihEGJzq7Xpgw2ltWq40RlUDC5IzOFvko49mGN7ykU1vQ4ADTWF1AOZex8Wu50iDOHA/RZJ8z"
    "fZG8R3O/ikyhjJgPEElbl23SUTlVC8nhNhpv5+ksHyEt++kqnc2s8YaNBx5bUWKHhaSZy4xDZcC5O2YLVFqkV1mLO/xNvoJOYbEa"
    "53OxP4IUVrGYVGd/tlEWt6ql5M5ZgnYaDxfNUhhe8JktVCFUAKSEtBrcpykcoxeLcdmKylpInzvsen6Hx8X22Tti9kjEHk5RIWn9"
    "OF4PRx6uxOuRaD0oKWdU2RhmkUp+P+YTt9PpcLWLbFvEyWCfAaC5P2aP9NcLDs2jPgktCf/tjc75iemTwXathUXRX3qm5ZcD3xBc"
    "u7uec2f7xgWiOxgMGgOz9MSXyLS5w5NIUj8XFtzFwOuAfYmbSPmANLrcCXVd9a0u8brP3/TwRi0p58DvYBKIRmBcXFvQ00W2ZfEI"
    "iek1x2JWJElDLPBh/K7D9AH/+e034HAylYjl3SYfAXb8Qm8SLifdx1Off3qQo/8exafEFx5IdhQbHaFm94IEdnM7Opdhm2ow0AFV"
    "44eWNOnl+JQwI4OKz74BqRtZfjUaz5jUPw0OatwZuyc9DFdtWopqmiheM9JofzVoNk1BkJg3mUSsYA4Nh6atJPijV0C0+WkxebwD"
    "3ju9FoMff2WZVcDfD8DvBF1wCAjtqCb8cQ3JfK6Uv6wn2vrY7KAkYb/W80SQz/Sp9K0/I8+N37mWpKc3+hH2AYZ9bBhywrUYfuy8"
    "Uu4jtsk9czCIiwYOTveKcxVVMmAyja9cJjflQJchuWhmKvO56r7IYVkhrtXi7rYi1dB5LbqI1UlDUAmX1ilG1oscN0G4pFg15wlo"
    "Sr9zYfDG9Troh3RdAfIbDd7LkrL/WiL1suMXjXTkBqjDGzX0WfiPQsK10PGiVEwPBnduxPacktwQK+cdiAExZ/KeeRI7Mg5LIEBr"
    "TrZ6h8Q2XH3tA+LKcOsLTQfNgScWHcY/EiGqOXitvBRP9h4uQUd2hP1Kx+fpSIJOSHE6BGRN8rPsfWzOXnVTMKunPl2r7CqQioMJ"
    "FoRigs0gLgY7bfO64ij5taCpLv9FDogcYD7fssxrJNLinSO3I7wZV+sv2eIqtsP/yqxkwJEes7aowct1RKg1fTQemNrf0bEZxzIP"
    "fRc/BoA4lBOfXbayjToijesK8CsBy65S0mSzhxFKETbLPublo/5pVHvH6T5NpfNAD0PwjlFfNYI8rnyfQkXy+Tjb/DSJrT0U8Wf4"
    "UDtfJferEE9hTcP90biAgyLoBxb0c/HAbrfZN4zhYrGe8POx6R1GTK/7+OkZy3JweeGVkZEaweFZ6MlykTrod8yB4I3sM8WpQ31a"
    "iSZtSBKPA3Wacyh1CfrpiUIuyJoIZxxbzQge9mqaBKbvSwcM/Sg0J9G2EtXUiiI05ZDZcj0MbEOccdrBIikLl+DnCwnGKkLZQuKi"
    "ktC4StnjIdMAZjZkGUaH5iSPj40RYfxcW9EauhuAlkTc7FRbJKF2bbRerXxKYslqK5KsMW779+30hXGAnJxUp1TE+HNYUj6uHR//"
    "iYdrlYqBU2GwTUdB3QHKSQvB2fB5MsMt5YbPlB3+avnh02WIKhumRzLq7+O2aPEqOUV0fmZ9i0bWd7QnQ+oFJ9ySsdH6Y56zCTsX"
    "F5xPkoTbC6YwIeXxY9aaIzE4HwfCevT2xzlg8yvdHgDArEtYsJFF/RDESeAN4Fa/ti/Kr/lYGKQMMe5dID70mz7ZsAdtsJbhuVSf"
    "n5E3OQ2K1+JaDAoQWYgfn0XIocLPTUb3zgO/e3xDZI39DEugFfD5lXpGWhyQPy3LIPaCrik9Ze1sDOSk3TkbOC1kPohO8IS7I/vE"
    "rFW7UD2wwowzhSC5tztIKnvJgmmfsL/XcXTz/4gqszmHxPEUcqvaNHaUKvNs1ziGCF64hwe7lVS6Z+/diLZqY7Y5zglEvatj7LhW"
    "hRVNBWcNvlmo65osYdVZ4g9mv1YSDHvnGVLaVKsWcLQfvWz40i66DR12nkhU6RlgfoWSxFoW3XrpTxNUbRt2v4MRG71AB2vFqqMc"
    "acojbAbGfsM2qPO7IKecznLXbO4WlT9JZK7QuqR54HXOWzZ9s0zrRunTtSbs1FNOK2wmyXaLq/MMvT82VM7dNNQh6X0ql6tFTa46"
    "dSkpdBogx0Z92K99qJKgxL/6ZT2zYZdIZD4W5EhchSDcCh+OnJh+v1iY+HLw/RMrRtlucFmfMiY1hcIXdX0E2FTldD34f/V9TD5f"
    "rkuB9v4sRTrN4VZvlgtifXH5YdJP/md6ejp19wDMgDPbnM7T6ZZoa3C9YK1Qxa5Ys5nQWdReZYUJwWCzXKVigIVUmprdQ4CaTJgS"
    "R1icXQtiyEcKNzpdZHy5YiSMhUn0idASx9CWZacknBTrGdKJLlzfJJAbKEwmYaPHgMRZolhNl7i8m5WAF5z/k80wxnrpJGKQZC3l"
    "qI7cT9sNCAmyRr959fOL79/89vb7f75685636YQkxqPoMHvMCczmY0L4UfQIP+HUcRR9mT1WG34XZIMjDFIzLk+Y4CKfq0dxy2Wy"
    "8O5dii0JAbNOGLkWAN+i9nsCGn+ILnIYna829N+W1l8+x7/pZgsBKC9fp8gpio1CS1e34co6GTGPuKGTZbUNXm09K+oLDtBJ2+bu"
    "aYZLp+VZPrpbVRFN0xJHYhyjfXjpUQdwQX6QeDHfg6yBLvzJ5gg9uhf1er3DgyCuPKAiZOn2CB1Eie6jJw+dbXS9i9fZcJatRimN"
    "udZH6ykZhKxHXOXYhnSv9Z/+e3z45Gnv8EkCVtQN5SDZPZILr88XYXfrhd0sebW8qQvoxwvdYxrwyRiW/D5cj4kH+d24BCw8uz7a"
    "AlmZkiRMZ1TJuXWrkZB5IV3nY8SdFksY6skGvVHDy9erlEsTU8rthDeBJjSYPc2lkO+BQ2f2owosmtfe4+xxGCyK9uxVZkAVlySX"
    "LoGiZZjtQ/aO5/Yq9VpeNRkOqqK+mvcwoOiBRhKDlUL3sNlA9RcvcPHjh4FZgAc5cUFhjE3od3sqVnpRqSkGk3WLUkmoM1GsGf0K"
    "E5EjWIYI/dJ554vodLo8SyEWHzwJppotoBlczEXMLLLxgrEy2mPVwJWsoGNtLvi1BI6gFhMFZZTailh5GaxkOT+K2gnDqiN7qPwS"
    "baLveJV2iBmay73qu1b0bSt6OYji+9GLcD2P6HAos2+pfHVFi/PpB2SoecEYOjE+HPPFmKiAE7xyjhv5lO3pP3ysW6+K361/F86p"
    "4voNAdRa0W1fBqF7ThcL/37cN31NbUiF8Evo9DG12XC8+LyMkKolzUijKMApFd+PcSGRCIj+aLDLHVXsrmJitNUd9V70C1a1tBHu"
    "ah6K4vhEsAwthfcKzjI4Pcd4H8QEkR+xlE0SZ2sZfmjcxel4zOYNqy4z5EVLVlBDolRdUK3oBTPIKNWgRQil/qJB2Hc5hVfwsb2o"
    "a80Wu7yRDUJXDqHfAaGyfBNGcKMuYscE7gouAQd+IWH3keUV+xvpZ8x8h0JGyv7h/g2ctf4CMuxW+ip6wUGZQQGio0rYQnNKL5g1"
    "v2Mr0Q9aGnfMiqCf7zhCM15w6Ndvw58v3c9E2g8iv3oCy2JnUFBsrIYR0QZGALmcBQz04phf9cyrb+2rA/PqpRddujnKxseWjTM3"
    "z4uzuL7uYFXum8F8PSUmNRvrlqaJelhTNCIV619Fa25vC6rBsgR5SePaO9R1hw7SOjI+gzN9fmBQ7+MssKo/5HDWUihCgsrnuvxo"
    "dR08euQ72tQimYBiP4+eQl7E2dJ73KZXR8gll8HLCgdJryjbX35Jy96ZdbIY0m0T8Bv21eGePXWVTovKPeI+vGLpPJGDszJ69o8q"
    "jGLaILEaIhZFbogj5jsPU+Oo0g9tZTlRAINyKvEkYT85k8OqXos9HHbU6t1u8LX1EXsj5dC4ic81UkfwriXqG1BAmqqbItvsa3vf"
    "3Aaz4c494d0a58NcDVDF4z0uQa+sLHqT1KnxDWsCYJR6YRaZ80s69Pf0wbiYwSEV136I0LuEXWjxT/73V+JeYv6Lq4IJO5quyrP2"
    "WoIQ4tqtmEn+wA8RjtBWVOGX9Hj+GLBXIkW/F1fgmEC00JFaXfBaFXPBZTr/J2bcsM9UrYPeYsapOL7D3cdxyVrgVxT4rsZPUNOd"
    "Bp6i8trxFVW+wRUMPSo0jtYN4YH2ssxeSJLvGkOSrELj9RgjpdnD3f7Wnf6CkTYPib6yuTk9Mkr2hRb5ZUdokVFDq3xhfN8LKnJP"
    "J0qaxWev3X9WTHyujPu2T4s5lra46dgnmFcBhs4tf5M3wi4GhPVKZxdz01/B78WU441ZNRu7U486hIUQV1iLK8s50Mcrar3dyx7J"
    "M3EtGQ29NhpHU/yAXL+YqChX4bibgh+FolDUHP7Vxg/QBfVX6wtnaQ6j7bTYzkeeFTAUCST2szaRrUcKlnZaYlosLiNisVMVgTRW"
    "qgCMy2yjpre2prw7RuS8vOSN9Ha1mOVFRtyteIdm5c/5LFusy3jVYvtGoySBJbdpX/GRSsZSbjW2Wec4Q+oC8SRSAkcdGyeisFxK"
    "1BY1voYhNwFbUsehWUhtdEAkJ0N0P1Z6AnReOJ/itKD+jS6qHq+lvPMG3kIennlDEqY53/Z9QzScqMx1HBgM4FvbNfIsetrtVo2T"
    "vS5QcZvkhRGK7sa//9sHdOBj9P/8n/+XiTACkeLLL0Olg7ir5MG52kOfk+Rj9Lffm8zjPkTi2sl77ogdI9Q1y/h1smTMK+f48xw7"
    "x1mRn87ZfaQsOvLrdVkj2f0DYkcedmHNGhT0QZ3l89ICylcZL+/v6OU32SmzJr2HzgPfZCeGJ4XRmRhlCKe3tX6y4mllD1zoVddF"
    "lM2W5dYAG05h5/YAOSvoqB6yehos5XrEBieshx6favo7b+ruEoUYmxKioqNJvOsdLewwst+tj6SoHzCIQAja74tifQ5Paoz3c2ds"
    "fFz1WXEtsVjnO9qZT4RmXg201vG7FoJrmpafG8uleor9aZfdiLuj7Oc7uFkdsqxpn17ykxwi73CEHTw6kBLu+aU+J9UQAKGR2u4A"
    "DehDY+Qb9iK8MfLBDUHFGIqJGLAZ6D2Z/zIW7t1G+apcpe0NrxYA4kBhTS2YCGLXYqmzA37DjHvLNPCSDYNM+E3lg2pUj492x/+E"
    "YCtLJLz0NadRnHVOOyaS6nW2QoLSKa6XwqxEdKakNv8QEQbOSW4vbcA3IXpYi/DD3LVz8p8CaJvZq9FiNZd7Ky8uq3DxxyIBiIEa"
    "gTfmcnmhpnzIAm5ActrOjiUAILF/L8RM0YZkZjULKCETYEKTRPrIC1lG9lNnhYsACfvnv/LigR7WuFbN5hNWqObq7it/jeBz+rhN"
    "BkEG2Wwzmq7H2ZE/+Ff//PrV25/lmk/QjPxmOkVirViZmfBqJ8uW3xt+/I7rojblG4TCvdjY7Go4neYg5juiCtpLCE4Dg2201Rh8"
    "4UF3+8h/twpU7hHkJs2WjCVUa3EML0ZKjKlqBWy+xmfAVQROXYfAhDEUQuJ4Xt6+7O62AfCW5YdoTuLskbdi8Js1v6xnl5gefIVx"
    "ZCbjK5mfB+Y37Whn+KDxVWDSUJ7BngpU8tVqRdLMXQT840VfLuzttr0fhofcNIUJEu0s3nqdu0lAKfzj+Wu2g5W7ZGKx1r6sLhyN"
    "d1zL1L3GOZylKFtoYIyGUH7H9bbeZOmKIzBfI6TyMoPXuQYIgvN5Id7n7M9nul5vnWQIRLkmLv56zmELCDsZsbnTccFHDmH4KivK"
    "+PWOXvmOeWO+WSsRqOq/ximqMOymvvtsTNBz4nAl3Dbu7/MpLJLFjzip9724yJef57KMmhqPlIdtogx0+RR/3flV7qQcLjpDtov+"
    "VT6X3UddqeKVKP/Beafrzs5vwc2usnE+Kr/mQcaMKotQdAZctdR4awNxvN3tEc1OMsJYfcbojedweEi+1ZBciLUQjIHo7q/EQ5x6"
    "qT3ylQ1FlWdwLcFVYgGHaBMa5iCa/c//wfuAjzN+aaAhYKa6mXJIGTXtFndXOpVpd8LBGi9nHFR8y/B5d6ci12kicMQ9YPaG46JJ"
    "5qIS5dm6gm0E58J4uyOgKc8fd90cUFsM9mcOfg7yxjyy0wGNpgu4GnvhFBojpdjTdJwN16ccJh9tJJF7Gd/lV3db+ulYo0IgXj7O"
    "dBMrQif6lg1raeNbXyndXLjiUe/X2RvDTKs7b/gdNf9UBCm3Wru1DAts9Pz61Yuf//7u1fskei1GatU0E0RUZeP9cHBzADx1hW+a"
    "xXDyCCpA3ZU4Ro2zZ4O3hSZFR7JcdQdxQHxer0U9pqyLO9vxA23a+2ZnrHSyL7pgGGH0rjkW5ZSH8GWicLr7T49Y17rvByvUeAIY"
    "s6RJwMaTzAkewbZTofL5SS2gbdCP/WFtj71QYBDWBGYHP48VO+YdgpIGSDIfEDDMt615a9eNxbOcO++qQRtUnyMxWl7AhWUnEbbL"
    "R8IsSPArVi3yHDVj+2dABjo1Qk9j8K8G1JpgYSefHGjLO8T8OEH7d6mHgHroD/3YMe8qku7M6ARcqeMaus1XF65iJ9f1Hin7SsNP"
    "6L6C66zxLKroSAqSq7DGCBvLLL34IZ97gX3PZkHIHxwE5YJ9HiXr8SzdEC9lREIJNY3wC9Kqqqn5hA/dhc5MHN3PDKYq9Wu43hEx"
    "0UVP8vDO47b8hblw2RVTk+ZpvDvJwoFX3lZQbHJS+u6eiL7jnI2Yd4Ql2ocF1ORL3pNQYAqHhlJuYIefNrLDesYuf2SAV4+xNtvw"
    "tGxeS4ZGXWHSg9nYW3sA1JhYa8dJ6E01A1UubbapvTR9TKSNMFevvKrc/krdS05YzI/LMJSm5H7xrNtbctdIzY/DkJssF/cHzXmB"
    "ue2qSgD4yqO/AUUsDefQhiYR3yKPNuF904a+oWG0vw0/bc0nX05fXFTyX1okc/LZdu8YDwhfzWqMC/wM7ng5Ay0X24bFmhKOqRcX"
    "UwQgjD06JG3LeOOlc+WcMGM4LJEY2x80ifHn6N65YOWc0XJu0VIVz+NzDr5PDAsMHgj+OacO0N/PsMTvYekRX+AZvKgdfpPJyRc3"
    "WMFglsNFFea15RHLWEfbMHg1o8U5bMlvm6zWc7tzCETJsLVgu3EUyqIpj7wU5s5ab4Lc+hKYmhrhG3rR40oMltFitrTK1hp5UoGB"
    "GJymMDSo23EaV/HEelHW+1kpKPmM2r1PDkMpft4Ey+ozA8yP6tMoRMUgIdGhiLlezy8kXccH9Rj0SI082hLqJSalaV/XJ0yPUJ4W"
    "kwC8bkzYY7sKHZFG3R1ZmcD1lLaja09y3X/gJpy/OH8jrtwM1fUVtAFFjTXqR+/ybihZD68RmaGgY90QcoViWCldD4a/54hWtHaH"
    "08yXKuVelNtiVad46/fpATs8qSnUWCMYe5QwqWgHQ+rMXWtqwcxTZVVLOA1/6D4wJKxvWqbh5cFepQrnvHd6degBa6zaDySVrFdW"
    "9WOEcrZjqSl4sml+mkseyz1hpxFy+jcTxEk6UUrMFY1qhvuWTrcSwjTXFO9gz01aZQvFNIzQT9Vqkgke1Rjltk6ZWDi7gABxHyJi"
    "yIesW5sxLsTgWDvU0utNGBuPzrLRBYxQVQ1qf6MQiaBHnjgKGBUytlwUN+ONO8pBtryw2Cnx0qPse5KQrJyJ1LKFiX5BhDx7UTZf"
    "Hmjl1zThDXIObkLm1WnHmuJoACSC6KUmN1iyg5An+ojxk+exH0MnAuXSQlPPrucXLjLxGbG3GSMC17x0OqfRMD/FXY3AC68Bik1T"
    "GmuflBfb/SVucxOw/+pNLe9cDG8vi5vESmevtg3ijt8/iTYkNG31eeunQNcdL+jicLi8bGXBloYKERzdJw+CbbODMFFTjcV30Cg/"
    "BxpN5htZF7F2qsW7wKx2WwUX/286KXEp/DB0Jg3+knwj0ru3EN909Nk/v8LdkVR2C7aDQD1SgC3dmTsVcZFFpGUsyrqTou6+qXQL"
    "qZkDl22bFBrOUstpZ7xOcOJ1Ow9xqgVfrvTLYeJyQffpAyK/TDuXHlDsBVil+JE3JH2jVYT6sbrFAYj4LwnDUWTpanTmA1ul43xd"
    "8GrdOtWvhBovTXRGwnhSHfXEjZrtJYKhMxGRE9pLmr2cEA5cznH8vNK0463IfeyFH3uef/nHfcljTpe6Ad6q3rdwtBbzbaHsmVux"
    "YF52NEE3vLvthOD1gr3yvdAOhlx61JfK4W3Ay3KQFlamEe2jnsOQjxV+UGdMM866CfPkmu4aWaOYlrkMm1nKd0FC2ZiP1lTXNLkc"
    "V1K04ApAp7LQ3OFf1EKggC2kAmxZVmbpGPRzmKGFWbY65TSnuC1zNZrSeH7fZVufq4OYMS3JFeddJaPvicuvRs/h3vzcHHFYgoHR"
    "n2cmIUNpWEOZDWYCuYVOOh4HgVJELNE3yAZmmrLBGCvEc5axa1uYP8nU8ehoQDgl5rZv02yjm48/aUz1iIilZCLxeArmyH06/Mzk"
    "4dS+N932BulVguFIyJG+vzHLol+Y+Cml4rIV6eue95qHXgzq4WCk8iViG7g4io+TkBqiN34cQlzyIvlKV0O0IDozfY6Hye4RrQ1z"
    "clXsDszVNy7jAN8kfmfK2emyaUcWBa2IRVw7XvetF1iVrpW+YcoKXXvfd3Uo99CA+c3sabYNbO+vwto9rd2r1O411f5YxUi4dNeS"
    "ULvFpqp+chLzfhlara/p1WX46irZcYpdsRMBJ38+DELIrIEm+fCoce5oX8iIaeNSF6hJQvRqdVQD8bEeygt1Zb3BgoTX26ZDlaEE"
    "wd+kIfbeiAMGpDDlbQi3BFG6s3RKjM5lOGClLV7gmdqIPPJzEUwPpnTUkSN8hBN85B3gH28yPFJn3MDmSAKbqOXqj3JGINoXCQjB"
    "3ajJH2LiIHvGMUQtMk58Ip6THckyJFY1y1SCzhtYs3w8ntogynLVLWlc2GYplTiDRcagAisk5Gur9KjFphUSNEx+SWAvzSHNbpwc"
    "VZmPRW3TnIIuZTYJDypDWRZHhAix03CBtwnef2ZefBy+CjEGnSrh0L8kXL1fso+Ue/cWRLJoFna4n8YQijEo0oBGGHWvxTimkuxd"
    "LI7elytOABWW7ZSLN5jnr4mrrR6SxRVf9mUcS6Dfa0UgTwgETb/a+pNNyug3kVvYNBY0D/qzTaTjYx+NDEKwKRJn9JkLe8D0NoXH"
    "aL/nfgbB8VLoa/rt9IyDHdOf7iBQPVEvCQXpSEhXcSW0kH739LecWIkFNGIy2+YSla5N0pEYkBHQr26AWc2pRFWIJCkETdbo9r63"
    "Mj7o7uApPKrOKQ1xuZzmDfer3KffbeA6BAKSOOLCf/3bB4D9yFYOXIDIDxb/MAu3p1wDU9HfaQh3SZDlHJx4cdcLSRpyuJa/kEBx"
    "S3fo3lMsEc8jyGEktaJ1U8mzsORZcKZpNKXtf+0JCHtr7kyAXUrgbzlJ1WaYGmDCeom8z/QM5fClqIb5N1TCl0mdW/NCZL2RSyVE"
    "zqYaA6uNoWO/LMTCsCw8K8UDDefcv3QF8OydjkbJI7weoTkWDiBJ9NQsG7ieS+UP+r1BzQXzR9+Ft7bEdBDVUJH7lumP4p78G4d8"
    "P6pA8Bbtj+J47H30gwKxE0qtRMgiqQ9Z0zlgguKC8v/IBgD8dL+HrAqsx0nhh1EHJp7VBQQJYg9xPUpoL4NAkBzOfgojonFSY9gI"
    "+jv2lqCZagiFyne9a7HYLEb6d21erBtielUDUpWFW7aot3ZLoCW6d/cCTr5QxayP0dh9jtGE1vAKYTmOuUn9NarG4VKxAxrawk4f"
    "+xuAtK3BBxVrfmzy1rzw62FxPw60CeOEPZXayE4aC8CRBThiN63QR9bzMurTYOj4h2r6gmui+Ixk49CFue6u3h8hEiHiJuk8xbq8"
    "+j9KTNoDILE/OqBSB02luEQd7mgtNyrEo0oMYU7QNOrBaR7eqWvwbrgRu0CglnUDBFisvnOZAd5LVEte+VZK+dEEe+dGVrWAdjbd"
    "uJ7jSlN5PSSS1+hFGfN6CStCVxMmdGDjOVr402i8Sq/nzMosrA+I2Q2+erS6k1acOirQqC+Fb/G3kuHI/H0UcEL8I7ye0W3hM0L9"
    "5kidtzgAHBgn55QD02DyZ8A61s3/9ZUKtKC23nuRYxdOdrWWAH6hXlCIw+Lbn96XQX1VnILXvoUjxqepAirqgK+iO2YdSxYK29Xo"
    "yKxLe1wREUOnjKqAb9qsCos5W/+6wt0W74rthkWcyr2/6OZXiLGLdWeVV0aA4IRq4k3HSzhpGvynqsqbYvL7JvAtX4ueD+pxHhgb"
    "U2ZKnG8It+PbGwonK4ab/Md+qIfMuxOzs+gdCxkSgE5Dv8F8vtH+X6YqMJf/jA4FQU6VdejQNPw247isIEzdZJcdvhNDX0ngediP"
    "z6FcPKpQGKNQNd6WltCIIa5mNfYcKmHiGA9B7jRLpHq1M61KmA5anphmn8M2i5BYcYEprxeWfrr8E9Evko5nbkLm254TPV1cROL2"
    "aYJVf2F9SiAOv8tO80ICwbGTqLQ3izRGEnPnUu+oko4H2XgMLOFUpLR2ywWWAzmwHeJIdkToOepSXnZCQ/oDDgYs8Z7p1P0bYqHd"
    "xz/0FFzqktwt4ZzjotwiGajlQuWFRDZbDKf55ZoEia8YOA6oI30isJdBkP8C19g57r5rMq93C1MTZpeLUkUL04EPgb/3kqVLDwIi"
    "+/OlTcu/3en39C1R2M026EF4/azUMge5PMBf/waNdV+QaM6Y0kNevpSfkDcYbt+7cnDXDd5Vg7lmGBxL3/WCKd5suST9YTXyx2pI"
    "h401ffkYCrGL0chXfEvYgiah6pNEqmo0IqB/YOUrhzlqXZTiVr11WRNOOHU6dUqFLfeZX6pEtgoOVcnfsfSP0JUcj3pg0tOuJDur"
    "1W4bvLjb6T1SvS9CN9Xs8TyjBnY+Z3Mv0XCgR7rizQvcdZNY984mvAwQzhGU0wZ3LsUp5NAlwVnCFxHBWwkd3vkEzemyK5ZEiA69"
    "xN+6Fh8zwOe0NwO7FdriFscTgp0l2+p4f1iGjZfQFbiVXDTtqrlcaAnpYt7SfPzrX5LOhp84BgNcMM2H5wJSfqqF/kpP3FGjc5lL"
    "MCkyV7loyujiLO5WK2NyJ0+hUd7GFtnYIhuXK2+McH1jNrsDH0D/PEdf79E/Xt/QB0SttbaVHDVrvDX+rCM227NpK8MAt4wqGc9z"
    "c9tC8Hzwqua8opOIxG5oekSTQxz9MPOcwNnzLg397mQ5d7CU+0ra47v4dVcJ+6ChtC51V8FQ+6Y6ktuMd4JVt+hP3d837iRfqS01"
    "VTdzy26HlT6h915qi5+r5iJIrWdicNsrSZyzmtfO+FU8dV65DKjGKCBRxll6ldFkZfNovBCfXTZaqenjw2yuzi2Yla9GqY4qlrno"
    "fFFLAOMfcA054BRbt8gCZ6pf5/OxyLb9frdVTy0y2JvLtRKSPgx9dM42u/ejJ8f0WCt7jrLauuZTyFvR+aDpIkaYE2QsMAvFTryJ"
    "EaZ0kEGgpEJOKozFqCukheT/ZspywQaJiLx3Ep2buHvmwk8uw8x6dFkG+txBOvsJ/P2TKEMmDTTBz72BTxPEDgkLCSlW+NIC7oz0"
    "D0xLxAqDGcJxnjHHuyKGcDGDhDWlpTZFZF8fmMf1Hkd/wL0qn0yImiBeCXHRiFDKOz9x3kKHnUe8BR5KjkkfWm3VthBzglrIC17V"
    "9GmWzrfwtvAVbHpPjFzpwEAEVY4EDD3B26/cuT1i3OOEpveBDklg/BHUgDKKALa1igu6On+VNNWWTY5VJ1ntSKY658d6xpzwTvkV"
    "TitiIWAhz/1+jvhRDA05vZ9wZuwnj1hK+yP4eMi5ph/yl/gO71I67qgM79jOH0litu6HSJnuESJe07AIDK0Rgo/kbIqwVvRHS8g+"
    "nQavRFt7RINoS8CJlgyRNvSbxZGJN47YFJff5fY3bYCPVSoYMuof+Cz5zYpkR/xbtcSIEC3qYe74xwbrXJC/bPw1iDD8MjzYnKrb"
    "/uxIatGvGt4d+f5TtPLeQKyOzrLpEklbfHe8jCVuCAu4+QBX0BAFZ5YubzZH9bb5VGjYVMyHmVueirPrEiZyJ9G0ibWbUOtMXdAT"
    "TXVozH7444Jz9giYCZsO38ZLRaQlVSskgYaB+2NtZG0IHXf1a6wdl37cAjOxR15iWxtzndPjsllOPV7MDfAanKoJWO2SyBrQ2Ksh"
    "V7ghv+rnSDBOjy09MAXCyzy0p6nxEmld3AgCJwJ5L5nyKslWvb5zbtcdWjq1x++FCahxTSdWJuXC04OawNLZaKcFdQWetwKnuSgb"
    "pM8ulaGfjHbqXdo8gxagymg7rTbWOUob/1ZPHcDW4nD2UQNxZGqijXxJG9fTUFcvQABNJkwMetEIZyPBfhHcyn4knMhv7oa8Mulz"
    "ZRUIhvr4PnBstbWE+2kyafOVvmLSBkMS/1ebvhlFoDVRtoy/kUTG97vnC3obalPyuUh9IkkG3k2mgd3r9zPVkrdXSPKqntZntOpY"
    "1OdmWJ77Sg4OpIvvtaRr3vtrfj+oCp/ncte+S9qcub6d/7/svelyG0mSNfqfT5GS3bZGtkAUAErValCLaSlVlQ1rMal6espotJok"
    "FiJFbEQCIHB19Rz3Pb5H+O6L3TjuHmtGJkBJ1VPzTY9Nl4hcImP18HA/fjzAqt6bYvub0qY7iZXgilO2PqC+55NmMkUWZCXfJxcX"
    "ZULYe7r7+VCMqCB9gXIoN62pxLOXm6con3JKRo2bGmOmu+8U84lZ8ocEOVTtKVKSt6/QgjDY0ZHFjuqHefeYe0jRQ43/AQrQrKsA"
    "ElglGQTvh/NEw+s/brXEo0mmzQk7vGwTjyU+iZzphUTLa3pGhqoR1IMqVVyYkdAOyE9AE6puoHXrS38HKLhHBtKTZRkYVOcmXp2b"
    "WHWCVxfxVxflV8sS9rMlp8cEKZxgWpGymsQLA84SgUoRECQuoQ9DVAJ6VfbpsyJMSoOx3bP3Rug1ROaSPV8dp0W/YAizFKUO1QVD"
    "j5fMqmN8Cj/8/Muv/hGdrP8StjEnUDKKa+APP4QDGGeLVebU9XODa7Og50yAxIQsUJrQFQPd9WVg5+h45QDEhoyFDaP8N1k/W5k4"
    "PwewHJjDLdqLC3q5e8VEvZEYGIFGLz1o9OkXjkVRT8z+2NEqxUz9TWpAYBZ2g449iPjhWqUVR5CJHFO6FxHunz4oR+mnQ7bvVUlr"
    "1WwdZVO1Gfe3U6K39uJzZpXBOf3dVLOJeSE6s3h8Tvi1xfiV491Q36YSS6bmEXwq3y8NkhmVfCAXCDaGahyjNBKGow0/3gkf75Qe"
    "L4PNAijyKIJFHoVg5AUpKHaA1Qy4cS/FOxy2G+Ji8WMZrFQi3JJ2bLIrT1MNzYxD0kfI5kq8iDkIVsBhz7EKtVtfsxgm2liTtomO"
    "Z/ieVzO6DXQLfQzPIT6kwXJPh7ul2q9KB0It4uDvLMXmjH9xBjrYuPw1YAf9F3/ULTbeG3sPFj/+JZJ2lnrETRM1WktWViouZeKp"
    "r4k4s/oZ6g2tVujJ8Quz0C2CCWGjvd4Oxb9cutT4kGx7Cc35XQ9TkmjQevJN4H/xv180Mp0aIUEsvcQGtbsendrwMa7ZDe0KZl56"
    "iPmF32LKtUpyg74dm8IkqfaA6EeVKHp++64w+imZDfFqFY5+6uDop1Ec/X4YvRoqJW+HnNC3VZbbdM2btbJdG1l/2Ft2fyhD9qcC"
    "2Z8Csj/1Yu60zlCm6Da6Tpx4rNDuISTfY29SzyWuoaBWOp+6kAdjsbkc9ufTIUdvsebVAIGaPsyKfSiDuk55AL75929+VPvBT69f"
    "p+65+Ho2N/HPpPeLuSdAY1k7z+eYefwNGaXRIc+39CCQ2ov+Rh5EZw8mZg/Vccgo+W+WiVPpmPYXRSv+dDv7Zb4IdTmJadR53Ib5"
    "pMG2ga9iZIb57AXzUIM07S8uJvhTItGd85O+bbQCGFidIxwBi09teCAPsQBlDJWdEvGNAunX++qFK3rE7AuaSZGsPD0Pg6MpfwhF"
    "joDRAY4cDnyH303t1uRr4NDojxz8rqjZOq06o1ycTVQm438O5rP5svhPqalmtMpNWewgXRSn9ntMsD3Kl8Wq6dbQhij+WbeUrUGG"
    "XVDtEa5RqHDiR/pDIH2A05DoR/oK+U5gvG55of7z25eCa36qO7uZcEsi9uq3t97U6hAqledcoFtu2y7ugaHJx+p9NZLbjosPv+UU"
    "TwAT8+1d6c2lfnPnvTmWN5f8pv/9S9R0C2DAts0uiEsAXHa4smMcgw9cuXXVce4AFhlst5/TeSL4iFpawyumXLMbiyqJxH7pvBC8"
    "rO5bK43YZS9BD385xu6qBrlNnnUCHeIQe9zRULum2i/xIs28ZtJttZwZ4x+yiKPOVfEdryxMa/gTaTuP1QkP3Foep41HE0ZV+geQ"
    "XOZ0rGnvtXq3YhoxNsWY2QgQJdiRmqEu6S87MXd2ADiYcuyUo63+mRTDtEU1EIzbUQC0l5ViZAR/PS9KS+pymc1UnxY9Dd9rHYXA"
    "ZfMu+30MP51bDBaz9jTCpY6jey9spKx6yrBKIehqS1wvKLGS1pM96252m+1YB2e3lluW6Mgoy5odbG21dWGYEx902HchEOqmFpn0"
    "NYjhyTzlpGJMlovqlzouT2dJzRZunPLKOodiPb/gkCymD6bDXJNMvnKzE9y8iEXn7Ny67WTZk/RY3qR06HekB0kCLT74fskaYArT"
    "MoSEGD289QrbdhwpxvfjFNYMetwSF5kltQJAtljy75ABa4A8X2qs/oL/QEnWQoclTpztOmqbx2lVs+aEX0HCF83+xvlfOA32u3j5"
    "BNDlojhr9LNk45An8ZE8uHac3Eae42vVXyEmn0Lpgo3G+Uo1YiU06o1VQAy28onBzNDRJqVnJd1tYhS+gme8m1b0n+awCxjWYmCu"
    "hQFzLchUTMRjcVDXwoC6FgbUFcF473Y0bsBrqc0SrzLLWhnfvdtp1qrtVv+lrhGEjS8SuA1pn2KwsQUm1aIqE6Ad452ZRFsZrQ+6"
    "d6r41spJ0vECXtQbzuZUb0M0/XdESnt5y8mWsGunUf62eGzgHllGELZQmO0XIHXC42DBUSc0agUG0d/VSYpPlguFlQSONTNc3hsB"
    "g7xzR634xGELGNfYUSdgYhccRvqK4KrwICJ7zUjJ3mH8T/NKXpqAWrG0w1DO7Dh4tLThBDm9Li+15gSLeag1yVynhbdl3xEN+pbY"
    "FRe0Nndt+fsJ6aPqb1EVF3o0FlvO48lKJ3+ysQj7e6E7/MhLQ+DN5l1bpu6uE5un27ZMym2nYgaWtFgy10jFqqfYQG9zi60/eRe7"
    "im1OTYlL4nGkfh2cSqvvMMlkel0KV543lS6bRIPohNp99JDRxGxqdOBmMp1FBvfzepZ5qP01qv0L0QUpG/MzVbmUK7g5NZv1dJZy"
    "JTchqctkuGF+v+6jrxl/j4U7RcdNZxHeFvW8DcQwwklKsel35TDmpeKdbg2pKutbiOP4So0UE/uZ7Dl0CxEe6s4FRDDVCred76i9"
    "ODzDrfvXw1UlwZu8ahjezqMgzPNrTYjCeRoER63mNVEcWUwzX8FAnOovn6tPqI65EM9lGsnPc8lWoUs1JFwf9XcsG8oldktd7OWe"
    "/LKX1z42taxHUmnXhKG73hLHJzpX/SA+VWcQDCTj/Loc0Sg9NFOzcbYTSMP1lgf9egdgw/WWFV/9i75wTHQL+hd0vYtYCN/M6CQz"
    "o6fMSDJe3spV/D2uUkA0MuQpnpT1P4toQWjc+4s6NcbZG9tUSJNtADNeg1yAkOHaCeFHv5mHJn75ekzNIlGiBtPmfarnzft0X0pW"
    "Oy8CrLS/snHsrXMZOum3xZAgSGA74WlbUZJbFUXG4IOXrfka3sRKIuHML9OOXvU+3aQixGVgfDy8ux55gUVznTHvYwlERkgtoDvI"
    "sqpBZCVwnWCpw+Ag00lXBLlUA40/kMiM/oo4N+kzMOQ0cE7B07TnaTP7+7QqFoTtl+HJwVTghj9/g4+rUtVfeoj8L97439KlBim9"
    "qap0r9rXuhROdiqfeJsrWnRwbcsCaUThZ18lDV1seJxCiA9R+znetRF2AFygGoZok9Tx2kUeDjAoF7Hwcz9QHFNvOBlZYw5gdgRW"
    "hpOCfJ8G/rEc+sUxkrwXtQEZ4w8j3TMJ9SxpUh6SQnyUaYTN4cuEEd4llHAtMQ83Tjzhhli6w4BCN6LQCSl0YwrvHFSoe0h9wodT"
    "0RtQMdQP+66+wJglz1Ilk2y7O604iWpSYf98IOU7p4OiIrRMPhw5G+gDs+GRXlpGaXMMLzi+rE5zpkyQonUXOvCs6EcC8Inp4Kkg"
    "AACNXBl4evjo7Xhnc4lerq/egIfheSK8D/519hebLt/1dG9jdahfS6U6qw/p1Ld1jmCxLYnDskqyfUC5jfvy2P3U24OtdZespJw3"
    "A5SRlO+LFpqx4ibBsjWWfSZRZzdVU8Qh1BbjsGI44IR6MluVRvUel2EZY6jGaqSeJ/e10Vmt+xnn4SOr/H0QHMFtV2oPEqNSRrdp"
    "XhS50I76wuYXCaRmt1heVDm/HCN84O4KhFeN7wsFl/1fjuPLLyrqBStKPi+Si3AMJNOhMLBOg4IM6GTj8+sYWtcm53bL4AGZOIlh"
    "QKaoeiIoLimQkw0j21+vUh0m77oFAGkpJvPFsEgGpraZX4xpEkPztKMgbZrgdq4HUz1wRi3Y6nPOoxeU5rsWHJ/MjOhaje/NON7O"
    "VzI9L8r7p2TvuneP3kfIzxD5BcDf+US7coM98IVDbIsZqsd7PnOWD++UNn0Qp7ijJNDBLNJenvmiacOy2q3HcNeI94bykOisMeLR"
    "cFgNbMSW+FSFNUCGaJAvoBtSiuOlhI0JLYH3Ub8s4GUIFwo+Mo4sC10fPe1ludx5VZPv++VRujbVfEwy6XYHhmAAS9P//b9SKkA/"
    "avhsyxRQWv1gUETRCsZWFfyasvwJ6xqN2ndDCkQL9D3ZZmQKIA+UmQlQyjVi2eZ4E5yAwWj6M8eSxweccQFO036B0nYQMrNhL9qs"
    "JsXYmDLM7QgzSTHmbz4OdvyCLQr0BbF0ituHSaIdQ65f18R2Ymix1708u2TARNlmVzoSz+msYRdj6WNmc9FkqlEH1lzbGCu8WKcV"
    "pXKSwIhFm7zuTnfNqbu29CUgI1M/jMC2fTKvabijJxZd1hPVv6rDqR74UXZVhFluHIN7saVTodQNI1h0yeiD0tKmtbLL4zt+XFoQ"
    "PH4a+Srpimaq78xfHD5Cl55AyaJGW4vWvFmysUWK/3gU+1yBUVTlOY4lGmHm5SrGSo3xF3HV0M77+03T8+Xy7rZpn4XBCoLl0v7d"
    "1x2Eq9RFek2YXqILuqPmS62Azvvlvgp7ypVa0hmILi0JmydIVEHa8Ji5KtUN+mzwhTpvEpefml2x1OfM3WSydQYboNY1QC9utRgh"
    "jc0Y9TZb9fzyiAiKxD/n/fQQq2FuQ9ohkuxSyXuh0gl0srrtKpT21Mg6cR8T6MgG8s8R6LKFRUXvXYTq7yFSv7xA3StOP02Y/leI"
    "0t9RkIbCwReipGzwlIlIy7JlgOj+K9d6KBxYQ4aAYQ4xPq7x1eeUKtQBK9FBbTWfS/GUxCxcTmAqfqPm2KABCFiFidjmORBZkLN0"
    "cMGvnhlqui6IIfcW2eb4iOYXp495xBsKDZPQQq6w8HGTwqOYwVDXrNC59ceBsbUcZU0+wFD101Yoa6FL5rPRcLkcDl7RIdTTJu9p"
    "YRwTNst+vWe+1jFv6C/mmwpqnRgio28QGf0qJEbfIDH6cSRGUk2204fLvV/lbvBAHMXSRXEU/QiM4y5AjupvMt1PpGDtvvURHBQk"
    "uwnfKC879DsW6980A9AHg0RGUBOZbXhWMdM5A745D6B69St6yaydbvXaCdaRQRmqo5jkEc7CPbyVfG8Wl9pRCgqm1jfDrXbBB1RV"
    "itqHze6PLC+Gts7bgU/dvMWhFoCtRH0Q50fKD+K9X4Ib/tlaEfyCioWSLJQf3th1POQzLUfO9aS6NSVjijBMqqaUz5i2Co5BQjMN"
    "Zn6GZScwaDTCoXgwHGXrCaCcM4bmD2wPlI0Dwu69UoIr7GkB6DMjzHxEgYuSFDYjmhZSoGzbdd80Tbpzm58HZh8u6Ha+ngwgK1XV"
    "PGZXjm1iGwJzKNYRIza1bd4JTqjpSAcpiv5cF2u1Q5ipSGaJW9Wxkru3VyppKUd+om/jiCqehFAY7Uwut2ey06njHaZJGoiwZYQq"
    "Hc7KpNHz2S9Md0ImI1+G/whHeMko4NGjQNkUsir3eku4YMiK20zec1SS90R/UnhyBEcA7wGOvEUM1HtINe/ezdmc2W+ehDe+y9MY"
    "NfFMNYVPMPEWUvWUUorvmS4JrSlarabsuuoPKTTmmhkv2E1cpeOuBWgwY4/eeOGnlVzbtJLjhdKAqbgo1/UYO4a6Tdo5We9RmFXL"
    "x9xqU1ZUI+dn6NFnfhLoT1HPaSeeRTbguh6QDWjtAZpUKfHtCsU/kWgUo4Tt22r/6w8MY31gGH/mgUHOC+5x4Q6nhbFzWhjzaaHm"
    "sDB2DgvjXfD0f/lZgSYtnRaePS3ZXECAjgdSn5PQ9Qaofb7nWqyDTzj7xiib5pDqtfuG6CAc4emf5fV2PqZ8LrQ3sLJP9gLHR0KM"
    "e4EnR2nqaaT1RlRRYmO9kAVsW4VQYQfG3FYyadTux/PRajjjWs3U5bQXaRQRtrvhHdbqEdAWgAtB/Ez5qlkuCnENkTCKU+5aHeRE"
    "9Ap+yXlRLuxWb67Gu+R7bkQhLKtnabS4AxS2GKOrxEC1K61xZHXmmOCoUTAOPG6TwAcFaQl3LCFPtHRB+InTFz5Qi0FGeVtdng9B"
    "luArEhx8u07cXHfdgIK4iBB5T7kOtMCnapI4p3DYLrPOGSnloEPHBsD/1LKaftB9SNalGNa8SohwCrRg/ew589zjx2nhOXGY5rwj"
    "aomIDfI9q6V2/6CjjYRlDBJh2lHNpvhPzXv1IOlUYPScXdXZUVVRJY+fXQdkX8CJwZB7giKll1iPdU7OUnKnz2dlg8FI9TotaHHo"
    "WfcneFWK4Bp7ZRNKdXU5WYeO46XwnRs6K491IC27Sd9G4wC7NuCwmbytjAfsluMSbcmvorGJXsmvKmMUK0p2xopg6vXKlM0ayw8H"
    "A+/RrRFPXSQpkUELqVNVUVbKnIzXVML5RYXVBLLnrQYzv42CmV9pMPOrToWIkK+16wSEIx6KNuPIz6AaSytJOBTttFrdo5aWFUfS"
    "nDiNZbtKm8v6JLzw4VKp8nmK1QYBNr5SEuW343yCcGQqKZo6KMxLKI8u5gvwoK/Rj2tW59ekzq+NNl+WpGhOuaHeLNvQDFPFPsN8"
    "fp6syV3EfGlrKGWvOnTVsqitYb56q5+9tVefYCHxsxFmtTBQTCt+MpQbFvRnJOTdodwQtMft3Y3pXNM5wMdu0tOI122ffJeZfU4l"
    "EmxbXdgn3HmtROkF40ZL63ejhRo46ur8dPJ8pa+Oog6yHCZw3UfEzqs9bjAx/j+lycFkdeq11If9doT7lxrooH7pWZNEVXXXNZ1A"
    "5QduXqS6GtexriAN0lA+OhSS3JUh0tMHlq+RQAnzVFoYt7Je0wTiRtWf9OwiqjmAOgsjui40waC3NLAgmrwCLtJgosMGOivPeGTb"
    "lt7huIFO3eyr7xbuhnvSDWSNMSXX7fjuN1iToBVlPbHPsQTnRS851yYbJEpUB9cmTYKePWUL6qRHWlaTfRi5/p18VB11aEkee7rY"
    "t3WFUpe8wpdwm7lSjIBp3J+z5VebrjtpiLO2IJBPfz5dZH0QG8DAK5oOdbPAiAD+QR1tUmk5DS3XEwDDlvPFAhqMbj8UI3U0ZEa3"
    "MrMsuVuAHD6yOOHMQV3BSm3ITDKDIZpkV8mvP/39x29/++XtN9+kmsMNrEpssNXFkX2aGN9MHmttGrSUJ4YHRdXI0r0B3PyOIs5t"
    "qs98NgwuqQr9I5tcm9+DbHkdPIJL3jPTfOD9VufNkXeB2o+cnwv/0ptJ5lKYvGOvlr3wSz7buRQnM8qjZfd1Jy+QFiQuDbA7LdTY"
    "DKuYaRw6YMNUFyWqCyB0fy5CQDmPqznVmrvE3+rh3qBOc35bCzdPKUE5tGaljRN0lL/C5AcGoamTm5Nl4cg5tGYrXS2eV1EYugXZ"
    "OVhAsqc7RakZ5trQNUficq5b2vJ6i0rSY9NgITAPIjEPhbxr3i4HKG6wxxrm7YoJnbDve8PXpdHbD5LvDVmXxmkfazj794alzX28"
    "E3scSOd26+Gji9OKEMN7cwq4nSvdrohGsXqptvX3jhP1wsqm2bbfpOsdj3WJ20hfcJrmJMh2sms3E36uY9rkPtdxngOA7qI6c896"
    "kcdoIJ2UDW/VaXgYO45o8tnRl+YTjKkEuqoUweTTK7npRFVlfGLsyiAhziSj20d62Hs/MSnfgBL7Pp4dKC9nB8o5O5D6VF7ODuTo"
    "A3S+pt07jTZtSPMsTAo0nEx+QJCnGlrzXfKkN3Ue+apgynguJifICj0X4Twr68Qr0YepMhbUX36qY58KQpekWobuXP8uE56bMLko"
    "6XkYKzfcXnH+zFwYisWogHG+uszOHwJ4oAbpW+8CRQU0k5fhxe7FqV6UDfT4t2AkUv97CYt546164lv1v5fCaxusrMl6mrl1abe6"
    "f4NH3akH810+/qt3lVk0cKfTeRje6V44m9S3pO3AQrSeTXJQVyjNB1vBhoygDPamdOFqNSLjdnKzVuq7OtGmrSAWOKukBA0yAIDh"
    "9K+pzTCUE8kXtxUNJdee2rfG88mgaEGH+DWV8nnkaITUkyEtklImuD1P9eNiHXvuEpTxrWbSfUQpNVpBUHMfm17pzDJLD8lrgHc5"
    "jYFJPohTgE5XiHOu0+J7Nu8BfimlZzodDl7cZjtcek5HjHaY0Gu60EE+yLSEdCXNZByys5KVcLrgvMlBCbNVmeF7qklx19P/iNHi"
    "Ovd/3XP/rPr+IT0Yio6JbkokV2UVOXyCRgp7LlokpLo5nf6oDXKlkVtDCtVdrpupGBcQpDIhZgLTnfYKJwm2S2unMWDB6GRb4c4z"
    "G8FJ29kCHmpssDNn7SeJ/y519cxf1JQ/xmcHpK/JQgZzFh1eROfvA1pajLOB0iHp6AEAK2l0xq1Brih+AMr11TIrCs2mZTXAYN0D"
    "1PKKZ2WwZKbViUg6Qho/FcJ4XQgzxvPoeQEGlK7Zv47XpSfhgZfR+0o/FREi8SW1mn8zIM1kOFg1aKlG1xRxqdXNfWDofshn1Y9w"
    "jgvtyQ332PlyQAeaipVJh/qq235RdID1dusmzEg1upc6d7wb7iGV/iJrlfQzZ7CrA4+3iSxYdj67K/WokhdL1rqeAwH3jax7/65f"
    "Q2bMwkjTA/ovGNuDJ3nWQE4/0SNPr9i/KZuBPBT0A48QU/1x7mG+AM1lwpoLRsz7bc8R8jBUmUlasSEm9L77SJ5GU1Lo7Bls8cod"
    "i1d1Rg377O3hWTacPBuUPNGZJ+/ZKkazQ89F6pz3FRZ98xBUXZ8jgdcRC/84Hw34Hmg1BQ99LKfRM8oRBOh8of6WvLxA2JFITnX0"
    "2vKHZDpU4hHZyjl1L4vfVmmlfauXJ+WtaeJNJRCBuI/QEdWkAFXvRXCv5HeBL+VW6DDHwprZFg7MdnQa5DaXzYf9K1AQHU9Ap8Nf"
    "2+prz9TXUv6iXMPcAA0P1Wanrz1TtUm5Rjt3cpfIP7fIhrYklpfTMsHnzr0bZQfdIu/9UtTrKAvoznkipF45mAq0TAbq7ISGm3NP"
    "16uXzxsNp6fTgMKIxiOl6gRmY0vKOqOUeJNsNWwQxSe4XS7VLFiWWsekIK53DwwdUH6Cy/tpQkrZa6gmMG4DPUd/7aMbbPhUIqq5"
    "3PJbh0qEqEFKBISueu1kFftAzQnko2ki3zCaXgUtVMgtUrJ96CyVlUmKY+pOYLs4aEN8ESpG/p5iMwXa7UvHPz4jm5SFy4fAJ0rI"
    "SsZvre0VMMAeBfA63jz5Sz9/7xoP9CeboGIiFN7JI/cz8OGTUJSobJs7xW6nLJCprpTZ2AjyKFArQOGMSAUWuzs3wg9rgLJb/qqz"
    "WZtYUdG9K7rKx0utdJo5ts+iOJ/MzSrw3qbdTJBZ8Yk9sEbHJCvEF6H+cI/lR1Vh2jrTwXpl7coUqSF3YVSX3Slfnfp5MOlLCFoG"
    "DYaAsegAkAyQiR1tbcjm10F0mi7GQV/YLQ7HIrPTNawmElhw8EzUH25EafcRJyCt6EV1gqeMBH+tf0x1doQso9CmAqqGpnPY0DZM"
    "Hjz6fqpNCF8lTnVDEaQLo9nbFZmnanXs1mpJc1Od3miSdSocyWosfhzy8YtzUmaxIZ4RVC8IxFEiJ1+FcUDFqjAoPDndKZnFWDs6"
    "JMLxwB4BKXy9iEBq1Ovv+G3pMJKhYa9pTpVGeBxL796PbUplYb/7hK7FOk2YPaskp6YPaoTng1KqGE4SE5wTgvwwpdQdOnlY6cbl"
    "tooqhs2ZTfhynsYpYkKDZxCF1NFBSB0dgxREMnV0IFNHxzF9iCOOyGrrWkcbl0wZa22yjUtmlE11IrQoImmgm2KTgGlaJuOUcfOg"
    "xBw0ls+R6eHFOEzZypiNEQm5LvaSomkAX21SyITLDTNGc5VvQCIVDui6kPSWmyKmIIl/QGdM5dIpWYRSVL9OYyIu8PI4SWcCP4/p"
    "ObfpazGHummbapw9Xrdt/Hf3OYDSmEPLApYcKbdmCxVzRjvXN4WTuaEyl1EklVGYychkbZGkLZAVJ16SmA1l/ZYM9N7WClL1WZKV"
    "PbvhJibOKs+vcxM6IPgpwNCQ7Bs/eBg7fO2ZXKO+7fhbPDHr6IoMB/hQNE+MkzonSN+jvT2RNDHJnv/THmADRcgL9niHY7Mkfk9K"
    "60yOE28esNsNj6jWvkCUiPq79YKzP7MTBo7DD4kSrC+aAgChBJjsnY1k29EgV4NbrLR0OQuuTxIM3yxnh02osPN+i+2Ke4GzDhBG"
    "ICt9eNC4wvjholawPaBkD/4SadVdTGgE8OU6e4a0wIKUD4R80qRNzgeniXYtkNS35gxrz/iG8AIV4AZt53jYTv6//zfptpMRA0G8"
    "9AOj+fLICZVwNBOEGmeLiUSWcYCAjY2eL+nHRO3j6A7C0iBaxCkMfAce+RIrPGOK3yPVxMVMCKbFAF58Cqai5WvGBK2hSYezNnuq"
    "dBIyrfkiBcKRh+sXfdfouhIJKmQ9rJszI5jRqHpA/OTFxEYkQuSYb85nbn5IpY8ji6tjay/mOfUVK2qtI4/WiwYjmxTzRA1F/5pB"
    "1OSa6zm5rhmAoxq8XDOa4zbb2XJ0/GoZ2qIJDMFEhhsIT5QObiXveGRh3HJRKdQv0qZyiafJLaUQoRP0epG8X5PaLXMjn5VqZfAm"
    "M4oqsWRQyMRkAU6tw2RAzB/ej/nDTWrLA73b/Hw0QRNv07H3XU99uQD204NEBI0tgyfeLSRDswcwkrFmSDkOCuSaHRoQjpsc5BTx"
    "ReN8ObAhoUce2VghayxfLodX6wktDYOzz5ccTtqwSKjJUJ0Nh9usb4Jqhc0zX31D4FZn71fXfij0YeHH9fRyuGzlxRv4QYac0MnD"
    "q0qzv6fkOFKenKzkYJ48Z0annmzxcrmZLH8imxbefQAlskluextyQ/ctCpfseyj1bTmtD2wKlt2ajUzXnpHpuuy3tUzJ1l8b283Y"
    "enbrjiaPi85AK7LXCGfRUOWI1lgQYutyqGqpRkA9kBk6XFXUW4yVK7MdWagmCsPGluwIJCPBZN6/bspw56vCrRQibmWrVMezhB7J"
    "ChthbEQfIGkQTgRqZEk5Gt46UnCJgBftdSywYUgVDAxTCRpa65KryDGteHKnuM6BtDSMbCLyiJ2iFeQwwi3qjsjyDjffm0KSQBu1"
    "T2kwIAoOlVbEGjt2ZPXGDVbvzXe5a57myxXEuCji2NDj4s0H9Cs8qpUiQJvJOI8lXfJPifjEcfcUf6ji6Q+XtbWEWQJ76wC5JMgu"
    "Q8pFKRhzSWci/rxp5DjHDWZlLbGpgLDlqXohdQaCxN5NMzlHkeP8Iq32wIihpk/H6+OMT8ay0DM+SdOvC9Go16o/ks2wv1LdoN6a"
    "F3aaHoUGAUbVmGNfOBXYqouz3qLtH0dcqilSORhhqRV5mtunyWi9JFQmbHE2Bh/zXenrWBey9KbRI+TyBumShFW900xOwJneVYfI"
    "kC09GPDljR5x/ss3DCxMJpmFySSzqMokQ6kPeZ8iq8AC3o7BwrEKyJSJHODvFfUxEqMFnWyOE1NqMxlRAwY3/vPY0fngb3N1Loy4"
    "13gxunyDy7RVKjVKOKIXlnF4dGMYhwXuKHc7zl2w0dexA6E6IgvBkpVKQOGRX2F5wnO1+bYJ5ykyTURxoHSKIuPEUE2BYZfm6bDD"
    "R8xhN26gIBwDXrR2B983SAxe3nF9yOiVIZePpSwHeCL2qnu062Vj1BZpb+Gxaqg3sdF8MoEsNjytLrEanm4EGdD8HYb2PFiilS46"
    "hEZJ6ofmxojYotkZFvVkDYTKndfCYzE12lF5GFsczhpdEA3H+QL+x8GCxMQD+mOwMKTK6hqzKkdzHCz4QdyvXy7BUly46XQj9Jjk"
    "RuRVU7A1R8lCXgQFm3Pwu3OYFc32Scx8VYxz4pF2Jgm5HB+R4xIUZO7Hd/FPezYdKpEN5A/1euYs6cBl8fd0mciXHl4F3XiNH+8c"
    "/GzFrgxkBndrvhz22Rwyk8x8fAwrEP078cGQTcfDol1LRc8/PgJzpM+Q3WTqUhzDU6Q0IIw9R8XrL2VLIUSidMaBMkPPqGqSszS6"
    "be2KqvkegWB2TtJa/+muKPlIvbmxK+xy6bTbtXB27oZf/bmy06ZCYrvr2mj4EsRH9eQbpeii4UplCZpunjL29v68oOeaYg1n56hS"
    "Y3AxZEce5xJYwhRx7ahCtePuI5wL/lHddxJEunKgKxCGW7kd21cnlqI9nkDLhUrBdUuH3noBsQrIPNiAzxR+SHvn391pTjJ1t/zh"
    "lSERWxlisZVNBrfa1bDQu3DvlW7dKgjmVb0chqfaSRg7X8n0u7aM/TKZUgydX9bHcrRHRnT1GOSv6O+ety0HCbpY7WtzbtMX5Mhs"
    "xzaPId+hP54kJ1/Ln1hUbatl49ynp26jgQfEZ/7z9wB/dx63ReEeSb40nS4NhAOnTh3Uq756LdvbgnbWofeZhn7tAX0g8kk/55Wk"
    "VIO7TY2v/Oy0HqsXdfm1KzujGpqvhp8rR6YEK9RfnFYyp/ac5qerf6M2/zTxfzfuG+F4v2kFZVMiyNSACj027bbVeQcqPOrrRS80"
    "9DW13Yt+uxtF05bFzCai3+j4QnHCNiDmidbMQ+P+uZAHAuHv+l8b+eyMoGPTrToUTHfqP5dXv05B+VKKo7pnOsOMYsBlYbJ/azFB"
    "KBL+BAdlfmXGtGlgsHieLCxaZqs6zLeereVhlN5E7NzFa+yOh5hXpCYc5REXCNz6kt+3lMC4hjbF8cKqDgWoDA1Nq2hUbCvx9APn"
    "6ajOGCNWcb+49b4YJVpxvrj1vliZDHQw4ASgxzxPBgNODnrMMybw16qH6ZGoP1YwsZQN1CBk1AyoS5yFEonfWqYfK4ED3nnMxQ7l"
    "dDPdMmgmneHx16kmy4aYaDxsl4VY3Zd5bjXM9pp6Cf3s5UP033v8plaB61ZQ4SOoOWVck+kKmDVZFcTnsuBMJgHbr5ZRWluXPqJG"
    "Fze8EXeljfB9qjJd4D3FenbdqmuZO3Iv6A06rq1n8HH0RJ7xMB/9XqH25SPVRmsshN9h8gKNJd7UzhkTn48tOBgP5g6qos5yZhzT"
    "VhQamLzRZBVxroqPlR71F4Zk2/IIl/bRe14tlVh8EdCddYjv7ISMJVaWS0QKvwB8SDd2FmJ3EnvzjB1ZI52/l9h18qfRGaZH/pom"
    "m3hXoYMiu5wMVdsRGERWAUTLHzlgJ8NyRqUCE8ebRiv5CS5yNYuWCx2Cxuk9Ot2kP019H4b2sDFPmbOH40iFfZYNxpe0HY/I09bT"
    "L1FSdVtU55EqXjhH1bQgH8hcHb3Hw6W/KY+JG8ruL/7Wa8GXwHqpZ8WUhakMO9S5/ldtBscd+cM7HPtJWauQPXuxQcJHDOm9cytC"
    "In8H061HwNqfLynt0Wo+L0PiBzl0IpDMUvMKSQckkeiAyHOzDXsam0dd7KUOu9HrS59ljVY7nEXj72od6XiLfd/WK/48gQGmY+Iv"
    "EeCD53R8j6dkau/VbCDOTopPJ3NBMzmrOHL2w2xg2wMoXopdZQ6wPtIsvKU4iKX+qy85wI7NjWdc7NsKvVx2LlapDClMv09YbAlJ"
    "8S5b7CsR/1cU6jvFO5ykgH84Xph+vuxPypm0Lq/EnK5UtRKjFIY0m6nvrYvaA/gSQP+3opEtgdh/G6Oc6vf5MVoE/T4/Vq0l+XoQ"
    "9r9+v5kIi57umyhKjf2MpBQ9I89j1Q4jjQvPvfa0XEF8RWdDJcMovFkdDa9cNPs1lD/VnZ6R5jpN63OpX15Zow3b2KRy/rhX4Yam"
    "8wIGV7Z3yfBHBhvquG/rUdcCW7GuDz37JBLxe0h9CERVOjtFavSoHdanVB3eRGTzKXoeMIQart2lOgionwnhyzxC9q26dCwIajk0"
    "ZsksW5JN3MKxDbi6GK40XrvMyKz6xj08mKNB0B6Ayh8kZy2C0jS50RQDroTRWQttQ3ziXxzYeTntCW+cTAoiZnUPOwwTPLl5L7Gr"
    "ToZqD8XBOMypRn3mYmjwP53gRAPbyw3NizOMwFNVXTApvwtHM0HmQT4xyrogPki9ICTokxii7SnxGcKrCDsgk0294r5h+qndTX1G"
    "1V7kY8G3fGA5nP0c5tku2RlzClQES1zev46k3Pz9Rd11W6dF5xL91Oj8euT8x806v25fmONArayEMGS5eI/H0zuKVRkOzTeeJg8e"
    "5IOuf98qeCZb3Ndq/9EIIXfvORVk1tWcjTthOZfD3Zz2rGzFuLBLTE5VEi9W1b0EWzKhMKwNxEy5uXES60NepU2X3PjD7LpMNLj3"
    "ePcFjnhUg1z7UtdpDQXa+UapPBvO6A1NkRx+RlOkXOlrti/TJx/Q5Wo2Q+BHN7pTNhXErxsc+Hgq0+ENh0KejfQTdmheD/LzmZm/"
    "H6hTEedfzWxsZj+Zmzax6b+pnP/hGuCANj2vNzWMk87BmlfLRi+XTXy9QAJ9fXiTTH2A/exGeCC9k2ctI+LHyOTGGZSmjGgL4SnU"
    "PhkmiP3HeGeOoxTLhWSxSu7PZ0HGWPVgA/2xXJJZUT1AQGEOhTw0Syx38ws3u9pZS1JaNgnaxeddwSgLY4DJHIszcZhmFQdXXvTM"
    "qhBp85XuHSwP2hHSWNdcqc8FiKCriIClx455H3qitj5URsmilamlvhBNcDsFMYCnq9h9t+x0doKkdBTaWYsFpqsY6C/TnUgH7Y1N"
    "MzyVW9n1YCeN599xaIp1BDKZODVfI736wBduwZzF8195E5bfCq6VakdmTakgfLJdnStoLZdjo8rmFMfUR7U+qGF7qCn3S3FTYT/2"
    "sttMHNOdZj2wBjtcSfcTX7Klec2RzrXWNmP5ssb5emFIvRvjpQ2sb9z15Qc/7qFnDeJfu9XRr3rlQ/+OzOzaSFhTYUcy1oTEdnVA"
    "bANbqUYOJQ8JvtoBfPWMnbI2lTX9jFSr4ag/DBMX0HSPkbhQOoeDtOzP5alswmppHMzX6G5ZqrgRrvviaA1nZLZ45cEUlQJ++ILn"
    "qpJFCGSlT6i4VBdq75xSsZaiZx3NBk+vuRG9D02LYZDiLNvRVlPiAk7HaFMO+SgPv+WqNnVChiaLekZNgTM61+IE9vw5woH+Uuan"
    "gctfPyw0Ps8xVf6amsOLaQihSwxlGrv21csE0PsquK5fjdwqHbsjmyHVhBeEJQbLymdtaS7U3GdoAv0lUw5pN8wagBfHDgkei8z4"
    "wD/qKukx3uVS2DGza0CnisAr/NBjmRpzXK2m49fhY2IDcUJv4fDQO/AiW6n9mJYpHygAOpAIkqKy+mpihRaKsoHCiZqOhCuzK5QK"
    "Sq2sEV9dpLlUlX0tro7Epujr2Pb4xQKrw5Dgs5b8bZqQFayEYE7LvcqUcUyJK7E5NiSn9D3X8qBTFPKvare7M4V4UUSmc67jq3uB"
    "SSU4DapSfvq3+9Ge5SxTTxNHX4xMbTIv6LRRCMtTv1v0I9Wmhw8JLw66qoPbzsWxHAmJZo+4FwXtQmeiuJsP9LEmeQB6yT2ulp+x"
    "m2tmol9hbLeXOEh4l2oz68eYn6pxNp8XyBxBDMy3hLNegolULdOX2fJyyBnt1C+gRJLBcJXB7WOiijyP1y7JBgMTrTTj6DATr2Qi"
    "p2zAVN4atthY0PJjYM6oj8kMhwiV9kMmOlayv8eZpeSAwuErzUTr98RGqB6mWY0ff33UTETCtFsnVMo1PfSoqSc8//R6pRj2YeHo"
    "j+GogWwaZfmM4oKWZLNbelY+MoTEeAL8JnWDNp14bTrx2+Q3qf1Xp0kPD2xRM7HrUIdWnkaCO6ybppJAyXHqOB6dMJiXnCstvXoi"
    "uJllCTPTrSq8m5b8tephNfuXXf7Cc/zu2SKDpnFknesnEX8TAv9oIOBlbwOE9EY6s2kVQvu3vllmraHbP+cII/SI4rS396VMd7cO"
    "amr9RKkITUDDVB3b10jPogNFvUjAwbDIr2ZJQ0x2agv5U+pgZIm3+jYvuKj75QDC+wYOK1/khI74U0cmBsR3+eAndM898hm28oJ9"
    "h1wPsgFYpANHECgRwncZKa2mZPvh45T4pCB4sDyN0MJbHItn3+rE33oYCwE8d6JeLliXofo+d8OUegHBgjH3UgSgxAwtOKyGQ4YW"
    "Mf4lLzzcBYzXsTAVQjmg9GoKjCk/gdVUcNZw1JgA5hxQUXLs3FtWfApTuDWflfnZli1OuqSfoMkbewwrKOU14sVq6+hy3O/ptVzO"
    "KGAtUMT67mIJ6YI6G6pOAI6Q/l+tpnv35KOxgI66EYqMTrmrec/93To8WNHi+6euSquGwJUPFLDlTCGE9OPtu/YziT8Zu1KPywe5"
    "0/kpibWXH2VbJG5RbasDyKKj7azIEVYhzaNIleZUGx6jkbCpN5OR8KWn9Ket5qi6mo7G47xiqVHi5etfgUJU/TygdKwruVGlfmID"
    "PyZYzrgSJG40HJLhSqjnfS+43ob+ZhSnCk+mjnqTrAG6XGQFW+mIdU2f6GUNMBGgawITOeGpKR80Sa3qSQT5JKeI2KXS5eZTX+Yr"
    "Mb4mEMklB0h5MxfCT91oLVg06ymsrtykjHaOPvyg9HAQmbye6UhRrwQde36hDz1UOXc0/qGakww3+WAICA2lLzS9fjt3upiUsku1"
    "Q3KSRZ0bcjbcOvCq1ZxSTzKdg7wqmpbOIVz4TB9/LpyudoZWhjHT3AYYQCiDmG4B5CkrfpHAaBM8WbnZBMoLJ4d235TS5IISEOYC"
    "2yCdImhTuDRaSSjV9DFTBBsK5+9x2WlwvvSKe6O1rb0DqmfZPRpZ+kXpjulDmDtNni+lzwnGejX8CZX3djgX/6qarO8BQKSet3pY"
    "pMqxN+UB03FeLpcPiWoiPdcU7aNJs7lH/5VKNzXRQk9rKGij1/9wqbftZd0SdfmExLxTca1F/UWa38Qpa+grpWSzM/VsyefL7ChI"
    "NuJibPXEK8HL+/PpNOcI33nR5Z2qBOFijJ4W2sV8Omw01vSUyZqUauX/9MulYjSfdChc1h6FyzqgcIkz03DL+OzubETMTRNuRlUc"
    "Nfg/6tUgIUbXj+t1BodGz+PNjdJguVsrjwZvWnpP84NGaSPwhJOkLjIYwiXzMVQTNznfvuwSqwBmNAfQqmMZnw63rRswqqr/Kum/"
    "pX1h11pEqbkWlPTPrGkSSJADs0GjsViwFOCeI6m38DeMkjKkikOOLuBXkUrJ9sr5ostC44K/U6Vmhnw7tTJbHYnVNADw1qaj8krC"
    "xp+W+1gTh2AvKic/MsEvR34+XbEhQL0AVxAl/vX5pEqDExWz5WOMdEhEreLYj9rTzJnVsR3RrDrkrX9DiH3dfd7C/8/YGPC27kuD"
    "Mx9DqGvtqHlnpKx5Nzpyg3TJwdu9RbytKuJteBpwJrCqmhLAqvTnPIl7Zi6XmupM5m4wme82V13GKYry8chH8ploKKza6TnNTuQc"
    "YLgaRiZB5lyuV5LzLKPINzEpNU2M1SXAdw3XnDVMPEomibGyudrAfTI0MV1w+rWSs/n8WvhT1PQeWvKsQHNyV8lpiUNLK8ViHaEd"
    "s+claxPHAltWVHXh0EcLDCdPJcUS5dmdzl1yFGHeGmezmGI/TRrS77OB+CdIuZ7tyMRigs5wnoWskygtF6umN+ufrt31WpFMrcdR"
    "0I69sahpjZddzcku1a3f8ytolohpgRNtoYyavEhGQXsNlYFPgqrab4lYiaiJWg8ty9BphH2J6kBNlUY2aJzlaOQOAnmGDF2XpAO2"
    "TbF9Hrdq/k9Enot179eiCjn+3w01/vpA0PjnAcZVh5Ww4TXIcDxehobvHZTALfhrEYV5q+f2QbwjYODXNkDUQeD68Z9IfKVKD5C5"
    "cFD8C5obhea+FgTj6y8Ay/0fAoQ9PydwFaW8RpwWIWCdX/TRY8r/pn/htFCJmvpDAV6bh4F0SwjY118Q/vr6vyH6VeNOyboh8NIT"
    "7GIH8/AKHl1VMgI0jYEnDaiqmTADRZOJYhzc1ZfCV5ZhVsxvwUJ2LcQVHmSLOWtMjVzQ1iehNWPgKtRiH96KKxCoFncZFDrWDtUh"
    "NoPiRhAwS1soFKW5JmktonivZ5qqhEBdxBICHMCB9QAMUdhp+XjDJyaijJiuA5RfKGIIa1KwMkon5YbS7iU9Lx14doWQ8qIpTD9L"
    "aEVKM60aWi6Pjc/WX6vPXpxgjowGTkJhm2guKrwR2fw6RM9i53itF10pSN6uCNgtfhoZJowgVD7YSF7r5QsYj/tmdbwC7yyvP2Vf"
    "+afsHs7+0TZ7RVtvIkLSs6kn6blTfIaQimHMBOVL4p9V/M1F/TdKkfXB8HFkPZPoRcS8WU4QQRvR61jfq/8uV1di8Gub5MTEA5jb"
    "an9KLWnCxLeapPRC+JuMg97cjLfs47/A658BXq8FqxtweiUY/bPg551D9h+LPP9ssHmYfSkx+Zdq0eEGqQsUMmN4fcx4tAkaMG1s"
    "aHfC5j7ag83VGQGrs82IOHABr90S4tXLRMW4ftoeGasLYj9sh1XYXJM/5i74yBpg5gsNynxRBmSSC+fFPxdc+dr93MfQJkY+nNdy"
    "vOuPPw99Vo+HsjCoCgqlwzFQBgXVPRABdQgGqgTK0da6KlhOPTAHXugyEsoH4nyQZzQWSobjINhTREzdBZIzmNfAcV5E0Df+TL0j"
    "LEq6Kj5kxM6qbzQCgIYa0ZK0c0EVpLbvGek4BOt3GW+pWt2gO49FMHCfMJJ70VX7hjNkKFoKjKEaxKAhDC+H8mAtcKEMW0hIQofA"
    "hWsHm+C85eIRImgEVQcHhRCHIIh51nwzBkKocHC/js1kFw8WhxZQljg9qcUvMWK/RL2IOhh5UNbknFrdCX0Qwx+M3Mw4HhaOIQhl"
    "RJwHQmjSAEcBCUnJXzMK/TX+BCmDEmKT1/VLvllPJsfLYTGfrInydzKfX9ucMQyMRxobOOUy4mtnVhBxXjlpa2bZZFdQZE/OVCDG"
    "VVjOsOO4xv1S5sv8KlclaZqr7BLE8Y+I5QqpXIbZwOPaoW4mTg2usS3JVD1L+pN1IdlAHF6TCpenTWy8chP8eGFXjMzjo738Pc8n"
    "aSt5Jb6u7CrLma9kGMMN5jaKghKBOtQNQllCTcJYAtuWB9CzVzrMvD/OF6438hVW+asW9ZL6y4KWLGMyPXCbD9gY8Ko1BuvY6iAH"
    "5igyVTDIFBgZT6VU4ckstt+rJuh6fIUDSrHjS1wfdW18GiG5oUkhw7egbEFIDYLfYS7CbJVvIHH57PGVQ+iJj/8F3ytV63pUnWSa"
    "eGG/knJTZLihZCb8mb+oV8PCCAmqE7B0W+Vs7Zhzn+nNRRm13tz9RRycgsf4ODDqT5Os2M36e1yzV3DNWn8srHfijrX+17K3q5/7"
    "Dt2rPrbP8OKy7LjNtQVoaf5S17QtaJmz09YabdQVccDmnl/WvXwXvyxGHJOYRl5PldDDVkrr7bUUE1NNz2MuC9NsV/f8kieyfb70"
    "NS/Ntyw4l0LVfPKB88ngJV6S3lv6ww9iHxa14NYfsYZkD0fI6/UIqPFx8IAkE5cHwuEdIfHpY4zTCH7Zx5WDwSnXQWQ0uuWVKdnV"
    "6dI4WKwmEIhinZ+K9GMZ2thSYnWkTkevxBqJ43xfPbsafqtEkW5jUydGV628RUsRKqC0mxeTxTjDMfVVS//C9jHIVurqqxb/1SRq"
    "xp5qq68MjK6w1HEobLgfoIpHqvYGVmFEnc5ypapEHphBPFEXjcYRf/b3RKIYZGuaYeCm+sabyTxbff3QvbWruBXpOrWpdCP0hihm"
    "6H3B+/hkXXEr6qYeCV39CNZh1Uz1h+efHglf/Qh25NEt/qh0TKO3YCAeQTaMlNzLt3qiNUZbaw+5HqlbOz3hGqOdeytKjrJNKliO"
    "eWHkkKBqjWJtXu2SCg5meRaCFXsbnkWErDZpXwUmbYzvObkNr5S6K3/aTxnghhpSuYePmeLjwA5uDxB8b84Bm7hWZ8Nv7S+y5jeT"
    "l96VbmAhGuq6IFL+W/L9HicvIRQayE32rfrfS86AqeYCP6oONH/7m+QuUz39+K/0JhG+dfCZl8FZADOP37TVOCGObd4Yrjz27aty"
    "crMrUGp2fAZ9/9CvKfTIXzUDL0UxncNvpJRI+JlOkq36n2gyauedXU10mvHLSTZAckf13zSSJ/fdP33+U7YccbJWEFl8Fitr3J6+"
    "xdMjzbC12/HyA83WacRxsDWOoJ1xBG3JETS6lav4u8YVVLBT93xn1vh2e3Ga9EObQ3gafHfuSoULspCo00fVxBDlj10PAulxjJW8"
    "EtlKySuPzJOnn8QjWokGY9CJ+ueJ2gXUv3XgLlS1cZ0ewPspqQbbd8BxaZgWlqNP7PkOVzxaT75wZ0rPPUrb70DR+Wmkm59AcIkz"
    "ictuiSQnTHMRJ7YUBZ6JJR04WVcyDHCvR/kcdQrHqEpQRpH1Sygy/vEygimzrpG3dcevhzgxjNK4nCPUGGZ0W0/pdtyuijZolNg9"
    "9ETjmnNu8jRvpzyR62BgDgisfygITL3yT0V/jTwn5OiPjf+K+u9HjgN/NL4b3sv48kf7cFznG2cm7Edx0STZpJ/KU4ivwb7Y/yfA"
    "tBYj+k8VUqvzqEQEeCAwSGk2ZGk7ZgNbFTEgA2uegltfbPSI9vmBqTEYSX6SntZ8pEElDJc9NpFlFPKgZtSMWL5yCsAkWrLhNN1H"
    "TCgmZ8i39cWXIyhkPvs7otw+laWw3Bi0RVMXMsjKoS30PL1WFS0Jof5WNLvd4Rxl/a3GzEFl7O8MZm4UJyVUz4foNfXSXSkJHVBH"
    "DaajHtBBua3IBAMJeUnGFZzOL8logNM0mQraXwAGcpAI3gcE6W8DHEh/VwEDwWyhfCGXMLFwG9fbU339GZqYSjvNdcjcS1hcuCfW"
    "O3P9GXoile5Y7/7w20O13L7LlqDmz4EMjnsIHOl0vbnQyJkvxOI4KlE4Vsme34u+UZ2065LH8OL04DJxEE01hoZry3sLntT1r6a9"
    "i9OZ9XQ0KGTfsRBhs2vHEGc/TKZlqcMQnXbTonTsz3egm6w+Ae/CXFpYVses2iIjlp9AayTWG6yxB85DsSOxDagIk2dhpdtPbP2M"
    "WSMxJmHZP3Aein3CXSnuGXjfSiH9iU8R9ShIVB+e9W4VXLVmwzlEtHKyLRJA21Bs7kRs0pGVThp/ke5QpetK+fDGiA5HmAZ6uq6d"
    "KLdKPEAD2egTVmqnWPXzeJyzEqZmCkLXPARPD3oSYkhtCIem6l418Sk2miGWvLrKmsF+AUXgNI1K08SESjxIx1Z1EDFnEaZ75taP"
    "tTvJGs6yKgVfGzlmefGWyVY5FJbJPbyIcBNyiJxFt64z1vPBlvnwySUL6q9FBo6Gyc7SnoJYzwlZ9DMT+o4EoiY04sIQUlKHIWrr"
    "TjKXXj+pg73E00ASnyVgZfjacjhY94eNRqHWDSmPhVoZUyiQzYT8LR42oeaVXfSVC51e8kWTmg9vB6eVMr3A3JaG8e5OfWA48+xU"
    "4+II21XPia7ufb9ys1dWJKGkBJWRzJaRCceJLjUVLvnG/+wnSI5GFo8m2So6YaRykVTG3lNkPXWTCKp5SiZXN4fgafTdMKWl3/tB"
    "Sst3Tk7LLtlc4oXaxJUbx5C0Makq9fZAcYpaij16FElSGcREDMrRrfW7rOP+6O90+sh3afWOax2ZOLt4z8d3xurt1/321vt2xVbs"
    "fHvrfbtqVw6SWPKpwCSx5DPBoUksXePtMz3cJpflSX0uS/uyzmg52NpElkioFs9fSazNhwVg1OsdpRSDTjLLTw04OCitZRi0E01u"
    "WZ3Z0jl60kKsj9VxQ3Uus8G+CJ1PM/39IUJ0yiY+7p9ADzskn+ZdD3s28sXRYg87/VWc86oqX6Of1efrqpjzpbSa8Zyah60AJhwa"
    "ZhPRu4RjlkPtGHrHG97/PdSMOHwya8DNYDJFOsV1cT2fEnsd9j/eUsHWxkC2pGGYUuczl/GkSKPL7UURpACN2jXFPYPVsn8FUwtM"
    "TJP6AKlY2JheULqWAnK7G17ogLW21MGOfQ6caajoBRvpeFOknS8lX4/woT5ys2+VyrOFOPrXxuhfqlha4ak2DYkMbuCGWeypthNB"
    "Kou2ZrvQEdJK2DeFqfVh2TJF/eh2FiQSGWUDh2jaiGG/Ra1hMbYc7gk2kMiSf4q2Wsco/kL1mmvljRqL+xmx5H1wacObSX84mRS9"
    "ktGZRARZaoNoFpFBpptqCctNgAy+XS6FDh2mjJdhIS+9Ul5Giim7qHHO/YkchQv2FN67tyiF1pQCa+Kc5af7Anf4YxSqk4qnkG+9"
    "9O69TPdH6HTF94bni67P6UwPnLgPnLgPlMjzcIzsfmacj1PUyWcWpeTrL8EZ1uCIG8wMrY7zlLr2FumImBgtZfB2MVyCP7M4Ck4z"
    "OKtoLiYkeZsuiEJNKSRz9ccShxpBYXe67TbjRQsCYw9n8/XVuOnRqSG5g1pNlBvDzRQJOB0TotLPEEpMwN6WlwtcGvZiEljcXMWl"
    "JmzKef0BhUcdI/bmQdINR0YefLda4lgXcUCTsu4U95XjzxJuxx+UvEAuE9VBaRrkNFc9+OO8ugmHhn6JmKLheUs7Fxf8p7ABTwP7"
    "JAMaV2qyfwE49/0mf/bBg6ZTU9pY4o75uwaqEaL5dwxU495AUz89dAlCgaPVZFnvCV0zb1TGMPGTL1NbXs2jDul3966s324ZL6WQ"
    "k72FvAxKOTS6jSIP9IytHPIS93DF0GsZI+nWJhApO0kQwHbAy10pkuLLhLt9sVljY970UB8QBcc72SexjwfTi7e8w0qqHvQwBo4o"
    "gLsO9bRUeB/pdOmxarppl3C6KwTF8nqca9p1kPp9rzmOda9CJz7mgkuuaMAQyALsboyYYvns2KRBoQ3RbqUwHGN3XM/6w+Uqy2e9"
    "I88rR8F0RBFKj09Zg5zD2L3uX+/0h5iORC2sQvghcydLsMaCrpYZEWk/DTaBZ0mnDFC11Mtdy73crSNf7lr25a6lX27E+vOBrU0a"
    "L6oc14gNNELI3HWZmLtlKma/PJzeupaBuRulYO7GOZi7bgSk0bx+g87zGw+DuvGfHahZ/9cHr4c//megl2H4Q2cFxcgFro6eUOaQ"
    "CRoVjq2lE1pLJ3YtncgiOSmtpRN3LbmPPSg9FltLJ+5aOqlYSyfhWjqJrqUTdy2dlNaSnX4ndvqd1E2/Ezv9TsLpd3K36XdSO/1a"
    "GJ7fCnbufuAt5bf57Dej9vSC2spJ4jejt0fqFM7Yk4oZexKdsSfxGXtSFbP7IYbWnOar7h7q70Dr8nivY5TftnSIp+jZKdBwrwzV"
    "Nx2QU36V9qCrJh7Cryv8ooncThncH/sm3pcJy68NZ0hy5fHSn6tC+0x77wP4+9Z4JE41nRJXUjtf8Vsx2Nc9+vQeNOZVQETq8U5Y"
    "StKrCkpSj5PCeRwRGpop9Kofs3td9bVd9Wpp/uqbwLerpQl8Mx0SH9qEu5j1wbAfPn6xAGyaETIZPtg6uaHXVweGXtdSv7uDVkf7"
    "npTiKMu87564iARZG7sG2X9dtakUx2bLiUbWV8TWdzX3dLeSPj7KL86b6KewvwcE2nsY4O3BrY4A3uAaK0jgu3uYtcOJ+LG6c41M"
    "v1M3n6QaGxzp6jS6Z8SngzsQJ3ogTj53IGi/xv7eTPQuf9BAnFQOxIk/ECQpzVCc0GdoKE7u3gUfDyYhgEHjNpvAAqWUqCuhDUBe"
    "HejbnCJHO+4n6vtNCtafs6mCUF9HHuWfgyJxOdcpX8/EcpnrDRlWq8vhbs4HySA5j9pvJ0o9t6neuCjmI88QZ0N0gIbd3IH05g6r"
    "eSNLLidzdUDT6QoG+WikipytJrtTr5LLoclosLLaosPYzh9KW2EOuprUc022AcYoEgpKK0vRCGqGYVuc/u//1UzgG7aX2QCY+UmT"
    "cDKyhfGY0QNzzr+A8WuoruOjDEN8NLqCixInkWF89znuiRcc00JmBbdRMskOdwWx0OAHGRq15bNBoB+DtPAzqpCN3MnhIQwJICAh"
    "k9582Yet4h/qo+lBnAionqaQcOdtlPYgw0HnPGN9gBCcqv283dOvi/CFv7P9XU7VXU7Nl43x7wP87shvuGP/Pfpsfxk83PdhIqKV"
    "qxNPYCqfE6+6dnOXmzIY/EwRbLAaqB13UbBqKWYQlEdCCBYc/gWFD8ZOBHHxFSh9N6nez9c91dzGAgyYm55qDf/Ju3yBjzCT02k5"
    "3dyKY39WYF6FqFd/wtJE4m1enK9I/csm+Wao/obKQZWXe9R3auzVn/Q1PHKK1gf6AK57Ptb91Ar6Q0PJTKYpFfAvHih9RtM3lCws"
    "03z2bbagSNdHBv3rJNbkGUuHF3St+Bfe6j9z2K3VgqEf5lRCLtL4acK6uUIsDghh8SkcdSGJkwZZ9zGT50taobQ2LYiqR4+9G+cj"
    "Gib1lFuWpEvDitFi7dTPkTDis5SRRNIVlLclqO8t94Fw6pnPNpPr4VBtmJAWdGax26+bshQXkQ2V87cm7KxtJqvsykSw9Snc/8PH"
    "qkwEYKpFWvOneLLF7LtwC7RUt19lC3tLGqHu8V+nce/bLZ1316oB7Ew2nsU5/T43yTjnLdA8rrFsL9KSjsHuuZ36JxVwShtFclFb"
    "eSaaOWXzgtY4OzIdX7fUDlU7Sd0qzVsb8XY/sAMQycgi6VZ9lBeJfewfau/CZm2EPk80Dy6xmi/USWGnNP2VSbJHG36COi69yGkj"
    "KNYSE6R6gjrsxCayWOOgTfdccByALi1QZ3pPPuDcgq4EQI0JPqN69rjdeow4zMcX8aBaQqcQdTQ6CS/+JfSRhjl71cF27Uj+jZHs"
    "IPaUHcC5XmGbJqS2Tey7rMkoREug9hlQfPvkmgcGhi2wRrlcJXAxJBD71yHZjBcIgTn+7/YpNS7owMUa+Fi1vL7mHtwTisU56/V8"
    "KgdCHcwfTueqhSYP89i/u3X0392L/RTdWobckac7JCDlYpFeKteStBxbxjlNiZJtHsahzx3HvvXyK/ni+Pets59hfo8qHXX8Kdro"
    "F9eVriRdIU967Vr+gty6v2MB1JIZz+46z5WYSXol6alkJuTlelWSQ85Yq8kq1qsivpj3T2DOJsXdvFrbfsacXkEKqWmsuo/3h8oe"
    "5FK4B8NoXdWGvX2LmmAbTMutmyPzCu4Zy8p1U1hY9S50UEpbtVNWlR4SMWJTfcAVUsNzHxb3+2qI7v9GysP91ABJ/D9iOWXV5Xw2"
    "mhN/03I93AMIFyMNeiy0T3/03fZQJmr89hTkjVM9abLxvG2VnveqQ0OjgyIfpveb8nm42UV7Dj3sYfTWk6QiKEWUwxbK8U/oQsmI"
    "5bboqJ6Uo0OH9sZFt+XPM10O65XYBFFHTWDcZG0xLe3ngUJotMVKuErPJgfzy2r4aBVHP8hEu+WeLIZ9nOTpolF3k9WtUnzSoANl"
    "kP+EvtPt08oyWohoFreVBAqkzOcc8VCVn1DpKqpdS5Pyl3yCsvmwgu75/6A6c1Szy6nIgBquy3TNJ1x1nO+rbjyld3dKNxhOBnwO"
    "VtrQbMfQSy6TXOJpeEbQxjDGj7gDarwPYT+QB+JEWu5NAdfGi1ZbU4RUuxgj/IZYI9mJuZrPOWkdJXDgamZOvxx5mzXib+iIzyjS"
    "+czJ8mugKXC/8ijD7otswiZVso9M4sRuZHBwzS1hYrn+sGhRemLdvU0K+3HLCruah00aLVNOtXA2bIUu2/nsZ/oCWW6eJvfCUXH6"
    "/4BhqRsPe+83btRvc/6mW4WoaOMNwIh+kXJeNWEvcVvyXM6KPRzvYylEa3bJsjdq4bPFdj262O5FWhNbBrNTmW3UZubMC86eiiGn"
    "ZMXqLK5OwV6e7pJmuCgirCVmRMlKwsehxRpw2vN2FGG6w/mdJh51XMNsbPOI0rBbVJmAz9fqI5sNAuEnf4eXZLeIw5wXC+2OYgaV"
    "NdSdmxv/4mYTtQobBWVNW8GCcJyNYMhhKuxRNVIDC8U7m4165+am4p0uQAmtE3rlHuwfgan6BhYj6vHzBUApNxen+yIRF4TRcb9U"
    "F6O84CyInnmnxKj7WfzC/vnggzN1PXbh7qE+LsMtvAhSGx+c2NiKg6ihXlQaimGhhSwuhT5nD2/hyPb0qfpeSh8MKBV0CAKZ8LAE"
    "xHwna92z4Zk21ICLQrirNQOb1JKehajhRhFAFstWo9b7UXg28pMEk/tgS1GAYnxqBlkpWXfh3N5HgaOJCNArWbHLNsGdVpS1ebBy"
    "DKx5VJsOIyICjxJLnZGUc/9wwUahv8OsSAPBhzTElPpDZp/QQzf0Rm7IPjAM3rB+7DzD4UnpXIWhM3bKzzFPJlHt/M76+ado6N3D"
    "NfQ76Oh31cVtX9ar4ydNw9TfJBhJpIKuDmxKvYsSXPuNj5Hxd3TQsBla2ylXhLRQ4o8oNb0yy3xEkynV4bmerWXd5fO0kUPsA//S"
    "Lox2gQ9WqhFQNb6YvvA/QgGoTSpgFsGebAHu9vmru+XmnFJb8omrltOuiWIJs0rRHw0n2ba3DzMVhWQP5P0c5AqqoY8QU5j8ta2E"
    "UVYkl3zqy4oYQRZOdCYNwLRp93U6RzMIMyDX+nMBI8QqpcO3d5zDGS7wM0OmizJgGAOiVgdfLSBD1zQf0DYHYAXtYrEj0dlUg17P"
    "mtInPXLv8cj9kCMaqPX4UZPEyzIr6Hb7sb8P/kvhsArHDyWFQw/E5+sbAhMiV8wP+1yI0/QPoaqc/EFUFRmFek3lB+2f/WGPiqJL"
    "u7uGEpb9sTxTHM0kqLVWTEqft3pJ2M67qCXh95/rKf0vreRfWsn/wWYJPe/vrIjIaZ9cBZTQl3UIDvpSxRaFIRBtimLSFDydbxQA"
    "ZIAY6XowEbPx0DHVIwy2GGqdhkzE+PKx+t98sfMieyZZUeSjnPMMrcZ5IelqlsP+/GqWF9CJBL4GEjoO6kEeGHVjht3PM36vVxPC"
    "YwoBlVMJYmWYW5Sf0mvQgFaCngRqEBuBW5azJ3hgyBXCEEbECka20GUzBPx1cN/TuQC7SSWoQn+rDMwzSY0glWVQIooSqPl8TYki"
    "BjFsMZVJtUAC0leROAaOGeaMriTzLweHePMRgKvUkwuzA5eFEBkZJ9bpXEkOIviOjc/1PQn9zgKRcUh7jGRh2FtUPoGj53JARCN0"
    "cj7Vrb2pT8oqLs9L5vgxO6PaYuj9XknK31HBjOuVkLmkx6nvaJ1SfYuG0Kp7rH3e0PijGuphFxoYqdwfXhW9Ws5v62jMvzaxHWlc"
    "wTxTi4LoeypSKxmdNwg3sXmWEDNVEWRi8y5FNuA+4kjeEuxnqf/qSxzJsbnxjAt+W8l5LwtGcizp0JV+38ux5F4+LMeSCd/lMK2Q"
    "IMzSg+E8s0QNTxOi/1I/HtAPLxkF6JJU4+gxYupSP+ixmpQUAckWUXH11QaHmLelkwoXJw6dd2UbX8vMIA5LF1XxpzVNaPimwMtv"
    "mFYoLQIh7CUtwtULJGNI92kT9IpV5ff36mq8/NYXWyhCQ/nUwfNhdCx8MqyYHmkzAPzzx4uyAtQOhGGAkiwAutclQQCPB9/aP/D1"
    "qQNsmKjVJRydwdESWq1WnLiIKWo4sUA0q0BiyaGu2+k+irE7U4sdkNk8oVpWZRXwd17iqGPasfF8Ucd9t6Ea6Fwwmx1xUlMumKYl"
    "+6rn+iIaMp5AmoFMppChJuNZqDnJZB4SlY7lCdvPDCZTaOPMoH2vVTF63ZnPS3DQ4x1o0EGhWcxntMs64PwAi8X5C5TCJ0zrl13J"
    "CBRS8fKhQT0m1O+3p3j2gT8bcJoNk+5Cy1NVAhlpIwOjpFWl4knEL4OHgoTiqhzeGi+a7lMaEMatTonBdx87qE4EoWZsiIC1Guor"
    "LLvnz5mDF32A/m3cx1v3mzTd07rUD+r7akEbe+dyaElxSH3vibVSckG9n5Pazwr+VC24Bf6G3jCF5h+n4pz97ARvUHMcAqpzdXhu"
    "X5SVSlHUunSYVK9U8BYaCXyT88y4QXbFG0OWoH7X0UlDlNx0z2/yi3pBokQBHlVNIeUvJjto51xDAYGSVbek/mulTJTs0OE6HDPZ"
    "4M8hgbb8zZv8JuU8Q9/ukTiqGETWbKj/OC3aTfdzJYhOYaMmLj5wrc50jbSCXLacegQrKLbZhplHHtrFBMvBfUad1i4mzMPpVkTV"
    "dNctk7FXk4jjPSu78HJJeAUl4Y0wcQXeq8tcEc9d8dN6dYeqlinFq9NENKg9gMSr2lrW84bTMLq561YkjtB87nrd2fUlFd+XvKAm"
    "YYFoRRxrLykL9JCD0D865MxKSbLRJf+PfFP37DNNkeBCw82HyDIR/5LHKHQ15z2iF8kxIOAyzdUs9iFi9bCxpj1rPnkIH9Z8VJXa"
    "hTlN2b3FXiwwY1JCAmJWM3Qhmp+9XJ8qebu82ptEi0+fktGgVoN3kyL8aNMgvGSK8/bBBP6VIvduqmUp2eDySmcb5L8i6QbpxtY8"
    "Ukmy/IU2gc/bBvSIOJeIaZmJlvHlAWmmV7DiXNXvDIktTVTLyuoepqVygT/GUhXYdAVm61La0tepmS3xl/YT1jq5Bn7UHUSzz1XQ"
    "3mLdkoL2MBWe/R/t8ieieNjkG+ZlnyCGn09bq/kbtTIGDWTR27sRfSydrfCtn/7NyJk4ebQc4RyNM7Z7XL1bT3m17d4dsm2QDqoa"
    "TO9RFssrii87xfvq92Q9zeRClAO7hndUH+A/SESIw3jaU/o87akxHR7bZElvR6BGj9J5LIcveklZ72Z1+s0y6/t3A8pX3Ppme9Xj"
    "Bn/lPso3f+2h5cENTb+0/JZq1n5IJ4T9llOfqfQe91bAg+pSvQgTqkvn4nKh+t+MeJnJ83cWyekpxvL/xui5h38Ql7QOVaz0hPSS"
    "ASAfdPJ6qDdyzXvgxx47Aze6OqPR4aDenuQglUB/Csnr0UnuY2gn45Gt95CfNa15uEl6dDOhs/V9Ckw+2+M3Nx+5u+P8sE9+jMxV"
    "x58eNlI71Mv1sh71Usf47k01iv/QaN3X737omSQw5KKzST9Ys1JjCfWqacNDkokaF788CgUBW4V6FDqZsGlQIivQZJgQ5FbyD4om"
    "oVAQTWqLWJWjckAmVeFEaYTq49opRiUv1wU6hx2V3oyUJvmFqUZBGyyGEu+CaBol0hHAwKEtFOFhasIRD7oGrSCYCj3HnB7qO06c"
    "lkU5DSXYqGiV01CPh1BeOTo86o1j1qzx1Bief8x+jHJ6tQPSrIAta9muYMsKaLKWy26d3vso7nXRB0ooijWeQm2mdhN/LCnt1rKb"
    "itU6zMm+RE5euV8yZLsF9W1BfsYQSRjStwXVmLo3xKg3PTfW7ovYCfzH9fRyuGzlxRs0dSjpWTbIArpNuR82B+yI0+0h/sI+qSYk"
    "upTcbvGUwWjK3GkgsKCMPxHGC50lQCISzgzBGwclhC3R5ce8aiYq+qkpNijN1I6I4R4SCZK+BHL8NKKsGeGki/9tveB8vPQrEFQN"
    "BK+p+mTLAtFH2WRX5AWFGzVZ4KgNqD8FErA/ltypdAIuZNX7pV0Ok/drJZMGQnmbLwUF0RMm3DpJkMYaoWXRU+2LI9pBppQ3nSYb"
    "MTRF3aWGSS94KI12FXIggViRqsxxaTVaiIeTasq8YbxUaYN5rtWmKsBUOGFkuqCFeuxhkKqJG/pnIa6aOpQpnirmXxCsLwPBSpxu"
    "vicxZBVxb0QNpaYuPf53Pmqe1AW9eS/8O7/QrXXactAwBfKSwjEZbjKKXZzOB2o5IpC2oBRivPUXvMLnM41ODgvz42OZ2Z9AqqR4"
    "zOFdyGe02ETVaApBV0VSPCc6FiWwWY70rPQuS+1eSeDY9feED/BR9I0eKkPUpXriJz18FmZdZb6oE0B1rHX/k6F5ps/2YPPKbH4I"
    "2uPsEValZUMmTVrMWBzMe8wx58Ty/bnQuDdb2BVloKAt0nGeWy8ZDKfiOjPoPMev7pDdZWCPZdxek096Sn6q+pRycRPChO2yqXXA"
    "PUocsjsQSMgJgPbW2/l6MlB9Dk56deBTLzAerkHZvv1AdzeRJYcsDyejtGn3bFt71SHSYJitaCBcXjtaCtR/P3G3+UA6d/6560p2"
    "kNtZnL/XaKri74O7b6b+CZVPMRXgbMfTNb8oEVTAyU6rQVfnfALsBF0CuVLV9Ti0jEXBLZtHlSqPNpD3a8K8cj4riroHj8ZEGOby"
    "A9nsyX3x7YGHCaXnd/ytrdNqu8eSrn+369wN6daUvIQrQe0fTPfFAKprTqgoXSy/Vst8Oh0OXtxmO3UpnlhkAhvUlvyeqiv8rqxP"
    "/B6aF1UxftZ3P+l7zHvW3/rt7gs4zWiH/Fn3iV3wxNFBwK/K8xlngqw8nnHiR74NQ0jdAW2rS4qfz7a6pK2UFEPrxaBjW0YQ9Xdp"
    "LWRMAGNPMdUMYIxUc54xGjAmZgSNoAV0bC92LKQI8nFjnXZ8SzWQsVrE2KPTKDjyJbl5sLtwpH4FvHHALmgtnzAzIpiGJgFNcVPQ"
    "C2LyjAAECeSyAvqwJoO3j3HYA3FwAA4H4xvQrAqAg4U3sAiqVmcq4A3n5x30ipKFx/oP9dmO/HtckaXxC7i97ubyoi5woA8yi+vd"
    "T7LZqFmDM7Y/0TcX8SqRsklHWD3byvCK2o9STUvoCptwkTfkSqyFDKh6zR1UnoP7nOoVngj6YlPP42pPAnmRkqey4BqsHoe78xWr"
    "dnq9P3OkHsGU2SPTIaOwI5mJU74lVdDOfXez9MtVPezUhDm6vkxF4kPnLI4NVoUU7qjVG6jRE1GqNxGdOqqRUHILJeD9yp7WasK/"
    "1vAMkdmCcANWkxzuksEcyWCIUSgvbElERaTUSTAde+wXY6UeOpnUnaBYyMLkfozy+T4HtpqQDf1WY00MqQResEXiWVWfDmMTbFFZ"
    "slqPyE0kBa0cFk5YzHuk84uFpkJvpXwqi5jeynaWIYl7HWoQ1WJ/zrf/XRVZVXVXl8XPGnUWtz9Jo/1+VmscP/H0WXWU8JFGePtB"
    "4r/karklRRZThwJ1qsYkqqH+TFrm0RfSA0JhuGT7b5sT1Ec13jvu/6XdP9zf7wKcdvZ+9H/VphTAXzoa/dKpAL90NPalUwV9+ezd"
    "/5P3/uqNd8+2e1S9y/JUh0uDzk4b7+y0Ie5vTASkX4vCVS4ZqlKzF4cKM4pLZcbrtXvJGBO6dVq5KkdLQVjKyyb3kn2FZAcLSHIr"
    "Dwd5NvvNZF34jcV2TxWlt87nrj4+WrI23hOzcrZYTHIHHLAcTuebYSTJaANyG1PJdUlyor2sYMaGSzUYQ8u2BPPOUsyJCFUMwizj"
    "5kzjRLDu2WSltiMB4MFFyzbPkEWPPbt/X5D3Md+WzhAl52PJjF7v9qs6AHuetvXF6eE+NW/eGC+a426aboMszMGISEfveHstksbb"
    "4ZVaJojZ/C5bLobJu/l6Ne5J3CbUJk66TMm9XR3AJrZg1YG94Y7aAOuw50bKRN+eI+8GaQhuUV1OFwGrMjHvou8CzSAcPm7IU2fa"
    "qg6IzFusysenPu2WeUV1Xadd8SJ169e+sLNrqSXrQCdrjw88dqcR7U28PmNb+EgPIB0rIps/LRXtLlMTtuHt4mmdu4k7Cbx23sYf"
    "kHA/5ZC5mt3Cmcb+xx0z8wVvemxklh8RG3Opdcv5ItKJXl+LjLmL+dhgOghZy84Bi+0QuK2Gdkh4tEbZikfEMdQiWb1mcAFpvJPp"
    "5LGSN2NVetN6m7PbbGfLFNjHkUsimnC2F9KjJW8jMCEzVFOtPZhsxZ+hA7u5y9JW8oKEmWvapriPbNUf83gXTV4wiO9aTxewJ6vV"
    "jAw08uwU82lurdSpY0bGt9j83UyUeKWcK/wW4VjweTVHdkqYDftDrep3sHpTzY3pdBvePpH+UY3bUsh5xs0WhAws4viskg/IrSFh"
    "76og1R/BgUPjuO0QtpLGK4khv9wlwx3R42qZRjCcl9nycsgObecYBA/YfGZS+TCvLPfh0OCySUY2dd7pic6ow3y03gFGTYgOWvZI"
    "mmqgLhQXNJ7SAjSnlR/WxeodHeMOO6+Q9jGkdRI5uiy/ORyp/To0Mj+qNCOvaFE6mVxmi61/oQh/7/4J56cn4hersyhCL49JmrC0"
    "e+QIvKd7GdKXO7mmbLQ5Z1WcNPE8qomrvtJaXAN/s6ysyEtY2GeL0qNbhPLt7AO78IFd6YwyZNtkSVkJQe/fGND7NzzD1Hv6ABA7"
    "o+x2ZFyGOh9x+RuNfcdq+v6zx9bUgnH139QfLrZ4ns8WMd19aw4PWz4y7ONXmNqJtjMm8zjeidbvlFYrGCV0D9OOlVwq2XB9F12f"
    "3sbEK4GPlDqYVyFAaMKqRSkHfQqqp+eVhojLejvG3zJbpLzY2YFm/BtIQVqSvNOy+LUXjGfcndxK4L0QAayhAA2A/KCz386T3TBb"
    "FmkUHaCW1mz456JGoe9RbAwp9UANaX+p2Yeg1ett6B32EWcjDNC4Snjn6mFBORBzM+MwBW6gk3yPsuWUHKSCyvWow1EbbPo//Rgw"
    "QqNbmi69C6eWERMXTCGM5fQ4YjTs1yWHoy0KbZ3r/EWZ2umUrssZzdxQoTBNcBA1lDSMSkKcel7UkGN8Ex09aKYECzlxQkbR8PSL"
    "AMZB3XHk40X6yHWnaXFN36g5oL7PBzIaBWy4Ucueb5J780e3ybHorNJrayx2bwKT3Zs9Nrs3n2S0m8++XxV6GTfUAE/ix1wmWYFU"
    "svtVJduDADO3TC+id6SvEmerC6M5yE9LXlO7hXkv+FEe5a+FALRz+D37CN4OMihIg4BBq6i+XD7fLTjOgoll4OhSVzr2Clxe8pXo"
    "gdqaKV8sJYN1Y1KR1Eu1CqB+fyhLlcZTptrtcieI+RH/fItVWcBucQafhk/TICXgOeeg+xi8OLikUasbBghou5UNk3Ff9JK/O61n"
    "dVUtxG+y/riBqXVdNbUC/Yr/0mabWA5hu2w1COqabcdjpeNSLiSzDz53dj+/rmajp+TVJTWsHGCM2tIHyGIQV4Ig2J46q4qXlDEH"
    "28nQmJSDRRpuwKfEeto941EYICL5LxnfGoauquK8fWPuC9xTiNuMBe7O7BDJzTpbruiMdRShFJHNwsaSUkX1vpKyHcck0TBQvl5Y"
    "lmlTtxTzQttdx1S7lXxLWwIMPUVIrFYiV+NwC4rqIN2g+8htv98BrTQGn0V1sU7xtIu7VL+R164Gp/koLb3QubgDTlMvYAav13xf"
    "8NKxL6mWl+fU/pyvpvfFdyg9NZ8MInBPIDORWYUI7Rkb6narNenhGC/QN0yT6Kg5THBfa29g006P9uPS/MU3YiM3n51BjYj3nOme"
    "9uNYp1N+qKdlxKd3+lZS4plEDMHV35Cpov6mRfDMHWeK/qRRBpOHEicNHlfnYWIwp1tSc+/e12kENV1iVClRoODb91m5ep6co+Xd"
    "C/p5fnJxYezzzu223O44t6fdpjrCQM41ZTw4r6VLVMakz/dgdICp6GO6jwHF5gULD2/uSaKMVhCbdCCoyNAmUESUWlhQo2U9igTW"
    "gydRqfIutWKcG6np86OUi9KMiNN8MJjAAz3UyFFWYcFV7Vq881UaOTdecogxDjEaZWJNsW+sBbUCphLVGRCpeeaE2uMhs6GzN5Ph"
    "LOsIV4smaThjGII1/2Le1wXYk64XV/VEt4urdbFwbajtRZv8irXsinHrs6q8daIM2Bn6J2KW62+reSv6O753WsGBSPVZE9lPZR9g"
    "Jqoed/r+vFAyW7NoFe2LWP0PYcvaz5gVj5UPMSrna9BRtdXqX1OoW4+6eA2FhlCGdOOBvaGuwaWsLt3SY/bd2+r3j8lS4tzUbz2o"
    "e+uB89ZFVR+IG5gmJHu/1KmOEIpqxgrUC8ctGQnjAf6gxybGfhUd0SR69WMFHY8u/eBFE/X9nTHfpVf79R0dKEb55ro8TdyqfRo3"
    "Qvi7rI2Hzww9l421JcHlXX47NH+pjfZJQhBU0rWfcfyue+qM0lQGSOC4LNLCyH0wKpcigVMzTrParoVKLF8bo+nrKqaQ18ai+brK"
    "oklCKMbI8RqB06/3mS7JFNrXOAuyy/ZjhtnQMmqNtFsLq9hjry1Fhu6xlVb7sWeUzla6ebMvWoaeewb3EFlcI1OO7ZUhzsIxhaS+"
    "09faPNFqW0Jab02K2pA+03IkpiFboLPw9Q+7FX3k5HIajvD7OJPEY0qx3LMS0kIn2FwNEf2i/YiD+SpxHIBuWeT81FY+NjA6tj7g"
    "Pzw3XmBTCXxNf0ws3h2cPB+/gNUkZifBk+bbnqnEt3JA4lYto1/y2c5fRNGFg8f++CvlyEEBqFn4nVLfYbtmlveG2Dhu4Q++rx0B"
    "8EJPsgXTqY9BVKD+Yu88PdDThfXXjEyVF+h5nIemyMpKAVd84pCT7Nj5dlPcDUeBL+CYErhyPa7g56dlwyjeOf17n+zw7C8nrzjh"
    "v4ccynbk2G6++eHnX34N85lqjzsWIMd4OklznVOWLmiWLSlOrpGpV/tqZhLFvOoT1XvZVYaTmkb4ZCvtBhnPkTw2k4S5Rw42SGwF"
    "DQ90cUVtoeA2soXpzOKqob9QqdmSxEVfWCoBI1AnWnUyzJjpjBwk1oHCgzIjuglVs0tVi6nmxWWYwcjteqp0K/mJIUn0MQMgc41a"
    "DPfg85+1WBCJS2aGcTVcRPw5rpnN9+rQ7SklOxrxsOuidLYjlKPPsah8xVk2Fc9Wz55HTa0IymDPtxptAQksXjQHYGWELxY1T9l3"
    "CyRWcsmWaQlnq1XeH36PJNmASyntdfhiZfYi99VIwiK/5A+COv9N+P+Jc4gf+Y0MWb+pwf9NzU26MR8hznb6m0SZMpGN6o7fpl0P"
    "c2jY/d8tXEL8DEb+vySXbNnP8A9+wdr2FZPq+AXQ6P/Hr2NCBTaTm0A8U4w9bp47PaJKa1GPNBP3akeuXjST7a5EX21lqXhhcwQv"
    "44i6csXpGmdCxKMvxmTPobwAN/y7o+QrlXyunlKiHk19gCe4hc1ELnecy50L9RK1QMawsd3Rs+ofJGxyNgJxI2yNWhn09bzf/y7G"
    "+mdaJg1Du2i+qj/RNIqGnhfnK5L7GbQw9TdFR3/nhUfTM6lfbjyLgKg0TpqqsDC+nPot6M9WugXfz1Yn3RfLZbYzO2m33KK773t0"
    "kvWAK+qbaptTm/SFu++aT0w4ksS+QkHfyQTf4ncvEEAixbjAFq5HFm0SnjalwWoxyicTPIg7Idz9SzZXVeecvqXq/eABRaLbRkuN"
    "Qbb8nRds96lTiIviwz83mgYSS9/8ggGC9aJgNiAWVn1OyohhofmWxkN32v77l4ULxRLPp+sK0PR9hBxqJu+aSTZWusE4kDH82H8w"
    "vuhPdNpynaOqLe9oxf6qfaoNB4cUulLpaRf8pN2f/4FOGLPI+JX/hscTly+dy5djEhmhBNg3QB+OfM8mjxUczHawyidOSWoHDZUd"
    "fmSYo5E7A199x/yicfT11EYBdqfC1XofVn/kHMId05GrFt6mTUTvBbwRRMNPBjlt8xQr2YlmLb8eku8bIlw9nFpmkVCTJ4lFWQSG"
    "O9LfN1k/AzJCX6sDpr2befXlj/m1rggifjdjN/i7BU0q9bMjP4P8fTSQlHQCwHBhpJNY4qRjSepq65nR3ul/FDvxQJ2i/E/j4gVW"
    "B144ltlJE/YiYEUiNrR8oBar6N6s8fiaYpPVtcudq7blq1IFZ5e6e/rDfNJodKitA1TnskhDAg6BohNhB0Tum8k8W339kIXu7LIE"
    "zrsc7uaEFIgHDiF+u1Cr6Vr1aKGE/nUVGA+CGZL1+iLCdmjOStDEzuoZhc4LpU9hGRR9EkkLI5PKBRfafES8e9IxJqkFlK1+SrPD"
    "8P9VfVt12LmbT4Y7l/Y1Wrn4Gfu+LlwNB/dkFSJcHDDc20YcEDNMrEaOftrydVP/AyLAp5ZeoWGaInH+19iS0RRq5LX+w8T7q/lF"
    "Af98TKdpfhKZzzjQ9PgvOpQNtWpqMFgEGWCH+t/0xL/NdsGEu56Jp4V4OirDVPTkcyY+lW9nPk1Kj2SvgQ97D+iduZiid54kRBjB"
    "X6ZLp1ydAC5JJvYZhic+OKjb7cvhiElvVRffvhithsvaRSRr6HomtbLvm7GSS02uWlpZlKoaKWAob3apy9NVsMXRlVhpJp2GdkKT"
    "T1dsE8+ThnqJNFmcGTi3V/BQ40Oy7SUkMpvJrsciupmscJJXP5cY3GZi2qNr0mq1GqZgLNMPH9PkIxSXBiscexJbMJmUnYjaJaut"
    "BNXGATlDB9OaT5xZzjhPXYo6ojrxwjKPjVVAHYNZsvv4F/Cer2eE1CdT4uV8sNN4GWFctSf5Y5NnTslFtT3FxDca8VSP6jNnWBvO"
    "8fZHGBmeP0cIOXQM6vSZVs7UPqgnGQnHR/REhO8iI/4R9eKTp0Ltqt9DEaYGCCwJS6AdWGpLBC6qLKGobtyfzWms7lcSTovwekVJ"
    "BBrXM6tW+sKWVnC/4Qo1K71YeDWiXJrQo1w+zVRcBeWHHHJOOG2cXQe3VOtRS9MyHXQj4lyLx+qWigwl607wkg5S8REAPFOiHMrf"
    "VfHakx97hU/scWX/99ndud9jO/pf927p1Fd04M6j0KcBOesLNWcGxk/fV4X2IyHMoYMeHnrp6fy0FlzPj4maYpNJoDA046HsaGbJ"
    "sFtDjIg0CfatnwXXw2IA8EWGAdARln97PNkaAvBdBQbA9f1/t8/5/wWd/hdplcOdB9NxuaPVjr+dflpn+3dxb/vHcLW8E64o+bf4"
    "IRP2KGFkqeePQs5QY35wZ/ban9n4jlIki1N8CJaSU6M94oup/m4h130amPUFs1yHjkWbpoYa72ABVENeoThQxZt7qna42PculncD"
    "cNmTRfQFSumhJDoL9dXfffwtNNqoUY+7yfuImlA9bs8xrd2mbGZN3mc+hnKdk+c81Llz+CAXHpzN+pB8Oqhknaxt6G1dNmID+kO8"
    "AZ2zFllh7fQc28ChfFh/Idf1Ut0+lWMbVINBMiTYosRIGnN2MZ7Dyp5Wb5ANp2dUw22UXKvdNBtsyp3hZnMYHn/ddHuVg4i/5sdt"
    "7+D71PJ9feSxkqohJhn4THb/4AT1KrWJaNiYjQPXDwSVMGdRK788p8Uh9TDTnSaTTuZqppRXNnum2Dexr+w7MlfGV7eLhMkHkSgA"
    "wN9fmFrDYHd6FOWwVE8+T4TI8tyaQy40peW7mWGztKvJIbJsGreQ/s06oKa5THp3Lt0vwNskjbEaZp6qg2nMQ+IfT8lbe5V6b3nu"
    "E/9x79SrfSqQmC/87UvNBvU5MwEiYdf2vzp6dJVNKmYCv7/PEQ6tmwnnhOlYncPmpWuUR0QuttVvNSD6CVj7wWqfX+WXE0kl6dFG"
    "UQRzYYzi18zgdOR6wMVkBYPli8lEdv2/57PVYzbwUDPl2X0GUV0KzKBPjcU68q5+CcxiKD/6PjvLV9pZLlH0z9U23tONMBvMcMkM"
    "6NHKy6S/Q9sq6vdBuFCCeglYgv7hqndOBc8iNTNXrd/+FZNSmQh649YG07nSD5V4J5setrn5uk86HJtt0h4nCjmKEhgzYVUmjugh"
    "hfZ9g0wIRIZGp0f2W6u+bLAT/2qsDsdHNnUC/LDiDrZ+XrIo2myM/aHE75VQAcXwyOPOoF0sw/AAeGPaWzC22HiWhQpgI3nRxQLk"
    "uP+nyNKhalKMhwM169VRkHdJjRYYrZeEaCD2WJxNUePCGEEJF3Bkj+mk7wfOa66dPmCLG/3dnKI+zSBIIpSlRRSQyxkoB64QxYoy"
    "ybz0UeYMDWeSsKOj2oGuMBCMfKWpdyGddwWPpyZ5KNwsaDbHhvV8A8EB4IHpOFV1rgvCHV2WNVRMmNF0uARNPQolkMAKtoYU1n2+"
    "HDK2weixUI1gW1HD2213vz7udI/bD3vgG8BQ0Icuh4XSVqiuxEcwmRc6coO/D3KIIy9Q86c3b5L1bDKE25+kJLpPVgynA5EIChNU"
    "kAEdPlPzg9Kf4NhIWxB0gHqvvlv0U3nNHl48f/m/3OV73eUY5FoxG99EXCGrinD2D9kNcD4z8hWjyL6253TmC1yULFlK7uEZzq/q"
    "VvU+EaAs3lWTTjREeZVEjSV+t31tDDyH3OQaPx4gsBfW+SVuYRoj+dPzY8UTxmwPSBYTS3rPPp2CbUCRySqw4XcGNvyuCjb8zsCG"
    "38Vgw5WQ4Xc4J7yrc7kRQJgSyYCIjcHD7RKRgs/i4IGGNe1aLbOCtVw5EOFmPQbz3oQ8whhiRjJImuwBHq7mQaAO164oaIBMg8B/"
    "4uZFqgclj4EwmZtM7ySy8UuGA+s+5MgjveGJuE+PYhWJVZWbQbXR7mz/ptV8jvwKagLxK+BvS8tx9vkoDdg6uALc66l8jBGVnRCe"
    "oXc1o2E0dPo+Jhvil5swK40DOfH9gpIxb7qNrJlcBjdHa8jmBtZvFADhS92mR3WiQQzfw3/MCC+sC/5JEC9wYsse8D38yd5DHf+h"
    "GMCBNm/oc6iAUr2WoJEr1N492WELn8OfsFZa36wPBOcyeazKfiyQi8vJvH+d+sKfUu49Vr1w67nZbuE8m1wrsbMYv4yBnj1q8jbx"
    "kCfjWDaoNjGLg1U9EB7OyixTg3NiTD389ZgMmgjeMqa3z7AOz0hBMFOtuqDrl77k3UkHYLcNnAVbuXVaVidUZxHo+fplAFa+t6Cc"
    "vd7caWzj2SV3AVQGB0hVbkHlYkC87V0mJbEelAtcGIKDXSWXgZ728BPYebsIJu7CmbmjDT/bCZ7tBM92LmrhLWcB/5FnjxpRkpqU"
    "zEuPPFvUiLLRaAeAM6SiPs/n4E+JHAzseDmw7TN39dJUstYI3cubuVKylVw4DYDcGgLNWr/NV5OQ9iwnLzod9dxDgvX96IIE0Ou+"
    "ofHQbJ7cEoQ0GZNbkY4PnluRzzlWIW+ST3F2VbAjCY4EvNPQqNtiyNDiDN7RqYU96w8Z/K8SKIR5Tm6XqrjUIXP2K6X2LQutbjrb"
    "1TTbWXg5JRABRLwJ/yixl/F5YzBvVR5N/toDSpwyVw50DzaIFjLl7+B0Zs6kpiddFDon/yOE83LYX2Wzq/Ukc48yFWcYGDoBvU/N"
    "YYpKoky69jx1AA5ZF1R5XKndkRwh/fJuUlpzgcwGccpiWfpq28yvZnGk45eU75V6F2td1dIZOhMpBf4rlNKOjXpQ2Cyaz5w7DLKP"
    "DyV75H/Din0JU0GPI3B3617/P0vwB9nLDhLrQSNv6PRujzXwkNKco7rnhPfTs8wQBQV2Wu5MJbTV+BCEJZiLejopuScllSebQ4N3"
    "Q7QnVAeMSx6HSb4nV6X2VOaOp9J1VOaOozJnR2UujsrwLPReHwDeY2rO8JfUAl7K97UYxMl7uzjeRw4l7+texulZFXDsuzM0PI7X"
    "iBzCC/dsXlikMpZIcWGfwqBDXt1gPPXA8PCdqzGdvIedocQz9zF6bBjMiSajhFgQJ7QpvSqfE202ftoTl86Wq0NzQ0qKHFNVFWgU"
    "8opRoAcEKeCpCJP3p47gj0HvDpt4v9/Uq5x8ptHvU2cuomLqwj0e3DhwAj0ug/1eBnsPtZezdvHyaUX0m1DrULgPzNWrIAmxWGS9"
    "qDg1V4kTNZ/1J+uBo+rgqc1QtYfCQoVhlqN5rZUb0Wov2aKZMVuf1lWOKii8YQCfzuecWN0h2HAi16DLFIZfVRdENKtKL+QDFyVB"
    "JcpbuC2R80LSxTnMfy9/+uU74nplQkLhqdWhasJke/KIQWjkCkDo4YsfXycTWN/d1G54QwK02DlqdKrsUmld9MzfiPCGiGGGnAYd"
    "ZRIRLvk6JQaNMrUK8RJDkky15la745R2qgo0eoYlez4aNa3XACS/6Pp8Bk88Vdq4QYi9L5/J0MjIF0oFy1fShNSzk1urNvXrL8t8"
    "WgoJc2OR7VOR6C8Ta1M2PLK8/OKhNmyzxCcPjbTRFXEibWygTUWcTTTM5tyUpKNsKL+1uvO7RNlIS7PVOX+qOspmsp5mLygph5KV"
    "sLe0W92/AcC7vLrMzgm9f8HazeO/elepLXSn03kY3umaXqFscOvVzzohHOn8DDZsn+7teun2cDvS8R+qWTb8Q8bUV40EwwKfQLta"
    "+xxvXKC+HjaNf4kYcOOYvYAUQfX+NfwE4835NZWEAYgwITxXb/R8Vg+XbdkJNKJ6tbC0G+ONmkd/+1uo7jbwzjNkla5uLcx0Z7Hd"
    "vLJlxIFnW8FsVWqoV0yLrIrjrUomU4NangZ14+f25H+TSUlyxWk4vava2y6b7LPZII7FvFOTniQCbF9xuKDfErW2VJVS+hipKHw5"
    "6Hu6y2iZcsM0+4Evksu5J/rX1XpWrpOexwKKDuOgJuoPUivZjG//5Kus+Jg7Y/1TSxu2xxPnsXf5Qfyy0pjiT+vLKbe5TF9aWgtq"
    "a3PGmd5yHjdoShQWw1Pa47B8kPGUptf+S9VENM5RE3km1Z1YEn4FU/E9YS1NH77fqyeSn4N2dJs6liB3y4GjAZLPY2ZIOkQBg6Lh"
    "OzvuUUUI96gbQj+eOfjBr5KTWDPCmY2X97I62GlBm4raic03T+3uUrYhugqLjjTv2RdEdf1NUkpQFDl/QcKEPobGR3KAJ5fzrQAD"
    "KAhUqXqE1J8Ol1dyvQCQqkhbR35kazcWGmaUBHCHzjE3HYn/IeF53bNaSfKxKVEb5xpi3kzsX8eRPy88EFOxnr76j301wUO/1j8U"
    "AII+0WhVUm6M5crIwypLFXUpaTmn3ChR07b881f5uQssc4jqUx2t7rofQN0umQyA/kmoHHKF8p0O3+lQrvpTeecZLnX5Ttd7h+6c"
    "8J0TfsfBxllkEwWicNIbOm7h1ALi85k+Bu1YDCIXB/FhSM5nBqscxbg/GQeaLx3I07zI6ag13PaHi9VwIFNznwMeTeFe5mhpGz+H"
    "vMMu2iBEpVncyy+uhZgzdMuhAxv90lrVxa3KjtdBnl3NZ2qmEbLmyEb6IMfmfK2OTvnKtYxLWSPKya33WmsSBwhIPWHM4uNsAWSW"
    "PsFBAVAib11o8nGJAs8JIcFwQ0oSd63e8TyUdvp6fl2asnp+Gh7n64BygKDneuJ+Zeaz5lHUc9jeCd7Pw5zIgCyEF62vlBSyXO9E"
    "S/OXuqYpwJa5cfHLclRXeD32c7N9h83RLthGv8LK2g8NohcWXWkdOxNAw+H+wIGKPTE0XZwMPTjV37J3hcB9Mrxwh+gsPZTbEjOH"
    "Bll9n6PreGn0s+VGIHY07ZqC/ZQDd9rTW6GhUKHsYzJ/KX+Y3UChD9PmSaA/4/tiENtqfpupzdXyujAtj0nrY5GIlo8H6Tht4Y+0"
    "yYLsD80Sz89KrYbrpk4LsBKuoHlK8qLwiHkyj6jnz4WIDxewxiy3Z2AwupOXhV98uXvFC7DyzP/9ssbbQjaMs0MJREoSykdACVeI"
    "FEr6kgECmZD7Mh5Ilrzq5eLsTgQUAUrJrY3vIbnnitKao9qWgopZMIjc1SLg/2fv3ZbbuLI2wXs9BaSIv42UQBigZFcVqUNILp/a"
    "sq2xZdfMMBjqJABSEI5EAqD4KxQxl3M9DzHX3Vd9X4/STzL7+9bax9wJULKqov7pdoTFRObOnfu49jp+a+0l8BhTf+ZA9Uk18q/t"
    "NkpE9hLTCFZb5G3WK2ezRmvv6Q0eEGhLYrVeOfOGK91PS9ft1suYkJ1vNClneG+72yoS2bCX+JBdCKKJ7TfPwvL1y2A4XLBip+WC"
    "GzND8zIeGx/iGI2QD49Ez1+e9GpdF2z5xC7vmp6K/yit4jlhpvHTQg1HA/iyoIC3zCeKk6UvEsU7hBTDb6DTGq1WR62ai4APWrDM"
    "tr5eLVawtllPnrdd8z4sYvibg++ZgYTKu3WdjwBmzLpLt29n3cvEHim7fBcwhhYZjswmHpEWzLp1asB70awGBCQOxrDFQSZM4zpo"
    "VQSr4olpKpR4WeInRj0JsFycgCbxcSc7NKpgLVa0OCNAl9eVP6JA+RXZjqdBAhQ3JksIBjJ2gTf3pyOkVfT4au0AmrGjOI04KeSX"
    "8AQFzyX7hplbKI5xMrrQrvPxCot4JSe6BaLnAXe1WAzB0nVarylXHsf1jCvL4Ir/gEU4ECw6pomLMNUs2JoOjKusxS0kLIIFrBfM"
    "NXQ60PzbPNjgAEXvz5w5gZ0C882x/czwhxvDV4gLPlkFJC3ttOJMe6URXuEaMqp3TQKu1L6QYMNJ3YJ/5w51+Fg4lZG0xY9N2/na"
    "Wyd/tmm7mGL6TL3SOomus5MANihpGKtRnDxrEnLgc8GYdZi6p6KjDxx+YMAIGiYwchInxjWbMfDMF+PqOjQ/FawUqyccbruORsx3"
    "5Ga56qZOQMw94DILnW2EcnomLMYbjHIiBOxikBihY119XElT9XpN2eW8CLNG6bhMjDjl2Sgz1i/49AMx80zl35q9zgSGO1ioyx0s"
    "lKni5V62ZQ/ndDvA0YpYFVSucVORNMH7TfbjcfXz+XmDE3mCihqcB2TMUW8hFVje5VFoZXeq8uc5HX6ox8Aie76rERo39PwDGvqH"
    "XHQ+zEkndI6eMr+bWLMa3KHVDteQTo7h3EGmuOeUTfVC7ReZj8s0THd4YaOnh6JA1gsFlT6wtx+LWvnQ5szTL/abQkhr2tixoE2M"
    "BQss1LfKr0P5dai/MLB6B5dZnextyen9xjyMmnRrZ4bANxkghjgroKynTG3NubnMHFTcvB1VKTYYanZA4GWFoPpOficfkM2cUe0U"
    "x3YhcWVoQa4RraJuspqNhi8FSxgvROmUI8g8PI4TiC//8pcPePMvf7FvHtdb8BR6KUXsawbss5/vpTUY+j//3/JI0xj4y+eLANLD"
    "8MXfjfO5vv+AvFqnEQkwXacFGZotpTtJjOgm9+H8dYmCT1oeaGolgkvR8YE6K+IGLQtkg8FnlnWAt0vTdNPvQjt/WX/+GONQ6GBc"
    "5uw4wYH4juc6IpBf6eH6Cmc6YVwNd/FqPH+lbrvAgwCn9IrsT/ygXL8iX/IKW5Z3eBy/Ivv0yqyTV7MjuyBrCdouvEfURx1IeVzx"
    "dR4JTpPi1dV7uzLi1VV+e9PhJWI7qstgTlFqvwykdoikl4HQ7mX2rRTtJ0X7SdE4i666nG1DsXVrg6ZE/twWNdCcabyrXjdsqjCK"
    "6lLiq3DxkAfI8DK0w8c7JPo64pwulb6taHNauNA1s0mmC7NtKF5LO9xWeT3GA6F8WRSYav31nIri2+0NqJep98DK3xu08vVY5zzj"
    "gLhAEIguWBwgIG940R7LAcCBKZIBkVosvoMn0SNLTHOVPLYP77Ue1PDUXtcjLG36FRIAduY+4wG2suXZG+RBk3fvZDf2nQiOwaYt"
    "cCctMDnQeRgQtQvm0g5m4eqONny+zuHW5tmiFR+hhvpySFd2v3tfULTc0e0OzulpCBp4aLEmiI2iX8kRqzt1sK7X13kOytLIE1Pi"
    "NPZ0BMHKMBJZU0voov3QQe4quEBc7H2kQbHf72an0cy1KxAOZ3g/NwDh82gOYzK6y/MJjZMRsIzx6c1NxTfwMPL1K1zwoYx1rxnX"
    "woqMB8l/zl4lQmV5VTJh72jZvvPXVXk11kiJr3//+idD23/+61/9C63/8X/9v3dilIn5xZRJWiUrZ1sDdNbl/LB9sOXBvaUK826r"
    "/2ea2lngxfdmzO9/aW78G+6HNV6Uy5cgdu3h6ELMV/ZBSK/NQ7PXX4+xcKQKa9lxRNIIyOa+KXUBahjZ+JzFDqYUFzITBrlICP48"
    "jmQhEoetx9ZBDIbyDGaaL+///b+iFq7FB73WuXlAQ6gE/NOqc+hvF50AvEA/Lg25Wtikhop1kDbkzuJsOr7cADqHn7YVPfji7/9V"
    "NHRVOfP4AiNxllDnAVTn1E3I1LBZL2alkfmPQl2SfkGMmkGwETsH4yawkg6I8GlTSB/29OuryHuWYfveSMqYobnkYDStMN81dxUP"
    "aFaC8yPFU7MRkjaOQkMnKvp5CV0NjrH2TNwLTk5mPjZewuJnPiqeAfGd1skMaMe48KUP0tIHYekDc3WqemKHE8AV2ubKbxMIGODV"
    "4c1L3tR9Qk7AtPnX9TV3isBk6mjITXOY3CnNJNxxizSeEjjCAguB2jcM/Go6pmPveD7HdnWTsxqJAnUkY5hY4IJJaHv0iTRFhaJn"
    "TK8QszYcn5+PVmqB5xnke/Lokba6iPrHVo2GXyHrA/LcBj+7Fcscte6gNXfCXb9wMxrMb/o1u+hNtYdAjIko0cl2NFgvVgKY/Nfx"
    "6lTGGvU4q4X1Yhstf4SUPJq35aWoouUYXsc3zcXAyo6j9cnoFKlYICNZxhBCudV3t06PA23cakbsoZMDUwHpJv461Gg5/FDmRLwB"
    "i/AV98SsWL12wcFQ31PHgpXShE3z117fNOqvvUPGKlqtJ2nIYLGauyUA27Dzivis8gtK0pc4u/KL509/evn9T9+2Xvz86/cvv//5"
    "J8PGQitrrcjhygQRgjLY1WUxUq33hMNa4QIvHTzKbFxVgSId2S1LSdhUjUbik1JiX6p/ePV6jHS9MKRblJt4B9iKchvhdbk1lGhJ"
    "5xTn0WKOZEYgVJ+ZNk9HyAVzJYGOTl87GhPBxgZ8QqjTZgcBkYRR5ReCUfdGb+ZgriGiKCLXyhBgoEnZ5LhsidhShNhfvV6YGxhT"
    "n5jGHgzS0QvkEapsIKh32Gm570lbkQ0ImVeKYLWrsvjHxdDRtjxuS7hFzowA+P18OHor6gJxV1kKAwE4qKVsON3IanyUbWfv9Wxq"
    "2CIBvWIooG+U8kQAVeP8I20Lk8VycI6a0KUICPUr0IaYrEVrOfIj8hTnMjrYZm2Wy3XUpyNjMVgsVsMxXvgRZsNAXx6jXclYmNq7"
    "2spPMibec8vCASXbvsHkoPA+DhfK8Sm7DA5H8QdsKqcSCxTcDdxjENcbbn1NV5zCIFXY3+tu6xveOJP9QQbIEjLrcJYyY2qCgR+M"
    "ZaBW9jXC5i5CVsI0+8WiqmvSAisI1lDNtnER2TY6AnjY+8Ppe4Z/2Chi1XNaXWoGUWXPaDr91lQJbbNTHLBNtifw7twMJqN19W0j"
    "toMNKwQIonwtYxKPMRPgS1ApijIb4bNK1Ev1fanEh8A2TezohvlyNxgJaxi3UD/oHjL8tpAhqWoeAR8I75M4zthxb3LQOHtbH4l1"
    "NBLMtfaoCZg6HQcb9FiumrTvAs/Tt+g8fQvOk0D89C3CTz8C+AkmNxq/9pmk7/QT1z6TFJ6SUfwkUQ2jhRokGKTu8OvgoJU4q1TW"
    "1cQ5rpidflo0qQNu8wPWqFcffT5OuPelfPgy9k7RbWgtG5fVjmhSNAlDI7UzOqrXaX1Z5JSucsa56T5ouc6bQ+baP+sHz2JtpbVr"
    "aNCtOOhcOO3o6K37TSKTIHFexm/39e1+8nY/97YfayGU3F+GezoJVJWB0UINJkUEqxU8v9Tnp8VxIwKn+dAPwAo0g9/tdvWz23K6"
    "GVXt4lQORbE0yFymJ+JldBxGh+zE12s99xwf4lKRO5/ZSaSbDCECipo8uCTeyHHcjYo5t9tSm18Ad1uei78XTL673/dsO5jyRxJB"
    "OVuo5EsGWYVld0irJLBcGEYGDpiRX/ConIttGwOgnsGqVyG6tca9CdkLRsRinE68H7HkvJhQGJuk4wIOCy7s0necOq0B4xfhf2WV"
    "M0iZMjh2HlkkuKsRI6T6/uxlS72F7TA9gGcT2x1zqG/M9mtXFogVOkDTYGqagmrA71F3zcEIX1u41xb11+xCtW2sfbPTGrv324jV"
    "mhESqK0fgq7P3FsUHQcLEa72SlA1pHaJ4JEoHQ/ESM3RgiG3RsJqaQaLcnpdwc0p4olMpUbMEUFAmH76Cx2FDJfnky4WoYjlFDvW"
    "yapIdo4AyYabh2NhCgzKdfvc7JMXwm89afkfH7xfYeA77VgqcKOtJv5bj2QsZQy1vSf6164kRoYduaexTkBGkSgoNkWO1HzQ4oyy"
    "+nsxSK3bj/n44B0IuyFnYWsRzTdFAVw68vPEta1tH6pV2EfMA35oZcTGo9ZGNYYCM7u1Ip73SHL5Jr9jJPBJKVyI8n+l8Bv8FWgn"
    "tBaoGuRNKij0MtJRSEnL/ZLI6a2+Y4ipvQiqdO90WgeucDQ7ZEsl+exHMNm62aaLpWiqnWbmru8CoDOdesbdl3xe0Ru+g/EbruHR"
    "6vyNAKOe74i/uEw+Fr75e+3N8MvL5KPHEYq14JpuzPyLcnST9jSsDVkVgjbEj5N5oDmDgeF1/DsVLnYAVN4Un1LPioGL/nDBHz72"
    "Q7x0nhhaafaCDf+w0R82YiNsOh1o/nlNt7kpVu5qwHhM3npoKkPeCvr0+FbzXO1HbUd+c6d5j+OMoNI5Sok9NBGKSBGR81D1A6dM"
    "niBjuKniaKHOB0KzOq9CZra+tAIqLF62x6HILY3QY2RR88hkc6KoQrzwDT1YH0nX5QczBk4tbH5S9F9rwlyz9k5amSpCGhSvNgGa"
    "n8GWofKchTiqR1QkV1gKdk7TyQyPbADN/zznwZBDOP5U+Mb/6ujGCbbx+/T0/vn8OUhHM8BH/4aHeKKLKcLavVdocNS7lfLd4qo1"
    "BD63ZF5Ftm1h5MVPXcFPYkh2CUzkBj3yGbTpV0yybU24kg9eCiowbAjPwv0asQW48XIxtZpc/TlalYALffKETgXRGI6W69ffExmu"
    "B9OaMHznmb06O/zEmLCzQwVfsrgi4YhPhX/quagSmoyjAjAbH3LznjvM6XTdjIbr9uwwgoh1UYBWvF+P5oGgF3cay/63NiIzT5hr"
    "Ccv+d/c7RCChe89WvYq2tWEBnySQQZ9jd1V0Xb0bsEXHInu5MkHGIQs0DbaAPAF8t9S1SM9zJbBU1XPRW9guaRZeyODQfNpG3btx"
    "o2SM8EJtwk7gGPV6nDv/R8DD9fPEjZzNFdeHuOsl1jWyfgE2pn3/C/PNNa4O/vzAXv4JDgaHPQBzwOKLbwYftbvxmwUOpLYw8iJd"
    "bL7djBCCsc2sG4Z1PLKIH35AO5IZgY/+ZLHKw2Wk8NHisIof4D/lS7U1tXGPTA9Y77F4gOnNe/oxM/Sjg7/g2T18t/9FkQDlC5WJ"
    "XFGiNXKA7nB9PGrZS7sssp6kDYsj69AYLZbUuWgXbbBzwdaHnkwREIUkhIqSYURUtcNADo7TbISYUlBrGgzJMlVhXYhDadO1IQqs"
    "FT4KwTYgykMPtko74EW5LGrwOJxkaYZNl31PTYRccS9G5pBZXwvFpj+mI4IIiZMJrqnVsXbAZC+IDo6forHE9BOyURbXCQoYAuyW"
    "Vx2pUbcOS7itKOfoZj5gmM1Vub3W/dAxQ4e/Fc1uHbdpgNS9LFflumaAAfDYsmrCgCRjpFVa8KpUj6BUeHkK1w39cQmfjZoNw5IU"
    "yV5DLfi6pjdm7NgjbdeJ/AnVDvFQszRc+Gz/aMlYS8o6POy61i9mo7a6uESFZ0Uh/oPYVHzFUMXwsPPHjGkAC2wlHdj9iKLE+y/6"
    "dmI7cs83rUdxwUAfNnPKMD32ZqeFatWiV2Ltmqt6e6Oqf/+YqhP/WbkFZ25iOcr4BQeC3sLMhwpx8UzS+dXgU/3wUYte75uj+MQ/"
    "Cg58fI5HfD0glTBQXNG6hoJ04cHSvsDS1s/Lyu5nluxyNcJITqqTScMqtJARwipGYcrtiy4OfNSBJfN5tFgi+FBH5C/FZ5FOzlqn"
    "+ZUPJTon5/95q20/HvuytwKIMmmCKXCOgzZqVuoXvLHFN774xhbfFElG36d07Egy95C4I3jQkGNm+iUZstgEgmM9PY8zVZu6bNAn"
    "CLZQcjWeI5uP88u6hpwc6FrHmkhHPQB9FsGFAzQyZ+flZjT6d0jgSFMM5wZ/cHSTk460XwC0v0FvMnF5sSe3qJ1HvykNloglQLZx"
    "H0SP7smjTE7XRWQkMW/anwVnBAXuYQeRQYxedz7NYR3m8InqiFseZboPX3uCX0fm1eOkfIQXj+UwPyucj7rmeUE7TY3m+KQ7vLm0"
    "Ongcm0HRuPKmfKETRxY2R+4gE00c+Jj3WeuafemiyOfUgAvTI5sGNmCvY2XIdFMh0QVoiNn3ICA5CjLBQp/soh7QqtjKTuxF82E2"
    "4b4cnAzCIl2444N1aQ2ka5NC06e5CsUqPDmt9XlS5b0gBgSX09dTg7z7+mMICnWyM5MMjw32ou5WT5JB5vjgeDTxEe0l6cylITLM"
    "SEodMxVIbhkVDo1nDO3cNEkaYkkYKB5aSU9SbBisSVzebXEDtcvIkpFsR6qcJGRbQYS8Y4965lA9sCxJ00Bk5jHsUG13T+yRir09"
    "wfl4YP6A42gdgqnchgfqhIelOz4nPFyTIBrHF75DjvcJ90MUcrhzc5hXBg3742x0MZ6HrXEX5iU9LTkH4k9+YRoHKzU3Cc64A6SQ"
    "iHeTmPtcf9xFQ4WGxkmF8YHbZSBPrfINzZeRLXbSBWLINvdgW9eS+APXvGKXrJy428kJo/Bci3mjw/tiAUM8TM+H9wiaEdbGxYKn"
    "nTcIJkhYin1loel4D3BTLoeDHGFTgvW6hAs4Oalkds5i6ucVogQrIhZUn6Wvav8p7dew2Xdz7hw6VPpEhr42ImN5X/jhqjTbpAz9"
    "n12bnaK9rNSZDMDYla/L7DN44Y8NKSrhCCdg0JRZEGRv/fXxVtG9lR7T+sHnZBfcSU2LwCRv9nZ+BejdNyUBdISQ/DH1F0q5AlYi"
    "/rfwsNYz4fViRU3ypmeWUq+jI18jZU6VhXLkJDa9bGhcXXf0SI/Zm+qMoHeB+qSnWqPb0qRYe1TEmix5qSHy5lM06d6HNEnHJ1Zk"
    "NSqzoixPYeYOBrzCao4fjG4N/ZYMNfGeHPVEh3bKOgn7FB0AeR5Ssms5bwAngJF4iZZN9Hb1oypPZBxBOGrRedl8AzBBM7NtVq2+"
    "Ipz7Le1qs0TkajyEF5jzQReiEpUOhHku6fbGU0fzR/eUqY5C9jRteqSdc4eM6F34sWegOtS6fNmhrgxMAU9OHDlxZbIiSa4PVC8m"
    "K4K37smt8HgUBurdR3TotqUbTV0aCN519zBsb6a57lSx7Q4Y5ECFqo0g+2+qLuIwVVtA4kzT123lpB8H+noDty3LX6GdEfsp/Ndd"
    "6T6yT3BLSAFWlxS4leM9nG8OCF5EsX8dX8xKzG+/y+wvoWZ2PoEDsD+OIxXpSh5xa2ztLrRj6NpUd/A8i16MouGm40ozXngS9kas"
    "JwDwNc0xF6H9hPHOpt9v8M3tcSwdDaEdetS6L54uBWv32R1YbPR22T6QCUMk6udS8O5dQxAl3FjJFl49jgY0byWMh/Z7yi4Y2kOS"
    "z3VefTDHgKxkPF45chY6sl1V8o3QYdN04UrSf5gRxcRbX7WrN5hF4GTgPd4IegJntavqOEl6zvwV2oS3tgluZcuK4/p161mWKe+9"
    "LYoslxuxdj1h7TiFZOo2ytStZNdEizhliQ1BfAH9IiigeDCBJlHlaGG2VBawYTbKrAzHyH0F3awmx6o5jaHO0fTcYgiXyvYArXRY"
    "kycKzZvlqxoRE5NYRGTEwN6Jy2Inw3t1E9DF8ZQQBZ2W9fYN9kLVC4mL4bc7Slm0bOB++BBQ60Y4a1dY6hSsQPQqIm1UgsXP8z/M"
    "qGi4frZ7h6eDoJFp2jQdUTna4oSK68XX5lVGj4T8lBn8TAri4Q6riumg2tx6vZ6yKFT27zWoMInqGKYDu5DItPi7NTvKbXWeUQ5G"
    "GZgwNQ4c8HLrWsd9KLS+IcOwmaVnicgigZmQ6zrhkOFo6MnxRm+xgLlwVX0dVoWVeYDinrOGEFSrdJM8zrxR/9aYCB2e20K4zXRU"
    "zt0aPvJ7ZLBZMbzLMz54/bNKHTuQ2PXXA2ykQMiwuLEU4js7BRUfnutCfjtBTYD5tm8Dh6xewdLSDIwY64g34HwSnm4wzQyU7VyX"
    "lg9Uq/6kLrBOhKpNSNWoRZYkB6YWOWUwBxML/IlrdbwL7m4nUc6GfN0200WsovJJBORS2oBTwDTe1IrVi62QR3gKaIxpLzMy9G1a"
    "D95IU3rAGmyeGlLTi77Ry9fvnuNNQ937ib40TDlx38XsWDUHTu+qZ53u+QsrtZX+h6z2C+LyVq/Niswn1ZSmuHQSrmUsABdYV+Iu"
    "SuTVMbLUTXdURbbNpsndCrsk3GpfrznXndZ3+AnXLZDGXYZ6wrZsqbr7rqixT8waAyv92tRyH9cg9etaOl6eAKbAAYd3fSjeBncd"
    "J97ms0P7bI1n3+GXGQspcKA13NMa7NsWAVdqkPvuzSgbTEISqeR2vb7fCZI6klp+TleczG5Q7gcHw/zM/I04QIl5fgYOjqkPTDXz"
    "MxjADClSbm+jtNceDUMltubWMPSsSl/RYqd5ZZXjaGTvX+Zy5gxQkGsnAouyCeAvXHgpsq3+LD4HTnfyREwBR4Yl36xHzrAcS0Mb"
    "v8KCxTa4TCzhFXAn3gU9NMc/7u2iDs2rudYTBJU2Tm5bl31Rm+FkjvuqoWB1dp6zZjSe7EHFyvbIi6EiwM/o4LJNe0Uu8Cre6zwB"
    "G9fp164XZvCfi2xbO2mfy2jFx212Xds+z0eZhS3f086hRLhCnwdc85DfvBcvZ2bwBZMZnOX+TOVJP9sIgFIVoPpLMjXRiLbagtM6"
    "EmYb41uEm0X0j4F+19kQvKb9SeskXrI1vbsP8bUxS88WCzAdqUfr1KG6eiSYb6AaQQg61baEcmXXAuAThzfxWg2fEBLECybEdG/2"
    "iDHC4fW8nI0HreVqcbEqZzNwxETDpVMLl794lycgAMi0a71nCLIsrihWb2xFB82m7HL4EU3NJUsQbusKsfQyf3NRzAZoveYDRZeD"
    "eESfHHMertYC22JoRzf2U0noibLrG1hEzf8kV9/MU/8UitpY+Iax3+hlQt8To3uw7YfbCLZ0bub9QYQNvkHZTQ+nNI6dIfxj5y7R"
    "Qeieq+aG55Hvw4btL6i8+VOgfplFqYO9ycOWvxeVRxOAt2fauylCUDk185d0+MzpljviNaoU3LqQnqBTeCvJG2EWBANsdKQJGq4c"
    "BQUZPxp36eLXDlgCN6pFaO2ghEo2XRgVFWptykVxk7Xx8uHKDv3spovBhDmeefxk3Vj76sZKrx59wbq03roJmabZz8g/sfjGARHy"
    "XM819gkc4tWeeiN/eD+RoUO8dUl7bN2Ji2C8PBSEP0rE/UyK7FjH6vdWy/LTnluGbUaiOG1bVD5EVUvCMnXv7n9ZfyX+yJtesjNp"
    "M/BLvdN6009L9KMSvr5qffKmd5pNJOgXyCPv6PwBqyKd+c3X4t5qV0eGawiUgzOrGsxCL4Je3Gu9IWk5voF3ZsZ959MsREdO6WF+"
    "o3Cgnjked6/KA7sqj0kN6LUJp53rhcWEocM7rHooWGsMDxWgk31vww37mCO6AOPeEYS+e+poF7tdYo5qrkvqVemBJcvVRQqUF8m6"
    "oSz0hjjFFH4DCj8Tb543kqA0lYgTTw+s0vZY5GGzHeAO4TXz7fYbGwAJMg9lb90NaKDeooGP6OBYuzE5bnSV4ZfH+s03WFF8+R5H"
    "+DjS8g8mcUFTdzNjSmpSQ5XGx+a2jj4gu5rPyypHZeaRp1q0kecdbq433NCPRcN9cIDh2Cj0X7SlWDjplB+mTSUJvTamFnM953U/"
    "OL+YIddbnFttIs+fI/V0rGqscKKHfZA0bZuq2Hle1ahRLUr81t51Oc6uy7miXLs1KVpL08vJqQ0Wd3VXMxk6iRivK7lLs8/X4Dfp"
    "XGBP75Uhf+YnzneNhI55U8MCDqaLahSo2ZSVNS9fLTbTIRhGYTXlJ6ufIauZkwQ2RgocXseDDQbXsjTtzXlGmbtoGLudY/8xHMLm"
    "vD1Wh7N/IGn+B3AJi7wbvm7UBXbPtkFfsvhKlU5uHtoyCJgHeygigcMLSDZxMfEDI+p8lC+ARR8rJdcPmLNGrw60roeidW+kJovN"
    "Ou/PlmMBTGEVWdmeTuOcn6binnkzmwCyEfopTMIXJZsQ99QgrZhLNyGF89kmAKQZYrg9+/qbn3/52rvFusBIc3rS9cYiOI1Xee+j"
    "GWSzJL+ebV2YDMPlJZMs7ONhx/kSyJ53oG1h6JtL1R7IoLPYaymMi1uuRk8r6D9HwwZMbo+4VU9k2NbMZgC6ax08lixpzPNOMqOo"
    "dvY9V499fWyzJGrC9SMfTJoCZ7XplIWEO1JtDWvLVNahBoCLgLngSjpXjWej46BK78SsGd+C9QC7HaNb6KNRKM5eiGr3WeWz9kj3"
    "QF1Lt3a6EQbGevSyjjL1B8CvWCOxanakUkOQ13ESMCth87Vg2dCSvDJPV5c0JZ+c3O9Qg3XyZad1eHqa88NvRGciMvjq0kKDy1WM"
    "z7RkkeUxrlCEV+npQGZnyIzQt4eXecxmGxXzSEeGQE6Ixh0uAxynS4EcL+oAzdCyIg3QObMO7vjETFxYKxfeqgBGFgJqpnrkpcde"
    "HV66ON+ZwDjo037wlNY3yPN8NiQyOC4u+U/RDA+1XPl03ofN6Fyzt3Ey76Va98W/bQRACSIXmTZe7y7Z15Kx90elueWra/17lWEF"
    "Aumq07pac4ktV4W3zwh21lvgyaAQ/l7TaUPDBNWh/R0+B08GGD6QXfba/bo+xqf567h+vppHT1onFRiC6oqNxQVzLuCDs+uaq0Ht"
    "zHu/Bz6PbJtmQ8qeSjYbZEDzFy5HkqeOls4ia9I5aV95Zk70ThYqsMhsY4BYEZXmVBMmvFhEXm4xJovDX7kZ3JStYH/4t+wOd7TI"
    "1xyv/z7w+nLOo5p96ed54j26B6PwH4g2KDhQDrjyE+APSrDR/3wYhDZHw2q8vhYkoqF3LqKXVuSc64CdmUdZnbQ9wrPo2DsxU1OZ"
    "YcXQ2VO58q5AsQbbVPOSFX/c2Mu5ZCvhKLnVX0H69s8wYMGzZOh8uYu4nI7iiYbXVaC8v7nr0//gAI+EhBZ4x4N+p8VohB0JfP41"
    "0B69Me5jwR5T5mMIoXiIQ40jMDy2gxJ5TCcpIlCCEFNNk5XFZMRrO2AZ5XEm8et5jNvr6tmH0mhOn/yr+yEa0zZMUNHyvHY4nUen"
    "03EYi24RnkO3aycTgVvXvAOS6zlVNq9TXIt1FthCncsBVyPLeEXVlVwPp5HWc7j6D7TCA1yPigHWG8NQDAN0D7m7XafrOfK3ZS6X"
    "B5EbMb6J2q27ki+/gbmvH0YuNiW4M+/bkJCN2QdDpg/i8EL3aKcgCTnQFx/Kiwfy5pRvYp4O8KpOZMPWs9LckGfGCQrrhJ86dM1K"
    "Q+7Qcw2Lk1v2zIsPiXSd0/ODYoz5iOXsTXPlN33lLGT2kmPIB8SDe+KuA3xFr0m0hyZN3uUUYbTXTNReBolAxpL3XNSCgtZ+tYgA"
    "Hniott2pOrD6xDD692yxfq0ReeeMaEKyBtqwp9dJZa3RbLm+zigU8CwA7rYJWNfh+397PTbsANtxNZ4SVD9E4x6vNYIL98yat0Pw"
    "mbQ9rOl8gWinyrk7kOGg1O9kex8rPa5cPIboCWajCATDRWcI26J6G6KOvdkwlo8cPBQj4mWM4I9g+ItuWNvL1x5iHFoNkR+gCGlQ"
    "AKUEDV5xNqa6Ai9+PloxgbAZks0Sb/RhIvScEmPH5kiiG4Wi0PUAuYTYhbmgpsHfjiphvonlZOq7GG/pgtC9lVqBfojtipPzQjBc"
    "vtpNGSe11+DIFure/YN7fJBXMWtAQcxwOdFnUtcM3MYbeTokXZJ8YQJGQwEtk7srIM90qJY66wkwR0x78QhHDbJx3ZbaDYnkg8fy"
    "NcnFYj88Os7X8thVIo2ylTyURkoltr2jptgTwg48XTekI5M2QDJiPfbC+jVLW80XUzQOqVEKiOdgW17s+xf7dL9sb9dBVYWECNe/"
    "UdQyiVmnqZH9EAMP13G75KQJDqYnWvYo26PtOv+OlNU8mDIDto8j6Z/1ypLujCSnXXoy8Q0HC9CsgBqELid4CSczVn1bjg5ro3DH"
    "Tbi8+QUpxwAfWnLrFg+xdX5ljZ1fibXT7t9J/nBs0CfwrU+tNaihDJ9d/9VU8UlUrKpRpUQUtSDAERD5mN+M5T6W0geR0LeOhT4t"
    "chEXKWJlwvsYhK2hdwFlA+snFVs48aIGGiTEBzA/inQu8G7tdZBQw6rr60YLe6oFhxqU61vgfsHXbL4IUr6EYI1E21B8sDwgmNLm"
    "YGRM0chapcQ4Y4aq44INc9hiTUBKSpBT4a6GMbTVoFeIbGcU2c5UZNOPr8OUlAFClNvZ3olXeWs8tcvivYc7fgZPocomlrIcQ1sN"
    "JFej1RGduGK862Ok8zGl7Y1bSSgqnqklWNkEc4ojw/rZVFKQeQbO3OgQv8rxP7aymXAwRbf1tQvckHM/4EZifaYmWDErbSCB47au"
    "s1wvj+zyyyQBs2zrerGY0OpIhtgZ8UaDhUZ2iOMn08idtbot/l90onxIYBjJVUrFmvPG2fBCjRIw6cAvcVQwigiWeiofEuhS7fjg"
    "dTm/GDHREL073QwEWfdSrS/2tDXdYw5E5wvjbUcrdybAWxETbphFMs/ktEuN1Tmjp4S4olLIbZetC7O/pyM6jCagARZRc6wiLDjb"
    "zdoz+ZxYu6ctNoK01WIQmK7OF1FlTEQlgXdbhtBZbXjdV4Fhe1TySvoq8tjdGBj+15e/PP3+2+9easEDWfOj83IzXXda4Y64EynV"
    "q9cUTc5cT2100B0cwn7tKmbo3tVL0GG/dktZvbXFa+adC6qeblHkFDZKfS3KdTRwNFVyG3K4TRO7rZ8tdvEdM7Om6RixOxKIfUdH"
    "ZChZreKUVeZJlIzP33jypHXHDYWHPzdj+MtmGrOvSiKlhy93W4VtDONkNCcwfhA3H0bqmL7eWXYu7xz5o0RSeKUjFSKjjwbbp/Hx"
    "V4v7uYNz5fIOTM8+xaTbFSozEXS4dXkrCgr/fUfFIjxtZqh2i4VBIS5xmpdNE1T672YOmResqWJT6SWqPHknoe0dcGvvT3OGJSLg"
    "eaRiMiicUJ0VPSjMpPoZhsHET3HRbEBBb142ar8/1lASMjQ1U8Wly55+kqIs3WZzyE9dwneNvzR/eqQvlyeScT01vwTeU2YERuvB"
    "6xGzyIHmy6Y/NDtI7Wqlbrnz1gPsk7kNd51FafcssGXBLKgSJ/DAglWDQrm799X139RyGLup2aY04TmemD6CCzm1iyyyNDBSXVCZ"
    "HEw4BvGt1e2a6+vTWBLint4Qthivh2B7Hk5rIXixWcCM9dWi2umk2ZeARPMRB88zsYsDLTIPTianQRN5g6EvvAme6LDgd+Isy0wI"
    "7mqFRPOAybPRIPPjfuHH0yKRYfgWR+4rvVNRc78e+3tBjbYJ6u5zxD4o+lUH+pzlEfW3ZlcexeAyXNf6BYGXiRCdGlQXOlKcxmio"
    "6hoKspFoMietNnyZTqQjp9zmIQQYvX5QsIeCISH1ZmVmrAeQqnDdTE5PG5ShWjqD8jj/ygyh+AEIceclfOB+odZCfzy16TF6IZfv"
    "59ZGwb/LeRFwl7myGY8RS4VJUKouSIq7BapibiV0peULXEiBwq4vLK6qK9QaV0qzcWn+NMB6OQ73KCAA43kMjcsThScVDvxpuYxZ"
    "z0iJO4dOdpimPuaZS2647Z6I9F/c2pXWOx3ojGNmNB8n49Mu9oaotrMqinrZR7IYjjMLXaIWTsbRCr56PTYnWJtPMwsgeB9Kcvc5"
    "Kb9cmDPsNFaJ5WID6j1/U/cfd86N0YfenOYQGBd+YOg+yUWBY1eWR2jlWHSBUYa1xQJ9KT9dtB5zWUEjIrdec466xHzp54ebacsa"
    "x1kmhOOCRfymuBm8I+vJe6naGJXZkqb7Gtuwc4OmQrdhYQgPiuhx5TCtmkc/YTUUFbtY1CNSz6eHiQeBWJ2HhLCqo90gpel0R8M/"
    "3hcPKZhu7I1nsUJgmiCBALBTyUhDK4cayiD2E5HKgRU1Gq1FTEHuKZ89w/mcWv9IycOOciMmLgc9OFDRJrADtBvJjKB6W8dHGgOi"
    "lojAROwqJUD0cI0CyJJ4psA1/50ClhzpKfG+o/wHsitk0hVSzfGRNdzcH0LPjGAh7tTBLhlVwjUqYNnW18pxtw36/wERPiWRhCyq"
    "tlnEkQ4QruMDn7mhzn6shfMoODQng+XpyWBwGnNQIWc5NA0bmqPu6mKtPp1gbdACMEAn4XWvQ7anr9e8PN1BfnXh39zZUk+U2N0S"
    "5M4NfHXaROo+8ShWdhQZNqOjSMfBi3XeHlKjgySCeF3MvAOLt9oeiIFhAPU/gjkHlt3lHUCNYuYmpBOPH7lffRpxe8z6HpMK7+zn"
    "3BlE9hdNDRzO26WXpmmEo9iKOUTEdmTDxRMcM5oJWxCUUF+Kwm8KVp5i2oR4mHJ02Kr4i3/CjkOTG8wEntQQPQkLAYpjLICfz0+i"
    "XXqaAD+qvQMvJiCRbm00NWjHdmcqc6htFshyoFr0RJMXWdvHFc3kQNKhxTuuK8lbLTMuNNhabD3ilM+PQxtx0izy+V4JB3eBjr9p"
    "7ezXgpillvB4XTh7y4aOvu35PAP1S/mNOhvy3vO5IwqXPiYtDJKtbfAlhfKTpSzgJc1EstG9n+rePIvUuc/FeUIIFVqzXN6sNfog"
    "in1OZDyVkxdi7qrsF3TjFZLVkLFGR3bP1WyoZhzb60WRJ7KS6R0fkGQerOuJ279H9l6dxIbtMbVI2gV+DL8KabS5zCCW59Z8yB96"
    "FV+3HA7b4XBGEHKyAMjCLXyZmAtKrYbrRfqsZiqMi1C8zDOrakhimNwf5PRuYhL8JGbBG5sGa4ImpT7r8UZdvjXiiZpa2Mc66/iP"
    "Itg3Y4eGss/74Ds+ltG4zHIYtyMOA6s/YDFqmMEhR7CP61I1RsxwvW/o3+UH9295Mw7qH9s/0cw0dbGWCseZDnwHV+bGUeuON6lE"
    "gRCqf/WZeoEoDSzTrNnTGedSq5wPrasEDiW2n93xmScoqLwaz1/JF17pF15Zq43XCDj0fNip1ZmP9FblVYcO1wsSW2BLvYLg1VS/"
    "5Z/8dwLPQCqnutX430e+xqZ6IPGk3SIRfLVemNKjVzCgvBLocN73hUEiXsmEvOJAvjLNfkUy8aqUhr8imTC/QCjw+Mgu94ZquE5u"
    "XI8sq04c3uqDOX9m3PHZagF9lkD5Gy7FLpKO96sTjlVt2B72U2x0zkAn2sWr13CLMxxyKQiE41l5MSpCKE9iW4bheputBJ7UFAWm"
    "1l8txKBfu4FVvvqMC784SgIVxpUCA8nLkdUvdK2IN0jVEf8K+ghywTuIofVCzAzjtbcxS5wkrbsegVEqYraoIHix0sEUWE8CfZrR"
    "5C9bHW526XyoVcDNsSnF5/l4Dd7UNY+5Pm1NmrRVU7ZqKrAVdZTwJjQTO9qOmP17iRgLcSvMmYMTQ6Y3cXVim7A6I8iUtIYrM4lw"
    "BV3Ma6ZgmQFPVWrj73pEdYcHwnLrQcyyR75G5Eo7U4xU5ztKpwmgL3FZqEX82Blyj24F+S0suNN1vDxooJYUAoiDoSnLtQdVsV13"
    "zFILA2LJFpjxsF8yBU0XR5Vp8WI6hNsmfhVxOr+r+d9ATB8FRmRYFK3V2XBB6RP5dhRrGiUAeNRKTJrtpAZvm6/XLoZvYKHYpgk7"
    "e1sTo8bJm+Vz8echg7vFwyaYOzoQIifoD28Ox0dfLr4SbxmJaNQqR3Nr0LB3ftqYvWLvSZyDoZi/Kghej7u4eiHy26/yPLADBuFq"
    "VaJWzRuiM4Si9Q4gNeZDRlgKvcYuzKH5wxgeIY+gZh3Pr4/QHiBDuYuveLD0mJHe/A0DHKNRjEIcnUNzPbmvS88Mgbcpj++tUFTG"
    "7sKyngvVBGE+ClCHSZ5mJfbDKASxAWrZSgK+AtvTikhgPuhixXQBB6lz8R/Q977TbzjMD/Oz4/W8sJ99FyVaMz/j5yGMC07IX+ih"
    "Nm+qOigivqO5+sNCcX5gU+MBtep47d6jFMYMouKvWI/dbteyKbhWOQQan3YBa858UDYpgMzzJGkQRPfLEJKsLe5YL54//enl139t"
    "/frd99/gL2mvOQG6F93Ws5Hhddbrzyp1/MfUHklwfpzmxB9qcIw3J4eQQ3fcvtnMlp78iWr9vH4C18/g+MR0i1yV6weMc8B6VVxj"
    "75Slicfhf2mI+NXi7GwaYGfzcMRB6f15ABGxiM+hKnRdgFsCHIASuBtHXarIvyZYT02Ete6KgVGq9ppxQHQw0FglOYM1bHjCjx20"
    "vOqDEPvAv1gm8ADBziPM/fPFMVBUHmFxmqsmGCdmz/YJv9ttQCavEoVPqA8yGz8jN5lqwhTnaVLtwnwiyG32m3lq8xvyapXA5Kc+"
    "3OZtF4v/xU4UgS2744WNQ0MgRBYA+u7SJetyNXYMD7HnnU36Tqqpqt7ao+zt26xnhx5FtM4tJcyekfXtJROgzbZ0ypd0YLONoTGo"
    "KHl+l8DydYUhGm9KC5wY6v2cv4/EOx5eqI/QxQNT8q6pqT5mKznYlyI5aQgUm2JIyz2+ZpoRS8umtMsMY0jT5DCjrQzAiE922Y5D"
    "7KfJofnsg4LW5IBa+/mn3nKCeWEpe6K8odyOZszPZKGtaFPOLFVTwK2l+1ZPWS92m7tYNJvdlVnB8pu2yO6qplxq6fMLeV74RkwO"
    "6WficR/mZ4R5KPanL4vAQzqtNxXtTPxQXYH0pvL9erBzjwxjHIo3VQI7kYQbzoaKFHG4O35QKSlOhkemrS5w7423IhMF/E3hNSW8"
    "gQ+EipU3BZGT+v57mX1HsoBvPbYJrd94x5aAnFOXusoOb557BGCzf33P+RtH34Ohej6aJ7kZDFmYfrL8DPuzMuRSMlgv/4A8h8kY"
    "NAXDzVMvWCTUCI1DQDhgyEa0z/yCxrLSqqSss7PE+4dxDM4f5Pz86XoPZICAb2AyEviNhK0spDbZroEmPVKTm168NpzTEIZwYXSk"
    "Q4ItZpjiymozIrDmVltxH8Wz9lYtlxSWQZg30btsM6/bYuiwjyVooEP2h9GF41kMYGv4ttWPWE/tLA4+n9fdh+c5rfy1eIBcE1mN"
    "SOrXUQz0W3n+lhBsfP4270kHFvlasdjMMnKJ1KvE40iSqNPNVp5KCkHs/fj2vfztg9ZVvrS9XUj/BeqvvwP9bTRct1m007rqtF77"
    "3Vu0E3gRws09Xf/2O/cwRb/n2ZHfiWT66QF196KXQrqXEQpg8nAmPnemuDByWW/J+sog6zXu+MVKQ0AUqkt2hMf5IhiFXd4+lcl4"
    "HTDh2HBwoGH+HrrVmPeZoZY1k0ePvWiKtMZbtXRwdeHdZlQF9YXqC/HyLnpFlJjUwwUb2LRdpZ/AkdArJEV5pu6EVLyJ0k3TNoJU"
    "RMMF5x1Wafa5vgz9bTdBJl6NfhJgCvpkmbVUbTNnhpR+zqwUzKqs6OAPAhju4VbAwx9ko7Nq4VwZKkH+GTynqerY/HrIn/fsT5vK"
    "MEcXBkxysmFcJoMy4Y4Xo0i6z6DpA4AjAxtgg68MeGDxV/4jbosOLfA39qnbpHUOzhRULANE/Jo3gY8wZLhvte4OGezLoTAyCSsZ"
    "HuH5+31OKkH4WW6bQLNLVHguccHClyUKpVHV+laB9t5tbUr398hmO54PoEoneNGtOOLd+5KgBhvQQfV8yWPTnHKmo+3BtJwtR8im"
    "JUVm5hAqI7d97g0z8TiAy8262/qFfak0/mg1hx/MybajlZ6mebQ261+lErNWv82uT3iTfOtEq3KNNaGZbh03fxHn+72g+2+vDtmg"
    "6Jcn3zLVLmtrfyuAapHTPSZ7xiOhX9QgLdO0vKa2mebXtTXKbyC0JSmqsVKX2BGmNkFjMZLhlf8NaXgcnz1uhV9sypWweHr5kLhz"
    "MHg90Fvp8Uru70dmIz7werbqx/JtpHh7o0WA0izPcHkm3cuGyFt3+bG4y892wDoPt6FE1h8dfNlpfXsyOaUcuswlcpesSKqeyHv6"
    "gqUF0rAi4lxJpoKcv28Fb13TqcL25wRdRBPw97T7elxzE3YQZ+CXMXzhu0gB9i3/nppVVnu3lossVj1EGe/bHAZ6DdseaJpaecJc"
    "G/m+aa5627V3OzpnOfL3tQrEbZn9e7ejh3srkBboqnptloQuouw72mr5qK7N6eLYrsEdCN3isjESACYHTYvfx+Eejd7hXvv2BG8h"
    "DqRrjhxutzNZO+GgerDb5RabUjZAlESIrbBv03G45iVExO1Znmj4hsWtr0ELb7LHgBF8FtNr8v8ncrzMytWFmSVNHi0Cx38Bs/Nf"
    "WrNORIErwnRPr8Ns1vBJGPrktodmxzmlvos9lXIg0OqtKCwbhISz6yg5HCthMlp8WJpmtpBzq4OZxvrZhanhAze2Igl5YwufS167"
    "9ouOJLHJnRFK11/kQqckVxNxB+s6JWWBDmOQsLNDCeUpSZ/Nr778IkmfHEb0LMwxZOoRhXBRNKaZtlmDJoeaNcivu1LWVPR5qkpN"
    "rZPDjsCQynPfIPf8NB/dhO8ONuAFX0QRSLmopxf7Qp5+77GeSU0qE5L9ItCpcXuPLtrm2x3zXpElIwEw7QuXyW7+Vn/G+aqCeNl4"
    "tn7vaeDVitNlfvb1J+drKosjeGH+Vl7gi/ievMAXMxDlJbkT0SUNFpVPRXPQT9K/xU2hBjb6FrE/4vZpmaABIPfhcfmXDrt8lx0p"
    "iiLTwhkamOYYMLUd0kuZF62jDGiP22mhHeuwC998MvxTHAV6udgQh/4CuF/mDDf1Qplmvvw57x61zHt1TJ72ioq33hdFfT3Iqvy9"
    "IQ2hWxyc7hM7svUhXrU+l4baga2PsBbJLKalUg6p9V5tvvRddl6qvZfOV1Am+oDrrOlBZs4mUUq9w5CMHGqVN6UkZ5mEaxHOMujD"
    "mZk9pIphqj3mDNQrQ+D6Cn+6Du8O+jZdYcx6BPSqT+F+LkN3hl92HAd8JEwtPywF+2HBflywnxy00VLgUlk2nKa7j8121lOtiDzz"
    "y7UgqHl8tVK8eMp1rGigGuDIeYqP16+xgMoASUV0c2ej9dVIonFwEmtYzmo4WoU2yKAN7dixxr6xNHUIzHpYpTgGxaclM25IzOan"
    "jRGPgjO9abxupFyF8eKw072MDYEu4Co2+JFOmMI5EwCf2Z6xAbCbuBvQxaaGE/cQdhNrNTmJvHhhLHyJeKkGWFbHFJgZctV5mJ7n"
    "h2mAt9KM6zCsGyuvPotHsV+khgTQLQOAgC783C6tWl6QaBVcLayPU7CSsouyXAV6pGoJaBbrykU18tjwzR4rQfE314vNgCJ3ANhv"
    "rq6pckpWX4QZZOZkS6NOTt10SCt0NEnJhD8/zCIHKX7nwiEHUVTKaJ0C/DZUlZq1FF0NBnBqckyNHrhtuhD4Mn6mBmaphdyrpgUe"
    "ru31WF5ls0ZNIPD6OX2V75ilw8+amv/c0HM7yuVAB9m+Q6C1qJaa0mM4Xv1GwQwU9zGkLVw8YVQCWBhDcuYhjpIUPJBy9dDMKAGu"
    "GDY+Rxq9XrdfNOoFOxqoLtdQNNF5xnAaVEPRSQbtaLJe2fSiKCLGqxSXL6dEl57ekxEQIxaWZYantBYHa8eqWx1oH1iAk2KqNteF"
    "Kl/UDKIUxUJxfXwkXSjCXtfffyyJmhVbIVY3AlmAsyPIBqp7tHh8BI/wakhT5jgY+Ji9clqO26ZEYYEEgKRpRH4+1G815FL/NM2L"
    "FkzZA68QUwOWNd+o1SNm2vsYqbKn6bog4Qibo8XDLkdwg9Aqth3PK7PpFmNh4dexxNNnkg5bvjlj2sr+F/rRGY2b+FljTpKl2C6Z"
    "SacEs1UykQ72dtGUTuj8/OfznxhX9ynO9tt7AWC4LOxXM/Ex7tHuCBlXbF+ETOb4bXJm2u/KVAtLrjQ1PHiRqikHyk1cnKzTzaPW"
    "XqemOo1J/aKWqd+TMkJ5Vwhxy8vjWDE6MQBPchGCymEiziCuSs7yA3jrpShkojeiWWCsrDHqOkZsqkMZy4Q9xpBjYcwkPyMW67kP"
    "Ggj8+OLadvK8MS8dsdAdWzppXMzmDxcRpx/6DOC/nAi1wpmrMXKKdejM/znPNVO+FvLjduBqcNqk0357fVhnmE155ZhBXolDaG7V"
    "sCOwsne6wyE0832RvjdJXzr0b+GyCm5Xwf31kRmVDgfliAGZmbrzoeE5Zfh4/n8uRMcXgbqsLOa5YbdnI4fNDbpvsTYoqZAxUDyO"
    "pBVKPq/mUbah5c7p09bgWAviJyn8BO8R+AP1puHxjsyZp2IvR4xy05yfw2xJ5tlxzpyx4lPNsPgtazumhFCPJv18E1ZS6Z3K3zJT"
    "7frX0eBnO+MNihuXq6l5+IobLI/3CV0IAmostbH43xLYY3bH0PvyUogpArEmQ7QMhdJYm84Os38aRXyjxZRJVkW+P3IpQlXiVrS/"
    "qnoYYa0q9zg9ORwu5NyLckcx3KM9QiLfKyXjcW1UjNALvAxh3x2tNlKpjckR+PWqokbDHI7lsGNxGSMCvSxXa5lTH+2lDfrMO4EU"
    "e4bXjEnEs+Q2ngox2x6zI+ii7zGBwtvrZPdQhsmnOklRLtRxzHM7uzb9cNvL4NYOiFtrWlbAESMq8VtUYtPL7nLUKum3YthrZl7Q"
    "R3/xCdPt7Qgdd0MGkhDS72+6L9vWIW+xWbtAPYbuYfqXJWf/7LpjJmo6qmLc/rgmTRygJ7xU4TL/dTwGho00KeoI8A3e4sSku3nm"
    "uGpjFwRIoV0psbdyTI4rIaPVNkuIJw1FrWfOusFbl52aeCfUeovNw9SblHb1y25oWJfW3qCgDW0iX88Dia/WEU7iqDzPy5kZD1I3"
    "JKFPkaz31Mh6z+jfI07l6iH7ey5YwrrsoxceaTBR7WApxkEaRy7YcR6GiyjWKKmhjRCBGFajci63qLZNdXftXPBLgcWehFDFFZ6P"
    "196q6kBkIwBgrvySYJ9Fiu1P+EcOQc1nOXBNRmRynuQpOJMMonWkFmvq7bAG556e8cswVQTjHxovJD93OEOFBc/xPuTx45Q2Sg/x"
    "Rkrd6gEPWJO1vnvHeruW6Kkd5JzAkr/b6vd6xQ0B1nIDyYAQ09j9ESEoFIWE7HxrU3urfhrtCgupj9OGMLKfJDKkpXu1OSwkbsrT"
    "no0RedarBYkELnCilGFpzir8stxb7s42FelXI+ajE2z6p1Cl8IVtRKfaA5txOMPeREHRjp2x/uTY9RE2ZCCH2qCzVXQXNKAju9cw"
    "WyAeFKFfL6bD6uhWRh5VwTtNMZziOpk5dHDORHVSOIKJ4FdNJt114bbzmvcSVjHjBXd+/vVbQylzqpBd/EwuBRXzYaCN3H4Dlrnt"
    "uJU9YVWe80lpmnn80BxunHxoE6OUVObhYzx0J6N634FxDpKX5D5uux6cx2Ytmc+JLDXbigzk7lV600hBA+ZfWJU/I/a2JvPGh3YQ"
    "/pwcUS+D8MWvvv7p5S9fZ2LEGRdfDzA/qh8qGmY+riJfah9JMfa6k89q3tRxVT5VIzi0yKNaIg8S8UoDDRhBjKWTnJ9OtFgMcYCW"
    "y1Eoi9XFr0xW1TizaoQYz0wXi3kgtBUISvUSiGK1psPFXOmKyOVhJeDH6mRK8a9uK9ZW6U1yqRwkXleO5aBjrc6HOc7lyoP4O1fw"
    "uJKb+IUfBUqsus+331PM+BLTh9wBxlXyiKQjEaBcxgvrQd5GoQ6KglXFny24tiKLv8V6n7S4qXDdFUaXl1tD6o/kkVa2latt4h1d"
    "3IRNDdS2l+IIcWnIxQ/Oe4mpq384uQRNCPgUudPBE08xEASVQajj7DF4qL1tHMmZY6g8HaqzTeLy7s4yZ+ELDjw9v8TB3ZfM1fXY"
    "1jWr1zXL1zWr12WHLuEgFNIXozmz+jWp45LeWF2QZfPVyxhvyMlN/hy/hL6973/WnLl8ouceG92u+jz58bNw7e+hj5+n7sOmqHva"
    "CPhmPcyh+/vBbgpDZwT38YcgFTfOlLHPciiXPwRzalb1M2A9mhUksUVs6Q8af4T2fh4824bPtlmHLXAvP1A+nfIq/FjO5W00fwab"
    "sgQDts+xs86xkmG+fQaFgSnxdVBiihJTlOjX9qvPOtEc713ZbUN/JH7+c4RrfgF2ERyg+XNwEOfhqcykocgx61a/i3PPzQ3ZZgRo"
    "pDm14vIsdtq823vY7TCs1nZ8FpevxwG+PFX3px90KWqCzFJWUtnDWFUKA5J37jTldQyySmZxM03DkonjLQfNoyYcxdSfi83IunSl"
    "Tl0saZiTQ+upZa7v4/qw7rblGEqQND6/j8R8uDgUk/ZdDAO3Ih8d2kd0FhtCcjKbyYwkShxoDfe0Br7dD96WW/6tzP63LeI89LoS"
    "E5RreBQ7jPVkqbMhzRLY++BPPpDYDXcND1K98nSp4Qw6LXZZJ6h+kerqMxFizKTUUD6jW7pGZG8y7bmJPg4ab2eqFKJZKtGEhiEc"
    "yXSnpT0MJUZB+h4Zxtnvx+W62Amdl/YhohlfBzQj7FQjsZj602tI8oV+ZInFZF635LYsGJhXXhEQNaF9iUjgq04YdYcedhPIqdXI"
    "8KTqoWXZ+cR6oRrPI4YjpmFTjo+FPkpsr9af3zCy3biqb8BsO+euwFQ70uhdOuFbblbii8EqO7NJwhOz2YVVkgkUWx3PSiORyeSF"
    "EkLCqzMAM5Y6qLrvWM51QQGgrIVngn2uGwaCVLg7gjIXMRsdIrT4TiIimo5rXR3BEGWtLirYYc190AWYHvoOaHh2Ek5qK6uJK93W"
    "3ygLLeapMpUacyP+TadueqvOjpGxVvqoFvHgcaBmauSHux/vxdUp6pmIKixkxM/ZBvBnlX1YlzbQMIJg5WUNsQy4HmH0atZ8Gb28"
    "U0OZ1jYvV1atkiDUGemS8556zCKyBGuRvgJFXZ056cKc6Xjod04mkQw1FFTo4NO778wmB9QNsFQhGUak2L1dxWZH8dP3x/8MscyM"
    "meT9W44QLRzY4s6uI8zoEBYRiZI301EndvLwFlNsmtEQYaBRTj1RNsBldKHBPWvraDG/ltjbtLoQCGGzlnZYg2JVLqeYUa6P89GV"
    "1CBKdu1ErXUBgRBNBbUoJN6yjL15KRNZnlbntSH5aHIPkzoAjfPIl9UiV12dPhFX0Urz66Kb2TwuPkoCsCQBNIm7a4TLf8ekjYFN"
    "Njt51eVmNPp3bjKOvdl74wvfthBgApFgI2ecqA92ZLN1ibztiHRcQFiv+2U4aoijqLLVuWxyHVu4vCoRrMrwMEJDF7ldgzH6FrQa"
    "we4ZOhT5HWuc+wx8lSYLzTGbt2drsdWbYTg8eY4wmqxXbqQLEJvhDKETVrmJ65Wz5FaXUGy4OsExm2sn3r74vmbWbQyur3FvW6a8"
    "O4GqcrYlzWI61R5/3nM/M75HPsOYEJ8q0CCgJqFhx7W3fNKyXNPCJIPZtGVxNjk6oGZgk2pR+qaVD61v6RN7cYDbR/jnsXVAfYJf"
    "B/bXUZ0FDwJKXRz/Q43jB3wcAq8IRunhl4fqe2oKFMgvjRL/6T81uLxK8C6vposQGAAni5SU40NeN+LokDqx7TY9HSxIc/NQZ16I"
    "YRGmXBFf2vPH4iNMuTKi2xYogVl5GicsxkoAWIIpLKmm3tVdik2ZTc2leHNsjT9YIu3MAntfu9NUMnQTBlwFgse3RS4Uu5X1U+Ia"
    "uMkWvyAUxiH2Urs+yelLIVvBMspXaHkz+KZCYRTksTIUvub689lRAG7W7X1h7hiBLVkA749zvI41XnhBbID+OAJKpkKBnQamUgdI"
    "2jXHjJFwnZr3IhfWfZvsC0y+4F9iA9QNP/gu+CTwT9NvNn31Bgzc4Y34t8Nd7NthE/eGszqUlEQGs6ejk52OgoyUX7T+zaGxltdp"
    "bQ4724I9ayC3YeohOQ4Apcpg6gCjeV2TOQMjDMWDC2ArgyFfr6ejmHMoMrxHEKEN7WJVidBWnsG94X5rpnA3kYuXYfVS6cJ77gHW"
    "GV8Mhkf5RWXsy9aVmXoG3QVOEmldkpR3Mp5PyAzBaWKdab/jPv5smhpYejCkR8JN2NCnyJgVJFwO6lNvDTAiVsqqQ1eXV1WtLR5h"
    "h9uCzMd8RFQ4mkWGoJp9czg/8fG3ps0dxUCWZv0odrcnT8iDQs0j7xato/Ct/hfWDUMf15apOMwv5lH0GSZlND1v6s9RbjysRSxc"
    "359FU8sl55PbCLsdJi9znomWdVxkVCyGOIg4Gi7kIWRpI8ynVQlgNzHPXNeCtbl22yh68d1ulquz4+C9EYezn78JuBshRTkGR55Y"
    "YhWwOZbG7eJ0GvmcG7ElOfaieVDeN+o6N66DBxHGlHIjngzHj/ZxJDV+RA+A5+RIsNk+HVOSMg/5UmnUUsQleMcpYAZIqH2wZ907"
    "mCbHbKhmu+GYszXXjzb/9eQ4C8jGfffxTo6pkWF/v9+JfzCoyQ9q+bUyBPSxM0hDpuhBAjNmnvTlSbICGsVi8eIblVCQnJerVBaG"
    "tk8l97J1uTE0CVm0jFhZO5zOLZUTmkFVndOlLeYp4HScaL6q0diaavHY+zvsyF+fO4XnSMYx5jlZrcdyHIOYdVy2gsoqna287slp"
    "Td1S12MmJ4HmFwso5VGeq9inT6qr2pwQJX4BkNgGYrnx6xtgALoJ/hdR/v81Ue79y1HkLDjgRwt+rUCQAYWqmwdb+2h5IBvmCXrt"
    "8Y0kw/qAxS1Fgom0te9rBm3GxlsPH0a7y48G2/bGFQAmi102WEYIRjdHAi4P4hVVX0FymHAJPdRjXQGF2JzNcc60mXz+Xvz5h/x8"
    "P7OgP+TzHIDa58P5te9igt05LTd1Xt0Z7e5S5vRnc+IldZy1xlTi/6XpH6yrYxE7hNnypqxYcPBEhHAI/d3JhCTBid6QvJ2H6bPF"
    "Asvkhk5a3OJs2I4IhpunQrCpp376uvXry1+efv/tdy9bz783vwLzxVHrTmQcq15TXjzzRrY7RScrcGfyK6m0uDivhzxUPr9yTUJ1"
    "9gIPa0tYFzVo3DRIwsU0LLLuf5LvmfbDJPORC43LagOqTsjRjFfWrdPZCs3Z3m19v9ZP+RiFo7S6ckeMRD0YAvEPOyV7GyHsxtlb"
    "dGSGhWnxLqTChsgMp5WZCT+7lmnTkR8Tk27io0HIqWiWD8xZjTGEBG4bgwxBYkMKQzZK12szEmYqNUTZ9LJWmf2KVKvGzmeKTLQI"
    "XGLXGsRNxpWm0bq1JLSUdpscOrjYuPuwrSsHR3/7dr1niCbE1ndKQn8HJlL/CxG/dAq0ERbw+g4iLFioclEWEQi/PNsopdOS6sBz"
    "mGf4pSevBfdUKIn1dRcEWN9Ew0X5FvKHthFe3IvzdUMFt9s3qSI54tPMUfeaGmffzwZ06DT1bMvI5l385H6GlLPmGOicp56ifI/0"
    "13r/cXh7PEYuepGb4BZuhBc/0bMmKv2TlP4p7zLofNwCpBjvjWkqPTDtEPkOXHe0vn6hWkaUV0WzWOczU1ljMPxo8GrsFa+U2Kqf"
    "QFNqmiBxnBEboriz2AiNQM4bBwD6IlFaClgTd9QhY25B9quRT0KZ0/edjee/10ByIOgfFsc7dyvW6S6fP67OmnvcRZeks+58iEcD"
    "ckcARD7GLzIrQEvOscg3ipDMAoefAczubPH25Hnenmqew57aPjsDKo5h+8wFkWB2f0H7lcl6lMlEYKoE3ss12Dpzff80l46A32VK"
    "Al4fnmZyEgRcieDfu9QEDv++qdkR1sdJ+636l1sM/E6rjZ18LQZad/u0qZrt1kcpe7xAobRbuKNipZlnCxuuamUCZNjhs6aaVwK/"
    "I0ALk7MGo9rtVSGlKpbqtE4W5mPwyFMsHRRaQDYm/gn+RUD7sd43EjGDb1ciyy3qKAHpb1ACB1Du403URwTKZfqBOAC+gRkKMh1+"
    "M9drlN3NtWQV/3XfE9EYKfMieTOKZnP7CQdDsNYlawiqL3Qr2uCi86OWnwqhkcz5VM4l/ME+sqjtNfiGnJ5tSS8hUArh6+Wo0a9d"
    "8BwIvwOZQ+DQIWcITjraeKRt7ahXopCWBGTgfVE3IrTVioDhDlOcCOdIpnSe5TDlUd0xplzlnCtzdLWCLHRI5O+nndboWVa7Q5fU"
    "AUodQAyGxO44kNFTh+zEn88I5pQ5kZwCiE71ON9GT3d4X5B4L1ejZg0C0eSewp/1a9Oii+55w4a7YObiwm2tx0K7CW0AmoUJLNg/"
    "5u853AXB0dpZxztbS78PR2KXNwQDs3AeJITSN8/5TiYSw5WiBHtBX4did6OCcaMCVNahNxIvDqOxWpmxko4coicr25NDwjQlXel5"
    "lOG9tMaGnwwOd1rPd/rg5CDxRPkSGuaEMfq81a+FDrizaQQ27sAUO8alKCZwtI4O/sI7Cnjnyz/z5Z/Vyj/LAeQF7SXOEDeT3UnH"
    "t3ZoJ015dWqpAuWkISGIYZYKdlsIgik/V9buxAzTIS2WvX4jItLA4ro1HvxDjtuDY1yYUeBFdOgPn9kCz2yBZ/kDX1Ejn4ZziREO"
    "5pK/Br2urM6nQG2DEFl0ZD72vvYMrz1zrzUdzjeYH438//CJae2MB9CYmSDsDezEFlSTn2HHRQNKqqg3XbyWP3ly+wSpS5i+9KRc"
    "tykwbJ+enuZMPHmXYCt2O2E5BT4bz+uyssApmLYtVjUH4fHaMvd11+SDnBjvU0eXg0nHqnrUJROfkaZSz8Fc4LljbPiffZadXEod"
    "S3UINJ8P0DOPHlIsbkRTYAWIBZocpgvA1nFfo6iCekBZ8fNEHkosm96Q4D8I6sP/XJi661ptZVrLcCtszSqUCg6lNvOymfezEHF8"
    "+6wTfuQeyuQIkqn5sSyiE/4bysZkNOWuRsiYJVbiU+Vps9wwkQEC+L25uG9x7wMdqbTLiAlh3aK/4LbIHJNRIhqkkmhsscBFFvUo"
    "He3v2Qf294xDW+8vV5JM6b54JyPMf9g3n1GtkEuLGa3PMEl3unJ4ukNnMBydbS7gGla04t8SzpPENhuet/LxxJU3pKx5tbZoZbdv"
    "WwXPe5BqUavEvPMWDPDWc8tAEtA59oxzdHMgRSle55315WH0jtREIbzxneQ7a8uaA8roufkmgW1rbZR/315/N3Ylkork33L9GxzR"
    "bM/MDGF8GnRg7Pt6TzfbWpuwmXGXiXyoj8l4xr0rZEJkRXFCNCiPKBYuCx4Q6uGgeawk3VxTlT6fXu/wDkjDat5sYMgbk9ofBOEA"
    "oUvcDWzmBzVrfKxTmkuC+Qa/eYTiXMfJUsoWcz+KNp9vW3xugX8I3NRqGvPMgROFxmhDUZv3acgdSfyuJO2JlHc/sT1PIu80Mm19"
    "55XSaf0i6UV3nGaqFhtJdvtUTcUUurYBxD6+mV6MJqtuJl4GqiaVxHfZnQLpTAL9z7nw9jE658fZdoiehECVK9ZjKm0b4aWIpBZ7"
    "z8ouzS1L3Uoz4IafVU4VGkZg1IwrYpZ6reyNrLFyOiViDRU53BvqpVnVoNUsO7EcDyb7IxFimW6HOGzHoiPm9WCFHTpPxvZK3Zco"
    "WDbxy2Zo3BJsr5Q0UjI0XF+H/fkrPghFFZ4+aa0CG/vCELFVYFRfNH1GHTd9FuOxpDF2a/cJW3IkH2wQ8DmIZoG6WsSW/NDfQAnm"
    "EtTx5um06ko2Qbbh/U2c2v0B+owps+LfcqDakwVfktNAyPBrORhfyynBfSsPNIPS2SGzd++hx0091g4SR19HDkj4+Lrsn9dBdj8C"
    "0otai+/hJDEU516dgd6xl8T/A72QD2g33AfQn/gDOyqTiiQ82rxwA5Xd2Wa2lEhJsBjjat2suDpsDBfXqhhxKnVYNvVtuCjRD06P"
    "kcN+EcUJ8u/2C8KMPcKzIWOvv5BcL6oOc3mNXnxv7r8tMhyp1ZfsVpfIISw0hsKXOGzTIcsdS/DVM5wgUlP40EHG55bDUe58MmzI"
    "38aMpW9fBEOYobrvAgqzj5Ib6gPBlrPT5g5jzT6bXES6Lc0+rqlpI3FClkeAB2PuPiZqxYSIGfkDCENRubetGfFVpyWpzjUZfZE/"
    "vqYLSv7UCctYBMbRDHBsdDYmJlquHzSCGRoLlfh+oWAok4AZkPaSv7sd3OaLRVZ2QxsL7V61nI4Ho7YhOf2duyfiQoZcvcHgHjfs"
    "NK+70Jnd2obl3sjioKj4vGyA2LNZbbdPNZ/t9pnTvW1VMftFfaqt3L1UuTuVrwhmTclLilBCJNzOZNkkbJ9sSoq4SL2jrwKEf3NG"
    "QdDddYer1NypfbtowOYA1aIYamTvJ1GyM6/v7Kjuh6GMEFp5XRQ5v0dd7vMXJXfzpjTNOQcl2uC1TVnk2SDDoiwumqPFQT7OF+Bo"
    "xBZEn9njvDXISQXOhNu6GK09Z1QVeZ2pvvbdiPYXryqXrhxAzoFEw7jAL2uBnB7kIqroibymVAhXRzo4e8FJduBg3AQJI4/P/n4P"
    "xFbokqCgO+KrkEJt+bsdW2If5NZSloRPCSyVqPsaUggPr0xlYxEPT5xiEnfdV8zj7qwOJ/gfS7vgxeI9PFaoVAHdCfckXvcb/LAB"
    "hAqlHA4Vf8TvxU4n4fZZzKE7lY2jtlmF1124SCvv+jWKXLTyqFZsxzkdnBtxraStLLMH2SrIHto+OTkXj23GJeC78iEkOTI/TGXd"
    "bnfJXXcylQR2tuTX8jlzBz9OTzsKafNpEGneR/lP3vucPNNyPgrkJzPwzyXQr2rx0ZEHiLEOeNAG0GHGhzHUc2yYihKzuuLSHLuk"
    "d94TUHJ9OL80G84V1SY6CK88FzdFh9rtc6Bl8nXQwzBIS2bRCcqLcizHBCLA6A+Az6wFV9UmE4HNHyoOAckksmPXV/Zr3WtSAxbl"
    "x9lmztxm86EOowWkXAg8BCc1SUd7Vf3emIHHrj1xwDy7/uu4vAhyxgVl1p6Dx0xLLp492fSSBGlsikuHJ79yufDkSZgITxFXkcQn"
    "zb2j2vs4heCJ2Ris5VTJMFK7VZYEGyozWgGMyzA27a0Z2y96RVCzG7cfRtfcG6Yy1N+dmN/t4rTmRQwf4vrbIjqlQlM4dsqvNwyX"
    "kTZeLAQeel34zMxyF4OzLqJ3PCqZH60dic0aMgSkKhEdhhgGy4ttPhke2Cd1yB4m8PzHLnNWbODWLoWW0iSDFNIo6QxYJGFc6zq1"
    "86Ge4+emXy+EmBuWdFqu14Zd/3ExBL+Cok+nU66GOTPO/nwOrsWsu5tN6A97tlCQ96m+KWZ5b7B0d2m3duEWB25QWGHtdY1nWFGr"
    "KElTmnGMFfVDl0knWTad1tU6ARQU/A/6zeWSDePoGr1d67rsaBy2uWfGfiRHlqYbPDQi/FEd5C7Ugke5PByODHyylSqbukc+pyQx"
    "cxmjdqumBteAtbON1zG6SNzWcLTGQ4aqH+HIqJbjSS09Q7iQ4ixkW5/dMxJHKVb4nSGuwnF6i+ZsWVPThKtxZSG2tPNXgPxxx1NV"
    "i+gjhs7ASKtpuphFNq2WTaXixkRD/BZu3G8+CgmdyqFZniyxty5PJW2Mp1/I06BYq//7/9GWQhmLXLWMhvc3cwPkZqMDG4Sa7hMO"
    "fBa2WS2Hp3s6p/ZSUtVfHZmt0LFQCEDC1LXN7Bf1BVyNTCXDMEGNtbGocaecSeSiObK3Y6TjGTp8s3kN3kxtPTrvwpKugHhWT2PD"
    "WfXR6HFcpoXKWTBXwe1wLkMN52TOWKf2BASzyxBBc6coND9LNrpVcn0UrZk9ySdx1mjHGhqK8tjUesVUTvPuTGDDpE1PzDfljmbO"
    "Uop+8g4c7qRD+L2j0MPvFMQ7fuk4bkM+aSS/V7g3H7Xi75LZiHrga/nBs8OzGhdCS8UYCXDLaxXKcchUjBIU98wyABKg0nQz+zXU"
    "1DSfvNEhvlyNtrvyx8YHUbDif3AHi136bvK83xvZE/OFQppnhTPkJ2xPJBLOPKVF/XObwZB3kMDVtu1EBNPuJshjGbNrFUwn/MJD"
    "pmU4QFLXPvkyBnY8iheaGV0RVMZK7ZNkwcFGS5JLE6rSH74YFeEIecCCG2Rb7XM/RiFDmKF/OjkZPxbT1u9jkcTRgEQwSWWdOo48"
    "kSkNkRgv5kHstADYmbraZtavNFAswXG0YUm3MlBzcZx3Z3ccWXf/GqsRGklc58eyc8O8l469YYZasHO/8MCchzo8HXmRun0RenIf"
    "tcKnKyaqzVVjWBpbMJ5Iqg7ievtRvZniWcTnm6TlVDb/au5Eorzt5iPTd9YSeOKItRkZ2+GwQIFrmgDc+Ce1VJ+m82Qm68fybVMz"
    "bNaN6auaOiRmXZtR4SqAQa0+a52tyjnVm9SfqrGFXFxRY3DiBHuj2XJ9bRkit+kC8T/ek9S/1iBziHQk9GTW0eMpPFYdsGIJZe5q"
    "GCCpZsb+vJyF4hKJzr8h6zR9KDLudJ2Wz+pmGJBeLolXZH15KpFCZm1sNo32ucFeNOcDNEjRkO3lvb0B5nHa6s2GLb7XqorO7tTU"
    "AVllXh7N6Pvz+XO8cTKVgJVexPXFBTiMLGWG2CyMuqGhwQ44sNErN/KeRgLyTU8ceb4C9+qHvF3LZ2fD9b8KvEHoy7sRr/779z0W"
    "wXCjTNX9AEdCTDHDjdpiGt2Law2BOnkjbn3wcPFjtskatQaK2vCVAgZSUtceDo6DjrPePVDcPGI9a6EcGFNmsCKBB+yRle47Tpry"
    "n6Rpy2Zifd+ga8wdQ7Gkf3JKipUTw+vn0spqF0CFb6TesaqsXT46N+DkrKyOwwGnFZOQ025rzpjoeNGMrTvPCIduIKodRsul/i5+"
    "OYpdhEA9DyQNunkXhPz12PBww/wxdVvMyT/YDJVwiS3kjk0ujDuumWzOybCTPhfWM+NKZb4ef+Be7QP3wg+wk/EH7jV84H0yVMuV"
    "G6r526ah0vmj48Kqcont4cFsTiJWgWnh5w5taJkWeWzmEkLy/G0hX4hK1gVSBszJAJtuPYHZ+USNTq/HvCKgUYs4DE9a9umRlNYi"
    "5megdMiofH7m8l+uBIK/PX+r/LxNXLKVX9tCePu3XXsDiyM2eROgogaGoB0oqF2SRsqnpIX4mt7FB81lT8QIXklfe6d56RGQThvv"
    "LeUrN5LEXSc2uEqtgzP6nK3PtlLr8w1M6pMm7a6PKfKSB47FiQ0QIAVEVCxbF+Uylyc8NC7U+PZQ2Ak5I3TJcjQM+IUUCjNXop/Y"
    "YfGoqws+mHfJLLmnsq6ftJIJE3WYHeaj1sYhveo9wwfByBasbzc59Xfvxe9m2lGGnnqbp6jdUP/NWajk1NvpMnenoecCcnl1PW4L"
    "l0N5jAtDYc037MG+aTrYG1i0P8CgNbJn25uyZ3uZM3MSOfVAE3/2SPiz1hNO2tFuN36MgOPOhJf5ImRmNhvq/Oonh2NnmviYhIUJ"
    "rzfqb/VbNJeNPI1iHeeYmWxavUA9FGbGCDYg85tKvCltjR2Pt0qVWwjDUvnaSsJVtiXmB9katY5A+qFxn7QHr7YuxlvCtha3Yvyd"
    "5fOW0+4lG+gGfEwQedWQk7FRH5WOcqiUmhSmTvU8EWVSHGyCMqaAz4WV44vUt0rAShrbZ+unILfOqTOuxtQTik73CRBCoBntgnc1"
    "P+/30oUtX7TR1NVmdoQqzClD8iVaNI773ZZwoVAyjw3pN/UkbLD6XmmNNoet+FzJzZP42UHr0DCwG4RtNj+/Qvhd/ml/z9vm+VVe"
    "x488LY9c3xfLNl1wpzTLNlYWb2YW5/fvgWYtcXmsd6/svSt7Z27vzHcLDprNaphkng29U5lNQVrn1yjBGaZuOPDhekKvh3gyp09R"
    "B98A81yuT8zVqRxaj+TQal8jzEom3T7vhWs6oBTfQB9nM+UsvM1mMZc0PIHnQMfHgVRrJLYJ/BJCzaLQCXgNnENaMoxDgDBysSqr"
    "qpYVNvYimJIZoP8RHDngiy3gKF90QHPWo3ITPn+ht1AktqP+mjOK6wpatmJfoNBvrw3VoX6JTGNfc33Ze6H/psr6LDOFfuAuET/Q"
    "ibv4jP7TdvnClkWDARoq0KdU30PD0utQkh2OV0kHrFyVri97eptx4tndOuz1enp0E0rjXf6opuQ9pqYPSYrxV3Uretcq7yPdG85x"
    "h+/GdFXHdWv7UJjZWn+pt9b0GuERlSCL6roR7FGfusT649yK0ckcDzyar2ENGdNG5e6ac25LoGXChY0deBf04IS4yK9mYVnnGdtm"
    "xBRbk9gYhsbFqhOdxaqgVztC2IVOHcpLEhotEYvrsmXdiuzMRPuRz6Z8/7FGdQHWx+XkUhMgHMd9+K+mFAlDfdNdCRvjFfLTJO5F"
    "RbxdS6sVdDtS9YSiMQts70oBDWmQYCIxe+a8VjIe2bD4O7uvXckKLxI5BDjfdPv0OCHPVBdsVXVRy5stAE07BI5oswVgidhyRBuo"
    "alCJ2X0HR4gDv7vaEYtMtV4M38jSYV8+ZUPu3awhMmQondntbrzT7b7fmhMZtFMzW2rPzpik40TkzoLtPRfUshV4IdAirlSillJ8"
    "wjStDVzcBI1LOUrvx/YOb6t1tziOXqSCJ7IC+7Jifj7UDNq/o3VeWxkMNl64AbSkmFtN2T2qw8R72b+hvsvmRs1z2d7ryNMmr2XA"
    "jMHZEuZUMyuDxYx8AeizEU0Yjml+vB1rBm0LOshp3tQmZM98mJbUdZ63lTaZsVbcPo6rzFGQ33yieZh9D6Vzln180pBKXSTNAyuj"
    "G9IPlicQ0hpQXjDoAe0SithmK+TLTgBAcErgjBBrDBahpmEi7tPSqkK3atwhBvDx6a0MZNL2d8FG3dnnoLcZldzDR1qRYnplWhg+"
    "T2tg+4A2DB1L4yRh3GSY3e7IlgOMUzodNT+N7JtsaPJqhtVPomM69BafVM5XvDZ+taNGvLu96xs4XMcFRjmMC+/o3VQ8SGgc8qdK"
    "dyP10/1OQ+rioomnlFNlfpbJU8r37woDjESs87Mik9/Y8pZNKY73JDgWT4e6P16Yx16mYiYwJ+sqYYNuxVHhx8zaqGXr+lPRivh0"
    "pSnDF51cAEwbw3V7BfsQA8xFQMKdC0PuptS1zMQzB7n6VK76FXkZl4Zti10neHCZQ+9Xs/GZV8YGAi40YYdCtEHrsgrS4jld6vOc"
    "MjVdEqzyrwBwht8s/n4/P8EkooLaWh1XP7MJyrbVzL9NnEUucbxt3fl0sVi135o1I6rFDl0ZJNDrICxy7YqEtTkr62O1367cFdR0"
    "V3LrYYvxe763JyvFKhycOg3gY+6jl4vANPM+HYGKwJ1vNYTy7Q75kbGh2rq3iBUN5b+3WPbHMefTvDKOWjdZXB+yfuwKt4uIBcIV"
    "HtalzhDpSLBpRCmiUN4/TdzJEwcmCgbct78gDMYLBpHT/0AxryRJjwS43+e/DyTYnf/w3y/575/475+/OI2quRpqPffdS39iGwtV"
    "4FKj3P0CTIEpi1+I/GWXlAANOubJadHAKQXJ1SdVc3b1ILf6pPLJ1XGt2dVrudQjstwO8q4X2bTqNrKVCoOgNJR2tFHkzSWk6egu"
    "hHZ2G3ifNc6p18UJSNMiPwGcEuGmiG3M4YqVhI7iRBm3cZj3vsiZIXaZOGK1qUwIYS744TyW00BifG+SSpw7cVc28bYroGKR0r92"
    "Q1bxatam1miAqbpSvUfhUo3Hk3m3taZx3Xzvnupr3teMKvbh/QiecWBxUQOMxismY8zHFLOeHR4Y5vGxWw06zrucMPamN48G9VYe"
    "o9ena28ED7OqH5+WjIJf6elj5JHfpjTRWBsZg9oZH3l3jmflRTaunptLN8OTVo92cbMdnrTAmGszn7j551CqrVmuFcLqCzi3/ZrE"
    "UERsT8PKumheRKfFPm20ReXYxfx9vY/5s1OLlNk17k9qgJYQrN8ok6w+4Pyy+eqj2EDInza0X4JMrSxEGQ52EJusQVxqQ6GJzvLh"
    "oOyOLYwiChMrzRkO2tmIftUkPEEoEOTX8SjrviMhlJcC3PwuUntZ65ikd+TlN4a1kW+5NnHMR8tyJel6bSBS9HyzjWRhN1dQts+W"
    "QgLdj4fQCOmPeE+ymqtye91O+ksVRMe1suMaVJMqkFsw08iYeBOvCkO42e5SQYmwjAOtZi72BmK44qy75XDYnkZrKDNk2hm3mkTN"
    "CCgGUSPiEI4U+Tz2bEXdavzvoyQ/qv1csqo4dBvL6EqhOKCaxcOIat5o31mVV3c6XFlapY0gnJ+hRg0hlB+7wL9O80Azt6Kw2CDA"
    "88glw1TNSwIBnzEZ27rCGNXxykYexIbk2I4s5uNu62/iC3u1uBWlqdSI0zMQdWs2lu+zuiXW4Bnsklfw20UIy7harBfz8eCWS2p4"
    "sTI87HgxP7aY16vNfC7Z7mOrgVASfKbid8D7qvykFqOXX7/QPEaIU1/+Jj/iYBRlgsvZcjrKYK8TF+PH8TzgbAxxEuSwRHmSIzob"
    "u1l01cRUZOJSZZN8bxAMgSPmczYd3u/9WLoyJcziSTAVtXQYczAhP9ur6wl9DB/6+c10Ua6/fPB0tSqv8c4BWoSdpGF8O8uEROxN"
    "LRzFgU32LNhk34JNZuJOJ2ZO0Am/f9V+/cb0I+zxIVhTMwpvYryQN6EXbw0oBOVjkBBzx4l4bwQgJBrXoiYxfzpckM3JhIN4ugcO"
    "JEta7buxLN5Eav1oroOPNjnnSPQn1i19FULnBEssdZtExPKdqRYrtQMnF7NsvHpN941XGZrfHSzLY7uDvEbT/EYlEd1VzQaJlDjb"
    "2u/fwOEWC9CQrvnw183Mr854bZr22NVpvo9Lw6Q/8Eu0IWoqtoCcCQllM+urGyTFtvrCjVpyUJkmtEynemSLzOyY636zXwpdA7qy"
    "FPBWIq5LEJbrehSIlQnDQvODSCxXVRCRJZTsNOG0Qup5gXl2nwwjs47dWWMoObCH9x1XnQA9YWzYenMGLlbmoHAZi1QpIieKO0iK"
    "1myxHc2QJbq9XCymrXL4pkSkfms7Xhhuf7FyQU2mAga2XMz//t83rf/xf/8/OBv+/t9tRyUabwaEQAn1HRi2oVJpQmdgvi7nF1Nm"
    "XNxUo7+xDVWkRduz0HKEcI8vVLLO9qwvXVePH8nCQp5yCnRcWaGHFPtc/UOdpPQTzX5SdJPS1dwRryk/rJDHulcn49MP8JaaQ4Yx"
    "W2R8Kh5Tv4nHFEbmfzlN/Ys5TdVWQ919qgmkqdGRygkmwep7ZN2njmPqKaQg8LQKFstxYzjJe0fYDN0Bd1oaklZeaG66v/+3PjLG"
    "O6cNF19qlc9UexjqUa5ihyA98jZZ7ssUtgZgUa4/qLFcYxmVsRkVX9r8jumNBhGjbCf1H3ZVvUl04oQlNSPyBnTEnen+K1hhKHVP"
    "Ssk06OoypQwLdsxoq2BITT9PaDOVuR6k7IZFLtkoysf7GqNNZbelf6HV3pAM1MuBbpsf8CQx0w6GOxzTLrxhzPONm2pL29uwRyp1"
    "yAMU8Q7gLeDSIAdWOQX08LWILsRcYwMod0uJyWi5TidNHHY4cXL5UOVNfOFXWStPnsSKeFFe9WmbwDvxBO8foUo8DO34hN7RuRGI"
    "3AyftnAgB+gPgN04MzVrwkXxBpA7Dv5yRbwC2ECougsckp2UpzmNyhgEIQ5XsKjKpU1ocCuAzbMuj2ZOVuLFDIWj4V2WTF54hn1F"
    "X6BIptXEkqg3wGbKQVI7ufi+2d2LuThEUKfZLtV6Qx8rMynlrcCFBQ2tOPUOsmEVZD6MYELTLofZFS3rk6oAGPF6HUjcC80kx3qm"
    "psXOruh0GXTt2i7G9MYMgR0y0W+oBlZIryD5FzEaWif+nkTB6QVtiFcuMO61g0CqYcdYz8bAXtoOTa04A2BtLU4/1s7IPOVPXZJA"
    "N+phlsAvMmkCb7KDr3KHhNnL9pCAtmza7uc0wRmS8yBLSeSwKOfXP5odgDdqY9jM7Gmb8wwMM0Xu6UA9tFYhqZviXYLjz1dTO/5S"
    "7UObLPK91rhQNUTHyVjjfHo/2RHxdmgGUEaj62HGUVhl4PDH8EpZNvixL/O4qicMQcMOrbUMvhlonaA3/pItck+KNAB4S9WwHLKG"
    "/bkAqwuAOstrsRhYSymqp/8FdHJt2NnaudYFz+HvRNpjA4N6OZT0SNF7kzRA7KgAk+9CUlgv1uX08IMW7UctTVFe6wDtw/KXk+qH"
    "OFliaB+6H8ZCuVqLVG94IwZQP1ZjA32XPBsYlN2VgGp9GPq3vEHCCeombL9EH3lO+7YuGfVPWtMD/zDyxz8sGtax+wISFPjvyZQa"
    "5tQMiLvG8v3wLFKLuXOqcWw9idZCpv5GTDrP53gLgHken3bqZMo0eQGG2rLJxykYgQ7wakyiiTmi3cGQqzGbh82lnR7nEtpoj9qs"
    "gXkd7J2K6E75hRkcFuAgP2Y/WOH9kTQeZFjwvNyeUJXAo9Zhb0eMXpaT9V4R2tAiJRiZ0Boxu6hTq/NEBt7ZUcjTlTF0SDlXD7dF"
    "BPy5i8Ntw7zhoEx4DjCbtw1aYH1FGJJQY4k7rQZOuNUWTtiadUJ2V3nhro3lCAMblKNfp2AplUKNXVet5SbixJWfNtzCcFRJUnRw"
    "q5CKFcEaMCngkzPs8fg84utvwCSzfeL/BzC+1+XK9NPsiW4zDtNt608gMxs5NglfHDg2ZTnip/+LI/4YjtgsqoaRax6vXNixbeof"
    "A4KB0SPXv+OMyyCXVY26i/4kCE/9MiH1k2Meh5OsTsY6X0AxIYQePiG4gL3GUP1h3z5BHe6pEsQhUJuHfc5z1NWe+Gp9Ed/t691C"
    "NTHO6/J4h+QiXks5+aRBkrj/z5Uk5od6uDWnSZiQzW9bW3+gKMeeePe+UJcVBfMLXFImJ/3TfB6FxWDiEOJ+M+T5z8IJzg9vwAHO"
    "Dz9cKMkJIthLbiPJmSmiiLROTsga8526yEjIxbaI+aQJcXkFbOhPDDiMK3WJZ3cltMjLqB82Ru6o99/PBU/zrBiOgXwJsK1U/VpE"
    "h6KfQBqhckkrpw0tF6naRYns6kiHupfIUyCZfo210H4VtvzYSH5T6XSbYRRQ4dh1kMs1az9p9gL5b60n/KzkZBkzJ8v+zzrOnjc6"
    "OD6JweeZz+MsE9wo1tfm/MPE+cYdk/Rkt6z0B6T9p/+y0v7T/dL+03+EtB9I8O1Y2i+8uH74LyGe/zGi/AnFcUb5HP4TBHJLCP7n"
    "EsSjoepxTDitb0JeaxWSNzNEhsK9gRdVvwvPFP/tu4+ImLkKu7VqIHsfJ2P/I/QGTz+B3mC/7M8s6eCH3XP9+UkVAwELkKoD/qES"
    "v3oRvwv9TbjmxdwnRiHk7SCH4XOQtNUGRHm8A1HUcJWQ41Vel6oAIcDTFO4wrYtNuUI+ExVx1Y6IhCA3tXVGpuPhaLouI8tebT0e"
    "0BBKkrPLflzTyrhJ0NdxkuBrbjoSA6rIzs5O/jS1GDKtZ2NMHkxqzszosc0sbGsZGBw7kbFR7GJaSK2OxZG3uY1DR6BqM3jt1DGI"
    "IVzAmxQKkCtoNdoR7kKNhfS8o828Lmn9OjLNTguCDLq6Zo4bksMYedj50lpf7SJygOKSoR5myrZdjecKtSLx9hoveS3JTdcL9CzM"
    "SxR29SixQ9J717ngbuaETUeP5lagt8EbpjCzIACFWs2NUQbeivogN7xivEZyG1hTTSuGi+EF9FmKaFVeINGdDL9PwxoqWdY7tSx7"
    "NSyfTrvyRzQrn1Sr8j50XIb3UzhChuzMypUZ4miYsLVnSnp7H7Tpc966N+SgA955vZ953skgC0qfRcDdwSV7/rjvmd91E4N8mC+T"
    "4ZDRF6nVzDRfjbTU8uiJ1I+8upwChRgEIyw3jmUScPbWhOf3ed8XvlD3ftnpNlJCfak8hdVhqsPIYc5f5IP0Lja19blkQWhwpokX"
    "AV30ghUqG6vZqfBGh5g0ITrGPvQgc1XUjrLYy7XpSNPj3jn5YMiEsAk7YBiAyXg+qYqa98+uSTzcPUUf6tCTbfx7F06CU+XKtO7o"
    "Bmdy1xziDt0jPE8CX7jw+DTHJQ8j5s2zmbbFOqCmCRRV/xu8a3HVmxxwjPiUeN5IRjM5yOT8oeeuPZtu+Ww2gUcMJsYdsv7rqgyq"
    "wyJ2b910Dj7MJeMPbeUHua28S8X6Edv8w5w0PtjW/RFKmQ87VIQ3MrNNExgTbioI/2FrdiQg/UNd8AHyP01axa0bam+cLHnY7XXi"
    "tEL7VDpZdc76Bvqc9T6Fzococ0In/l1uGwpsB+SdxpNTXWnzvhpxdZEHiHtLqk96U9MYNfkdz/K2hY9y3/jg5XwDPdGsQf69ie6I"
    "BAHyBMJqnjxp3e+0/L1vyoERE3i72KNe0rNrVQ435VRtx+2af2N2+f9DXUJ8oFWqX9qjlMos/T+iZAr1CaGbQWbJccZnolGoTzeS"
    "D2nEpZxusdBFzA5zXi1c3pA8KM0/REu0/oNqoo9Ve+VUSwqRHvuWvLvZ/mvwCunnwboaNVAfxjemWqj3t3Zpn5o1T+8TORl+EpL/"
    "kIAKHWYfVH2G9f+oLZE/wEremA2YNfmKf8ojf+8xX83UvsnMFunDwPrpNVWziH14f4P5cnPiHEnIwrfasm/Vwx0BLMTS5TxUNt3P"
    "6wAo+0Mt5DfX9H3gtPTTaQE9bji+/LmBIZQ0IqL51jG9JxeSzZNbt/9FsfuAeHCjo+GBPRRQ/xudvDc3mbysXGOOh8pIZ+XZlNDH"
    "V9BdnY+R38xLa22JCPj7fzPMIOLCLGG2aT5dXWEO0IUqx5qlpONU2LNg4MORUm9mx/qIqJ8/Eu5z+M+I9jm8UbDP4YfG+nzcLvog"
    "6obZafOfChgkfy7wf5oEWXUeZnjK8zXP4t4/hxTuInbSrNjinH1n5l5h68M3ktBPds7Me18SKWjHwdH3+kIKHBDpB1oOZrtOzfpG"
    "jtUUiB+dTo9CFQujhkKwZZ/sXeR9l/Q9UK4bAu4QLBRguUJ00NaqAcb41nlHrQXLDXNBnpWDCXUXnizgoE7UFERXdgDskiWxdFmI"
    "qQihUl6RcQPLEPQYhrEHxzgO/FYUcsP8xgmzU0HhYntMBV8B18a83Bjc8+EOXB/onhXkxL2h41VdIKqFRMfpns/LVYgW7mg0VkUu"
    "1a2ACddzPdeQhTtqyIFmzNC6IewU4aTIZK2TtNE+GSG1VWpkwTKpNATNTMyP5duinvyXTJ+0VA001lP3T5InMIxY62g2onWchhD6"
    "t3FV0S65XpihNoNST84jTXABSfpTApFcHBJUtPNfNRM32pDJ3xsuhwlgm7aa4JhLYjLPi3fjWLidbK1YquG4dVFu7HAgEy4m9Gyc"
    "qFmTUsBDUFQ2/onvx5Ed/CD8fWxa7V9sAuBqfVSoleX71zswm1toyg7UqYyb8GK12tMUEpxRPMz3c74lHxGaIvPxkKHUPeahYIuE"
    "uMu9/qlVPygnQWOXLW/ldzQxEdtdhi1OuHnBIxAQ6ab2seR5/sPgY/J1ZRrxPt5NgH0Y1il6q034OMBY4IjBLeaAN42bS0LRVSaH"
    "Nir71WOO5pBEc3MzkbmZKEal60cNQyKwho6RaaKnowQf4pMx3Fz69g6Z9x3eF2NZDObCigl+3Md9w/SPge8xBMfSHmKU4W18V3rY"
    "5oiPe1TSjPtyDQScYe94H/LgB6/DfctQWnSzxbhjNX7sYmz4/N4lWexOQh+KfWjDh29qK8vVBOSYqo8dZMdOMeH+jeS7+16+uxL5"
    "7n5WpbY3+lyYFGes4qYDxPP5OjIDXZTZYOi2B49mjmyyUxrZorJ9ylwVn4Jj2ivSW/UxAD9yJ8U+kb/1Afoy0ZKZVvf260p2z8h7"
    "h7XEUf8x9jHY3/8btzlWTJwGTkwOk9a3wIo2ZoZ/BgumHHclrJQwcBDhN2sX1KROMkx/hqw4IY6cLKgaNNyH473tAYNSBm1NWR24"
    "N7FVvdPy6lXr6JJT2h7tARgMgdvGPZFnx3CXwJdDFdGtCBXHFOWRICDCQfYgvGbOnFNC5bsfzOI97nkp01bTx/E+7jVU0w+r6dtq"
    "+gcHQbahF9acLInhwYvTOcqBAnZiUIm59dvyyemDWDWfPGht5KwKQNxcK5qnxAuUroaiK8vKQVKJWxrY6fVqPHtZjqcaGbdYVlZ6"
    "3olqIf5RcSaeyZhEpr3MprwK46GWMmRxpIpmfxGcTSNeZcDees5ZqVfLgPVRQVPAjUNSiX4taQzW2nlPeIt4PZwHywpdlnVwjuNQ"
    "0bzPg0XEevrkQ9J6gnUV1NMP6glWkROV/YSZ96Qt5/0aDbdHnylA3ekb+Za5QDgFobbcJ99gw5kvHvQZaNELvY3PzVZ7o4dhzQMo"
    "/lIfXJoerODD3lhK2Pilfng2n/fxpYPcl4Kz9G9h0KoReY2ga5aoQlWYe1+bjVAc+fKtO9g8dwzbNzovN1NxdETGqavR6jO4JFav"
    "iyPlmOn8aKTmuTrGRAcvc2ViMzLLVkV9yIF/MSTH5bycXpMR5wvttB5inA6gHZlLcwxpL/VGgc0P5DkBnl4Elc9rDeKWDHJ4sYjX"
    "LGnEq2kVpOyx6hSqbutpVAv2ywJ6ZlAHiAXL0aBEI1SbREw5DHM3HFZDGe6ovoCD4KmbDlBM4Fpt8YRZhtAurIiDxKri7spYXhne"
    "ZiTo2B1Vo9n2xsSHFNAmAdOFACoi8x/uIpbEDtNPNyVPt3RsD/3aF9XpQSoz5sjxnIcJtpx0AM1iiwM26UnalMQ5lAL4Xv/QpSCv"
    "qovoh2WvMOzPeBg6eqKd/Tiw4Mi2Mjoic4ReNEiEU2vBroEMa3LmHHkMYKsgMwsQFZq9SklW1J3rRZpxggnwSBQOgsRdweINUBtn"
    "aUIJw1Zh7Zg/v+chL6PJkpKVnxY7ifgJHgFPu9ViNmq3tz2WcEfP7yhz0MLth2pE9lkSwAjZumJF/oUcRJ3WRXySuLPkImR1zPIV"
    "cntBHPCLXqg4ty+ETI1/gczLRXDsyJYx1T82tzPcv2KSayJ7jBrjLmsA1SenDdmo3nvB1e8AEJd6JO5QOD8cNhe9DAriGxH0sQXN"
    "6PYl5+TQ4Ym+/v9au9Klxq1t/b+fQuGXfNo4mAx1Ys4J1WnoDjc0UECmoiiVsGVw8IQlG5wuqu7T3Ae7T3LXt9bao2S6b05SlUaW"
    "1t7a2sOah/V8Vhk6JMK0/DDirDJxf7AwHD7kg06kM9zyTCr/8EcyMFE8NMRu4xD/pav0ySFKvmBvmP4QbTLhbW/MIq9GQ+yGQwwC"
    "RTwPPLPB8niD2aHnvMVy2WK6TWWoOW+zfCe06JhmvNHynYZmvNnyYLOpOUdfZdmRHIIWh5V39xo9qRilEEXGcWfHIK0pGZRXAKNM"
    "P2xJh5BO9/zOchDVohJ7jAst2IUvp/YAdnk+BqWzAbuvYsV1QfT368ggwBH4y4XW7EKpTXt1XEw3WOjuVcl1b5ir+2bb3FyFoqv7"
    "mg+inftWk26K3m7Vvk3RhDq67yWfNY3fSzaKZdJvFTU1PcZp14/c88+4axlUzWF+i97R4q65k9taNJ6Zq73GuWpIcmO6mof6qfoR"
    "qM+BviE6mHIc6dmVg/WwhxzIpse1kHwANI1tg4EznvD6dMe1LO9mC92B9hDk07VnXhQ2r2yzUoHzIa5NbhNb8dWSVyeHsqGJdVfU"
    "JWuRveomlnkclY2HQRYtnfc9b7DjyBvsXhxAkHxi3g91x8fxevRpnyuK7HN+VLMS/KAbPvCZteOAF6uTq4gZw543U+4l2d23N02V"
    "B/0yGjjTf5pmFmXNx/NzQoe7NbqvHYU8R6BSMxuiPlin4b5ihUg5HvWLdCRKErgbIhHx1bW1U1tN03C4jXxARo2ItDW82k4iYBNu"
    "o9164uub7kbVZ6qbxqOyYoXTWNRNHoxsVn5UVsETjZaiRwwTK6k2ppGXuh3/Yr1Bc10BKCcxeGb7xrxW0UckySSY7HQS24R3WkF1"
    "Ae4OLcbtZBL4BtgtrjVSUB2FPQ7p0kfnYoYbj1bFm/H4iqYLO2hW0lX9MzR/+psS2dKLAcN83FQMzWv+gikZCcSJwJU+DvhjxnWQ"
    "Wa7DblAVEQLxchXC92wqJI4rFKyQlxzvVQz8zoBsUAebxD3rbeo5DrS0NqsonIJ9h0xRoypATppqKeea8RHOCVa3ClZJ5maCgz3h"
    "YivMn0yYkTXbH5PJ/Jn7rVn9J34RnkUxWNJ5cwbR9AGo53uhB/vJA453q4UqZ0m4VPDS3QvLJTUe+U9+TfQtf/Og62y7KZ8mDDmu"
    "DhoKqf0N5z8qAMogliaUUfGDxKsL5VMJNLoqHS9NUyJUwjzoeg9qKsmB1i87MIXL8KmDPfP9VrSP1iycfwB/NvpVHetszifSaoEU"
    "zJR6Bw62njhBsfXURPuq/tZP+6vBJFDGhCmFfXROp5CWEZR6EIqvA6+SJ9uVChmrb0Jh7NXowKOrA2RxrAYK7EshaN7eNMT0SreL"
    "ahXKaqNX4ScQ6ksoFVdf+IuFJxFC3VjXAu/9OWWHIAC2kxXu/OLuhGw/s03QfraTBSvs5JoT97haPYNFY1HCpvOgH1s2OcYK/1Lx"
    "99kvL6PvLa9fst0Nlt73AXSbPpkGuPI+Um6vqr1NfrmDFbM8O52vA6aHNfxL0erj2sFz0cZux8UkNY6Qj+bS6tyWNBsDrjLB0zdY"
    "7tkpLiOJWBpq/rFtaTnmlliHbTTVhSr3Xqhqh+PEWxjAuqBu70ptjZK/XNNzyS05W6m/ArUiYOjZ8JlIW8G/RaE017Ix0F/yfTbD"
    "Y89G/VZqRnBA9Vn8PDT+CUTuznN9D+qgDLP070+MJ/nPycGGgLW/jyT8RbLwknCHJnWSzSTDw7C+Zuc5IiVv7wp19XTs3GI5RhYJ"
    "6+I3Mp56pckCIgkNiGAgANV0dQcvBEt6NFqg4zD+7PEsHy1K2TI4zvmkcMhfY63X57PHDfLAC+iaVT8ejobQpWxvwBpz98ypyWMx"
    "ucpdMN72bttJPYk+v/Wft0R+rupcujGjiw+vNK37QDBNir3hqPO52VgzVN71/eKapFyPstX0OhDmgxXtaXpTIuonh0fvf/zh9Ofz"
    "o5P3dS6ecJdqvPNXkb+lsQQxw4AK5tIlrzy7F2NJlQm5WZM4AFLYeqnCMj4Un0FSt/fpcoeFb76rVs36uTebylcgeujDngvzCsEk"
    "zU/ldbRIujddn5GDdtOZATtGZ8bNCTgp3xmHQ7VvioTkmkk+tcHazMapVzb7PudlWKGQ5nQd5WYRKYeXqIWEJF4Uj5W/SZKHPX5t"
    "3GnplaxocecREN6BlAbi8M9dm+NpfltY/7z2MRVnsBbWs0PyAdX9GzJyRzBDjaar3TQn4vE3MWVfbBJ0g31HJGrGAhs7ICuu+GI0"
    "HRaLRU0Itkqs0DFCmGOzoGztVL0YT0SqnPJdPh4GpX395W45x2bUHEK5SZTtCJEu9+f75polC/XlSvXuPkCFS8iteFOlNGJLmsx1"
    "t8nLdghO7aivXoL/SFxDkhPlfte/L+Tt7oM7rAzc0PFKOu5u6Li7qeOu13H3eiN3OFyacEqfBxyubNpX3tHhTPkO9aKh0pUdyYEd"
    "r3nV1JUunyaHH84ufxfBiRejF3ZmjfhiJcApVdy4WE7vOUMRcnQOWJIaMR7gbjiN0KiKvPOBGRbI04mDkCfj2ezeeOawFhUJ2x7z"
    "BerNyE5js7sf8+E2rSLphZoyk8FseVPFzvhsgpgRAWLDhx13G5HRUxMDwDidZqRn3XpUZzJeh91peIjN3g2lu2TA0vfIa4LD0vrU"
    "6n7NWX2BCfp0YKsNWXFvwHIT13HJVDq1u9IUG+eCgEOE2r5Ottpb9K+j5E1x//O7S+8s+Vxe9VKz4fIyPEy2ZXiWbC+84y9fOEoy"
    "Kyk+kOjWcjoohqxOC0Sz6c11y0YI6Kdetpznkvn6IIqAQb7nxAUeFhcGsvspw4LP1g9o/wwepNT0FcmkmKarXf0LP2D87erfbb64"
    "bjJAlZvXcDB3C+d4MDx4aNXCEMqXpmqT1Mp8+VxlSkiFD+KoAObaI3/gpJvYi2oDY1GyndKS05qJNaJLNFRLluy1CN4ehQp+bvqg"
    "F0lF8STGvrocAwf3Oe3QXK8fEBLHO79YuzahiOPadL02L2Bu74DQSIKTUaybkLpHRUyDbtygAd8/v8i+FQ9ICWHDjHLVZxdg4wjr"
    "OhlH8KJJWgh0+CrOwCysW5o7hypWYg9HVWVTJ5rEeu2gWrWNigeWDfsz6X5QolMcW4DOdZCSN8J2DkLkpV0E++gCtFLPwbukszse"
    "y1fRPVv1oOUYQ8PTyjz55WCj/Rrr53JkZ7vKxadIY6ty8R3iX9dgJQGynd+xjEV/dq6vQ7sKvvRDXQL8m7jD+IgFjN8mZR3U58ql"
    "RPoWHmxNnpS7m+XJRCGaJMori/eIb5Mtz7OEvGqy43XuzMN++BAn47oplCDcmTjMfThT97vJE6TxG0mkSDR+SBNv6L9I/cH60J6G"
    "ygYq3t/aye+NDrtcUPs30V0xQDdSZ/bVFbvf3RRXrIs8wip/i79NCfbLR5VdnvTv2vw2N57Wsan/tw695JDkshQWv/vAO+4R/aF+"
    "NOpmclnQx8c99M5XCFzawzvMr98F8Ml7rjBP6+CWAD43cN8DNmuXAEQ/23gZLmuxdQM4eNZSA/H8pdp8bZuvEV5DLfZkotMSj/oc"
    "zvyER+VjA01wS2bnxSJgfAC62DH9PLUaPub+PoiY6XzdVmXsvFigPPFoXKTE+n4T1bEq3Iqs3IrwMqAQOVcSvld3a7r4MlmFc/kc"
    "+3Nf9XlrtWvf0/AZ1zX3bZOeSFAVnbTH2Y1eCSV/Ewbq+rzQQzs5Zk6ID3iMk45dleFvm7AN3ilYwHFpctqoKX+JpFJYQC9Ebwrv"
    "AfXwP/XiFmCtNvTUbehpFz3teriOZsAbV/mwqFLq1FoCS5OptCSEsqJppWXkoLiFVUb7ozKzqAiP5szbH/Wh8IapozTbi2jR2HrP"
    "wYbCuax93Zl6CuXzsr5ykUrNdhuo1dA0WhkDaN1F3A3rNIK4QB9upwlux1syRbGcB3bijqAEtqaoG0v8+s7X/0QETHeH55j+RDu3"
    "ytmlIpU1SVdm1+3TqZoUxJtOe/SK1Jv0lRxKaArkmXXi73Q6K36QP3kP6HTLg+SZziT4g+gLWFHkcQodqNQ4v14Q/K7ktRhcaO49"
    "b0yLMtgJHeZ3ZDOw60TUx2j6X0H0AY2PKKkxqvwwm4GkqTlFLSHBYYmZno8Brc5YQioGPTmjMqFtd7inGUFlw6ons58CqtX2u8ho"
    "C3kA2FARAB2ym3GRobI3HTe7Zt6U0H35fpnzdjhEZQgzZgh7tATWorQIkbnOJVK36syrmW33G18c96c//Yh3UKedBzTjyX6NaEfm"
    "HXGfL9rClfJ30mZpfJM1zT23grfFxxhbBue4wzyzhRQmNiPmKrtZZ8SdZDwwf68JCAfH/QD1Ozvz77RDPO+C+aR+2eCUPfeJcMym"
    "76GkCwP7/qLvzUadpLzECSss5UcuGoFLUavBv8SN3HTk7DqXUADdcVX5JD24IFpk87UyU+fY/TstPR8z+v27ifu4/DHnIK9inm75"
    "XYedJv/73/+zFaECsX1Q716AH9z3sL17MpEc7/3cToRXvLp+MffPNKomZV24SlsoagwJ/oTV551R+Q4myQKfI6kBZUBX42t1gZT7"
    "TjB38yGQcg4akKndkwap1jAqUbbvduL73+F+NZvX7n/nbfNJgQ5XPol9siT2ScnrKkJEFhnX/PUOTR07tfRoQbupdWg2UiXLmelN"
    "UT0WhdE8atzhK1sKnJPhFS7xzAKCnioqxYah7tFQcgOA9ZS+f8rwVZiRpF/0TL1Bmm3kshcJdYpyMYMyOT04aCeHvxyetHGZEHIn"
    "ubecKS21viyhjSoNjVSqf+VPZl9WTnnGwYpR8WlV+ouO1ZuLCXxjH0svphHp9n33F64XeCaz6ziNBrPXC1I0v5Zzr9bpV43oHdWI"
    "HrcO6Rw4jHYziWyA7tb4kdlweEFHyPhpXhCGajVxvxVJuXOYMx+umQmmdmezsmadbdkOO/lgkM7nVrf38NCqceHTv6IL+Ax7sM0g"
    "gQFfy3QTgARB4b2MiR9aAXs+Zan+AUD7yZWdyYXohmmSLX+0YCF9Lg609Ip5nYONBIer8ayd3I1k6vAuz3NhzhXBJEpyjtCqEf1t"
    "Sll/L2o6N6OhwkL0q6Ak91CcIbWgWQpzc0Nyz3Q0TZojr9p+xCAOANJk3qzFSsCgOJF00vzuprMwslDjAQPbQOncz9WG6ecaqSuQ"
    "/8TK/UlHEjS/tnqeh1pSi+g9HabQYIK+HYwWws8/eDc4TMX6r7n5pFfS1vpzoS426qeDAjGdMZsZ5xzjfzfia3oz+9V06KpxnmNH"
    "IdZelPNZdcrsgrgKRCooggGjwXF28GJe816kP6yKal7LIDdr6YzGJiq2Z1IFMGn3gyrVzvUqKEOnrdXaRfjfJUK3WyN26h/QxFtn"
    "l8+YfvV1G9vUWuggngsCYR+18Qt5iDwULQzAx4REG522dU9mrs2GWmEtI46XH0genLk8OdInZiJ6n/9Vnh4jdszZjv4j/DReU/9C"
    "7Xx+7HRZ0bQYc5066nicmFrq5b6jSo6G/H/lJkdP/rrE9R9x1SnCnnevmE1mrSeioBEc0WGHwNS37QegSBDQ2uTRjwkuOeMtbY4z"
    "ne1UeMt2QixOJet8M3vS/szXESw+0AkpdEPFJw7SaCyVK/auyXw8Gq7PCYxhO/Ssn1fpFX5AOd5ClvVvWw1la5UxveoTO9hfi6sr"
    "/TCVVIidRgRRf90yd3wF9HMrTNnL377x1KhaYpzfhgoUbSqElR/Lkdo6ffcue39+dLAVvCVQtvvgRyfvDs/PDw+yd+enH7KLszdv"
    "j07eh23NkoYNfz/9+eR9dnl+eBhCV9gNbDDGFuA061cQQ/nWddM9wtED1rH63b/9+VKGZB2mwtdI6A02GodW+U0/HJ6/pw+6ODs+"
    "uszenp/+ehI2zcdVhyOSa9/04fQXaviG2lxcZO/fnIXtAlNtNNofD9/+lJ0dv3kbz4bQ68tai8sfj05O6GU/HL47PT+MJbe7W5xN"
    "Iw7RnOmlbn4LLEkmBZc6fDzoJVtvwYJcVNjLKtMS6RtcgEak37STrZ0tX7LHFnQ/cW57ScNBdyAO4XpysXvMMpbxp3a3HWZXk9C+"
    "cwZQVM8Caaxk8RF/1HBHGx41NuQZ7+nEIxwm3drzP1ymNRMpEvofTPw+/u3IvVqP2oKEyxCcbmyCpckIYeGPsQEWwmc8jtoonlux"
    "IoV9VM6AadSPTNIGuzsR5m8U6v1OXv9b0wdAsA86oyeTvLznB8+++2iRs+OU036qwrbKp7vpimn8ijWz/0i6/2Qhmp+fYeW++nYH"
    "TB7dtxmVLn0XP5MUY+qq4Hml1kQZUzYkZrW1xlih5SRLl8hTIh9JuFyOwVUL92wjLKiREaBtOlZpANcipfsLLsGDEaGOmStb37Jl"
    "0zgUzjE2HifTNjXhBohzxiJfRxmhrEj7GXF6ghS/8kN1osxQHGrMPZ4Om7ImiCv7XBRo0pvn096YOKCZYpHssLvJViNJuuZx7ui7"
    "URVowmLX8r6NJSy/Cg2SL4ahspch9f1CKsNVzrERNuoUMSE39laTIzlakDxBUGB66BcSha24IC3d0x/fN4UwxkUoUgJFLEbOJgtu"
    "TNchtMzMlR8uS4dmiLdtiKZttYMY2hC6HmK7sdAlvpXevrGQpe4YBmkOVagC3yIiVlZALjuLSIqoXvIfEgbUd7f/wiZpaXJq8gNM"
    "aXyMgPA3ciDD+D6dBYaQ8Zizs/Tc8JpmA9tejWuv5aWE7d8R5hyku7Qmr2UAwT2aBo/24ffcI2lgfcNJ2ecjknweja+rPhxOCSJk"
    "MfCArCir+zFgNdpeQrPb5WjASe9rqYhYY6BKSdZqGqVkW7O6uJRHrwJfXwY2Yephuce+9ZOU5EKSIS0K2yNS3xibJtx6jCWFStVR"
    "GlvrQmAT6v1VW7Fnz5/HKLT46prVwS/0oVOHRIcQB7xZLTZoixs0xaApeDIpkIHb1/eGk2qXJ9UJFZ1ry2QV8D2d+fWZ+URPXjdD"
    "pC2DgdHDj7EJTkkmuBdxQArZt1WBykElHn/UJrR5jGG/l9wkz6FRzuvPBaCFIMpzZIPitmcYkDRv1dnUZkgZUhM461oyTkcpTSQz"
    "5eYG3mDno6p/1wDCwk7PZAIY/Vk0dVOtES2C3xe49HhyiPbTvCrEyIjpg+aOi7eZR2xw+8LUb3Nt5exmLPNkMt+wifYSKwkF/gSE"
    "cqy9I12xIO/hYHEGgSFlp2kiWLjLOKoig8GJ31rKq/jZBZeccQhzOMx4f+ggXegU8c2Z/bSeF1PlGrNkynxUmeUkQ5LgoyKRsb9K"
    "ZocvnbD6Zacqyirtd1gmaLVqBmWweHr8tm1wfUk7pn/XY4Ug3PiW4lf+pXVZN6YKG8gTjZE/0fSCHxd8jcn1KReDTXIu5pxJCI8P"
    "3sHl6X3bvUb7xJd7YMgsz4PMZtPMwkYg7wDQ9l6u39DcpT40/erPJhDpFwsLSzGOqaqZPVDOnB9Q7CUwWwCj99pNq+yB8R3X13O8"
    "O9i+n4/vGYv8ShcxwCBf3NulwQ/puBFMOsJlU0/YDFl5lw8KBSRhpAluXORDhcBlCAI6d0foJiPpOeNcRT1776diXsWd0QqXROjm"
    "4ifRk7tgCuYxJNKJZ3PdXOjdzjo/f0eP4yZlTgMgdI+3sNdqZs5GpqZDhjudMpWIW4MWsZ8AJGApipDdjG71qJu2j9PLmTdWUQZl"
    "kucm6y+rbIb/h0FLAbrA7LiW+CRulhmkgkw31RlueaoJ0chkJncd9Xi+9DHt7SIn/EhTxS/LoILnzUt3LxejSW2KgBuJrgUjbJje"
    "C4ar4a7RdJ2prSVTHUC97SVB1VaTmEDCluVsvMTp7qHsUNGMVZqwhYPeiC0CkM/AFh78JmxRB9mILTzQjdjCg3kJW3hggi2Sm3xR"
    "ZOVsNA6HZO42ohMQ7kwyeSspBYFC4dTMFHntecmhQ07FuYT3bODkJogMDumZULueiYj0qDk/yCSu1Ldt7ydb7nTqMm5BTnC8A0/L"
    "VjvyB8ziEXphF42wwQBdjEXE8c3R3nPfMmERMZgONeMgAoHzYIQKsl+TXEYroiyT8bGWHBX7ScoH8VdEx9K89LlMDU+GAdyCL9cW"
    "zVcwIdwl16rE6i7AUmei/gLbOK0uZ2+liqszTWt/GS99Nl0SvhgIKcgz5s1dT3mmVVdMoxOG3tgZ2KgMyD8ThrnMVAQwHmc9E4tA"
    "rF/EWEFEY0GhMWqhpyWJPMf0Ell7omy0kyC9XvUXNGit0FMuGr9+J0qYZWYwvOXLMwG8ELjAH9GTllvRyt3SJqdpQyWWbLbI1Jfe"
    "kg08/mlEi1vbQ5w2kGdcBlFM5XwjiC7jkBC3aHgWMdcZW3nAveaaggQucjGtXBS3nDa8uS1qSYNUgtBmCHtUEWk8LtasLQgV9JkR"
    "qkVT/3MZoZzSA8DPkHdQvJENwV54HjGBt58MXvmKwEsz2GYI3hyxcC4OB7K3hvlkNF4nKVyHiFE+PThoQVdbIbJyhoQkEl3jsiNr"
    "baNH57hgFEqOmSbWPb8Zj5CbKnOv8+7GpI9RukfTPNBO+KwtZCWCkXs+8VF8o2zE2zEtOGEY/2eHQYzOXlydPtGAvaFik4AsY9QS"
    "ysygrahDog754Nf7kzWp99gweuicrBgKfDqZDXbTALA/LpFMG05qLQ3fI1RLC814Fuu+VfeXffZdd8UmSafmDxKscWZ4pvBvuFsD"
    "AZZOCJ8ncFzCk4rOH+dLHbhe28tjOvG1ftR5E0dUOnDWLPVA3fddU780dyMrjNOJ3E5QA1LYMM97+fZGaUc22e3hp9COD7tuRMW4"
    "WHFDb5B5WbEUgdP/MVnyCWZBf1FgBi74kSfnJwKcyeMBv0xuncsdN1R7weqzjPEIwH3TT2jq0w+wkIEtKAQVjvsjahzCv/SxrUYt"
    "YtfbWpvcvp+NS+YH7En2E6F1PKcpQP6FfX7k61xNE3EN2NBIHjY1UzNqYztkSL2bYOnp31pb9l1mF5FHIiCzxw6LFW8YxY5K67XO"
    "OPfPoq2pbHmeLkZyg0RWvmKcwmldYf0paIdid7W1ZMfFcjHkMPWDw8s3R8fZ2dFvh8cXMohfDs8vjk5P6HTt7ux+u93d3e52c+Ze"
    "aHjPLZiG/g8wTzLQ"
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
