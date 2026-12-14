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
    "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"
    "u53O7k7nUZ9ZZpreTQOG0/8H8F+hWw=="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
