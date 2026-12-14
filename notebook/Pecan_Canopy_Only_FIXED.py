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
    "eNrcvfuS20bSJ/q/nwJS7MwAEkmRfdGlqbZDsiVZsbKtT9KMrWX0ekASZEPNmwCwm7Q+nThPc/4+sY+wj3Ke5OQvM6tQBYDsluw9"
    "sXEmxmoQqMq6ZWVlZuXl3p1vgjvBs/k8XqyTWfBDnJ8Pl3E2DibLLHidjOJF8O48XSzSxfQkSOfxNAniRTzb5mkepIugOE+CYba8"
    "ypOsQ4AA6208T4J5Upwvx0Gcc4kVw6H/lqttsFgWyXC5vDhB4SDodYLRcrZcZ8HdYL6eFWk7H8WzJCiSTbHOkmCSxPib96X4QSco"
    "sjhFf4JVuklmeXAeZ5dJXiTU52w55walo2mRJ7NJEErDrWCaLdeLscCh/10m06SIi3S5aAX5Mp0F94JsGY/px3k8Xl5FNFAaQTCa"
    "xXmeTtIkkzlRcJF26LATXKXFORUOkllyyfCCSUojCH94+1N0YoZ9nqTT8yI4Deht0KbhZRhGP1guZlvbJS0bF8EsifMi6AU0nng2"
    "C2i2Yxp4QlCnGfWH+3aVJOM8mC6jVjCiNaAOjKdJboH5s6HdPaLpJtgZNUXwZaQEOJ3P3flzwFGDyaKYJWa8xx35mgf5apYWwZC6"
    "G8zj7CLJ2qPlosiWsxmBuopphPk5PYXodrFc5SV4moKW7SbNqTQ3onZooWU6y1XEBJnG73eC1SxeFFj9aZaOCc/inLDD6bpprS8F"
    "Vss85SVZToLkMsmcuUajmH8z3BWtsIVu64WxfqYlWABCMFoXjPpXS9OtB51gS6g1DcIsYQjJOOKO5Cc0OfmcVrAVMPIRcq0XmDaB"
    "SftjSsUWulFs32TD0DoRYlOVglYbnaLu0OtnP71+976hp/T/YUw7RtC8nOBhMlrOEyCQNBpOZvE0eP/LP39+8fu7N8+eEaLPaLeu"
    "p+e0YzBMqk3DPAjm//N/0J4gHOxbWNTJhcxjkMxXxdabX0z/UTfYBAfdYFLI/BO4nNBtBEzA9oktqDwm/MGcxZjbGRCaYMiYMRaz"
    "mDT8LF0Bx2lY2OVAiOCKOuL2qsQEwYu4oCaF+oyTPJ0ueMfgZw76JH2ifbqgHTSJs3LTJFc09hmwIl8tC1CX2eQq3tIsFldYKTNg"
    "2hi61GYktFJE2ywk3p1Rn6Y9W/P0CIowWuyByjud1qnEBW0FVYBNq3jEuDCZ8JCovJmYYrns8wq1MD2ECS5KLbN0mhLlNrSRMC+9"
    "pJbD5arIO6NznmIm1rYreZES6ZF1JsSyoGZEvam5mLfBZE1laNsuZ2vUAsLLQAXZaNyWmnU7h4xT2OAWGBHpAAXHREJ0vYUoDWnZ"
    "xiDiQSiEDqMV4jdL6VyYxYXZfw87wbN/PfuZkPWXH34Ixmk8XdJIc+yqq/hyS+UXjAsZI7klcLRgWOf1gk6wCwedUJypgYFEODrL"
    "l0FMtaj1q/O0SDAhcU5TlsjW1LNwnGbJCPNQzvtEPwioliEiAIWKSUx4uKQiWSu4SJKVWVs9CqR6CQ0FzYHJiwxgBa82Y84EM7iK"
    "i3NCPMLiqW5WF6EWOImGBCA1q0QVZ4SN+ENUe0GkOwh7wXC2TlpEBrCpOp0OjdWZBQuNiH8qI8HigQkIXi5W6+IkePPi6RNzRoNy"
    "BfnHtdCnlLf6v/nbv8ErgOyHi2VGhH8NPIzlmCbUTDFptN//TZt7Eo+Sf5/wAVoetUopeFcz5PDn+Gc6ZhdLQqkijtCje9+EYRSc"
    "fht8+iYIbq9zoSmj4nb/G3px717Q/tP/CwgxceIRvMl6wSgQDJebJH++zF7E6zwPiQjNY1p+6tthxD2hM4i2Ge2icUI4dhr8RMvW"
    "yT9mRRj2Dmj4XMP8jQi7F8Qj9YD0QNKkCK5srQntySxkQPo9JcaHvv+NFvD09DToRlS63e47zV6tqTYVuRscuK/nBiYfI01dIfZl"
    "Qc9Ulf9pB0f0sDA/DvEDvQ3bR7ZAFLlN5OkftOCnweBM3uJgCDGglF52+/TncUBHc3r3biRlO6t1fh7i9Tz4DiBPqPcKMkuIP1xI"
    "Obz5/E1lDV7HmP1s1ArGeUGksRWc02lM/xJJ/IM4FpoyXQ7MWRY85tn6hNKdPClQlci4NNMn8OU4CGMxWz0MFrOUOesDWPUWnLFu"
    "ZaxbGhRt1i3GasoY+EsqssUc9u0H1IxHI65rX1qYF/S+nfXpLw0CfwEVxe+eBjSMwZI6yGs7TxfhFS1Mr6W/403YJQIURWcNYDfS"
    "1Q119Yr++F0NMFEMeXNG5dDaHZ6ZvlPkmj5s6J1M3hm98EtJzzb0PnM79/kb9+9nogi0rU2vZPpknhbJVfB8toyL+0dPiOfehldR"
    "/5ubzFvTatiOnzdOnr9W++aP+jag+XLmZGMH9/mvQRWdhPG4od9bO+GoA650aEvJaLY84Tcf0D6EwEgbccKZAvSTa8j6o0PunNQW"
    "vLbTp0Jlsc9liyvZdCntcg0JjLHh8ICxoQPBQba43ba3hFYH356CZTmmZVUaQ9VdMlbMVy5+KUQA68ySxbQ4jxzyVlI+nH0NR0MU"
    "VdA3I+AhV2hjnb79NuiZ2TBUjTrUQjccqlZk6ySqluMiXNiWm9Bhbgp+dgmpDtKf3HmcE8snvb2MiTEg3umKJVpvts3Lp7N15s88"
    "jj2pqHPjTuQqW46bZnIRXX8+oO4gPbPg8XxHu0HPbjOLNai14Amq+Yjilhwn6G85luA//1PrNQz6Bp2klqWPBBgPtJRJ+z4dZfrh"
    "nvlwYsi6LgZ9t4tBfMqzTTwqgmfr0QxHPTHNKWTDEbFrwmdFIgczT8lvRJjG6p32SD4QXhKQFiQAJZj6SqluED5PZn8ki/yPq3g2"
    "DP4e/LguimQxW5I8lYGbKpEiGRchKsls+Ov98ufnOBmTg647r9NGekzrdb5nEvm7TuRUphGt4uk7bsdOWolqlpJxz9yvk6YuLIjn"
    "HO/6cKkfXi4cxGwFfzSWdzgAxW0ILKcY1MKyoOYgv3CP8ctB90wG/Yc8tWls+NHDDzxXj4WPmOE+/XlM0AjVPvp0GEW46XAy+Eh0"
    "lgreCT5GRE3oxeXg4gzv8Jde408UGT7mI5U5MG9LCkyCD9RaOQ7JP/CJmKQL4in/klYsfQ9w+valymnwsc9N0VPOT5jfynyYit5s"
    "epPU3T1JOiYL+TH6jg7YEmMMi8aH7nJXqcvOj7uBDtPvzucKPu85Mfcd85PBFo1PB3y2eyciECs8r/MyDVDc6iBCBNQl/O7ZWKPB"
    "jbtzD0Oygx3ZNxGTwUYGuawPsIFZa4BAfS8ZjlKMGhPg6444w8lj8OFctqgzCMzHP9NF8VBmY25P9kZSZT4rtVoqtRJS1SVC1evb"
    "PvQFR0pqSidS4tDTVpBV5BLiRo4tL1J2SlgYVPTPMGq5QqFbjUOi7w38SmVky+aRKR3++9+DsZxrGQ20VzvGljLdzmjH6Swu/lcM"
    "l1ZSPv6vHjOxBDxmSAz7B63YtEr41gJo5gyZ8E3nQhGg/FY+9S2U0WyZN0OR6mZem6HI2X9Ie+cwmCfjlFiIkLX8J6IVS3DVwLcm"
    "/kkvZQ9L7vrmbHV5fnpk5VETSekpSQHDawigu+t7uuvlu0dEa8eprTgG5DaVp4fHDGMsBMvZ5SHkofE2MlSSj5+7d/nYYfGMGjyr"
    "vqy94BOkPMhopsN0kScZT2G+zApw/o+UT42q/YxlgDEN8BH9cbuI2b0cxAQbBSGpxTIFenoNWVTBLrwcDLELC9SlZ3Na4nU/GOKs"
    "/uy+L8regoR6p8Tl4OjsGtpJI3y5uEyyPGHl7Gw5bY+TIslI0IwXPNo4yLdzKPjSkSqWLxMqM0kX0KFe0HJeQFefpRsBF35/vpwl"
    "+cWWCOwCmmXo+fVaAjTawAgMDA9NU3SmeLudh99DHPdw9FUTu3ZBA76oYmIsFAALcaELYb8N5dsQmBTT3yoKghP6fgBNGfiJ4VkN"
    "Gz8IgA8EfEh/WMMVtE+DV7bSB3BKr2iNzE8DA2QxZmXeEMurkiqtdreUUDFnfQdY7B+IuI9QVckrp5dAYOLKykaH3sqj37S2tLTl"
    "Bts3W1qWBHuwd9w6vQrdXnmkm5btxosjmi/6w82N6pxH0giKxp0MRme8xbzif+wo3rQ7K8P8ZFc84b3ZtMbxnjX+Y0BrS//G5fyX"
    "E9Sva4HQhQvZ96KboL/tttuPP+r9iLHVpS8Xfl8+lChyB0tgX4wIBn7H9vee/nm04RPqtcz6f3bpxBEuhxfJCPdUo+V8tVwkiyLv"
    "BG+4Zo5BxENCzBNHzNIrv+Czt8m53E65U6DUJTaXjTWCWUZdgBa662kJcCeIIyFWXlBprBTHYt2iHQi9UlC+OjXP9tVZn9fL/sa+"
    "01mK+zXpYA8/fTOdm24kw3XzGWY/MqVQtiVC0SJdrJOqonC94trf6RQOUkK1K9ZI0IomE8zUxv/ac/QVth0CQ+fQLdQo50j09/ps"
    "OWgDqpw//SZIXgqETLAAXYArbEeVqKpOgoPVC/kOaWh+cXFX8ei2axWjMdXwSgm5vSXkVtfRqhW49L76SmXdpqjzxDOiN/2aKtPq"
    "/JJ5vKpjb2XmLFWW/VEnyhfCS1wQrnhVjWbb0TDyFIE+8upx+4PsLArMExW5e5fb6es7lsbNZ7NMTfyzDN5notGKnZTImx8Bad+c"
    "9X3SIh8sTajrKMfZcvUWthaeVEFr81p1Yy6dqMGjDtQoS/XOqr4wUrnU+dx0GgDNGarRN+yWO/+EwFLOMe2dSsM4R+wM7ZNihIr/"
    "CObMXGmjT2LcwlfQMbTEG4WEe95JCksgj3bjFS8RA/LXydS96TpVBb0vWawW2zbVp3nncjapZm5AmPVMKhehrsbhbTerk2VZqLNS"
    "E8UFNyAht7b4d8OsIMtC+Lnln+dyV4DRUeWS3flcQa894vQNEOtTfWDpmVCQGVN/075FOCjWnBVWzLREvoZrFmPyeL6aJfbOga0Z"
    "WkGR5EWTCLrvQtm/faBXxJ8yOCFKtwATE4m/YRqxUknOLXux4N84W0nI6e4qyWDGRhxDOEtx27xylRq38M5sYwPG013nRo5WVlRW"
    "B9WiDiTI0EPzC/cAyp3D07+YdG/zV7Do6nZZienWiKKocp9OdL42vGWRr6U3OioRDaCPXbA8RmtznrLuWn/XbsAu2cpLQPCkXIJE"
    "LiMBc9nXd98SnEhgXRosEYmH3n2LCnYCZ0t3ToYkclOlg+P76EpeNPH3KBPt6xkqDuzMMshyVsXWIqROtrnjJLWep/KMaWXgkd24"
    "mKFiWbCBh7P8uHKdN5zcDsICkDkuqCyhawomFl0z91psBPIUVRiePg0THjY9xcWNmzAki8BRS14rOvNXT+tUSi1JcNcjgySe8alf"
    "63kUDLMkvrCEDf1sGow1QMEwuNQ9AkYnw3O+CKUpaPNrzPjVc7+OsaM7Rf/voEOE3wShTbUj99ntm6n0Lc8Y8FFnTj/0Zf7SRlln"
    "BnVPGMY4LlhReU9WHo0ZdDD7h07OV8srvm5bpqIYYZul+RL2XGOehuU0i+d2HLCKK66WRDNTOlaXYyJc7j60Ff6F03ertGa2xEGY"
    "Tgm5dBfc7/pUks+3/Ku2hG7LU7TCmiaoQNBYpFBvuF+udMNMz/Vnw55RWsjTc5PO7sFqKxt3+xVzjwM19zioMMWQmulwgLiMMX+w"
    "urUPChoSNOGvjvoDi3bSVznVICof+4ZCK8L/nQZPvbLXIvhYRrmESn0wP0Twwsna+BWavUgaVKspx7JBXivVfxwc+Hoj17RhCSlE"
    "ivO5I/INJGJtKWZLDXkentHpNEtHSdg+iKrloaocOn0g0LjSbKMNXHQ+hjlcrRus8CiYrKysgO5Nm37A3MkP6F4bpu6x7XFBE6M7"
    "2t/JV/u2skVUlxH+CwwGxcDTKvafP3vy7p9vnr0Fltx+f7sV3E42U/yJ8yLO8DA0D0X34Fj+Hnf5Lx3o+Dub/T7vmYdDPGTJDHa1"
    "Cu33vHtsH3vHFqZ5H9sfZ32PCTM+GGE2HdK6Ej+UWuMJNiCo23rIpb2rmEkXTfcAdE7v2cn0tcJyjnh33qMvtMUIpmy5ERvtdbpH"
    "3aNjkmJGYHIOOo8OSJphErRaXoXhiJe3e8wL3MNDKzjoHEX+VsVh8+lzjRJegBLuXRhCruciG++0Y9GZWE7fN5cy5jPXw5iAnQgL"
    "3mBhAR1wp9t9+PAYNiU84tGQNiF9PwkedB48fECrwXLNfQy9d/8GJiu+CPMG8jkt/gAmnelZK3jhvWCq0wqeVl8eVI72gq9Z39CX"
    "F/TfU9ZNaoHnHZpWWU22DnhBu+4N/cfHPdXzAWECu52DR4+o5BvZtjzIF/zc66EDT0vQ7wXwe/MGS+Dof+hnbxW+t8yBtR4Sq6J0"
    "XONRMubmFoM3NOqpPr84E6UTnp9Wyv+GYXU7R72DI7UThWXZg/v0Yypdftg9xkGI0XY7j467Rw8qI9Yh9w7uWwgPescHFkL3wQF+"
    "DP1q/00a7vYeHdpqvd6jsho1ZRumTfHw4cNDH8IE8u1kFv5G6DnZyvP79/jxh/z4b1E50bwnZOKOu10Q0AksNydbp8ywLHOgZWBs"
    "OPnDu6onIvtOXMBOaLlGxFrmK2IjxUlkOW0PM6zRIoEvVAHbfngOwHMsD0LrcfB/9DrHwWrDl5mWVYzzxLN17BwQIUDBO0rMPCbk"
    "49capuUfVf2iuHbHPNVoy2ARzxM1JvvpjAnNwBB59JbwamCIPS+xfSeE/8i8O6tuW/AcApZWlwdXYdyH1iCuYtgWVXhyWJudemaA"
    "GE3NCJAehg1V336sVM4/3qTqXkK4f/YLZ3vz1Zddb+kPPre5b7I2+tTCZZpFVV4YuSd1xAa8ZGWLzD+R/Q6fvBgiQXGRWL4c3mDm"
    "Djtds0Ta/vOOnt5fi4AWgEyF9kUG7qEik16c+5V+8vtqR4nS1jqqDMVNqvcaqlsmpAaAv9ykB/FOEPHNQCgv+LyugVL30vD5FzA+"
    "LXYPAgfN5pV33L2nqK3urVgXbG2CCm8n/klY1eITjg6uVkCT+Irp32m5UJ62+GrxbDO1+9jMus52FwYwV4snznczI7aEZ6EJd8RX"
    "y2XeoB29CdKV9f3jEwKLGYlYCoEV8zXOOjNvWeUHyiW6P52qVvCgFZA0A5bHa8WVLaRuKeEcQtUFx68rHsyzLCNR9Pa75RKOfup7"
    "qS5KxRKHRraoeSx3gpdwHoN71QJOTcYvFdYNUm6ZjQhLxt/d9qay+KXI4WLDSjPtmXN3U4jsHpzWpHkt24IGp9t56I7P1CHqw+YR"
    "0AbbtzqnNNPmzWPpBMnYZWtdPun4vX/tScTifTnrhHmHdr7NKvoWV0Ra3rOUaHWeAoRqAu3khN5R4rjrTAUg7ZwN7Y+gOVWsdQoD"
    "fi+SHneJmm4Tk4O5O3Lmzm3Emz7nA8/gIZuzlS9hiHYALwCvm9TCAUtJuprTr9svhfK8/r7BEgrWy14xq+dtF25SrcrCYlrStsMK"
    "beOC5e1YWdRRDB/x+QOq5btqjZZMpMS4zG3kfqURw+C/s4TNWOMV0/KKxuWs2KnTXtLYOevgkihs975ARmFFo8XRHUpKQqAXmegI"
    "BZdkap1FZS66h8kHxRSMah/XoPycrIuM6XEJ57ELp82iqAvn26B91Dl2mQi3C1T6YSN9vF9BBGDiQ9692hJ9xrEh34TemM3wre5P"
    "QDCLIqyOnEnfMumXVTC3MY39e2z3hMI1+xoXPUAPnnMHzoELx92YOiNm/nbVP3TrawGtKgu4Y3d4QLr9JvMULtAKDC2B1JCfL2fj"
    "/IQ+8vy1DLSW9NmSsZa7wp9945b/WMfjLC7SERwyRlmq9m8hvIuZD4GhJRyKOZYEAkxk68UFYdRlnKXw3/CtLTnAxX+MY7Ac2mOq"
    "/P1MPAkOSLCqqHXBIhr9UYN7zWjJFjG2xDxehczFMhlVLtff9WjLc9FkNSr1BXhycHjkcSBZLBYzajCjxUL+eyfo9bqHxySoHh1D"
    "3EfdKPh70N08mMj/rEU0l7/nffnsGeykI1GiDiD82P/2XPnx5NXtDyyafMuengx3YF6eNWhNuUD3rGQrjpu4ip+XGlpDmQfxrL6C"
    "a/YENLbkMHCp1wm+P09GF7g4L4S7KBkM5SdsvBUJXCD7lq+2qShjZcfnOBAppEHJ7NjMHVVs5vj+Tm7JZJQj787HubBiZqpOW6ul"
    "vrWo6lroeCZpbvG2GKd9y/ZyYsxWKlic2wOgWMgK2Q98PR/1gwHgDD4QDvBDdoZtP9Bnffnh7My1I9KRcgdEX90tt1ZU9SfRTSD4"
    "QP1qBel4cyJAPtvSNOdSotPp8E2JS3iYgikYV+tew53vl+vZmC1c82QVZ/DA1wAANrCJhPWQQAPAFuBGZf1VSm+wZ0QQkfE+U0dH"
    "HZEyazubOSYOE71AESvCCTCIBebJmdyEzHJ69FUb11S7d8oz5xKrL+4CDUl7EJZdMFL9BI46d8xhdAMwnp2svLrn9DECs9jzeR25"
    "1a2OQ9eCGCYmu2b9meoaNCIEcp3BtMp61+LRSbHbQrbFFijXGbE6E0vtX7O26/3zek/nrKaI2QmLlpta9aZpR78aiEYD1I2s2DX9"
    "w7u1088/YeRNK+AaTNPcbAZsObsZDHc7bn+xKXm1HX/e+OvQNe32i5e0zhjDzkVS6X9dx/CtafSn1hAdly3OtxjOfr2kfUhSStiD"
    "nimeg2r79Stavn2W+cxeGZ+Am9hk11d6n8m+a7ZfmUqnxF9hvI//VUzuyyls0FISz0fz+CjCDU6zbX7dJ77ZUv+vstV32GiiYXPi"
    "lF/BziAm3rktOgUDqwRT4q5c4iAQhvJ0n6OKfacQzBbvYj6uWnywtKgXDcaeqywZp6Piez4kQ65r9XP5RbpqIQaJb0i4rwGoDfHZ"
    "peCvr7+G+2MXwd7uPIZVoK59lN75Np7KjAsjoD3MO7DYfbkYJ5tQ/RXnnZHGePlKkRlHGyatUXreR4b/uBEZ7jvYqRY2FfswpxUx"
    "iqI/jwNvSuhVk8n7JxcTy3XMB/MzP2jKxx0hU/YSkcBzrZDjJPb2tHKrxM1hQ9OWuY5wVDxCMjY+YLKxHfjkYut6hkg5v+2P2LZb"
    "OYa2Xr9KlpfxjSYDVk2Yobbq/z76Zvu2mLGF0nUy7/sNhMYzYLv5CqotG9OIZLMqm25L0wbea+cGpywnm8EWBo6t5w2y/uu/2lqD"
    "pTk/JMbmeYp4WW7MkUrUi+sjhLR2+V3Xoogopq3B4YfTpIBuAEZflbgCNNw8ZQX6OPm4TgKSczhAGXXXO3U/1u2jAcrdq+e4bmU7"
    "wiJOZ41r7Zq5Jwh+kFXojKCXfve3ljrWMOxvpbG//z2gkYUfB/yyzaZMdGzjHSxy8dbEsNItwCXFBzNtwn/XaqRNvfO6NVINQEOv"
    "Pg7QIaiuRhIIBz/dsAABpj+khZcOc+ko2hmu5gYOPzXXeSx2qMpu42CKK8owpaNOlS2EYfpeLWUJE6OaU0aDiboDGzBSa5juw4db"
    "aOq5hXIb5ztMod0NYkOAytZtaZRQnMA7nLeaDYeMR1eJqcZmncE59wiE4/vtXReOFsjxXc+NlvFbgIgUjnnrdSa5lM70ugdHtQ/Y"
    "mTKl1hZSKzTbZBvLSLTXtu2xgSReQeBk80gHSmmnrdYM69FFwiadzszA6hGU48T0l1ZMtHODs+hms+P46GgTA4ZF46toyJrkBmm2"
    "wmy7HcZxpGAbnGSFe6U/j7WUPUGKXW5vUm5QnIk0nAZ/A375DgqVagt0eLCB8ol4cLarJGa7zeHI1Mmc39+179klrsWvrqpCpTEe"
    "JTl2MfRJipiRPqZmaEXZnnTBN0+MgR+Y+9JOfmj0zwvKzxiP+8FMokWtYUsmP/wQmYX6EO0WGMpFCE4d60vf0pkbd8/TX9a0s4Mh"
    "9FFxtkUE13HAMlqE4UPrzXWCdKEhPHNEomohHudqOdtOOc7pQmCxVrNNqL/gwJbLjE4rIhx5EG5ExwlmekyHb01HPkpeK7DQ+Ahh"
    "yWOaAmrNpyyDDUKaIY4cgp+x7zuVcTfSr/BvhMi66ZZmaepSzHGQ5bj8KV75Phi4TC9cTbkbdi2MMeotdYj+DrcNOp8LvkyMQfDD"
    "X2Exh4gy8aZf82n+FPiwWsE6T8YnEsfLnC/K13OHO+dxHhL4SNyBco5leIGLjUEp0smXqXyJBF/K8GEyNv+tp5Jna9qQ+iND2wC3"
    "N2wsvcG5veHLtC3ebrvySG+3/LbmEMUiDL1tOCm3clSi6j7v2I0ccWi35iDr0DSnyVvS5G6n2BHDZawgaZH7Qj+2VafXuOBJEAKN"
    "tQ9HG5RvAcBd0P7RNmqoI9+2to4p69Zz3NFq7d112nPLo/6+uhoE0OurWy/a7aFKR9aqZspuTAiynJ0bBG98YZM/doCzuy5oV942"
    "khM9YQ9VqmlNM4U9S8TNTOGVyyxvYLGVuYu5Mlg8SDrYRvTv1o1spQYNWOykM8T0SDmOHUJvtvJmW60hAWo5/FW5k7i8u50BktXH"
    "tPFwuw2ZIVzyjrm1lCFU1kjhWtWz50CjF7ReEd48PTCRCRsF8Dc2j7dzXWOKV1ky4eu09hi3neD8BmMeND/Ruza9PBMdnJLiHHeT"
    "/MQu4aGS5nL+vWOkaue4IugQ3ghF0HiTD/d5WpQDYFWHmaqlLMyyE4vn42rDl8KyOPRWzDpW25oTN4E0E0OPfZ1MZzo++5OfRNVJ"
    "rByafCdYODc6R3WUpimDxQU0TAgnjVtBuP7kHsbjunDh4XwTW1Y2VZOtSr93KjQIhYe569SIiA8qf6mBMspCjhiV9TgSqFfUx7Zw"
    "CFeNdhDTH+ZIR+LDMRxARGsH4VB+x/ybv3flO8rfkgDEPFzdhwzvLpNVrnqXiOpZ1DTTUqu8hKzPNatxxN5ur4TqQqq4FQzkcGWV"
    "+syYgg7kpC1flhPlgkKoB7R+l87xDUxxgZBDPBHBKDUmoJvmLpHm+URgiKXgiUC4FxxYvai1gg45x0Y6nUq4xmSUCEU8MZIRR85f"
    "FxLknElvmUJBUxdISCffXZZEJ7ZORrcMUZrxTpt1uDcILKPOPKsWwuLRp4/yqR2s+MHjhJgD3A/yceBbG4IbRBXpjlyRyW4fLDs0"
    "SWf120m0AgKi/KbPTVkKc8rfAcLZv9aCJ8nKNh1tqrQsTGvI7bdAZdi7AGDVPSgKKoYyBE4tCTCcAb9R3tv0oikKHZeui83aPqKz"
    "E7vKrFXpa4styxxfkxTXYj0jKnrX60B952VfPNzqktlgQ3L/VkIxUHHZApsP9O6DfedHIwq38MXdygYPtx/kh3B/9HXzAYxTyvSA"
    "2aZUgj9uP8gP7H/6F2O6NWqYoFGDOzhUW+lk+wY2b0JRW0Gx9CJ4y2tLMU5Bnu2U41M1WKhXwfOvTpLVbrM+fJVInfy0EMe8U192"
    "oP04uuBTtovY7yjiyQnFAbuywUaY/vXMK/EFO8960vnLxdyKQ5aVW3EIMR3SgDEGKRpvOMIZnrYu3WR7iAOSc2mT+ySea4Qrn64j"
    "Rto9VHACvxSVyNFW90HsZBFVb4/CWCh/IU0QJZH27hDtu4uvPft1y1973kW+ih8mFClm1x51FXTGvLECnQutllZw824ijJd0u9d4"
    "dGj8pFSu/LwzA2zm+EDRjXeLPsblIy47xfq07mU8dvyLvROPv39LqMEBVoFbcaHhEnQsfITG6Dn2aFy0+Fa1gVsX5bIiuCHJv7cC"
    "0VIx7IawBtaY5zQ4JNQAkBNn7xg1wBOT40MOH5PtKdkivwodBWkhYQWp02k2gtuNOj6LJZNmK2LuEqoEpHaZTBACLk4v0kVgdALr"
    "omBaiNCHVCbTdBt67EWd4N25pOMQWNTaNi8Pv39IehFpUuPYcAYZzsqRxfSNO49ENewn6qkZ5BVTGyHI3NPcJckitjCBtTZFTCu7"
    "Z0wdTpV0VugyfyRSaYr29hXtIX5oG2oo55NroVbhRnUpUbghMlBXIgPJUCrB7pUqJpvir+NLU4fvvIbXRMOK3t3OA1xUKbmACTZ4"
    "KyZ09lPP+0SklXaD/rT1Hrj1Drx6D2y9Gue5Ujf5TeEeTFaOFMbC3zgrf3f8BZdOyGfiXXrTPsp/Jd6OiKs5/LJ4nK4rQXM4juep"
    "fmpJWpQd6ivRP6kKgInCCMfFg8OHx/e7jw6D/w7NwJ2g9+jw6NH9+2qaa+jJMnsWj87DcAA25cxQlYqCi8/HbegovDd0hKCLkacG"
    "35q3XoyGW+i8qLKiiEcieixPi8WvWYkV+brpz5WIb2kmKgaatgM7QfCL5IcvHxyrh5pHxsqipuHVA5RuTIDSjQlQuvEMcnZGMK3s"
    "NzVvLGeDpp31QmOj4KHju6pqkOgOdf1XVantRn3x1NqnmJkmpbXqLjf2ACLuUVgMaGC23mtmMrZVyT0BKiYYQQIkTHj42UEkK6l0"
    "gpjWD2e7L94qexQV62ylRsP/QcPp57q7XDIPkeGoGvuyKJAdSy0I9Mfj4L79cfcuYVpw5xR6oMo1SNIcmsbjRdUXwthKNBn0yfBZ"
    "o9JEHKI6lth0IOfb1bIIK0tjuRkmmJUFKj/2zip4NAaDlHA0l8g8MI/TXOqDKfXBK+Wbr2mUWO9qi3kow8n8vJ4Pk6yT5s+5pEc4"
    "NDysNUvudh7C98GbXosVrn8Sqjn+SZ5Ecr8SNnzG7iThZXnnJ5N6ybN3aaZJiQVnD6Pia3O9yjXiYR6uMfl3uAJN8xp/7nBCAJaX"
    "qJVwDe4bD5eRAzJdXLKUUIoINoEFsCsWsEOjq+FfMQfK0AENBvwR+SeIiWxzEf6Bk7QdO9/i8tMZG+bLKWe2jI1cg2SgJzYLI9Jz"
    "fJCon5o9DWwXyvSFE8yWyJWpXGCySmI6d23KMjc86GtwuzB4+nzCllkSQAfuGBiu6QWs6X1gbJI/25oUbiTxXKVa0FaLDGyoDa6g"
    "5FwuplRHOUoLfW6hht1Op0esJ3SdJ0i8x/6EGBdn2SA677GR9OF1kqXLsd2ZMht0qizeICTOJz8byoeSaWediJxBesdyRysLg7Mt"
    "f/fOKnEm3PBgnU4HgCMN0GUFtvL9kCN0gEfyBOShf47Z4EYSJSUqL8vYNxq3v0fdHQFdqvG4rFHdcEfoIe6ZE41Lu3Dp9cCGDVLw"
    "4ud6ziGRFsNW0DPuaijsGAuI7rXb3PI5H3dc5i6MHrgQ/7xHAxh6l2CjN/EVp/iIp7oJm4IOWc75boD8m48BRSMFsKm1xsJSAzoN"
    "PoNXUsF+KP1lQBtowmFlO40qzjLxqMu5l6hrYdfLbYQv9ZjRruV6vHkVT13c4Ub8cE4PuzqhHspdxrO8aYEVZENgxRm31O3LnJxq"
    "4/wTUwOAAx69GQxP8j2Mr34ROWddUCChYGrZVozpYV3Qn1VS3s0x+T0OUTSLDJpRn9DBhnJ3q+WsEYWNHTUrx2Zt68o7+wSoKkOt"
    "Wdvio6f6QIdfe9cs9XGMknQWhr3OAYd2fiNBt+wgyoWVHnkLe1QurAzEsxgNtZcmNxZHAitfyaONUFX/wtGpdl0ACmUWS2Rnwkj0"
    "JeosLzlUWIs9JmEZrQ24574AMam7cHBAwyUVK3c/FedAPmF8x74f6TQwB4ibXBhTPhdyn605OTaqxnRowF0LeYBjJEzIoxM1cth1"
    "CuJhG6ygzFqvyoPPZnkFurM235hLkNCKE6bXOQqKdO5nuHWPs4V4E1GvOG8svCsKXCWY4/GKHY6GiR1Wrs1I9lk6mDoJZ+Zez2kY"
    "1cPsLUyVyrMMihE9//2jLDY8z6AtNu4IlLyYGsFvtMz559muw+fPH4VfGaBSDp4vDVD5V5yYn8QOTMJux1P66278/7+eoP+7Hp/X"
    "nZ37V0sJvS3ULpHQL7zzJMJ2v1PurfpJVDueTdbWzlG9YpWkm9Xikc70WG0JxeB3DsQZbicj7+i1dxxYPmCUewsAIJ5ARqVEBd7h"
    "2Yhqs5OPdFqUWltPkW8ajkMNq/nOzbls1MsqgpwnhiIXuC8Yne8g4QJpvtQLeRYWup3j//l/kyCQrPKWJD3PkHAkGfukEL2h0/UH"
    "0wNLEivU8BpkoG42IcNYUB5Cc+8hP9wVI49aKLIaSQ7Hxpvn9UuO7PWwW3bKXZVMVuOapdFS2tNG4LxyWQd701s3bzSsxDI6LIyG"
    "I2tU07ZyeiPuDh7vNrfXOGzvJPpzw9w9IgcTLVRYkDK0E8uXVRJoSnr6F1layoBybD8nIosc7F0OPFgxiNYsjac7NVS+Hz6rM0+D"
    "Q2b8tEqTBnSPIrm/6x41OGD7VVG97feEN/F11AWe+BUdvsj8SGgP5oYVlb4H81U61pCvMnCiOUfN0qiwuAdWectRgVE7qppv7j4z"
    "MUkNB2dFp1axNjSR1RCmjYhuu3fWoGNj+3GcQXvUa5He2FbK7dO0qe6wonUO+aq2Og0wXamW2zaU8zV0w42VWYbb8nHDB66+fcwW"
    "zny6spnLAvmkhlsnVn39ItIG863yFsxfdA4qWODl8Dz0jrYSNQ7LJf/PStbN+YYDgVkPHW69bBANIJ+uG46JI97u8R3Q28F6NIky"
    "DC+ARArJvvaCLLELf0OIhqF6aOhE48H3yVWHEZ19PNQPcraDdxbEO33LAMWnNDMb4/ngdL7b6XFsmeWqjtCXzMMrgbnLaKKxcu/I"
    "EtBGcL5uK18r1mSix+Qmj0pCFcn0GBupy1ZAp3jZwc+NRqnMl0k9o9RtCsyRJdP1DEZ4Lu3R5UgX5W1xXqFHogqsyOudTkdaZIFk"
    "wkzrpJNHDTVhrsNFzd27LW0l6DtlIw46xirhy81pKeuzFl3PjZrFA4v69gCUfMNS1O0qtdo9gjJ8UnHEZjPFU+1OpcdWVY21m3Qu"
    "YfSnmgUECOpZRYMXKZEA1qwzAhkbPmXJeD1KHPOy8CMmJlh1kIvkI4wOoqhzWXPcoLpPv6SjlhszXTXKatoBLC9Cgc5ltT7k1JBv"
    "h322w709G+oonprD8Dv9ecNROaxCI1LH7CMyrGVWzcZJxibOOnwPCS9rFnuYhhUmAQ8fywFgERSWYyI3LN+qNUMvUitcubKw01WZ"
    "rINuw2RhBO4YeVzDhh36Cwwy4Ddi92fJ1O/bpGWoWKNPma/VSfLqPMkSn+PPknhG7VjGvxP8MhubYDu5ASW2k8v16Bz9UBbmPL5M"
    "goUJ8AOI7WLZxl+rdWmZQD0GEKQHjqoDtc9weckhXUSYGJJQElCzuFQoR1q9ITGAXGXRPE9ml/COQZSY2SyZBWL3iclzFUcxfScC"
    "EcscLFxQhPxw35mu03HZaSGIKbVBvG0y1lzh8055Psp7z/zQJUZsjA02tjNCXKM36C/MAiXPfO3206RrMNXlyktIU7/ppvRaUatf"
    "saBqsEdZTJ8YOh7Tmh2EYiUXD7ouk8XCSjqZ2KJD1lI9UZ9jCCWwX1FkdxJFO3UgluN3yxSjyvhd4+Vgm9QsyDypD81a/tMsj5Ph"
    "mvrh/AjFsuyHBCKaFZ/u8FakHakdkfQgb0XgKWUYef0KIg+/nEEtTJ0TaDz8OiT6roDoycChRwaDVyw7IYoH4x7BBWrC+soOCAbO"
    "Yo61FBwHIqs+08PllhXOFX8545TZbsbk3u4ld99F/h00lomI8lGNYGmQORXqHrPO644r59F3ixFmlqBaUWzm1EsciL7HinFXQqyK"
    "un74E9Dm2HNcAHkevDJdhKLU4l4rsO9Beu17LzaA3a6+I8znhtPGkE+ijuVVp3ud2zLiGxHLhU9SQ6s+NqA4LCookVFqx4Wh7AS2"
    "QuKiTvCrpdOy6pZ66uJr4tcr3NdewYEQJ0QybkkKsrJfbMEHXxohWRWVAiSPgV5hy2S3Ar3dlp9nLVdZHZ8LYTinGtXI7yvZrzvu"
    "cwVahbHCFUTGqQuzVed1xespYYhhxSLgUi/rHfX2pdDIqoZbsPo1oIe66nTshhYSGgg5vPtrwVDm9A+0N3FhCgh3BHWjvH4NV+Ma"
    "DZ2kbBjXxNT6LTI7ZduUXXGwn+Fq5CF82ofmS68odg6jF1/MR3JuRncrmuNacUBP0z6bA0xw4hOysVEkMBumoufphK9zZmDyXSqk"
    "9qxXyHJK57IN38a8guhfzFnNdC0IR2k2YuGE9dM1+pBPF8bQ28eHYQUf2MNYzUR7dUOsNG4kNOxVkGsKqYUfJOULLI16HeQXeB35"
    "FE4P0wYTMN/OaNxgDeaqQPo1mKuVsWx3p2TsXQH5tViltWIXlOCTGt2NN321rhtv+wKzvVq5vmGmZoncq8pOOm62fitjMooYKH09"
    "d/upREayuR+UuI9vqIU9kMYVoLkNnmJuz/pYN/PS3LC5tT7XcQro69uBjRCXdBGpLjN0mKR8QWcvK4zcTnJgAsKpEx9h2KceKHsH"
    "NMlfHWlVZwGxkGrFepViROSaol2VCWGV4MEZ9HWdWO1nM1t/ems5gzVNOXDMAGufemdnTVJfk432Qbdin23UJ8NIQqrgsCldHQbD"
    "lhMjSFVhlSslaxTGI41lpOLHdy8wX2PvK3t/eMfNXANO+Z6pPB/qkjJXKC1jfjZXQGf1jJSqeNhNV6zqxZzdMgVRLZiF2mKmhcQ6"
    "TYu6luwlXC4Wlwd+xl6+cux2lQ52e/rQ04ex+TQ2n8Y980bKVK7ECvYc8sltIzHF2HcokP8ikql8ho8GL9U9Qf18XqoLAnv4tDg4"
    "kFe45xfulYWr7bC9Lzv2hKsSkT4qxkVq+cu+PVqgVxaomZU6BCphq+HIsNKsN0s4pbLFjpJIGwsD/PgYgaodSLB3p4gJVKdlmsg4"
    "MIIoK/pJpwLQQn997DNu0K+PfjCtcVmDD5eyCk4YII3W4a8liNIry7eBFUPOnPPkoMU29+IO/nX3ox0IlQdl4NiB/uZkiSIEjDvc"
    "SwOJ+hQZI0/7ued87ulnT0k0CNv6HQPWDnqg7Pee870CywogLxdt1l6wyoSxmB3LmXOSKMhhvlwX5+00x81GtawEQ7Y6CcYp3NPL"
    "oNtCh9oO9WElgWSf6wojOWiLj0h76JfaI20b6QPBw+NXyeLEihZD+2tIv1S/3VKhrKWau5MGDd7AvXE3Csw7krGVE7d6VyFQOp/V"
    "NH7qx/cR2610SeodRHAz2ymMW4MGkEXbZ98c6l319i4g6VqY419//OXVM0kiIVfvV9CYWfZYZPtSQQY9Gxew8uDcv6YXzzJYZVM3"
    "xEOLZEn/kt6CQp5Cc/l/8EPwfLnOUvQrixc5a/v0mwcU8dPibIT8m3z+WGg8MCtZiuaO7am0VEU9QTLsL4vEXChIiSv4/Qo0nhJo"
    "/iDFjjNibU4IK1kauN8VqTjXeYqtdFGkM3VWE5k7LdRKgV3ZWJIOPSXk6DxO2QyN1pvE8uEWuUm4HOtBsUocliddXFADugBAvlIB"
    "OE7j6XIRz0RD+WE9JzjS0ai0w7aawstkVCxJllET6dBb6YiBDpHr0ZOc1DBNzNx46/4jN8Nh9BVgEk5IBC86yVOVomDAli6kebbM"
    "iCq5xYtXcVEA3a1Qzqgsy1WPNLbT7bfJeN7ySV3vQi9LRumK3Xu/yo7eC9IPHUV4UTNbHSkrcl10g0XFPXV1HjhBXVmqCC9kTC4n"
    "gUynMjb/zpnadQWN1TnkDE/M4FeffWvVgStRII0YDXXRclWuyORekyXOGmILGQUQgrorWfVPOau68dPYFEUyVievdDFZNt22Xl3K"
    "tF3BtO8Af+ts4gXYO17ewdUlwZp3lZ+76DIaT7u+Kvmiy9Ic/XGUydgZTOcW7KkCVO4FVrd10kBNOAsATDkIp4Msqln6aOnvTHl0"
    "DrMp7/mXkW8iV1jR2Xnl+QT0OGAlyj960AomP3qOAeZjr9OtZAQUY+sJMmJ4TieQNOY45yeYIGwhzBJJu3HpbzJ3VZoxUl7OXWUm"
    "vTnrl9GsPLupkQRhm5zA1m0cs83d6pwNp2C5+4PMjF8yq5bsV7gra+dOG4Q1To1hb2neOPDtKU8Sh7h+hBdswdTtHrjOemA52hBa"
    "CHgfPx/Di5p/Ss3eAb++a/lY+lKXAAYj9FlifJ+HcaHzHdUiWIqaeeRYM1FNLgwA5Yjd6xoIzBNw0plkfRR9NQ8wkwSUD/kNwJuZ"
    "RRP+LDc289lBfU1bcJVkROfreF7V6YqJplU08zFRQpODVI2Ue8HfXNWxNTRaE/vgHUWBr6AWTR8OF3uZJ3o/PQTL+37etriwc+/q"
    "cIbSqeR0yqj3dHThm2SaEsSMkPS48yiYGJsP4MdBF7+tAlsd20tgci7yeU6UeBkw7wYd+RM7a8xvPQz+xp7yTru4uIsv9J5POAVc"
    "qlydcy5xfHbM2HFhExsDBR4nJ8EMTNrMSCxAY3fKpHA8RT5y9fNnfMOMcAIT05VO5Oxd6qVFGOfesIqKJYqx+sm9Zsn4foUQfFKq"
    "3CRb0i25+RhZgdDcuPAbyefp4K4TeMG87Xv944uSivTFVsClB0aFKoy63CumAEoe+NVdeVWnE3VCQeXHMcMwlMCQDPly1/lSpx7d"
    "/w/Jh81twAesGOkQWFkbuT3suA3g7LWpU5ZAOtpAerkIzgBxik64c3SgirPpeZybEqtzOkqTVfF7sfxd8OTEWSw/RpIO+GJNVS7P"
    "5E6AuuhxdOyFrl6WF+pmeaF+lheXFaYOl8QDKUWM2gXxc1yEf2iW40Fbast3gcyf7aX9E8T/WhjpNYW9YJHAu2JGvZtBPspWROdC"
    "FmnigoNkckSM6MRy2QbWPN4GOW1jkoCILMTBxzVNHlj6Ce9jol8gB7Qz+aINlwoq8DDN5AAZBhTAIiTGZJJLhvV4oaw40xBQZFdY"
    "ImZE0844FxW2Wxy/yia4khSbudAoEpvW8OhZuvw6LfuyFCEmy9lMzK+taYJM1pQENCZeuEHEkJbjsZHdRI6aQyZLCzetL6e5dTle"
    "oy584jGOF5xDT1jHi0uwSHh6GkVw2ZewCYDA0Jrj7FbCKHxpLISmaAG0s2+3bht91I54AWI8I92wARHM73pMBPPl+rAIxKX9c7eT"
    "TVWC0E0EPaDZQNuoCu9fN4d36cC7bITHdOGJjTQKuZ39E9q9hike7o7IMLwuIgNLW2sVt/Tv6FJ/69+rXVHvvzqKQzXQgrtwYmeJ"
    "tDgGQ8S2EnEcNKBkJcbpB1bMc7i3nUFNNbJUJSZDGYOpGpbBjb9kD+8DOjp4w9xRHN7V2lXhRvFvU0UV/mTH6l/3ZKI1oOPtqvBF"
    "hek/ETWgj5XxvuqNl3wtYVw2wviXwrhshPEvH8aVpiq4KhqZW9/IXehkK6DVtKylUNmTkhSbYETA6MjZ19zSYxITjDZbJeg1EFHN"
    "FnHUo5z1PRrgiEVaOgYn0i6tmPysXAKt1r60ikSHo3VNDqdD+LJyLQgz3MtKFxAW222MqKgL+xLbpgbbkYmNclHVQ2ZqBFZI0wft"
    "k5xurEnj4yNqslWF2mjVFbUnRM0wDFe4COnCQqvHrgAwQ6ZnyXxRca4dAEy4WuvkmblUnW24uqzMaqOighVYTzmMjhTi3tSoX/OR"
    "MFid/xOsz7/AuHB1JXJpxYZksnZYGI/6YrwAMsHSNdJTLvGvCkb4VzyTdf3aZ3JZT/0DNR0xh+sTdKiNn+PLEzTdptqfG6PuYHqe"
    "s/B2auYqVJoeWXbpmXV9TUt5MM6ZLcKWMYFnRRVMqJEQEwRrTkhGsFeEiNf6xhXLyqrgiHhBmAExSMVGGvGCOauYt/IkScyFPSAY"
    "aAC0AHNDPE2WB+HTZLFICtrXk/RSNdsP2g8h28m1vUQkUxbL2EM5bE6WTGATVjEQUTpC5d/9+OQd9y60vJXDU6FRA8xTH6dIb84K"
    "dA51oewVOMQZZg4clfCcmlZSdM4GFP+CjlYCczi9hyra5wVzZmOxGqssXWbarIE0TkbpGP7ELJ6LUpuW2yGWLt/29g2hxXEr+LVb"
    "po5Vd/Anajqxg5NoZkU87SyN/5dJA89mUbLk21az6gb1zT5mnfHauCwYKm0+qC/DoSHNHssmnWCOjcriMlLfgGfDG49t029T/baD"
    "cXN4Bg76RMukFS/j2TrJQ2pFslzy1RAumyXTB0+puMnq8wc/aMifoqt21l9/Ccs2WK2hn7vsWhL4pHCqVengXip32d1HxbwwWc5M"
    "f/SZbAl1ZY4I27tKsIJd5Ljv5WITrpHdxJ28p5Vo5lTsMbuTu5pUvL3Lb+GpJG7numac23R+xkmfadTQLr59ow7qcwlYyRYy3Oy8"
    "72VtYgb3167LF/ksOY03Uv63LAYGqV7MY5wvr4N7yXAvr4N72a2HSLvgsMJiEuNOo28bY5bGJJkdQFofY6EsrgPvK4wsQm2aGWyI"
    "s34ThrrK4nL00sIwQEThGPr/dhzu5zqLyGzPjfhEZ/n5/o8vck+gURCNBp1Tk+LccckOpvGqPO0sO8znDN8LOlrVeCxBPolBTMEm"
    "XiEbMjt0S2puVSOM1oVnqKyxP+fp+CreunrIkquFVoBQTFRuTqxavLsr72pz0MzPMlGIqqa+k8r9iusSX54mwi9FqviLWOXeOy5h"
    "cX/pHw1DMwHBRQ/vBJMqBwvmdXW5ky91eK6SLjtsF519mLp/5C6bJHrevChXSjQ2ofAbNHReR3AGy4nLJcnxfiKLYbg431aWle/g"
    "DDr+kfFWTRIb8koMPko657PynKsYxHlpqu83R4jfeY9aD3JYuft0dmbVzlLff/6m0WRJbkAfa8o9p5f1HpoZMCpTGjKztCdutZbM"
    "5UkdRZsuVatCDXvsOS8qalRW2DoLYR775VdZ/p+IGR0/3bKHj2KXtcBeEDJaRmrByoRZZ8WOQCXTRfxHhw23wOE0fPvIOrqTAOdF"
    "t5omND4J4BlzEjxtSbWWU1uG3DJcxImTm6bEfn3XkFQUSP56SfIAEj9UrAgKEhkyvgQ6FVbvxuYETQaHJnzfG04c6ZoJGh5lgTOv"
    "J8r/XeaPlYtvMA2SwKOBywJ132P012IX3z2GfnulxwbhcafsmGTZSYPJHkuTrqpWSGSZL7YpI1MTsdhrpo55japX/RO5M/jzoTDZ"
    "Q6FDAwRjZvHFXGd5w510vMFOWDB4DOWze/uFUq6ZIoqJYZuT8oYTzyjZwOBJHCPRlLvBN1Gwwgv3gsRZhipYIPz9uMPZWvNIsUxR"
    "Jn3qIFXatnNVibWbJYuiIWtfmZtuwWnpbDDytILO7CgfbtTCQDllATvQ1E1I8hWUr07Ns3111ufEUPY3Iq0rOm6qEX/GH3Yl0Vvs"
    "yp9nsnNBHcFXN9XQLDFjFu2GpJPCbHFY/v7gxyeRZNBZQyoq7XzGyWCzoTXnHH8YENQzm9foA9IarfDPxxIjpdSHshQhSJuLtZ1y"
    "fn6nEWe1v3Ym6Czt+rLjlHb+qp5WdKFhbNtuuAUu65zF5hLnj/q+dqJB5WLnlFct4hnaID/TPBzN4eU+rpN1whb7Z2XgaK13qh3y"
    "zMGpMy6zYDKDAkyDV3tJZqWEl3AgYGhu/lCXZBGDia3HVAsrtj6rR1qWrl7uGmI5msv6aCT/DK2rfBzI81rNv6hp+0Jssf0swzIa"
    "4M/lnkyCvHRSDI+RN8W5GbnncTiLMza1ELxJcz86zJA6ddEPllCYGXT5QFQXEsGV49IMXmi4FSZA9YDEv8KIQpwVU6RekjPdZTnZ"
    "yx2m1dxv1i0hVDrj9jSqEjkuNeC8w/K4OasksslvsGfgC1/XjY53pxhRbUAC47GdDejcfFmOT4U5EJxJz5qSepqoIoSVpjjPGpwi"
    "mfIuc4nyLOhDtEisjYkhloHJ157hj1kSSxZjsepjUDbIQEkZYGozrbiu6tYzn+iIVDj13B+2tmdv4k7368IEgZffL/nqbn+uAzc1"
    "qh0bz4EBqXkBDFtg54Cg26ktjSjK6Z0yq6Kj0flriL+yLJpSUFZgrd2lmlaISJN7UdnFHQoVPwKMLT64OGvydXO9VtY+F3VZ91pZ"
    "+6zUZd3RrzFguXK4dec+pFg5UEmLuLy9XnmG5dsJTPinb09LPm4/QM2jgC1xqXSV+CmOsmhprXOLq+V6Uu6jW87zgcH/eO3L7J2h"
    "/DY5OyFHdVkhC/kPvhZjuA1yLJYdXoCVfHcKH0S7YYjGBPO/8gA1JI1NnVMsi3jmO426BxuyPPOpxm1gv0gFqKZEo3lVz4tDX8oG"
    "L9zkOG56nFN1z2eATX71gyXxOkuOL6/gOvlqRmtOSxAxwZfw8dEOf9f6ZmKCt244QdGSf4RSu5YIrj0iqEydJYNm6xtf6o2GNgV/"
    "67txNhHGPT79v0wmLNCesB09K2zkRgaKGj14nFut1bqoWNTQ/vipKUWB4ed+jn9uujrYKXb5cdyyr+S2a55zgDVIy1zH/PvDWZXo"
    "NiWXXlQSSvN20FUrznbmKd2Y42NbPzecAKjoR1Ez0DDwL8/2GGikTCVzqm6IaElBP5Tfes43l3auNt5pZAjSOC0d8giMeuQ51bbV"
    "aj2nWs+p1mtO1Xhrtdmp4KpnA7GDK7MvIH3fcTfy04PYgTrltk6GhmYNR+JrOJKahiPxNRyJ1XAA7weccKvufVjzufN1GJ7+ItLr"
    "wpJNEKiEfLJ+JrBXczhqKmM4lJbsxc9/cXqhZJZcxqz4Cn94+5M637yQO97yGzJzZaUZtVizUHmijYhxjTNnziZAyP6tibbUwwgl"
    "37x4GoxmcZ6nE/hkEZGc5cyyLnhYs1nCwZ3KVvSuebjVuKzrWZG2c6qHAEzZPJ7RQTXGkl8uZ2vpfR7PbfaxBZ00w+XyopIunE7z"
    "OF38tBwnszBfZxNWHJpuXLWC85b03NfrqRuv6xPhqLh6HcRKl2pRNZd4GaTyKpDgEoQcP3ofzs0HT/OH7O1N4Sp/JST9MULa73g4"
    "S3aX8K0WJ7XM5NxAo5A90iCDIwQZ/BF/PQO2kcYoHCFG4a/469JOasrmIm4wjwNoziSFAXM27/KahOY+1FzVWiCqpPmuJPrmFFUC"
    "aOMCugKgTQXQpsrRlsESbSbwfoOwvRAWH+MSqVawpsyX1yQFM39SzkTFV1n75PQGZavum6z3dBkwWq8Bzx0ySo9Y0UX1Bm473wYu"
    "/RcUqdbpVWCqyFKHvzPQolazNy297s4kEiR9zYaS+tKh2wLAod16ly67czdONzMcYnBs5eede6FJoOPvKtQZOCrM8nykOBN0HtO6"
    "lpltFn+SGLBIDnvYCu7Dx7YVHBy1gqOHZ1VVYM6qBq50D3krGRuEdFQiB6xXK0IIGylV+tAKfiXqgeskOobyIp3HnBhJipj+l4X2"
    "ibLuyLGoNokSTW+oK8GYj/Cg0pkyPmgUlCWQGl27gl/3SjJZVmvBZeF+1BgQ+iv6VGneIJm9zhSPIITzQ/aexTYYIgCe7Ga+ecyp"
    "aUJ6WvJknMNWc5rR0SSeN8wdRy3XHt0gZnlOMR8Nhjq+irdsPjZLEYeK3ZTFV7jQYFqlyT03HyLCX5DPliu21aTnc7bQ8pxi2fmH"
    "TcQ0Q8OMjjLbo+WSfl+JeRlOYMnrrANTZytq6oRZ/Bl85IVm2XzQFhJrydhjSHJuzpfZirqznKbQ/lIXF4630Vwt2sxsLNBXazeW"
    "OgOPC6hH1jluyFCtIRQXdet7sbPfu9ebc5796VNq1zn1F55Uf+lZ5ZEPPYDsqdUQ4KiSES3MI/cEu5E+4AbH155jy6zv9QfWwVm/"
    "dnzKYN/sZrkeMsvl08+qCcYqljRreTYivm6ZpX+QKBLPWozvLWIQF4l3P+rnyt17kvhR+0rYwXc01BPQ3p+q73+k9782oJl4EQQw"
    "+/6J/ng4PNOUSPTtVSVlQ8UrFoPp71LyubYnSMrzJmKtn2Og8koSRyAvD3/cp/yj6Rx4I5vrAl/QCC/0eX4DnIRgpN3Hipj0RztD"
    "VtG6NDc8CyRXhDRc8dRzYZSZjS1nUxFLs+WY+QjgTsj/KB63WNlSGgq1bCIZWMFAxdz4rZJynuhpBby06EOPScZs7wLvf/yqA17n"
    "X3pjjvjqV7N/9bMtzHfJh7jYdlgE7zSuFO1fFwNeKxuupde0tfvfXLs/r6j0eZXT0zMCxPu8QqGVP926hlo/OglUjLGWjWGuoQHZ"
    "zhVX5duu70c0wVptew3wtl2m77TKaG0CC9VtXTTSAwunw1XtCNDeblzovzb0drOrt5tqbzd42WuAt7G9RWsThHDaOAcktmF59IDA"
    "coa0LafakecNH2USsX3b1Z25kXTvm6ZPPdaJF9sdIHq7QfQcEE3iir/l3QA2YJyMifqvsLRPTZwTOpDjxXK1tY7QAVQbRHPgPWZ0"
    "GWw8/41n6P7rj8/ePHMCzMAWAFDDmBvL50mc5c63SuASq2p5wylmSvXEPM4vWkhLdhnP0n1qCkhOvA1anAcdhIbTnes28vI9LyTi"
    "8I4LRz46UOR7BJ8RHT+3bn9ff7XoalO5LpOKEkp5C+6WaKJFjsgNroM7Zu8Uy24SwIaMEyNwr3B0OHVH5EgpZY9aNhMEO0Wbio9l"
    "R1mNnKzH6Hx+ovcgMDZD8CeEnT0x5JoWIF8uToJ/AyFKNRrSnEqfcvHN/y+fXFUSx8cyLUef/+Z58P4bdyCccdXhon3JOo/nq5mD"
    "Ow+IJohdjZk1wuFj3/os/5EFR77AvQKz1+5xrkL68diqC+RKdl5Oj6nm3rmCmXGJsuj0tTNG+vOjruoiwU9OreqScREulkWIaY4E"
    "2yvnqEpSO7F3P15apY7BCMW61/iLtZbwtKZHogKQjaS3TWqWWHEEsMqLmysZPXcDrfbViHbbeCLq9IgGlrPuoCeuIHtbEMldtnpa"
    "nBtNJlWWmSz3KMi35Qeuk/jdC/VbFkVLsCT4ewgv+mFqTvCcyrHSRXEcE7aDhgjEyNnfDMoIImxKYHcRf2oFj7ocQ6/j2Nl97dos"
    "lnK0nKtzvKPnlrPGsEFtJgqgEupDKtbXrNpmIhA5i/fZnZqhuJOdctesJW5ukkwjI8tlaUhriCNxktl8n+3J3tU31WWxnOnXBeQI"
    "HF1/w3i3hON0FmN1DCCzP2Aqfc/bJRxHxLJ+X9hRMC3VLnJaEjwjIGSJel5fpUFoIt4ix/SPy1mSh/TSdNMh3UfMt+LcNUgmlVWJ"
    "4tYCiSkH57s+Kjqs4mJ0LlksOPAMkEf0OY+6xXm7xFXFKJ7pYO7e234KZvGQ1awcQY6w5lTelF2pJu1dJzutiwQGzAu+zMCI9cXc"
    "j2s2prY/sIX16la/e8xLkqzqeGB76KX8vHqNmUzyBp5lJgwEJ1HkyhUZG80gbe1pcMv07czQC1itl/TCfhaa0YT1SuQVZuT0zLeJ"
    "uxEWexMqIO2sNSHwOFuuGIF34O5BDXevpdUlR2d75WdinhRMqOnrtbTIEFWdKOzRk4B7CvruBJI5cSQiobMiNzNh/N2wTSeWgSKq"
    "nP8uG+T3LJZ4TIZvaTlqAcQRGf8+3Jqy8wNOncH0tC1DgTyCCYKFx9XvK1m637XqibOcBu7nVmmvbuSO7zkcwCjm0NvxGGGpsnQO"
    "8uu7/6phe8gRUJCcJdfENwLG3m2eBOM4uwie/PwDYXuO+1S4QHFGDGoJ+WHwKbYck1wquqBIMOmzWhiIwnJKi2E6iTWsj1axXbFa"
    "2OrRMQL/epVG85Zfh9l0GBvRReUWPqwd9kdaev/VMsz7ZralFTzbx8/cRGQp9Y8YxgApQnCH8cJ7wUmsJQyQ9/LA6r7e677oHDx6"
    "RB/fiGz+ELkVXvBzr4dKT035Z1KevXdeQFFH/z1lfx5URZWnDn1zhZxtbtUp751TpjxDcV1kizxrLFI14V6Mn22mJauFSKklp+WK"
    "a7ecQ3WbCxctK+uxGnyw7QF5IyjJYrmenqtlM/fQqpKDwy7HDLMNeV+8rjBRVFDfqVtW6NBzC5yvKGEbXX6z4PkbIgcho4V3kNI5"
    "/gP25Snz1t8xg0jlQttiXWDbfsXsSudO1ACuPldKYvYK+TSacTqOi8YDcs8OMcb4uzqHF4m+GJX6Vk5BGHFNmRrlE8U37sTCMFPY"
    "ZyJFQoCyOSccDcwH9kkHajUC5ZiqGgE+udCwoImWKkeFCNQcFAFM+Imli8pixUJtibJO5MaPSHAwSy8S7QD7ozpZjfTy0FEGwUYm"
    "Ygt3Ifty5Wd8ZTl4HmgvPR8GRvQvgQnmdfxcj4s8HRupWaitJzDrGlO915t6eHq0tkjy/MZ2z74Nmy5+ZFtwHRt4dezC0IRLVz1x"
    "WmQrd/m6OwBEtq/CFW5z1wCjEq0vXvm6zm6nC89u00tP7LZgLbGg6nXN6yyds2MdYEtqDGcPGxi0f1WBAxD3ggps7NVKvvmbsFre"
    "JN4KdYucSpeiHdNX14OBTWQc+ArxSerWJKhbZdMe01mKakb4EQDN8o9racrX6zcUuHpfzLQKfO28RV7Lv/b+HMuMhpUfvCEt3cNJ"
    "u/uLp1q+RaaFkrJ5Ggllmw1HCz7WdEnY17/ceJATGMFkecH6TeVzxXaP430XyyCBd7k48LDBg9S5go/+FKiyYsccqEVnsEFuceAa"
    "jQEugeHjYJ7mOWwRRBB2A+VIuEMmg6osRYQBDg1IHzQyvHr+mBgCCGPIvTPRzlvaP+lC1Ale0w+NG4voNQgwe7U0Eeu3rFYbIyqB"
    "hMkZnS/TUcKrDW94ydK4pMEBprG6gHIuYePXItN46RwP0SS1NH2RdGoLt4osoYyYDxCJJpts4lExUwvJ4TYYbxfxPB0Fq2w5zeL5"
    "3Bpv2ND7oRUldlhImrVMOFQGnLtDtkAlJL1MWtzhH9IMOoVlNk4XYn8EKaxiManO/myjLG5VK0nJtQLtNB4umvzUv+AzW6hCqABI"
    "CWk1uE9TOEYnFuOqFRS1kD632PX8Fo+L7bN3xOyRiD2c+UayhXK8Hg7yXYnXI9F6UFLOqKIxzCKVfDnmE7fT6XC1i2Sbh9HZPgNA"
    "c3/MHunPlxyaR30SWhJp3xld6SemT2a2ay0s88HKMS3/eOYagmt31wvu7MC4QHTPzs4aA7P0xJfItLnDk0gyyucW3MWZ0wH7EjeR"
    "8gHZubkT6rrqWl3i9YC/6eGNWlKuBL+DSSAagXFxbZsco90Tj5CQXnPYc50kaYgFPoy/7DB9wH9u+w1zOJlJcoBuk48AO36hNxGX"
    "k+7jacA/HcjBfw/CKfGFB5J0yUZHqNm9IC/mwo7OmmkeUA0GekbV+KElTTqJRyTMyFnFZ9+A1I0svxqNZ0xGsQYHNe6M3ZPODFdt"
    "WvJq9jnGGWl0kJ01m6YgSMyrRCJWmOjRt2wlmT96hYk2P+1M9nfAe6PXYvDjr6BZBfxdD/xO0DmHgNCOah6xsiFZz0z5y3r+vs/N"
    "DkoS9mu9iGTymT4VrvVn4Ljxl64l8fRaP8IBwLCPDUOOuBbDD0uvlLuIbXLHHAziooGDs3zFKdAqiXWZxlcuk6u2tbZhJ5qZynxl"
    "dVfksKwQ12pxd1uBauicFstg1lFDUIkyW1yIUOkpboJwSZE1p+Royup1YeaN63XQD+m6AuQ3GryXJWX3tUTqZccvGumoHKAOb9TQ"
    "Z+E/cgnXQseLUjE9GMpzI7TnlKRhyUrvQAyIOZO3zJPYkXFYAgFac7LVOyS24RpoHxBXhltfapZ5Djyx7PD8I7+qmoPXykvxaO/h"
    "4nVkR9ivePwhHknQCSlOh4DgJD/L3sfm7FU3BbN66tOVJZeeVOwtsEwoFtgM4uJsp21eVxwlv5dpqst/QQlEDjCXb1mlNRJp552D"
    "uiO8GVcbrNjiKrTD/85gMuBIj1lb1ODlOqKpNX00Hpja31HfjGOV+r6Lnz1AHMqJzy5b2UYdkcYVA9xKmOWyUtRks4cRShE2y+4z"
    "+qh/GtXecbrPYuk8pochOMeoqxpBemi+T6Ei6WKcbH6ZhNYeivgzfKidr5JSWoinsKb+/mhEYK8I+gGE/lY8sNtt9g1juEDWU37u"
    "m95hxPR6gJ+OsSwHlxdeGYnuERyehZ4kFamDfoccCN7IPjOcOtSnTDRpQ5J4SlDTlEOpS9BPRxQqg6yJcMax1YzgYa+mSWB6WZTA"
    "0I9c039tK1FNrShCSw6ZLdXDwDbEiexLWCRl4RL8w1KCsYpQtpS4qCQ0ZjF7PCQawMyGLMPo0JykzLIxIoyfaytYQ3cD0OeQksSp"
    "No987dponWUuJbFktRVIgqZy+w/s8vlxgEo5qU6piPHnsKR8XJd8/BcerlUqBk6FwTYdBXUHqFJa8M6Gr5MZbig3fKXs8FfLD18u"
    "Q1TZMD2SUX8ft0XIq+QU0fmZ9c0bWd/RnsTLF5zbTsZG+Mc8Z9PsXFxwmloSbi+YwviUx41Za45E73w8E9ajtz/OAZtf6fYAAGZd"
    "/IKNLOonL04Cb4AS+7V9UX4txsIgJYhxXwbiQ7/pkw170AZr6Z9L9fUZOYvToHjNr8SgAJGF+PFxgPQq/NxkdF964Hf710TW2M+w"
    "eFoBl1+pJ7rGAfnLqvBiLyhO6SlrV+NMTtqdq4HTQtaD6AQveHlknxpctYjqgBVmnCkEyb3ds6iylyyY9in7e/WD6/9HVJnNOSSO"
    "p5Bb1aaxo1SRJrvGMUTwwj082I2k0j1779ppqzZmm+N0QdS7+oz1a1VY0ZRzMvLrhbquSchXXSX+YPZrJW+5c54hpU21ag5H+9HT"
    "hi/tvNvQ4dITiSo9BszvUJJYy7xbL/1lgqptw+53MGKjJ+hgrVh1lCPNhoTNwLPfsA3q/C7IKWfJ3bWau0XlLxKZK7Quah54nfOW"
    "Td8s05ajdOla0+zUM9krbCbJdour8wy97xsqV9401CHpfSqXq0VNrjp1KSksNUAlG/Vpv/ahSoIi9+qX9cyGXSKRuS+TI3EVvHAr"
    "fDhC3L5GLIxcOfjuqRWjbDe4rEsZo5pC4Zu6PgJsqnK6Dvy/+j4mXazWhUB7ex4jhd5wqzfLObG+uPwwSe7+azydzsp7AGbAmW2O"
    "F/FsS7TVu16wVqhiV6zZTOgsamdJbkIw2CxXsRhgIYGfZvcQoCbprMQRFmfXnBjykcINpsuEL1eMhLE0OXURWqIPbVkyJeEkX8+R"
    "uXdZ9k0CuYHCJBI2egxInCWK1XRRmeK2EvCCU+2yGcZYL51EDJIEwRzVkftpuwEhQXD0h2fvnrx89fvrl789e/WWt+mEJMaT4DC5"
    "z7nNFmOa8JPgGD/h1HESPEruqw1/GWSDIwxSM2WeMJmLdKEexa0yk4Vz75JvSQiYd/zItQD4GrXfEtDwU3CRwug829B/W8K/dIF/"
    "480WAlBaPI+RvhcbhVBXt2FmnYyYR9zQyZJtvVdbx4r6ggN00ra5PU1w6bQ6T0e3qyqiWVzgSAxDtA8vPeoALsgPIifmu5d2swx/"
    "sjlBj+4EvV7v8MCLKw+oCFm6PUEHUaJ7/OCotI2ud/EqGc6TbBTTmGt9tJ6SXsh6xFUObUj3Wv/pv/uHDx72Dh9EYEXLoRxEu0dy"
    "4fT5wu9uvXC5Sk4tZ+k8+vFE95gGfDKGJf8ersfEg/zbuAQsHbs+2gJJEZMkTGdUwWmsq5GQGZGu0jHiToslDPVkg96o4eXzLObS"
    "xJRyO/5NoAkNZk9zKeR64NCZfVyBRevau5/c94NF0Z69TAyo/CPJpStM0crP9iF7x3F7lXotp5oMB1VRX817GFBwTyOJwUqhe9hs"
    "oPqrE7j4/pFnFuBAjsqgMMYm9Mc9FSu9qNQUg8m6Rakk1JnorBn9ChORE1iGCP3SdeeL6Hi2Oo8hFh888JaaLaAZXMhFzCqy8YKx"
    "Mtpj1cCVrKBjbS74tQSOoBYjBWWU2jqx8tLDZDk/8toJw6oje6j8GmyCHxlLO8QMLeRe9U0reNEKnp4F4d3gCeMzAM5UvfT85c/P"
    "gnfPfnv3zzfPStoOsi5HWr7CAQIHVKHewTi5TGPRnnKUez1vhqxGY+spvmIHca52Vua9pcOUTEawFe3gLNCOvRJD3Zhz5NB2jdOR"
    "hKAvjA0vji22PMPtUl9CVbTQb0wcm/8kLYGFg0yca52cuyfBbbZUc/JQIgtvspptb/u7fUQjL5IXNJvV/S6uuZ+Qv+cJ48+p8XBZ"
    "LMdEI0uxNOWomg/Z2+DT57ptr3glu5YCnEhv0BBerhXc9OVZBeD7980B6zwT1+XSNTJw7YdjG5fC/+J7zsxsSiEnyDHPW9UcaaSh"
    "KODZi+993OpEAmIwOtvl0yvGayFJK+rTeyf4FaRB2vBJIw9Fl+JUFgOqHucVPI6AdmO89wKryI9QykZRabDqf2gkhfF4zDYiWZel"
    "mrwl27AhEa3uylbwhKUMlGpQxfiqk7xBY1LmQM/gqHxRVz0ud7l0mwnNygn9ERMqWB7xBDcqdHYs4K4IHYiCIOfAXWTRBZFEDh+z"
    "3r6kFrOTvXuNaU3oMBl2x30XPOHI1iCjwUkl9qNhdZYs39yylegHocYtgxH08w2HucYLjp/7wv/5tPwZSfte+FxH6lvujKyKjdUw"
    "onLd0IVWAJn6BT8hGvpTfto61vKZYy0/dazlh5Ur9fUcwf1SFv6yPv/umd9T+X1gfg/7Qh3059bN09QcC+Vzy0YDXKT5eVhHbNBz"
    "11jp+xmJEslYaQa1cFRTByNh7l9F87xQ+cl+R86b2vZq8DNZxyqaN22KQ90QGBghuPEInevzPYMTTRgxdxedAehy2tXnlz37UtCA"
    "X/LCVvScNAvSfsnuOQGpdPFtj5BrHmgw37ZcS5qaHtl18DjkyOpaH7lSv9VNTHv04PjY9fmqBdXB8fht8BCqCxzYvfttenWCtIYJ"
    "HP5wavfyov3oERGP0sKYJeJum4BXTWU4HuIuPXTDCjVGdYlneeWuex+uYOc8EOauMi3sw5ebyxODCtUwxihyTaw718GdGkeVgW/P"
    "zcksGFR5bRNF7Mtp8qzVazGK7ajVu9nga1geOiPl8M2RK9lQR/CuJSpGHDC0hhUCxktIcwrU2VmVvhzutQXa0VezHe6cSkNNiLm3"
    "/h5c8la/ZGNEnmlcf8v7Sv6LpGa6gwL9PQ50z6zm5jodjUYDralLiAX/xs8zHnXo7/TeOJ/DfRuX5IhnvQLXnv/G/74nbjbkv7hY"
    "m7Bbdlact9cSshOX1Plcsm1+CsArtYIK/6x82GeP3Rad01txnA8JRAsdqdUF710xrl3Fi9+Ae0bYpGod9BZoQsXxHRxwKVNqgfco"
    "8GONcaSmOw3MY+V1yUBWGcSyoO9/pFHnrgmmtVfAdAL4/NgYwCfzXT1CjJRWD5Yw25LNkxlp85DoKztn0CNPyb5APL/uCMQzamiV"
    "zSvuOiF47uhCSbP47LT7W8Ug7tIEO3CPC448L05t9gnGiICha8vf5I3IBR6Jv9TVxdoMMniJmXK8ZatGlrfqMbqACGGFh7y0LCJ9"
    "vKTW273kWJ6JPU1o6LXRlNTGDV/3q4khdOmPuylUmK84CJqDJdtoG4pQf7V2fR6ncHGI8+1i5NjMQ+32RxKy7p1trXKWfltiiC8O"
    "VmLfVhWJNbKwAAyLZKOG6ramvOsjzmRa8EZ6nS3naZ6QGCO+1EnxLp0ny3URZsLDGJUi/B5M+zofseT35VZDm6OR8wkvEX0lJnDU"
    "sXEkupCVxDhSVwW4PRCwFXUcerjYxtJEKj/EwmT1CUCneemBH+fUv9FF1T+8kHfOwFvIWrVoSFm24LvxH4iGE5W5Cj3zGnxrl408"
    "Dh52u1VTfqcLVNymROIJRXfDf/+XT+jA5+D/+T//LxOPB7Ljo0e+ik6cu1LvhO+hz1H0Ofjbv5uMST8F4gjNe+6E3YjUkdF4QbOm"
    "hDGn/3Vu0OMkT6cLdrYq8o78el7USPbggBijoy5sv72CLqjzdFFYQGmWMHr/SC9/SKbMJPWOyngVJpc3/I6MhtGoDjkZtPUqF79E"
    "e+DiFmKdB8l8VWwNsOEMVqH3kOGFjuohX+aA612P2DyLb23GU00W6SzdbaIQY1NCFNq0iLedo4Xdq/Y7wZK4/BMG4Um7+z23rIfu"
    "aU02+LY0ze9XPbzKllh+d91SzSeaZsYGwnX8rgWsm8XF10Y+qp5if9rBPeDuKCP8Bk6Jh6xUsE9P+UkOkTc4wg6OD6RE+fxUn6Nq"
    "wAzfpHN3OBP0oTFOFPvcXhsn5JoQfAzFxNfYnOmtsvsyFDnCxsSrXDzvDUboAeKwek0tmHh7V2LXtgN+w4o7aOr5lPshWdym0rNq"
    "DJzPdsf/gtBEK6SHde8ZgjDpTDtBqXBGOt8ZLmP9HF50psQ2WxcRBth5llec4JsQaw9KIOauy5AYMwBtM3s1WmYLueV1ohgLF98X"
    "CUDMOQm8MS5NczV8JVJkQXKS244lACCx/8zFqNcGMGd9GighE2CaJomLk+aCRvZTJ8O1mQTJdF850XMPa1yr5r7yK1Qz2w+Uv0ao"
    "Rn3cRmdevuVkM5qtx8mJO/hnv33/7PU7uRSXaUY2QF0ise2trIx/EZokq5eGH79VdlGbcs2n4YxvLNw1+FRzyP8dMTjtlR0nTcI2"
    "2mrESv+gu3mczBuF9XcIcpMKU8bi6y854h1PSoilanlsvkYzwcUdTt1yAiOeIR8SR79z9mV3t8WMg5afggWJsycOxuA3q/j53kUi"
    "4PCF34lZjO9kfe6Z37SjSzMhjUYEA6DiHNaHoJLPsoykmdsIj8lIXyytLYi1psBl1yyGwR7tLN56nduRRync4/l7thoXywtisdau"
    "rC4cjXNcy9I9xzmcxCibaxiZhsCX/Xpbr5I443jlVwhAvkoQo0HDaeECLJdYDez9arpeb51kCMSEJy7+asFBPmh2EmJzZ+Ocjxya"
    "4cskL8LnO3rlurGO+R66QFi3/xjHqMKwm/rusjFez4nDNTd++TKdwX5fvO6jet/zi3T1dQ7+qKnRe3nYJiZHl0/x5533coNbzkVH"
    "rj/fy+eie9yVKk6J4l+cpb0eGuA1uNksGaej4nseZMhTZScUnQFXXSHD42S4nuLILH+Ft3lCb9uJ9b69pvevIQ5pLA5kKcDZYCJ0"
    "vLYBcV7vjkzAzmrCsn3FvBoPfv/4fa2h8RDzxJsd6uV74k6mToqdNLMh4dJkpBfFOQITmBBNB8H8f/4P3mF8UPJLAw2Ba9Xdm0M7"
    "6R24uJ3TeU/7HoEO8HLOwf23DJ/pRiwS42JsgAnjxPEJJYNYgfJ8T862ugth6cvDpSnfJnfdHH1bDPYdJyEA4WTuu9QujWZLuPw7"
    "YU0aIxb5CMLpKtBG5OMJXgFP+FN/B0boQt+wYS1tYlxUSjcXrkS2cOvsjSWo1cuoFDtq/qlIbiW2dmuZTtj54PmzJzCbeBsFz8VY"
    "tJruhci1bOmfDq4PRKkhKZq3ubt4BBWgbks8scbVs0EUfdO+E0FX3UGcmILxNa/Hdi7jP3fcgLfWsqE0GjzdF+XTj/R72xy4wj9A"
    "rDPRcMsrdOcYqHXfDRqqcT0wZklXgo0nGUyco8AuhUr+p7XA0l4/9oeX7jsh+SAGCswOfvZ1dsw7BAf2Jsl8QOA+18bttcUbmwQY"
    "05+vF47NS+lxJholhP+gwfhmLXyO82nZ0lAfGuwjc42hdPGvYuFfODZgaRabJ9N5sii407ejTvCqjA1IoLYJUrO0Ja6e30PkaC6P"
    "agkGhQIXJvNLXlTkFIOFy+romC7HwTCdWukq1rBR6LURXwyceAbFyvS8Yssq/IZo5KibuCApkacTvGCUSXM/bQtvCaD/iQQPbJlR"
    "hnaDUA/ksDep1db5OnbXaxJVRshbDGhqYRzSJuNjApZSMRiwbGzWh+cw/4eANZDM5QcyPSOd89LOSHjFOSWxbyPEdzRhsQIOuaZ6"
    "KBxitNh2xsZjgzzV+Rpn8SrJyygpbE41lvAQxhNc466UdAET9mQ8tgJji99IdCVPftRYY0zMUESNvW6Zw67mSx0vfvzz0Y0daO9v"
    "FNoL14+HUS2m13u5ynWueXEDX1EQVd8cnPFlpe8EScMqA2wd2Dh9772XdbnwnWvGedhBqvnOIYL1+fH4fmwFDzjJAeHkez8eOhqh"
    "OTyu2WAg/Ns+PdqX2UqYpUFEGcvp4UdYBkJ+FzWLm3+ZLk66UsaK5HWgTvOsUGe8sJJg73f0J16MvYBY/v0NtA6pxOrKA9Hv8v44"
    "8feqw7Niox8Jk6r0oOVCY3oktXKiBfCuiGn/Q3eHcErBEIm69LpXNLz8zQikLqhhMloiBaSSCnH/hUgTVS1wqNzKKhCduHl0HLI1"
    "fs2wj2t06rrD6xksqWnVa5G0MKi89uyl1L8tnf7UhKJsxv9649+3OyzjV3eNw6I1dg74y41G3KsaegAprLIeBi1xsLWCjCwjGBXn"
    "ZOCDzo9662EFm7fGohzkJGtM63GAmyMyLaqrioDe35dBxdFTj0Xm+xqk6WMqUknZaYYBuuCiJMsrgsdtDdvOyNzyxyhnowvJZV9y"
    "iDiYF+Cjnpy4pTbKyZiPbDrsrYjGoF1w3IpcwrkNV+eA+/vT11O2HWhxS5c90gZqGFCuwNtyBaTs7pjurjmtsx9BgSoK/dKbgJDs"
    "+yalvrc7W1Lw7bUFbz4p1V0s0fsY5SQHEvdsUN04rKo3Jd+WJd82l/TpbKxx4AXtekxDayijZuslUjH7uBN/ZP9x+H1DJxGQlEUj"
    "LFffvP5Hbrhu4Xg9YCguflXMa83ibJpkUcOi2pCTDi2tLRaRFmKnfILW+xqCVl0k6cFgD6ltCENwGpQdVANkwNZlu+CDXQFfQOcl"
    "vbcYcFHR6vIFgzKLzuuSY/z6jVrfp81YGGl4SBsiVxq3P7l7vqMn+27gdfRlqot6VE4zWMMwf5LmODilU1GmSFQCkbkm/x0nxO9z"
    "r+A7uHp1wdz0uq7bq69BeMcjdPUI8iaUobecKZdUB6xa2KkZKu1NrBAgatg31YifSqckwO8TxD/ZucS2xxKjUyKnNwkHrorgHSCj"
    "bxreuTFyfIM+wESaP/3iKO2OTtcNMr0fPZ0JqMeN1Y8d865y8Ts3V+RlqX5tus3XMtZp9bqSBUINVm9EOScWjaNLaAV/LJdzzuzK"
    "agWjg1c7FoJ1meYp59+9Ot+CtlIfL/h68SpbLqZQHLwEuwLNIZxesxGSz+qdKORubd9LKst6T86bKiraVFT7iUT1bxlXHpbLJfNq"
    "RXg10FwZNqf9Tx1BCFSw6fBlykkKIF7mOJhLNFP1hOVQrONkkSdyC+j2zeVdkJwxZ58YZrp41YW9L2MDyYyOcCXF96yxVTAQ3zB1"
    "kwnIWSLD8S460tz5LiFdWQcuugebZpaDb8/W85W6swl/Zt2j3IWedwJRRnoZDc7j2cQdquvHNXGPUuN9JQgElQhSrzjCZbN6R9UT"
    "YlR11EXAbyRhkNlmFQUf6bxYvc4BFCMS47ZENpMqCtyu9EJXrNQF9Z0hW9suoQCLOGOkdlQ8C6v63AqkfCnyE4Z7TuO3TLV6w4mm"
    "RZUihH8G1sc1lePUZRNbN7HB/c3YD8tbhwrGOjoU9P+FTeRVv3Xn7/EK5G63vuT99OtTV72f+ukZfC2HcT6oazuMB8IOOVw69tTL"
    "XXvf1+53Hf/OYHhlHY+TdBZe0beneH3uvT7n134bhPjvS2XR+6mb7c2ocSqJ02bLYTx7/QjO2Kht1C9eNHN8kDw2tRxnK65Zm+8h"
    "LNWGDYHPhnr3P8Tl//AcD55R+VDv8oe4zB9e4aHJPKDBQcGzLhhuOYtGPUfz0OZofooEzWxlH/mWBMON1K0lZR5u3Lobrfup0b7A"
    "15yVThCMYl54IprBAXd3iJrDjV4N5o6xCNRj31WyC+VmQewKVo2kIC4wGTd5nOi0WoCjMgRRPoq9fB5Vl/UJB6eC6UljWFc/8ejw"
    "qp55dAMELdON+nlVh+f1Clu3QlXMa8xW2phw1U9hanpmc5j6+VhNP2xC1thJcUq/GtKzWuNizksaO2lOY85RigXlRKa8oJKhNN7U"
    "P0iK03jbVL23q3rPrV7LWWydh0+cEONNATlalj6fE3vieUC72FMehOoDreRc/Cxw/hs/Zzh3RFZshLeynFJ+4gvLN+Jztigqphcu"
    "S2ZZHXOt5SW+0JMYOYlx2KyWMFO1J1BecLBz7+Rn7/2H7DXVOTh2LaaMVWpa2FmxtxT3u8Hf6tcdHjtQAhK+QBgZK0bLvbj2l1g7"
    "YQhtKPgTObBZnC8hCRfgdl/5SD8YIW7TXi6MsbC40cCukh0Q4RhgnGsiYxbU/6bBP1DBUAV5MpSHTfrtZQW+vVODnVvO1bzWPmmA"
    "z6zZHnGWrcGpzJs1u6zdLvHtNi3F5ffrwmMEBCmbMOfEXtII+3AF3ISK0JGF1HiGGWknyKVccSnvBYZY46pENm4kX3CtVoh/qWIC"
    "l37QbUjI8sXcT1/iVI6TfJSlQ76ELKFhY5VzIvFirNFUeEgUliAn4zSGBphHwnvVGGg495V4z2qcRK61FR+t0YYO7R/akZVeVxfQ"
    "KH3jKNNZvWM5d2/S/2GPEF3WbFFdPsm4QWOQdJAWtYADnBu1ia2zqqPLN/HVn/FmZQAV05vvrDscYZawf3zEew6bpv2fOH4+pvsw"
    "ZGA7NJIwVcPZme6Ir/nVFzviDs3d7NdDGopn42w57a1CnIPmJ/X1J+Mp28URd202sZa5M5KINqaQsE5njZETlf8U5ca+fL1uoqH3"
    "k8ZUxeBbj2uZrwjQYbcGxrsPPPCY6kOXpy7qPPU7zt1d46nf1doYzuNNE+IVYHKL82gHD1qxcN1vUt7AQ7bYZ0puC2vZX5r8oT45"
    "cYvCcMtjCf5TzGoKgAzDTflSQMI/C+OToI/ywN5XSClb07SvDn2e0EzQhl9b2C1h850u9MVqTkZuZ2KMUu1eHw+cV5oevKkab0yB"
    "jSngzddvwq7fpdet4P1QGH/6tZXB/WZd5OibefwNNolX+hLmiXjkkdNvnajfYNpIYjo6XPuEqdEtN++7e4D18yaozC+vn/1sjiOl"
    "/TkiKJYMDRtv+ieVr1A3h9ZJ4OqlbstVlCjLGdrtE8ORGM2SSP/e1ZPhR0oNgoaFrqropc8vNer5aJkl5hlmbS/3SV0OxjcJVg7S"
    "G9npL7XS5iJW5mrya/9LrtRVE65qTDdz2TFj1dRJejfhtMLX0duAg+IfmETkL0VUTCvu72wmfoOmCdGdtm/tMAzhKwsn1V4Uyfo2"
    "tf25bHtnrt6m6S5wgQeqISSjPokFUqcd+tmhux0oWYpVJLjX2J/GqPDC0RZY0nCW5kVjOOVXuFKkj1W8eeXZnbDlie+PaQvckwJ9"
    "BtWYGJm/c1Lk3004SzTpRh640Hjd0VklVHFJwY9awXzdFLQIR+r3jR8QPa4p8LbkQ3rF3iRgTqId8aQlWCKVdjZufCA7l/4+Di7w"
    "l62Y14P4QAKs8MM9CRWusb7+LPRSG6Sfh/p5yJ+/pyY5UN5desGdCKUXbe0XS+TZYGheDcUCaV8Xd3fGaU2H3EvaR/VZTheXLIkR"
    "cS7ebufh963KYtjIZpdA+E/UMVrHFOleLjv0XyuYjeUH8WzjpHBPlsqdliETpYboWA2oeMd4r5uI7PwFS33FCwMJF66vzDsG4vWc"
    "bTlIrCFe/6B7cL/dO6D/n6jJgRjrOWcc3zBAVHYPJR+amKlCLl7CvytfqlvWL8+fw2KSNe8QDECRVCPMKTLXjnGDHcwvxnbcKQ3R"
    "FcVFxABZ8+fqOxkqf4oqsqu14HrB1i+vmmnbTIJ9hXMSy5QZAg591KAYwuNiSsWHi5Y3PhB+FjjZUUTt78C+o/1b4chshY/AxzEj"
    "/x2C+n0qyHqkW+MOfaO/fYN7bU1s+xERKzuzcdSvRgm+1hDEHq+G4qpvDpFowuD/l703XXLjyNIF//MpgrTbJoSIhAAkyVIjuRgX"
    "SS271DKkquvK0tJYSCCQCSa2RABIoDh8jnmP+wh3Xmz8O+f47hFAkixV9XS1dYmJCA8PD1/P8p3v0PaqeqYxfY1+YTFMXX2qL/9A"
    "3UUHkxo4dQa5N3/BTXWWQB80nuiPAQuW6JUfRPt8x1P4HTTbspf5S6PJco++6S4PDWsNnleNeubPGC9GyjQiYbN4J5r5O3aVveOm"
    "3tvDJuWoxvyAO93E3gFhjdP7CURZesFR1vW6cI5qNvzEavTn6dCfo0C/NeE1g42FAB2nIEBi/DG2PI4c0hqiqioBgwVDJ2GKcn+7"
    "lMocHpO7co3Ejfa3tHXShcdP2DyYmxa0W50HCUQBpoBYw2zZ8M4t8FVWs1PfJpIQVeuvhjupKYgR0JPPTDeZCOHw83QlHmi3wXzh"
    "GTJfP/o7qbORCmukVbdNX7PrgQXGip3AdXB4Hl5ZKmwq7QlGqt36VulxxhwuSycyTwugigyvFBF7My4L8aleAt4SOlX5gUeEwOI0"
    "soH9ixweOnAIv/WU97yZfyHqFdXz2rD5jFrcQ1NyzSjsLw/Sc3h169cIuo5+VkccVW0zbq7d1zGux6vVMbA8SgJ7Dku5+zrMuUsv"
    "Caa5H+5/w/HHn8RzcCN5pn3QiXlngDYR7bvamCt+tWl/O5722XisLhOhBQrALkslPJOoUoR+BsYutokq5WcP0v1flq2/k2XLDkrK"
    "1ZkdbuAK9MxpJQXfFzZ61di8UiavwOJVbfDy7F2xFjNNKCcfnckepb02VKx0UiahdofwBBwW819rS6LtUzaElCGJkZ08LaoDayKj"
    "BQRreUyfXnHdTj7vRKcN1IbEAXo6gtTJNJ7azuuTpEt1B0Iyb5UqXecel1cE+7b9DhudWt2Y7i0bEyVJ9xqRSJRu7+NhJ116hEjs"
    "uJuDCf2lp3XLPJDSBy+vuvNNfop1xCFBunk3H73TJl03Lpb5gQJeKQAFgmpgw7CPMd61jTQ7akNigebduapay4Z0cWTUEiy0XhYI"
    "wya02nk7F/maKtcvaYrgJLWIrOJxR1TF6qLHlJh2jyiviko8bYIq4u1CKWgrTYKgUYFgehdPbEDsVELBa2ZTNcsWRf/qp/HMi7uz"
    "OwQiTJdFoZYrDGPqpO5PzGE+cuAHyLDObxVuPXLa+k54ufPJoDN+PhJOqradZ3rXceQV+m6jW+lAyeoQi+nQw6IFqzERByO9iRXS"
    "0hxAvn6hEyNRniL4/5wIqkN6AU8KK6nH8uJ/Gko5iuPtvuy41a77MtTnBiWLdWlLw7L9fjxZFcuGzDBuwXTozD1U5ELSbqHxUaVy"
    "kEy30UXdxpzf4RvE+VJAnsvPXsP6yX8uzjxWEOB3Z24CqyYDA9Trh245IfPxPkkfrcghgXeH+Ev01zj7N3QRiUhjULiJ0DTY+nAt"
    "CFR4Md6/82/t9C0XKzI3NGnhjAplJjqjrrTkVCl7mWIBB5Hzpe9pR0CHUdK2xoAlL0C37jXvQfQcsPiVk0vl9CxlcH2P5r3nXnlP"
    "3fLedEsUrfmewGdKtAWRtKr/PcHP5PdjTPGvMfVAe2IJ6iTV1h4LU5KjHaMcelnclIz0xfytg52ng3K32JyM/FtSmzUzJ7Om7UCU"
    "9N/mLTeCZZdxgJDeS6mxJmHY2KQL00/yPkqpME9M7q1EQFm0PYmzpyiGxfCAYDLkRHu+2hvI1ILU1DjqHMC8EYR9ZxJzZEJ2vJ4f"
    "xMPIm4ruhFw+hZNJdNxC3HTckKSgzlbDf5oSkgiSS6t1HQ+YHKE0LJIfNpHqokM00X4U1cDQjdiWQi8x74NYjVmOV9iU0HRPCRH6"
    "U21b2ddoM2t+dBhH0Yfgz0Ty9VId63ojl1p0wIszHxzTK8ch4YM4JENOfOYRmcMgubJmoSBWQtdF5lsEwd6jYvfUC4c6XGCaNR7A"
    "f/JQhyfrJDHqjeQLcfl7mNvHxjGLt79EsqkUmwHiKeCQueMG/ekvgOHCxwwQ5QTK0NuFnIFDr92Aa10b3ThiXIHm3WCwJkCO3HFC"
    "wHAx5zzvSnXIjVQmIW8IU9PxYOFKWM1Xr+N15oy0Bu4OhweUO0zBEBeP3i1KY6eY8IRcvT6dIGbQ+QZac2iD3PnoaXaS4b4tDony"
    "RUIxvpl1/XhHRzFqqu6bJaxfez9vwqtvgtXnrY6JScfEbSafjP6bNNpvSaGlT8Uuof880l+pegxtJvMMWodLvNT5E93oQZLA+XJ+"
    "K0JSfww8HX2ip82vWmaSVuSGGdSohC6PEQ2G27iPd4KQxNZsvnrXf8e+I6Wz0bJ/hx/TYIhoXL/2Y1JtNczP9Y4Ov3cyBaQX4sI6"
    "BNIVYNvNVIGjw1qah9FvL3mD6p9PCpd/i7mpaXKQq5J9KqfqDwgseURqSKyMDUewywOGRl/YpJ029QZ97ASH9Jrce+5cdSsb/60o"
    "U6euH71dS2yHKk790N9I8/yp6JfrpaHf0/RllEsgItkrJuMLhAJW4UGEnZbxIAxL4UasOICI5w8FerTafkYq9b5faXgYgU06iK1F"
    "v/h0dRY99iOJxHiMutw8s8pNPVWVoOM+ZH2k4flIkFf0BScBkwY1hWIaCcAGl8XgChmfhIrS/Eah8/VFzzEGoI5AKlvMy/39Rg2F"
    "ocJp4aS/Wil548fZaG44d0bj1U+loNUWSi4tnq/SoWTy8PdqwBOQY7DRzsJhl/MfERMTOQXphStKaerE20pAjeOkIofUUtM8KQVm"
    "dmVB1NrLYGIY+AxGkATV5wfmlNsU8seVTMtdfYnPtrLGO7MxsrqnZLnFgXD/CTx/5U7+3rkHo6x47i7o+DxtecKu9C6k6pF18o23"
    "bCo2JvWqZPGKPUq3QtAvr3leNKRRTVoFerabR/qEpuqfUJ6q161zSyvvTsnXzHPmTMTXLfk7bTbD6siD1YLlwLX2pMKmrMyawHTd"
    "kUZPWsVplWX1TbhZE+RfuAoOWJPedTFpDdc5O8cf4KD17mzkznGOxcxZlk/VjYVag5PW9ZkPkEVmAJ3J18Y8G8pII2F+pVOWKnVS"
    "om6K/nJw6Va27A/H65Jmq6U/waAx3dnkBtQoqsdDiOtiZL+aOOu9T6dNhBUO+s7L3WK+aixGqg+wVVNW6Qw/N4jFUj+bmb3Z8W92"
    "HAYukwk6ZTm7WMgC+FUYMku712K8TS01Y8vYsAV/15D8XmZAcHmOBNdWK87MdunsvqocrnqqOXJlst7A0WJCU9NHRsoVBT2L2hKy"
    "fIKuhPaypROsTXy8vLNJIDkGF+wj2AWFL1QqkKGkqgeF0TpmUF/OlYpVQsulwC1E6gB2pvbP8wJvmBbLCwrfJ84e8wQLPn7f/9hm"
    "4F63QT3dZGuFjmt9W6wawWbBrfktTaS24i1zpbZM0XRXWtTm0SAVgt4AkU4u8qxiK4tcQYCffhVPx5UDFtV54ygZrx9GoZ9x9lFv"
    "42xmD9u5l+HKI0A7/Js+eNuFzDXAaxyZggwM7j78mIlTv9ZtT7nJLHUQvsz9nJKPBXdhrsrTkvrvCOIO92Uzk8sd5zJ9enmWR7nG"
    "+OFr9U8uRgwleD8KUERojVa1His1HBF16hJy07XPCMb8NSSXxnle/UVrLZxsktHLkhdTJ7lH9SlrYiGSnUybo8x0QTMji535Xnuv"
    "40HY17K/YchKmXs/tuVTvsYL9G8STwsfu73xn+7I053g6U7q6RCwvfan7rqkyckAATfgWV9f+PrXWl269i9t8opTbEMp5Qhrf4zR"
    "MzfW6Ca+8TA5dmpd8BerhauaoF6pOnq57EVV2K3VLFM8y/PN4Au2LfUwbLr415fHtPFPjT6ejPVhMcm2FtYm27oOfNe8t1izbPxF"
    "zvZz5Q0PhnTQ4iN8gBN84BzgH/clf5D04V7eh8HlXC0oyR70M58Ral8GFttjkYaFDZGXRPMxHroJCtRugWDcYsm5nlvZdzazwaLP"
    "EZq6rul4ODQ8HBnTjfdHK6HyRN4ftKgsqCovE0TDYQeVFjWFHhbWPP6VIXdCmXOML+Hq+xRAiWNRk5fKKWipO5TyIDqUEXFYiWCu"
    "fKPRoL7/yS4XVmfIxa2T6oiGo/6rlKu3C8oXaq/9ik2yTCs71E4da0k9yNrAU0aH2MucoMA/HCXrw9vVkvAIftnWav4a4/xSSbXh"
    "IVluyEGOketlp51mhu0J0drq15H8pLQe6rfabhF4U6pxkJ9Hauv4eIqXBDQafeCaTkkK+4b2WxjHSO7SP89cl1Ef5ufTo/7lKV6g"
    "/mmfeZb0ksD4/QFvXeWG90L1uyO/+cTKTUUD2maPqETQtFF/wEk8VKXP9tTpeG/ZBr7BliQ1cECOs/admfFBVgcNYS8cU/WJi8Vk"
    "nGCipjb9daWnrdJBlRx3018OWf76Hx9Q7UfC4lMBtf1g8p8X/vJk1hhV9K/qE+4pRXYGlRcX7jlAoDT2dMCI+YU9dL+WXlIyD3cO"
    "dVIzW6dKXvolL70zTXBau//LdWsm4GsHSWdcGc4VI4pJ3ib1AtpYr9W2ir/h67pmTxf9hofrOo+lNScU5zX7yE9brZZ64sxYY9Sx"
    "vyo5y8vKI//IJQvMtS2Av53TURt5WNZT3dxgCSDP5dRcJaSea5EPTjtnES7wZ5ciI5pi8hHSRjeZZ+U0/Zlzgb8TN4hfgzNpf+Ys"
    "387NMPYlLuGLSILdTJ0DGiaMnf9nclPQX/c7ADeRHaePXHhxZZzGnBi5lXgIz4nqdnPq0XIZQw1FpL2FAXtRaW8oY50aqQhhKNCV"
    "NbsHyoH8u9YX1oMQSujJCtyM0k5bPLe2U6DJrkR7AQmvYYpZn+Bl6o/BCb0Nl9S6wuX1QP8ahPEXonbAQlua4aOcb9ja1pCDyjX9"
    "mcrde+U+h8n9yLMmDHPKFnn0SG1VDa5wYCocUKpMP7DAjX5XH6OOf5imKbhujeJTpRt7gu/HOG7rdKAOo6vOGRuA3oACj6fX6c+U"
    "W+u0i048HXRVqW6qFJWI6x2s2UGsZFQMuUTeDDrIUA8WlzVkNzj4rxCxs07UgKxBbzh2TyuieuYbLeVn2R048yO0kTxRk05+ZfZU"
    "mg85NkG0skHzJY9jvtTsHo77F/NZXxjUSzXxiSEdXMozbdFkZuZRZB4NV9LScNRbUwHLLe5S0hKZu448SYh++N5mWRauIOQnr77N"
    "AWCrsXrO6ky/MP+caq3o5v56JgotdlvnOuuxc6u7Gr+QW6jjFYJkcWp+OnfO4lmRdimmmHBvYwoIzAHPsrt6HtPJaZuKtJM8L81x"
    "pT2JYiogb6IxYZFk67orLPjlY0UebGbMJRgT2+aXYFshtmltvNIKBFaCkCnTFM5TH//JgOQKUHKzyr9pIj0P82iSJMspbugfc+Nj"
    "VONd9pveNTUzmpeG4TSRwiyZg42HyktZ9gkN8mDlIjq01DC8w/HCG1M7r8qFZtXQ7/pLJTxAwRvPYFzsBTuMNqjqAB6z0TD7jVLq"
    "Vg6foSSDaZxjuxP+BkE+0F6V0z5oZGI1+kTgI5APn/9xdTM3+ydIHqHCKvX1L/ReJEcKWq720zkBJEgL5ioNGIXU4TfFxRiaMAJ2"
    "5yadyJTaRH/3tb7KvWB3b4SmWDAKJBUuLc3SsI2CtgPToIs5MW9y+NR41fKTmcFX3WDjc0Oduv8GSof7+I/6y3PqKr27ZJG+XO0A"
    "TDZSKF8gPPK9+flkfL1WisQzqhwHVE/+UtVe547zT6mRfVUaUJ5I53W8MJEyu5ivRLXQDfjgsTIvSLt0alB7MDttmq53R21ffFXt"
    "sNtdENHjup9ltxxju+ziX9eDRrYvaDSXtNNDX77mn9A3qN5Tx+Vg3Q2Oq0G7Gc5OuO3iYGpsd1RS/dPxKQZEXNruIvI4ERUGA9fw"
    "zanjU0rVrVSqQL84RfefGf3KiY8YDNgobsxb15FyApswGiXKlr1NF0UjW3qH6pKPUvcIXfLxKAem+ussT4edLZfVkOJGu9V5KHbf"
    "PkXrBfBiB9RACcAJvcoWDrRIZry+AF+3UutYV4g6nHFEiZSa0qfQQxeqngXywarNAN3hnE+wnC7aDIxcqLFa4N/Yio8RoHPaGYFq"
    "gzanJqUBwcriZRUF/saoX+6mJo0lMTCq/wXo3zAkmCBEUP6WsJQszV8D6BEgedQ3nnKV/FPCRJZy4g6SET8EU2ScP+lcq/nK17kC"
    "APFyqRHE/FcifItubE2RrQ1cGYLLcUgoYsgB6j9P0dav1X+ctqENGmBGJ2tjyShj/SGEQuakPKrdMVO7fM9T7W1R9bnVi5mTEl/1"
    "yMzJlhwl0Z8XTiJuyn7a93Of8nRuYSqfytbeuIdf92RjP0uUlqluH9C7feoZElR4JRhzi/yU9b13JblGbX5SbDMHNtt/6Batd6KT"
    "fwvhIpT2BKY38u6ISxLnLMkjNsHWtzYzMsMsQ0Fh2t9ll/0NKDOLWTacc95kAq1E9ngHGGDkCDroYXzVRnU8YoSLlrvjFGVI42dM"
    "WT8OS7FkSW9dFbuykZ9FDjbyvJwE0byzIeu2pxgyrk1bBiindR1U0ysuwC5T7j2FINzP/nSi/ozKvud4YHo763en42b2/izliGHh"
    "RHXNqZ4oZuDPcm/zpSpQUmrOA8Fi0Bb4Z6diZ7kifDUnm3gvOSa0oCD+XT0f+YPg3z+lBqqzX1V//0lWqGPuBK+gvztnYfIQhLIt"
    "JzslU5HTAkzr6j+AljAKgwTC4bggiXepBML5FBrWhBjS1TzysvFYqfck+xuFoI9GajdR1QF5c60mAK383En5hkQ7cyTLwVd79GTR"
    "rAWt/li9YczE7+rWtD/bIWLPNbCJn/g76As42mDKKYXbQF19Zs/tAfU9Tmh1PUFO8TfvCRijVIVH8ghdo0+afZektuBFjlkHQZa8"
    "Ku/pz2haBz7l73BadYi8i9utfja4tmfEhNWj0FLS0v7m3VSdqW4+EC4VWqXquPsbgp7V362/5bleuh8yEboHxIHSJmqJDuoHy4B0"
    "WDP7W5O3fXUafMfW2p76iCNmRWvyJ6oF/Xrek686BYHa9X+MzW+1AKJYYF9Q/0BnyTujkvXot1iJQXDK5mFq+MdEsAG2v2L4Epsw"
    "wsycupGz3v5sMVvKs8S1XpBp8jXU6uyymKgFVrr6zbIgjRvKAjwfkAo8hUEHrCz2w1EDPHZb8NgiLU84LfCC8dOTlGg3Um+n3QUt"
    "YYPfSMN+6OZc7QZQylHNiCIhDg3rdVLjuBYGao/ByMpQnDiuX412XLi54/XA9nSAprg7S6SBULcKhuW0IrztnvoSia1VZZGTyABo"
    "jGvIFi5jkfpTNBhrx+YW6AK+Mw/vYwd8nvPbOSrKi4ni6xQTZT1G0ZxX4uumykon4UUdr2fITccok9XcsYMKdIlTRqenbFCfMwPB"
    "X0c6BbWZ+eQbDusfzSTHafMYVoBQ0LZWbSHhM5mAHXMAocURuygA8fJ0ASPitVq4izx1RjPbOPH9EfqBAL14Cc5PWi/ct7weVZ/w"
    "b2oGX6IuZnuimgXcQ6e4f2bFaoOE+2U0OiKXvvSkyXHXl8x2I2HrHBu2dBxgnGtrwf5dpEUMrCnjGWt9rEl6wZr6BdXz9xPNkocb"
    "JGlWT+IRDeMkT+k1pM8944NDDRuc/dQ05/oNXT8Llc/3VTkordtJ2vY+wKreneL4m9KhO0nV4G6nbH1Ae08nzWyqVsqp2t8nZ2dx"
    "Gs+7uvtZKc5zMx60opGVXptKPHu5KYX1vcjJqHFdY8x0z51yPtkUtwhyqDpTpCbvXKEFYbCjI4sd1YX59Jh7SNFDjf8BCtCsqwAS"
    "WLUzCN4P+kTD6z/+agmvPePzb8IOL/uJRxJuSc70UvKKawYUhqoR1IMaVZ6ZkdAOyE9AE6puoHXr7/4OUHDPHkgl4z0waM51ujnX"
    "qeYEjy7Sjy7iR+Md9rN3TmdmiyxlBSkrSTw34CzZUCkCghNoKnmYM8g2Ez59FoRJaDC2e/beaE57m9+w7Nn02YTVkqoo1RZBjzm3"
    "p6npu59+/e13X0Un67+EbcxN9GUDf/ghHMwXomuaS95QjWuzoOe+AIk1/+UFA931ZWDnSL1yAGIFY2FZlZRf8Jr8MvvlZvbKtVrp"
    "NDmD/srEMztIZuPdnUvIie+Q1XKbWmnWMcAKijnfIE3fcVJoUDorzr01GC+VqunkyWKuNHpuvNHps3Onoaod/+v3pF3+S1nlD7XJ"
    "h0b5tFXeNcs7dnnXMH9Ly3xgl/8YjJP2Ikn3EwxR/PBqYc1vejTBgGeR3GEcTyFOK5snfq6G+IgcUzqeybpd2NrBYcR4VGPyxcuv"
    "Rnh14uZJo+lufPemidrPzzNJRhRTh2zKU0Bo0aFqrufuFDhFBT81qZ63Z0T0ldC3+rOLSQF9v7ERvxMr7GqVdxtHGzLqA3AHO2nn"
    "27bR3n/9Ub3y+FEbvil1PUiC1V9QlcPiwuO1v9CGawKnFOg5dIKuQ4+ZcTNcNHFdlbpwiVUdU9J3mnNRd9Zb6nINwvSvQo6911+v"
    "5veIkjS638PUcBTiZ55+3CqlEFuuAuvbFC3RTQp8b12YBU78aXk6/U4JSafqHzvxec7LlQ5fUdOdoZxu0aOo6JEuqmTAyFqI0Wjw"
    "ODcWBGhBjzoXCaif5wxP17pp3vCkZrUt8IayVjvlpv0P31LW7WBP2bT/YZuK2XJf0uGkOum145H11xulbsbmzOOjTp2B5w4jVJNA"
    "BdqtDqBMLBKpkguPgXA5qKAvGwRJvN4ytte4iNppH9Fbxvz6NTLP4kpsrfNN5CtznDgL48RZVDlxFsaJszBOHE/tiL05BiPh0POr"
    "T/9a/adasdmhRcs21aJGcavtmcOAtm6305wd263+S10jjxdfhC8sifgnd5IfPy/Bm0b5Q+o5tRe8xvOb2KEhkwnd+4z69hv625hD"
    "PyZd8BZhzuLKi91Liq2szuD449ILxzr5wvGvqsTsnztCtpxFHBIxb5MXlna4JcuqQNDDmJZnbxSaf3TMNwG+7nZhYnerNET12Tqy"
    "t2qdDLZTEgy8mOBZZUDwYEfFo7DgWTomOHzbgtLK6y1WvZtqjNM9YX//cWmip9DI+3KBoOpoxhFqoz16tOHinbB4JyoeA9yD8KdR"
    "Iv5pFAZALWhV2wFWM+DavZTucEiexHDjx09aFYFlSQFTNUXenCCjIKesc2sSdWtcZtoFRWmHe44nqt16xJoI5duQJGysY9H7vJbR"
    "bSBq6WUoh5hUnZ1WQuxzjeWazxy1ChirKB748jdnoANl2V8DdtB/80fdxuN5Y++F4l3+BgddOKcnbPYwguaIgsn0cOVMxvKIEvtV"
    "l6He0KYMPTl+y3mc86qU6G8KwbRFlxofsm0vozm/62FKNjEUPXknYo7wv990NBx9hATO9jLLC+aiSGpD1rll13QqmHnpRekt/C9G"
    "wQ7tG/Tuqims1X4GLpt0lbgE3ZcBnzIZxytGRJQM3JuvyqZbl8lSgbvsMD1yiSlFDyLycKoc0x1YvtEIW6Sf26lPAthX3BIyVAi1"
    "v9iIm6zWnXD2wRKJIu9xpsD5yltZBZJv9L3E2ffyxHDPV2+LQi0Gm7oRZjGhJlB/anGQzT1N29Uuupjn4kOmUY2sDziyLMLEup7p"
    "xNgTQDmqjKDkp28bQjkllzEerYqhnDoxlNNkDOX+EEq1ZED+RafntBWfn3TN2z3EImPO3MOesud0HK45lXDNKcI1px7fgrYXhbKc"
    "g53lcPsYKyvQIMxKNwmZTHUiNDGWAV2Z8dadF4P5tODIfUkcjqxo2pEhvsE+TLUz1RvZd//53c/qXP7l1avc9YlczeaG+4ZsvuLq"
    "C5D41sf3OS4+XzBCbWTg9718INHxmH+2q2XfkYWIpFJ1nDrQLiQQClzh/WVhfxFThVowv80XoblO+CxcrYn9Qr6aIzN8PHsO2iDK"
    "WIGTxsaDfQoLkWM717eNdAbnumO+p6CyE0sNwUMsIOlCzyjYfsolIpooOSmKmPNZJ2MlD1/Pw19r9lqKIARZyBDmZge6zc/mVkTw"
    "ra8wWnlGKjaxuslcPWFGJuNfh/PZfFn+VVqq08aOTV0MjluUJ/Z9zGs3Gi9LJqDQLbT0FF/5uQPumPS+Dz2HYOnEDg8KoLyhaZUh"
    "FyBsDy2P5ml+80Ji2p7ozm5m/CUJXf6NnymAdXeec4GMb5NtCwtZiTisNzdRdm1Jro1AMr69i55c6if9xNuSd7tc8pP++8/R0m2H"
    "knDzcXQOa8euQ4m4CcMacuc5ahF3AG8ZjNmYk14XvEQtreIC25XL/a9qom0/0tuCh9V966H7Nkh6T4PcJlQlBZzAgXHU0WEWTSW3"
    "4EGaec2s22o5M8ZXdunEdlUtB5EHtyr+hIXmSGnaoIne1WSVUE36i06C4pBA9ow8tGJGbHbDmdkIEQpEv81QpveXnXgAOgCbTjlu"
    "3tEaviIBPW9RCyS+IZ3r0u4R/PZxGS2p82V/pvq07OnQjdadMGjNPMuYH5ME2q0Gi1mjzACnhNumF36krHpUxfRD6khcLziL+CPH"
    "VaU9+0jNyLoQQ5rcukRXIbJM43KyrdWeJc7KGfVdCIK/rkWlPzJ2ODdViLXIxQ/RyEX49YDmNV5Zp1Bw5meOyY6V6iaZ7ORmJ7h5"
    "VpVYxLRtJ8uedo/ldU7GF2f3oJ1Abx98P7LKmMr0HkKbGBXeepVtO84uxvfD6C0xmXY5DcgRRaNqfmYER5VL/h2SOQ9B7q/G6mv8"
    "B8qK3nSqU0Rk1RlTNGNi+JYN4PxCZK5essHX0dZQnSdVqiKkbYakdJYHmE0jwbWj7CZRjq9Vv4VYHEslCzYapyv1Easdx683VgHH"
    "9crnuDZDR4eUnpV0t4lR+AaoyG5e0X+ajj0gC99jAyZ9iDi0P8EWHJhyd64ldxsYcm9nzMWfyZCBBSbVIt0D7hh79l0arQ+6d6qo"
    "w/3QPJKRVQk8qA+czYk+hmj67ygTzzll4qGRbedJKvI0L8SevYzCF8LNbP8GUrd5HLxx1G0atRsGOQfqdopP3hdKuxM4VuVweW8E"
    "CPzWHbXyE4ctIA9nkJa4A1yHGMkrgqlHQbgCzUjJ2WGwR/NKTsIgS0B0woAGapd2CkUHTu5H+Zyfa8kJoIhQapK5Tgtvy7ghGvQt"
    "JQpY0NrcteXvxySPqr9FVFzo0ViIH4WFTn5lYxH290J3+B0vv7M3m3dtmbq7TmqebtsyKbedihkYSbFk/pGGVU+xoT7mFlt/8i52"
    "FcecmhLnlJKA+nV4Il99i0km0+tcaN+9qXTeJEZ/h2bho+fxoyQdRgZuZtNZYnA/r2fRuHCNaj9PckGaHGRT1YfUwM2JOayns5wb"
    "uQkJ/SbFhqnquw8fcewlFu4UHTedJTj7VHkbhGs2J6mFpBpXGXNWSqMx3Zr8ICxvIYb3GzVSTOqsI81IeqLoXnWH8ihTqyjHsn2P"
    "OotDHW49uCpWleS+8qhh9z1NBuCcXmkyPJoQOoZOzWuit7TWRr6CgTjRbz5Vr1AdcyaoNWfW2aS6QgiuhoTbo/5OsZCf47TU1Z6f"
    "1Sc7PL/y45I+JNN7n19R/MTVltJVoHPVD0oN4gyCgeOeXp1VZNU+nanZONsJnPVqy4N+tQMG42rLgq/+RW84YnyG/IKsd5aib5gZ"
    "mWRm5JQZ7YznN3IVf19WCSAaFfwEJWX9zxJSED7u/VmdGOOcjW2qpMk2gBmvQa5A8rqkzM/MzCuFJn79ekzNIjlHoqtN432u5837"
    "vZnn7bwI8CEfE4nvql23VzyDrjCD2JAgUWB2wtOxonZuVRUZgw9etuZteBIriTZnfphO9Krn6SZVIa4b42vj09WHBqjaPShAiNIH"
    "spcsqzqAIAqskDi6MDDcdNIFhduogcYfan8+pr8STmZ6DQw5DegpKE1nnjazv8+r4oDZfhlqDqYB1/z6a7xc1ar+0kPkv/Haf5eu"
    "lSVuv6l0r9rnvZT0YlQ/pSCq+KKDWxtvSCMCOXI63Yj6heipFgSqOXW9nCOcALhALQyRxrnjPU0UDvDHZynqoQCTqqZeMRlZYw5C"
    "LChQDU4K8kEb6O+y8KvjKMJe0gZkjD8c5dgXmo9IkvIQLeI4yxNMXl+GQuK2+DKacwHE7P0fgDCzPaRe4UPp6QmIGOqHfVZfYLy6"
    "Z6mSSbbdnVRoojqhhK8fSP2OdlBW0ArIixO6gVaYTUqkpU2OZNTwkrkF6iTn/spifkpNOlAOEuRLxHL1RJAYCItZmdDEsOjN5c7g"
    "RuGi/35MiRuF88u/zn570+W7nu5trA6knVSiM5CjrHl9rHPIi21JHJZVO9sH1Nu4J8Xu5d4ZbK27ZCXlZJbwh68ux0Lqbay4WbBs"
    "jWWf84Gdil+at0OILcZhxaEgE+rJ/ioa1btch2ULpBb3gWK7Z1336g+yu0p6pl52D2676HvU5+B6L5uOy3IslPP+ZvObkOiwW2xc"
    "Vjm/HCN84O4KNq8a3xcqjv1fjuPLryrpBSsjnxfti4SHmBbCvj8NKjLgn43PrWgo/dVmN75CQqll0Z9IXxBPXGOmJO1lUF1WrpZ9"
    "GtnBepVriiTXLQBoUTmZLwB7N63t+9WYT+KwDO0oyJuG2EiDQYD64FgF2OopfdUqrM13LTg+mRlR9Rvfm3G8na5kep7F5ye960l2"
    "9y49j3DvAqnywN3+WLtygzPwuZPUwE34RXAmvXz4pAyTfpWXml7ZziLt5ZkjpEOH5CPL07SpvTeUUlMnQBWPhsNoZaP1xacqgSEy"
    "RMPxArKhBHswZYBQUnkv9esCboligsBFy6wCoeujp70sPkRGv9+v79Xbn5pYSJhk0u0ODMEAx6b/53/nVIEuanIZxPSfWvwQdFAr"
    "GFtV8avxQgt34uD/j4JICAJ5T44ZmQKDy6mdCRDKdbQabekuTsAD7diZYxMHBXzBAV7WvoEyUBJCtmEv2gSd5aUxZZjbCVa68lJn"
    "CPNP/JItCvQGsXSK24cThDiGXL+tme3E0GKve3l2zoCJ2GYXqcRz0jXsYoxeZg4XTaSfdGDNtY2xwot1UlErAIxlyqJNXnenu+bU"
    "XVt6ExCquR9Car99Mq/5cEdOLLssJ6p/Hz/hduBH7KoIE7Y6BvdyS1qhtA0jWFKmaaotb1oruxTfcXH5gqD4SeKtJCuaqb4zf3Ho"
    "MF16DCGLPtpatObNyMaWqP7jndTrSoyiqs9xLNEIMydreanEGH8RVw3tfLDfND1fLm9vm/YZuOxGsFzavwe6g3CVukivCdNLdEF3"
    "1HypBdD5IO6rsKfcXUs6A8wi0WbzGEnKSBq+ZJ5ydYNeG7yhzpvE9efmVIz6nJGbdBtCU3AAalkDqWWsFCMJA/qMeputen59RAJK"
    "2z9n0PSQwwIUdo5FdUJk/XO130tsWyCT1R1X4W5PH1m33ac2dGSC+2M2dDnCklvvbTbVv8eW+uU31L3b6adtpv+IrfTvuJGGm4O/"
    "iZKwwVMmsVvGlgFK9VS51sPNgSVkbDDMH8vqGl9VGpvSFh2wEilqq/lcqqd83OFyQpaK79UcGzYAAaswEdscV7IXjHl3cMGvnhlq"
    "ui4pO8INEqeziuZXp9U84oyHhEloIXez8HGTwqHdh6GuWSFz65cDY2v5aZuSfxfNz1vhXgtZcjwbFctlMeSAP0+avKs349RmEwT7"
    "RZ75Wse8oT7jMLwErWIKkTEwiIxBFRJjYJAYgzQSI6smWqyOxItAHOXSRXGUgwSM43Oj8pKxefURek+ZIGUTPhEvO/Q7Fuu/a/bH"
    "DwaJDKQ+mW14VnGWGwZ8c0p7Hd1n1063eu0E68igDJUq1mPFvR+e4a3sR7O41IlSEpGOvhketQtWUFUt6hw2pz8y/BnKYu8EPtEV"
    "Q/cMpQAcJeqF0B8pN5z3fAQ3/MpaEfyKygWSapOCrO06HvKZliPn+VTdmpMxRdjF1afEOqZtgmOQ0CzT/VJ6sBXISDClKaV4WIz6"
    "6wmgnDOG5g9tDyQzgqPyldq4wp4WgD4Ht8xHxAIgucL7RNFHApT9dt03ZAvwKyOzD1d0M19PhtgrVdM8Vn+OMXNTpteRYje1bd4J"
    "TqjpSAcpiv5cl2t1QpipSGaJG9Wxy4Kskr2opqWo/ETdy5FtPAkhMNqZHH+PKjmehSzjNBDhlxGqtJjFCUPms984lJ9MRv4e/jMc"
    "4ZFRwGMCgLApRKUxJUCTfQXN7D1Hh3klBpPS20egAngFmHUFsWjvsat5965fz5n58HF44z/GeSotxUx9Cmsw6S+k5imhFO8zXRJa"
    "U7RYDZkGf0ilKdfM5YLdxFUy7lqABjP26F0urBMAAtPakJKdXi6UBEzVJfOcXOLEULdJOifrPSqzYvklf7WpKymRcxkq+lTDOz9d"
    "PKeTeJY4gOt6QA6gtQdoUrWkjytU/1iiUYwQtu+o/ccrDJdaYbj8TIVB9AVXXbiFtnDpaAuXrC3UKAuXjrJwuQtK/8N1BZq0pC08"
    "fRLZXJD8BgVyn4/a9Qaoc77nWqyDVzjnxqg/HWNXrz03RAbhSFtfl9fH+SXl8qOzgYV9shc4PhJiWw48OUpSzxNfb7YqiFxmIQvY"
    "tgqhwg6MuW1k1qg9j+ejVTHjVs3U5byX+CiKeXXDO6zVI6CsAg+W+JnGq2ZcFeIaEmEUJ9y1OsiJqLX8msdlXNmNPlyNd8n33IhA"
    "GItnebK6AwS2FJu/xEC1K61xZHXm2OykUTANPG7Thg/6+Qh3LCFPtHRB9g7tCy+oxSCjvq2uz4cgS/AVbRx8u267ueq6AQXpLUL2"
    "e8pzpTd8aiZt5xQO22XGYbNLOejQSwPgf2IZ7T/oPiTrUgprXrWJcPrbYP3s0XnucnFaeE4cptF3RCyRbYN8z2qp3TtItZGwDMhk"
    "miuE4j815+n9rFOB0XNOVedEVVVFHj+7Dsi+AI3BELuDHq/nBJuPVya8fD6LDQYj1eu0oMWhZ92f4NQrg2vslc0ozen5ZB06jpeS"
    "68ZQmXrsD3nsJn2TjAPs2oDDZvamMh6wG8cl2ppfJmMTvZpfVsYoVtTsjBXB1OuFKS74WsdDhQPvUe0SR3EiIaVBCymtqoyFMh3T"
    "/LeC8+acnlVYTbD3vNFg5jdJMPNLDWZ+2anYIuRt7boNwtkeyjbjyF9DNJavpM2hbOfV4h59aSw4kuTEKczbVdJcf0CbF14c1Sqv"
    "p1htJD/BW6Kt/OZyPEE4MtWUTBsZ5qSWoov5Ajlw1ujHNYvzaxLn10aaj3dSfE78od4s29AMU9U+xXx+lq3JXcRcuWsIZS87dNUy"
    "6K5hvnqjy97Yq4+xkLhsglU3DBTTgp8M5UYon2iTd4dyQ9Aet3c3pnNN5wAfu8lPEl63ffu7zOxTqpFg2+rCvs2d10qSWjpttLR+"
    "N1qogaOuzk8n5St9dRR10B/DBK77iDIzaI8bTIz/dzQ5mKhYPZb7sN+O5H2gD3RQv1SW9E/privSQOUHbp7luhlXqa4gCdLQfTv0"
    "4dyVIdLTB5avkTwT81S+MG1lvaIJxB9Vr+nZRVSjgDoLI7kuNLm0tzSwIJq8As7yYKLDBjqLZ/x4mOve4biBTt3sq+8W7oa70g1k"
    "jTE115347jtYkqAVZT2xz7AE52UvO9UmGyTJVoprkyZBz2rZgjrpkZTVZB/GWP/OPqqOOrQmL3OO2Ld1g3KXvMLf4TZzJRgB07g/"
    "X9/vBtVUZg1x1pYE8hnMp4v+AMQGMPCKpEPdLDAigH/QxvnSp4vIlusJ8aHOFwtIMPr7IRgp1ZDZfOOsAuRuAXL4jsUJ9x3UFazU"
    "hsykbzBEk/5F9vsvf/75h3e/vfnuu7xpmYHEYGvoVmGfJrZfYnJgDw7rrZbyxPCgqBZZql+Am99SxLlN8z6eFcEl1aC/9CdX5vew"
    "v7wKiuCSV2Y6Hnq/lb458i7Q9yPf+8K/9P2k71KYvGWvlr3w23i2cylOZpRD1Z7rTk5IvZG4KSDcaaHGpqhipnFSQRjGwCRhYACh"
    "+6oMAeU8rkarNXeJu9/DvUGcplxKDQs3R9r5MoPUvBPOJ34Lkx8YhKYh0YVl4Y7PACXN4nmVhKFbkJ2DBSR7ulOVmmGuDV3zYy/n"
    "+ktbXm9RTXpsGrwJzINIzEMh75o/zQGKG+yxhnm724Smk/3R8KZp9Pb97EdDmqZx2kcazv6jYctzi3dSxYF0brcePDw7qQgxvDun"
    "gNu5ku3KZBSrJfeRvHYMY1cP8HcRe5R9J13veKxL/I30BufTqP3F1vvSYtfMuFzHfJNbruOUA4DurDpr43oxTjF9O+m63ihtuEip"
    "IzrxwOhL8zqmRALdVIpg8umV3FTyqjF+UpTKICHOIqi/j+Sw935Ser4BIfZ9OjPkOM4MOebMkOpV4zgzpCMPkH5Np3ee/LSC5llI"
    "eVtMJj8hyFMNrXkvedKblAHkvDqYMp2H0wmyQs8lOM9imXgl8jA1xoL641IdWyoIXZJmmVQ3+nec7MaEySUT3oSxcsX2gnOnjz0+"
    "7jcY54vz/ukDAA/UIP3gXaCogGb2IrzYPTNU3Q30+A9gJFL/ewGLeeONKvGD+t8LyWkQrKzJetp329Judf8dHnWnHcw7+u2fvKvM"
    "ooE7nc6D8E73zDmkfiBpBxai9WwyXgmVnzoKNmQEZbD3eNoHdn4yv1EHzfVaie9Ko81bQSxwP6RmhaXcHHCOT1iOCuba5KRbJFxx"
    "C6QiNYvZ7OMeWwgPEKFrOKejbsooOdXIXX85LNWZcZXvST4Fots/5Ta55Zg4xu42Vko6+HVLEjT9JTfIOwg5hbpKiZ8ueTBEexoj"
    "DBC5JNV5ezmfDMsWZJ/fc/kcnnE0s1TJkM5JV04peKi4WPWeucRqfKuZdR9SGrhWEIw9wGEd6Vqz/JBcXHiWU2+ZhNnQXnSKbXSP"
    "21U2Vxd+KWFtOi2Gz2/6O1x6RqpRO0xCO13o4CRkB0WKvWZ2GbL7knVzumjxRu/XMFvFWWmmmlR5Pf1fKVpl5/7ve+6/rr5/SA+G"
    "W95Ef0oiv3pVQqMMHynsy/giIWUek9ZK3yBXGmNrAKK2y3UzFdMbG4l6iPXAMqUzjriUYjo+jV0LRqe/Fc4/c4Adt52j64HGNDtz"
    "1r6SePtyVz7+TU35I7x2SHKmLH8wfpHSJbrKAJDY8rI/VLIvqUwA3pIkatwx5ELjAlAKLpb9stQsYFZyDfYrgHFe8qwMlsy0Onle"
    "RxIdTSXJka6Esxzx6HmBEY8IDuFdx+PSk0AOyOh9o0slNpH0klrNvxuSRFUMVw1aqsk1RRxwdXMf2L+fxrPqIpyXTXugQ9lgvhyS"
    "IlaxMskYUXU7SISBLdCTMpowf9XIjEpfelvsISX/ImuV5EpnsKsDpreZLFh2mrsr9U4ln5esdT0HAs4eWff+Xb+FzPSFkaYC+i84"
    "CYKSPGuwTz/WI0+P2L8pA5cUCvqBR4gpCslEKxcgcU1Y4sKIeb+t/iOFIYJN8ooDMaPn3SLjPJlGTWd8Y0vd2LHUVWeBs2VvDs8M"
    "5+SGo4Tfzjx5z9Y8mh16LlLnvK/wRJhCENF9bgdeR7z5p3l0wFNBqyko9DFO/WyEOqKEXqi/GatLyEBOf6Sj7pY/ZdNCbY+lTpgk"
    "228rWmk/6OVJuRabeFJtiK12kkapJm29ei6B1yV/EXxAN0LjeSlsn23h7mwnp8HY5l/8sH8FChLlMWiA+G1bfe2pelvOb5RrmBug"
    "D6LW7PS1p6o1Obdo507uiLR0i1Q8S2KnOYmJSXfu3SSrqbp4P1uKWpBkL905JULKmIMpTGMSU+ckNJyie7pePXzaaDg9nQfUSzQe"
    "OTUnMHdbMtkZpXGe9FdFg6hJwUlzrmbBMvo6JjNxvZJgFoHwE1zeT28SZVyklsAoD9Qf/bWPJrHhU6Coz+Uvv3EoUIjSJCJOdMVr"
    "JxPuB/qcYH80n8g3jKRXQWcVcqJENhudWT2p0FeJO4HN5aAD8XkoGPlnis1ubY8vm7sGtjQL8w8BW4hzYKO9lvZKGI7vBLBAPjwb"
    "OhOXY/TQr2yCQorQg8cP3dcAe0CbokST23x/9jjlDZna2kFbzUaeBJgF6KERicDiL+CP8MMxIOzGb3UOaxPjKrJ3RVf5OK+VTrHH"
    "dmVU55PQWQHeO7SbGbKBP7YKa3JM+qX4UNQfrjnhTlV4uc6UsV5ZezhFmMhdOANMOr8TP3c7vQnB1qDvEBAZKQDZcF4wkL0hh18H"
    "UXW6Ggc1Yo84qEXmpGtYSSSwPKFM0o9vttLuQxgIK3tRafCU0eJP9cVUZydIPkptKqBmaBoKTkhHnkd6f65NCN9kTnPDLUhX9pTT"
    "Z/Gep1p15LZqSXNTaW80yToVDnA1Fj8XrH6xSaefGuIZQQyDAKI50mKE8UvlqjToQdHu1J7FGEFSEuEwYU+GVL5eJKBA6vG3/LR0"
    "GO2hYa9pLphGqI7lt+/HNqVCse99TNdSnSaMpFU7p6Y9aoT6QZRqiJMMBXpCkF8oSv2iE95GN863VRQ3bIZtwgf1JE1tExpqg+ip"
    "jg6e6ujYqSACq6MDsDo6/upDGilF1mbXqts4Z6pba0tunDMTbq6T9yaRVEP9KTZxraaTMs4kN49OyrFkeSiZ1l6M2pRhl1kkkUT2"
    "bC+ZmwYe1iYyz7jeIG/hgptM2QnDAV2XkpJ9U6YEJPFroIXoVK6dklwoQfVRntriAu+Uk7Qo8E+ZnnM/fS3mUDftV42Tyuu2jf/s"
    "PsdVnnLEWaCVs8ut2ULFXNfO9U3pZJyozIWVSIUVZsIy2WYk2Qz2imMvydAGA8g3up4cQmTwMy9Rrnikw0NMnGyeP+o6dJxwKcDn"
    "1AyjHzyMHb72VK5R33b8I54YgXRDiiFelMxv46ReCtI/aS9VIr1Ntuf/tOfaQCjGJXvqw7FZEi8pRFx2+HjzgN2FKKK+9jmiW9Tf"
    "rec5ly+5fBPcjs3seVOAK5S0nb3KiSxBGpxr8JaVli5nwQ1oB8M7NSGhJ2Cryk4HLbYr7gX8OgAegdoM4PnjBuOHi7bB8YCaPdhO"
    "4qtuY0IjYDK32TOkBRak8VBIM8V9QKCkTLsWaNe35gxrz/iOcA4VoAxt53jQzv7f/yfrtrMRA1i8tAmeH8mTTBAi3V9MJCKOAxts"
    "TDfSFKsfE3WO65TFFOXiVAaeBo80igWeS4o7JNHExXoIFscAdXzqqLLlS8YECaJJB12bHWM6iZ2WfJG6wfORaWOPkXUlglVIhlg2"
    "ZyYzI1H1gFQalxMbSYktx7xzPnNzmit5XOkqhWNrL+dj6isW1Fp3PDoyGoz+pJxnaigGVwz+Jpei+P3600JGCh+8XDMK5aa/s/Xo"
    "uNsYkqOJF8GghhsIq5QObmVveWRh3HLRNNQv8k1xjSfZDaU+IQ16vcjer0nslrkxnkWtMjiZGUXDWBIrZJCywKzWYXtAyo8/SPnx"
    "TTr2A73yXD6ZWIqP6dTzLsIgroDxBSA/wcfGoI+35PQjTIHj+JGxZig8FAVyKRcGPOQmNTlBXNTleDm0oax3PJK0UtbYeLksLtYT"
    "WhomPmC85DDYhkVwTQqlGxbb/sAEAwsL6Xj1HYFynbNfXfup1MrCz+vpebFsjcvv4QcpOBGVh7OVz/6RkvpIfU+9xMTZM2ai6skR"
    "L5eb2fIXsmnh2fsQIpsEN3DyF+O+RQ+TfQ+1vonTEcGmYFm52ch05RmZrmK/rWV4tv7a1GnG1rMbdzR5XCSyuS97r9mcRUIVFa2x"
    "IKTZeaFaqUZgjHziua3qDcbK3bOdvVBNFIa7LdkRSEaCyXxw1ZThHq9Kt1GIFJajUqlnGRXplzYy2mx9gNJhcyIwJu+Uo+LG2QWX"
    "CNTRXscSB4Y0wcBH1UZDa11yLDmmFW/fKa/GQIgaJjnZ8ohVoxXkXsIt6o7E8g4P32sS61utlhH7lAQDguNQaEWMtGNHVk9cY/Ve"
    "/8fYNU/z5QpCX1RxZGh98eR9+hWqalHkajO7HKeSRflaIl5x1D3BH6p6+sNlm42wVmCdHSIHBtllSLiIgkiXpBPx681HXo5xg9lk"
    "IxYYEM08UQ/kzkDQtnfdzE5R5eX4LK/2wIihZkDq9VGfNWNZ6H3WpOnXmUjUa9Uf2aYYrFQ3qKfmpZ2md0KDAKOBonzpRjErV6Lr"
    "Ldq+OuJSZJHIwchQLcjT3D7JRusloUlhi7PcAZjvSl7HupClN02qkMtrpHkSNvhOMzsG13tXKZEhy3sw4MtrPeL8l28YWJgMOAuT"
    "AWdRlQGHUjbyOUVWgQVlMl84VgGZMgkF/m5ZH9sxWpBmc5SZWpvZiD5geO2Xx4nOir/NMbow273GudHla1ymo1KJUcJtvbBMyaNr"
    "w5QsME2523HugkW/jtUIzZG9EOxeuQRC3vEbLCU8V5tvm3BKkWkiiV8lLYqME4WaAkWX5mnRYRWz6KYNFIRjwIPW7uD7Bol5zFPX"
    "C0avFFw/lrIo8ERIVle062WR1BZpb+GxaKgPsdF8MsFebPhlXUI4lG4Emdv8E4bOPFiilSxaQKIk8UNzeiRs0ewMS3qyhkJBz2vh"
    "WzE12lF5kFoczhpdEH3I6QL+x+GCton79MdwYcig1TVmg07mZlhwQdyvXy7BUly46ZgTtJ7kRuRVU7I1R+2FvAhKNufgd+cwK5rt"
    "k5T5qrwcE/+1M0nI5fiQHJegTnNfvku/2rPpUI1sIH+g1zNOI7CwPZH36TpPUGVwFTTpNX68U/DKlbsYgA3O2fGyGLA5ZCYZBVkN"
    "KwFSnPggzqbjYdGupbLnq4/AHGkdsptNXWpmeIqUBISx52h+/ab+UoicKB12IMxQGdVMcpYmj61dWTXfE9jNznFe6z/dlZGP1Jsb"
    "u9Iul067XQvD52743Z8rO20qJJa+ro3ijyA+qie/V4IuPlyJLMGnm1LG3j6Yl1SuKdZwdo4qMQYXQ1bny7EExDC1XTspUO24+wjn"
    "gn9U9x0HEbocoAuE4VZup87ViaWWTyf+cqFScN2S0lu/QawCEhI24DP1INL1+Xd3mktN3Y1fvDLkZytDiLaySexWuxr2fBemvtJf"
    "twqCkFUvh2G1dhKm9CuZflc204BMphxD59f1MY5S6RPNPgb5G/q75x3LQWIxFvvanJP1OTky26nDo+A79Mfj7PiR/IlF1bZSNvQ+"
    "PXUbDRQQn/mvPwK03vm2LQL3SPK86TRvIEo4cdqgHvXFazneFnSyFt5rGvqx+/SCxCv9XF2SCg7uNjW+8rPT+lY9qOuvXdl9aqF5"
    "a/i6OKImWKH+4rQ7c271NMOAKAkSZqpF/u/GPbM53mvajbIpkW9qQIXWm07b6nwJFR719aIXGvqa2u5Fv92DomnrYkYWkW90XKQ4"
    "YRvY5omOzUPjflVKgWDzd/2vjfHsNUHHplulFEx36j/nF79PQVUTxX/dNZ1hRjHg4DBZy/U2QSgSfgUHk35jxrRpYLAoTxYWvWer"
    "Nsy3nq3lQZKWRezc5SucjoeYV6QlHJ2S3hD46yO/b5R4uYbuxfHCqg4FqAwfmlfRv9ivROn7TumkzJgihHHfuPXemCSIcd649d5Y"
    "mcR0OOTEpUc8T4ZDTmp6xDMm8NeqwlQk6Y8VTCxlMTUIGTUD6hJ+oUbi5Zbpx0LgkE8ec7FDuehMtwybWac4epRrkm9sE40H7XgT"
    "q3szz62GOV5zLxGhvXyI/HuXn9QicN0KKn0ENae6azLNArM9q4pYLwt0Mgk0f7lM0vG6tBc1srjhu7gt3YXvU5XpAu8p1rPrVl3L"
    "3JF7QW+QuraewcfRk/2Mh/nO34siIFapNlpiIfwOky5oLPGmds4YXgEcwcF4MOdRFeWXM+OYbqPUwOSNJtlIc2x8rPSoPzfk4Jb/"
    "ODpH73qtVNvi84CmrUM8bcdkLLF7uUSk8APAh3RTuhC7k9ibZ+zIGun8o8Tckz+NdJge+WuabOJdhQ6K/vmkUN+OwCCyCiDK/44D"
    "djLsbFQrMHF8aLSyX+AiV7NoudChc5yWpNPNBtPc92FoDxvzqzlnOFQqnLNsMD6n43hEnraefoiSwduqOg9V9cKVqqYF+UDmSvW+"
    "LJb+oXxJnFb2fPGPXgu+BNZLlRVTFqYy7FCn+l91GBx15A9POfaTyVYhe/Zig4RHGbv3zm0Ibfk7mG494tjBfEnpmlbzeQyJH44h"
    "E4Eclz6vlDRGEkEPiDx/tmF9Y/Ooi73UYTd6fWld1ki1xSwZf1frSMdT7Pu2XvFnGQwwHRM3igAflNPxPZ6Qqb1Xs6E4OymunswF"
    "zex1hco5CLOYbQ+gpil3lbnLBkgP8YbiIJb6r4HkLjsyN55ytW8q5HI5uVikMmQ2gwFhsSUkxbtssa+UsKCiUt8p3uHkCvzD8cIM"
    "xsvBJM4Adn4h5nQlqkVMWBjS/ky9b13WKuBLAP3fiES2BGL/TYoqazDgYrQIBgMuVi0l+XIQzr/BoJkJ+5/umyRKjf2MJBQ9Jc9j"
    "1QkjHxfqvVZbriDsIt1Q7WEUlq1UwwsXzX4F4U91p2ekucrz+hzw5xfWaMM2NmmcP+5VuKHpvITBle1dMvyJwYY47tt61LXAVqzb"
    "Q2UfJyJ+D2kPgagi3SnRooftsD1Rc/gQkcOn7HnAEPpw7S7VQUCDvhDVzBMk5apLLwVBLUpjP5v1l2QTt3BsA64ui5XGa8dM0qpv"
    "XOXBqAbB9wBUfj973SIoTZM/mmLX1Wb0mkKvEZ/4tQM7j9O18MHJZCZiVvewwzDBk5v3HKfqpFBnKBTjMBcc9ZmLocH/dGIWDWyP"
    "P3RcvsYIPFHNBQP023A0M2RMZI1R1gXxWOoFIUGfxGxttcSnCK8i7IBMNvWI+4Tpp3Y395lge4mXBe/ygeVw9nOYZzuyM44pUBHs"
    "duPBVSJV6N9/q7tq63TuXKOf0p0fT+h//FmnV+0zow7U7pXYDHlfvMvj6aliVYZD844n2f3742HXv28FPJPl7pE6fzRCyD17TgSZ"
    "dTFn405Yz3mxm9OZ1V8xLuwck1PVxItVdS/BlkwoDEsDKVPu2DiJtZJXadMlN37Rv4oJEveqd19AxaMWjLUvdZ3XULedbpTIs+FM"
    "5JAUyeFnJEXK8b5m+zK98j5drmZhBH50oztlU0FYu4HCx1OZlDcohTwb6Sfs0Lwe5OdTM38/UKcizr+akdnMfjI3bVLTf1M5/8M1"
    "wAFtel5vapgyHcWaV8tGL5dNer1gB3p0+CeZ9gD72U3wV3qaZy2T48fE5IYOSlNGpIVQC7Ulw8S2f7ncGXWUYrmQ5Fbt+/NZkOlW"
    "FWygP5ZLMiuqAgQU5lDIQ7Pbcjc/d7PCvW5JKs4mQbtY3xWMsjAGmIy30InD9LBQXHnRM6tC4psvdO9gedCJkKe65kK9LkAEXSQ2"
    "WCp2xOfQY3X0oTFqL1qZVuoLycS8UxADeLKKPXdjp7MTJKWj0F63eMN0BQP9ZrqT6KC9sWmGX3Mrpx7spOm8QQ69so5AJhOn5pmk"
    "R+/7m1swZ1H+G2/C8lPBtah1ZNaUBsIn29U5jtZyOTWqbE5xTH3U6oM+bA+l5v5d3DTYj73sNjPHdKdZD6zBDlfy/YSdbGlec6Rz"
    "rbXNWL6scb5+M6TeTfHpBtY37vq44Mc9tLJB/Gu3OvpVr3zI34mZXRsJaxrs7Iw1IbFdHRDbwFGqkUPZA4KvdgBffc1OWZuCm34m"
    "mtVwxB+GiQtousdIXAidxTCP/bk8lU1YLY2DeRvdjXcVN8J1Xxyt4brsL156MEUlgB++4LmpZBECyepjqi7Xldo7J1StpehZJ7PY"
    "02NuRO8D88UwSHF28ORXU8IFTiNpUyX5KA//y1Vr6jYZmiyqjJoCr0mvhQb27BnCgb6O+Wng8teFhcbnGabKn3KjvJgPIXSJoXpj"
    "1756mAB63wTX9aOJW5HanTgMqSW8ICyhWT/WteVzIeY+xSfQXzLlkC7ErAF4ceyQoFhixgf+UVdIT/FFR2HHzK4BmSoBr/BDj2Vq"
    "zHG1Oo2ADh8TG4gTeguHhz6BF/2VOo9pmbJCAdCBRJCUlc1XEyu0UMQGCidqOhGuzK5Qqii3e4346hKfS03Z98XVkdgUfZ06Hr9Y"
    "YHUYEvy6JX+bT+iXLIRgTsu9ylR3TOUrsTk2JCd6n2t50KkV+Ve1292ZQrwoEtN5rOOre4FJJdAGVS2//M97yZ7l7FhPMkdeTExt"
    "Mi/odFcIy1O/W/Qj16aHDxkvDrqqg9tOxbGcCIlmj7gXBe1CZ5K4mw/0siZ5AHrZXW6Wn2mcW2aiX2Fst5c4SHiXazPrx5SfqvF6"
    "Pi+R8YKYo28IZ70Eg6papi/6y/OCM/GpX0CJZMNi1Yfbx0QVeR6vHbgSTbTSjKPDTLySiZyyAVPjVtFiY0HLj4F5TX1MZjhEqLQf"
    "MEGz2vt7nBFLFBQOX2lmWr4nNkJVmGY1fvzpYTOTHabdOqZarqjQw6ae8PzT65WyGMDCMbiEowZ706g/nlFc0JJsdkvPykeGkBRP"
    "gP9J3eCbjr1vOva/yf+k9p+cT3pw4Bc1M7sOdWjlSSK4w7ppKgmUHKeO49EJg3nJudLSqyeBm1lGmJluVeXdPPLXqsJq9i+7/IZn"
    "+N2zVQafxpF1rp9E/E0I/KOBgJe9DRDS99KZTSsQ2r/1zZi1hm7/OkYYoUcUp729L2S6Bzykv1AKRRPQMFVq+xppZXSgqBcJOCzK"
    "8cUsa4jJTh0h/5Y7GFni274Zl1zVvTiA8J6Bw8obOREl/tSRiQHx3Xj4C7rnLvkMW+OSfYfcDrIBWKQDRxCoLYTvMlJaTcn2g29z"
    "4pPCxoPlaTYtPMWxePapTvqpB6kQwFMn6uWMZRlq7zM3TKkXECwYcy9FAErM0ILDajhkaJHiX/LCw13AeB0LUymUA0qupsCYuARW"
    "U8nZztFiAphzQEXk2Lm7rHgVpnBrPov52ZYtThalS9DkTRXDCsp5jXix2jq6HPd7ei3HmRCsBYrY6l0sIV1QuqHqBOAI6f/Varp7"
    "V16aCuioG6HE6MRdzWfu363DgxUtvn/qqrxqCNz9gQK2nCmEkH48fdt+pu1Pxi7qcXkhdzqXklh7+RHbInGLWlsdQJYcbWdFjrAK"
    "aR4lmjSn1vAYjYQFvpmNhOc9pz9tM0fVzXQkHucRS42Srl//CgSi6vKA0rGs5EaV+gkZ/Jhg0XElSNxIOLSHq019PPCC623ob5/i"
    "VOHJ1FFvku1A14tsZisdsa7pE71sByYCdE1gIic8NWdFk8SqnkSQT8YUEbtUstx86u/5ahtfE4jknAOkvJmLzU/daC14a9ZTWF25"
    "zhntnCx8PyocRCavZzpS1KtBx56faaWHGueOxl/U52TFZjwsAKGhtIum12/mTheTUHauTkhODqlzWs6KrQOvWs0pZSbTOcijImnp"
    "3Melz/TxVel0tTO0Mox9zW2AAYQwiOkWQJ765W8SGG2CJysPm0B44aTW7pNSm1xQG4S5wDZIpwo6FM6NVBLualrNlI0NlfP7uO48"
    "0C+96r7X0tbeAdWz7C6NLP2iNM30IsydJs+X6HWCsV4Vv6Dx3gnn4l/VJ+t7ABCp8lYOSzQ59aQUcGcdqDmIhYNjqXUEKsWUld4E"
    "5HW5EoaJnswitW84EeGYws5WMVVy+4XSL4jYerZzl7JDDTEA4boGO9jKpjrrifsUrfmAVKC4+YuguRPdAKwbjYPXrU8lrC/9AGew"
    "9Z7QPeZl7fmQqUlBxZoirzVp/ffovzLMTU1N0dMyXao1x4RVaPgzGeAESnHlDraWPL+WKUOble4DxNmD098T68nqadrdkubE/DJI"
    "M+OilPXSjQD6g/l0OuYY6XnZ5bM+AsExylEfe+V8WjQaaypl8mXlWn06+XJJOM0rHRKctUeCsw5IcNLcPvxlbP1wjnJm9wmP8yqW"
    "H/wf9WqQCqXrR0Y7g0Oj5zEPJ4nEXOGER4OPfS0V+GG3dJR627skrTIozCUzWlRTXznvPu8SLwNmOIcgK8WW9ett6xqctOq/akpu"
    "6WTdtRZJcrMFpXs0uyJt6dhJZ8NGY7HgfZR7js6NhX/kRuKkqg4JI4AARhIt2yuniy5vu2f8nipBPWQsqj31sgamAaDLNhGZVxNE"
    "pzzuY029gtM8Tntlwofu+JmUxQoDAQ1sS5Ty2WfkigYneVDFiqB0SEIw5eiZWn3wtdVSnMNNdcgb/4ZQI7uSkg2geM3mlDd1bxq+"
    "9lGYutWOoPyaxF3vRkdukDQ+fLO3ijdVVbwJ9SlnAqumqe1Y1f6MJ3HPzOXoU53J3A0m8+3mqsvZRXFSHn3LeCYyHgvHek6zG36M"
    "E7aG00qwTefrlWS761PsoBjlmiZK7RzwxYZrECwyj9RKotRslj6wxxQmKg5u01b2ej6/EgYaNb0LSz8WyJ7uKjmJWMi0WiH2JZFN"
    "3DR94pph25RqLiAR+ALDalRJUkUZlqdzl15GuMsu+7OUajTNGtLvs6F4eEg9me3ISGXC9mARwF4ncW4u2k8f1r9cueu1Io1ej+PI"
    "HYttWfM1Xl49J69Yt/7MryCqIq4KTrGGOmoyYhkR9xVEBtalVbPfEDUVkTu1HlieppMEfxW1gT5VPpIFJVEu3UEg35ohPJNE0PZT"
    "bJ+n7cL/HbH7Yh/9vazC3v9Xw92/OhB2/3mQe9VhEbq+BluP4jG4fu+gBI7V38skUF6V2weST8CpX9kQWwfD7EfQIuWZqj3ANsPF"
    "8y9wcxLc/EowoK++ALD5vwmU+PSU4GmU7ByRboQhdn7RS48o85/+BW2hEnf2TwUZbh4Gc44wxK++IID41X9B/LBG7pKtQwC6xzjF"
    "DmYyFkS/amQCqpuCnxpYWjNjDo8mU+04yLUvhVCNgWrMEMKb7FqoPzzQG7P+mBa5sLdPwrum4GloxT7EGjcgEC1uMyhsKFRKbB+C"
    "G4HoLPGjkLyONc1tmUTMPdVkLwSLI54VICkObAeAnMLvy+oNa0xEujFdBzjJcIshtE7Jwihpyg0YNjnbJik8u1IMqvgUJvAlvCcl"
    "GFcfGtfH5nvr8da6F6foI6OBk0rapupLbt6IDX8V4o9xcrzSiy6iGbArAnaLX0aGSyQgGwgOkld6+QII5T5ZHfHBJ8urTzlX/pDT"
    "wzk/2uasaOtDRGiONvU0R7eKcBFaNoyZ4KRp+2cRf3NW/46ImyAYPuYmYBrCxDZvlhO2oI3IdSzv1b+XmyssBrWf5LAKANrcan9K"
    "K2nCpI+aLHog/E3GQW9upr/s47/g/58B/6+F+xt4fyWc/7MA/J1Dzh+L3f9suH6YvyozGaxq8fUG6wwcN6OgfdR98hM05NzY0G6F"
    "bn64B92scypW5+uR7cCFDHcjzLCXy4sjI+h4ZLQzqBFxHFahm00GntsgTGugrc81rPV5DGklF87zPxae+sp93cfQJkY+nFei3g0u"
    "Pw+/V48os0CyChKqw1FkBkfWPRBDdgiKLII1aWtdFbCpHtoEP36MJfOhTB+kjEaTyXAcBBxLbFO3ATUN5zWApucJ/JI/U28JLJOu"
    "Sg8Z8dvqG40A4qJGNNrtIlTAnpFOg9j+LuMtTasbdKdYAkX4CSO5F5+2bzhDjqelAEGqYSAaBPKikIK10I8Y+JHRDh0CGa4crILz"
    "lMUhuE3SoAW0wcEk/DJLQRDEPGvemQIhVDi4X6VmsouoS0MLKM+entTilxixX6J+izoYeRBLck6rboU+SOEPRm5uIQ9NyBCEGFPo"
    "gRCaNMBJQEIW+WtGob/GnyAxKCE1eV2/5PfryeRoWZTzyZpIkyfz+ZXNusOhBUgEBKdcn/FGxKsizisn8c+sP9mVFBs1ZjIV4yqM"
    "cxQ5rnG/lvlyfDFWNWmisP45qPcfEk8YkuEU/aHHVkTdTKwk3GJbk2l6PxtM1qXkU3GYYSpcnjY19MpNkeQFrjG2kVV7+Xs+nuSt"
    "7KX4ujSUyvs2694b2zgUSqXqkF8I6Qt9EsYSKK5xAN57qQP1B5fjheuNfIlV/rJFvaT+siAmyzlNBW7GQzYGvGxdgrdtdZADc5SY"
    "KhhkCi1NJ6Oq8GSW2x/VJ+h2fAMFpdzxJW6PunZ5kqAJokkhw7egfEtIroLfYTbH/mq8wY7Lusc3DiUqXv413hc162pUnaabmHW/"
    "kXpz5AiidDD8mq/Vo2FlhKXVKWy6rTjfPebcZ3pzUUetN3d/FQcnMTI+Doz6k6xf7maDPa7ZC7hmrT8W1jtxx1r/a+ztGox9h+7F"
    "AMdneHEZO27H2gK0NH+pa9oWtByz09YabdQVccCOPb+se/k2flmMOCYxjbyeKqGHLUqM7n0pJqaankdcF6bZrq78kieyLR+9zUuU"
    "LgvOJaE1r7zvvDJ4iJek95R+8f3Ui0UsuPFHrCH51xE0fDUC7v4yKCDp2KVAOLwjpI79lhCU8Mt+WzkYnLQeVFCjG16Zkp+eLl0G"
    "i9WEUlG0+BPZ/XgPbWwpNT2Sz6NXUh8JdX6gyq6KH9RWpL+xqVPLq6+8wZci2EJJN88ni8s+1NSXLf0Lx8ewv1JXX7b4ryaRW/bU"
    "t/rCwOgCSx1KYcN9ATU80bTvYRVG3O5srESVRIEZtifqotFlwp/9I9FQBvmuZhi4qb7x/WTeXz164N7aVdxKdJ06VLoJgkhUU3hv"
    "8F4+WVfcSrqpR0L4P4J1WH2m+sPzT4+E8X8EO/LoBn9UOqbRWzAQj7A3jNS+N97qidYYba095Gqkbu30hGuMdu6tJL3MNqvgieaF"
    "McYOqtYo1ubFLqtgsZay2FhxtqEsYoy1SfsiMGljfE/JbXihxF35077KADfUkMo9vMxUnwZ28PcAwff9KWATV0o3/MH+Imt+M3vh"
    "XekGFqJCtwVcAz+Q7/coe4FNoYHsbj+o/73gHKJqLnBRpdD8+79L9jfV09/+iZ4kyrwOXvMi0AUw8/hJ24xjYinng+HC4y+/iNPD"
    "XYCUtOPnIPCVfk1CSP6qGZg9yukcfiMlRMLPdJxt1f9EklEn7+xiohO1n0/6Q6THVP/NE5mG3/7h85/yDYmTtYIK5LN4bdP29C1K"
    "jzRH2W7Hyw9EZScJx8HWOIJ2xhG0JUfQ6Eau4u8aV1DJTt3TnVnj2+3ZSTYIbQ6hNvj21N0VzshCorSPqokhwh+7HgTS4xgreSWy"
    "lZJXHpknTz6JibUSDcagE/XPY3UKqH/rwF1oauMqP4A5VZI1tm+B49IwLSxHnxr1La54xKh84dakqHuEtr8Dyemn0ZZ+AkUodBKX"
    "HxRpYpgoJE0NKgI8U3M6cLKu5GjgXk8yYuokmEmRIEaRDSIUGf94kcCUWdfImzr16wE0hlGe3ucINYYZ3dZTup22q+IbNErsLnqi"
    "ccVZS3mat3OeyHUwMAcENjgUBKYe+UPRXyPPCTn658Z/Jf33I8eBP7q8Hd7L+PJH+3BcpxtnJuxHcdEk2eSfyvSIt8G+OPgDYFqL"
    "Ef2nCqnVeRhRKR4IDFKSDVnajtjAVkWtyMCaJ8hOIDZ6RPv8xOQijCQ/zk9qXtKgGoplj01kfQp5UDNqRjxpYwphJWK3Yprvo3YU"
    "kzP2t/XZl6N45IwAt0S5fSrPY/wx+BZN/sggK4f40fP0WlE02oQGW5HsdoezvA22GjMHkXGwM5i5UZrWUZUP0WvqoduSOjqgjhpM"
    "Rz2gg7KDkQkGO+Q5GVegnZ+T0QDaNJkK2l8ABnLQFrwPCDLYBjiQwa4CBoLZQhlXzmFi4W9cb0/09af4xFy+01zHnnsOiwv3xHpn"
    "rj9FT+TSHevdP/3xUL1v3+ZIUPPnQA7MPRSYpF1vzjRy5gvxYI4iEsyqvefvRYCpNO269Du8OD24TBpEU42h4dby2YKSuv3VxIFp"
    "QriejgbF3nckVOLs2jHU4w+yabzrMESn3bQoHfvzLQg7qzXgXZiNDMvqiEVb5BTzU5CNxHqDNXbfKZRSiW1ARZh+DCvdvmLr5xwb"
    "iTEJy/6+Uyj1CneluDrwvpVC8hNrEfUoSDQfnvVuFVy15sA5ZGvldGW0AW3DbXMn2yaprKRpfC3doWrXjfLhjQkZjjANVLruO1Fv"
    "1fYACWSjNazcTrHq8ijOeR1zMwUhax6CpwfBC3HMNoSFVHWvmvgUG80QS15dsWSwf4MicJpGpWlqR7U9SMdWdRBxjxGme+a2j6U7"
    "ybvOe1UOxjtyzPLijelqORSW6VG8iHATcoisTzeuM9bzwcYZBcglC/K0RR+MDZOdJY4FNaETsujndvQdCUTuaLYLQ+lJHYaorVvt"
    "ufT4cR3sJZ1IkxhBASvD25bFcD0oGo1SrRsSHku1MqYQIJsZ+Vs8bELNI7vkI2c6QefzJn0+vB2cmMv0ArODGs7AW/WBYR20U42r"
    "I2xXPau8uvfjys3/WZHGk1J8JnKDJiYcpwrVZMLkG//KTzGdjCweTfqr5ISRxiWSQXulyHrqpmFU85RMrm4WxpPks2FSUL/3g6Sg"
    "b52soF2yuaQrtak/N44haWOSferjgeIU9S728GEizWcQEzGMo1vrT1nH/THY6QScb/PqE9c6MqG7eOXTJ2P18eu+e+u9u+Iodt69"
    "9d5ddSoHaUBZKzBpQFknODQNqGu8faqH22QDPa7PBmof1jlBh1ubChQp6dIZQIn3+rAAjHq5I0rS6KQD/dSAg4MSg4ZBO8n0oNW5"
    "QR3VkxZifayOG6pz3h/ui9D5NNPfP0WITmzi4/4J5LBDMpLeVtmzkS+OFHuY9leh51U1vkY+q894VjHno8Sk6aykh60AJhwq+hOR"
    "u4Sll0PtGHrHB97fCs2Iw5pZA24Gk2vTqa6L6+Mp8f/h/OMjFXx3DGTLGoZrdj5zGU/KPLncnpdBEtWkXVPcM1gt+1cwfYGJaVIv"
    "IBELB9NzSnhTYt/uhhc64P2NOtixz4F1Dg09YyMdH4p08uXk6xFG2Ydu/rKoPluJI39tjPylqqUVnmvTkOzBDdwwiz3XdiLsyiKt"
    "2S50Nmm12TeF6/ZBbJmifnQ7CzsSGWUDh2jeSGG/RazhbWxZ7Ak2kMiSP0RareNkf656zbXyJo3Fgz7xDH5wideb2aCYTMpeZHSm"
    "LYIstUE0i+xBpptqKd9NgAzeHddCSoep40VYyQuvlheJamIXNfTcX8hRuGBP4d27iyi0JgqsSbO+n+wL3OGXUahOLp5CvvXCu/ci"
    "3x+h0xXfG8qXXZ8VmwocuwWO3QIReR7UyO5nxvk4VR1/ZlVqf/0t0GENjrjB3NpKnafkvzdI6MTEaDmDt8tiCQbS8k6gzRARpHAx"
    "IU3edEEUakogmas/llBqBIXd6bbbQgJJYOxiNl9fXDY9OjWkx1CribKLuLk2AadjSln6GUKJCdjb8rKpy4c9nwQWN1dwqQmbch6/"
    "T+FRR4i9uZ91w5GRgm9XS6h1CQc0CetOdd84/ixhevxJ7RfIBqM6KM+DrPCqB3+eV3/CoaFfsk3R8Lyhk4sr/rfwA54E9kkGNK7U"
    "ZP8CcO57TX7t/ftNp6V0sKQd87cNVCNE898xUI17A5/66aFL2BQ4Wk2W9Z7QNfNEZQwTl3yR2/pqijq06d3b8qa7dbyQSo73VvIi"
    "qOXQ6DaKPNAztnLII/bmiqHXe4wkrJtgS9lJigW2A57vokiKLxPu9sVmjY1500N9QBQcn2SfxN8eTC8+8g6rqXrQwxg4IlHuOuTd"
    "0uB9tN1RsWrCbpeyuysUz/J4mq3bdZD6fa9ZonWvQiY+4oojVzRgCGQBdg9GTLHx7MgkkmH6ZXOUwnCM03E9GxTLVX88693xvHIU"
    "TEcUoVR8yhLkHMbu9eBqp1/EdCRqYQmRsnplfifEgq6WfaIifxIcAk+zTgxQteTVXcte3a2jr+5a/uquJbBupPrzvm1Nnq4qjmvE"
    "AZogaO66zMzdmJrZrw/aW7dtiJq7cdCj23qfkbnrRkAayesdZJ53PAzqxl87ELP+xwevhz/+NZDLMPyhs4Ji5AJXR08oc8gEjQan"
    "1tIxraVju5aOZZEcR2vp2F1LbrH7UbHUWjp219JxxVo6DtfScXItHbtr6ThaS3b6Hdvpd1w3/Y7t9DsOp9/x7abfce30a2F43pXs"
    "3P3AR8q7+eydEXt6QWtFk3hn5PZEm8IZe1wxY4+TM/Y4PWOPq2J2P6TQmtPxqruH+juQujze6xTlt60d21NSdwok3AtD9U0Kcs6P"
    "0hl00UQh/LrAL5rI7ZzB/al34nmZsPxYMUOaMI/Z/1RVOuDEAT6Af2CNR+JU00mFJTn2BT+Vgn3dpVfvQWNeBESkHu+EpSS9qKAk"
    "9TgpnOKI0NBMoReDlN3rYqDtqhdL89fABL5dLE3gm+mQ9NBm3MUsD4b98PGLBWDTjJDJ8MG2yQ29vjgw9LqW+t0dtDra9yyKo4x5"
    "373tIhFkbewaZP91xaYojs3Wk4ysr4it72ru6W4lfXySX5wP0U9hfw8ItPcwwFvFrY4A3uAaK0jgu3uYtcOJ+LG6c82efqtuPs41"
    "NjjR1XnyzEhPB3cgjvVAHH/uQNB5jfO9melT/qCBOK4ciGN/IGinNENxTK+hoTi+fRd8PJiEAAaNm/4EFiglRF0IbQAyE0He5iRD"
    "2nE/Ue9vUrD+nE0VhPq641H+OSgSLyUJpLCJ5TLXBzKsVufFbs6KZJDeSJ23EyWe22R5XBXzkfcRZ0N0gIbd3IH0jode8pbzyVwp"
    "aDpdwXA8GqkqZ6vJ7sRr5LIwGQ1WVlp0GNv5RXkrzOJXk7yvyTbAFEVCSYl5KRpBzTAci9P/87+bGXzD9jIbAPt+2iloRrYyHjMq"
    "MOf8Cxi/huo6VmX6OuUMwSe4KnESGcZ3n+OeeMExLWRW8DdKLt5iVxILDX6QoVFbPhsE+jFICz+jCtnInRwewpAAAhIy6c2XA9gq"
    "/qJemh/EiYDmaQoJd94maQ/6UHRO+ywPEIJTfT8f9/TrLHzgz2x/F626y8kN+5f49z5+d+Q33LH/mSw7WAaFBz5MRKRypfEEpvI5"
    "8aprN3f8KcPhrxTBBquBOnEXJYuWYgZBfbQJwYLDvyDwwdiJIC6+AqHvOtfn+bqnPrexAAPmpqe+hv/kU77ES5jJ6SRO2Lfi2J8V"
    "mFex1as/YWmi7W1enq5I/OtPxptC/Q2Rgxov96jv1NirP+ltKHKCrw/kAVz3fKz7qRX0iwrJ7aYpFfAvCkSv0fQNkYVlOp790F9Q"
    "pOtDg/51UpPyjCXlBV0r/oU3+s8x7NZqwdAPo5WQizStTVg3V4jFASEsXgVVFztx1iDrPmbyfEkrlNamBVH1qNjby/GIhkmVcuuS"
    "hHNYMXpbO/FzJIxYlzI7kXQF5W0J2nvDfSCceua1zeyqKNSBid2CdBZ7/LpJX3ER+WQ5A27GztpmtupfmAi2AYX7f/hYlYkATLVI"
    "DP8EJVvMvgu3QEt1+0V/YW/JR6h7/NdJ2vt2Q/ruWn0AO5ONZ3FOv09NOtN5CzSPayzbszySMdg9t1P/5AJOaaNKrmorZZKZUzbP"
    "aY2zI9PxdUvr0LTj3G3SvLURb/d9OwCJjCySsNZHedG2j/NDnV04rM2mzxPNg0us5gulKeyUpL8yaQrpwM/QxqUXOW02irXEBKme"
    "oA47toks1lC06Z4LjgPQpQXqTK/kfc7O6O4AaDHBZ1TPHrVb3yIO89uzdFAtoVOIOhqdhAe/Dn2kYdZjpdiunZ1/Y3Z2EHvKCeBc"
    "r7BNE1LbpkZe1mQUoiVQWwYU3z655oGBYQusUa5XbbgYEmz7VyHZjBcIgTn+n7aUGhd04GINfKxaXo+4B/eEYlFqGTOf4kCog/nD"
    "Sa9aaPIwj/27W0f/3T3bT9Gt95Bb8nSHBKRcLdJLjfVOGseWcVZYomSbh3Hoc8exb738an9x/PvW2c8wv4eVjjp+FR30i6tKV5Ju"
    "kLd77Vr+gty6v1MB1JIZz546z9Q2k/Wi3VPtmdgv16toH3LGWk1WsV6V6cW8fwJzNinu5tXa9jPm9Aq7kJrGqvv4fKjsQa6FezCM"
    "1lXfsLdv0RIcg3n8dXNkXsE9Y1m5agoLqz6FDkoKrE7KqtpDIkYcqve5QWp47sHifk8N0b13JDzcyw2QxP8jlZVXXR7PRnPib1qu"
    "iz2AcDHSoMdC+/RH320PYaLGb09B3tDqSZJN522r9LxXKQ2NDqp8kN9ryuvhZhfpOfSwh9Fbj7OKoBQRDluox9fQhZIRy23RUT0p"
    "qkOHzsZFt+XPM10Py5U4BNFGTWDcZGkxj87zQCA00mIlXKVnk4P5dTV8tIojH/RFuuWeLIsBNHm6aMTdbHWjBJ886EAZ5H9D3+nv"
    "08IyvhDRLO5XEiiQcsdzxENVfkIlq6jvWpqkyeQTlMOHBXTP/wfRmaOaXU5FBtRwW6Zr1nCVOj9Q3XhCz+44ESzrwZy1laCXXCe5"
    "xPNQR9DGMMaPuANqvA9hP5AH4li+3JsCro0XX21NEdLs8hLhN8QayU7M1XzOSesogQM3s+/0yx3vsEb8Dan4jCKdz5w8yQaaAvcr"
    "jzLsvsjHbJJN+8gkTuxGBgfX3BImlhsUZYsSPOvubVLYj1tX2NU8bPLRMuXUF86KVuiync9+pTeQ5eZJdjccFaf/DxiWuvGw997x"
    "R72b8zvdJiS3Nj4AzNYvu5zXTNhL3C95JrpiD+p9KoVozSkZe6MWPlts16OL7Z7lNbFlMDvFbKM2M+e45OypGHJK96x0caUFe5nO"
    "I8lwUSZYS8yIkpWE1aHFGnDa03YSYbqD/k4TjzquYQ62eUJo2C2qTMCna/WSzQaB8JM/w0uyW6RhzouFdkcxg8oa4s71tX9xs0la"
    "hY2AsqajYEE4zkYw5DAV9qgZuYGF4pnNRj1zfV3xTBeghNYxPXIX9o/AVH0NixH1+OkCoJTrs5N9kYgLwui4b6qLUV5wFkTPvBMx"
    "6n4Wv7CvH3xwpq7HLtw91MdluIUXQWrjgxMb2+0gaagXkYZiWGghi0thwPnXW1DZnjxR78vphQGlgg5BIBMeloCY72StezY88w01"
    "4KIQ7mrNwCa1pGcharhRBNiL5ahR6/1OqBv5SYLJfbClKEAxPjWDrJQsu3Cq7zuBo4kI0CtZsWOb4E4Lyto8WDkG1jyqTYeJLQJF"
    "iaXO7JRzX7lgo9CfYVakgWAlDTGl/pDZEnroCm/kCvaBYfCK+rHzDIfHkV6FoTN2ys8xT2ZJ6fzW8vmnSOjdwyX0W8jot5XFbV/W"
    "i+PHTcPU3yQYSaKBrgxsar2NEFz7jo+J8Xdk0PAztLQTN4SkUOKPiD69Mst8QpKJ2vBMz9ZYdvk8aeQQ+8C/pAsjXeCFlWIERI0v"
    "Ji/8txAAapMKmEWwJ1uAe3z+7h65Y06pLfnE1ZfTqYlqCbNK0R8NJ9m2dw4zFYVkD+TzHOQK6kMfIqYw+1NbbUb9Mjtnra9fpgiy"
    "oNGZNADTpj3XSY9mEGZArvVVCSPEKifl21PnoMMFfmbs6SIMGMaApNXBFwvI0DUdD+mYA7CCTrGUSvR6qkGvr5vSJz1y7/HI/TRG"
    "NFDr24dN2l6W/ZJut7/1z8F/CRxW4PgpEjj0QHy+vCEwIXLF/LTPhTjN/ylEleN/ElFFRqFeUvlJ+2d/2iOi6NpuL6GEdX+MZ4oj"
    "mQSt1oJJ9Horl4TfeRuxJHz/Mz2l/yWV/Esq+f+xWULP+1sLIqLtk6uAEvqyDMFBX6rasjQEok0RTJqCp/ONAoAMECNdDyZiNh46"
    "pnqEwZaFlmnIRIw3H6n/zRc7L7Jn0i/L8WjMeYZWl+NS0tUsi8H8YjYuIRMJfA0kdBzUgzww6sYMp59n/F6vJoTHFAIqpxHEyjC3"
    "KD8l1+ADWhl6EqhBHARuXc6Z4IEhVwhDGBErGNlCl80Q8NfBfU/mAuwml6AK/a4YmGeSGmFXlkFJCEqg5vMlJYoYxLClRCb1BRKQ"
    "vkrEMXDMMGd0pT3/fHiINx8BuEo8OTMncLwJkZFxYp3OleQggu/Y+Fzfk9DvLBAZh7TH7CwMe0vuT+DoOR8S0Qhpzif6a6/rk7KK"
    "y/OcOX7MyaiOGHq+F+3ytxQw03Il9lyS49R7tEyp3kVDaMU9lj6vafzRDFXYhQYmGvdPL4peLOc3dTTmj0xsR54WMF+rRUH0PRWp"
    "lYzMG4Sb2DxLiJmqCDKxeZcSB/AAcSRvCPaz1H8NJI7kyNx4yhW/qeS8lwUjOZZ06Mpg4OVYci8flmPJhO9ymFZIEGbpwaDPLNHC"
    "k4zov9SP+/TDS0YBuiT1cVSMmLrUDypWk5IiINkiKq6BOuAQ87Z0UuFC49B5V7bptcwM4rB0URN/WdOEhm8KvPyGaYXSIhDCXtIi"
    "XDxHMoZ8nzRBj1hRfn+vri6XP/jbFqrQUD6leD5IjoVPhpWSI20GgD9+vCgrQO1AGAYoyQKge10SBPB48K39A1+fOsCGiVpZwpEZ"
    "HCmh1WqliYuYooYTCySzCmSWHOqqne+jGLs1tdgBmc0zamVVVgH/5CWOOqYdu5wv6rjvNtQCnQtmsyNOasoF07RkX/VcX0RDxhNI"
    "M5DJFDLUZDwLNSeZzEOi0rE8YfuZwWQKbZwZtO+xKkavW/N5CQ76cgcadFBolvMZnbIOOD/AYnH+AiXwCdP6eVcyAoVUvKw0qGJC"
    "/X5zgrL3/dkAbTZMugspTzUJZKSNPhglrSiVTiJ+HhQKEoqrevhoPGu6pTQgjL86JwbffeygOhGEmrEhAtZKqC+x7J49Yw5e9AH6"
    "t3EPT91r0nTP61I/qPerBW3sncvCkuKQ+N4Ta6Xkgno/J7GfBfypWnAL/A25YQrJP03FOfvVCd6gz3EIqE6V8tw+i4VKEdS6pEyq"
    "Ryp4C80OfD3mmXGN7IrXhixB/a6jk8ZWct09vR6f1W8kaitAUfUpJPyl9g46OdcQQCBk1S2pf+wukyQ7dLgOL5ls8NeQQFv+5kN+"
    "k3OeoR/27DiqGkTWbKj/OC3adfdzdxCdwkZNXLzgSul0jbyCXDZOPYIVlDpsw8wjD+xiguXgHqNOaxcT5uF0K1vVdNeNydirScTx"
    "nN278HC0eQU14YkwcQWeq8tckc5d8ct6dYumxpTi1WkiGvQ9gMSr1lrW84bzYXRz161IHKH53PW6s+tLGr4veUFNwgKRijjWXlIW"
    "6CEHoX9yyJmVkvZGl/w/8U7ds081RYILDTcvIstE+k0eo9DFnM+IXiLHgIDLNFez2IeI1cPGmvas+eQBfFjzUVVqF+Y0ZfcWe7HA"
    "jEkJCYhZzdCFaH72uD1V++3yYm8SLdY+JaNBrQTvJkX42aZBeMEU5+2DCfwrt9zbiZZRssHlhc42yH8l0g3Sja0pUkmy/IUOgc87"
    "BvSIOJeIaZmJlvHmIUmmF7DiXNSfDJmtTUTLyuYeJqVyhT+nUhXYdAXm6FLS0qPczJb0Q/sJa51cAz/rDqLZ5wpob7BuSUB7kAvP"
    "/s92+RNRPGzyDfOwTxDD5fPWav69WhnDBrLo7T2IPka6Fd71y/80+0yaPFpUOEfiTJ0eF2/XU15tu7eHHBskg6oPpucoi+UFxZed"
    "4Hn1e7Ke9uVCkgO7hndUK/AfJCLEYTztKXmeztSUDI9jMpLbEajRo3Qey+J5L4vlbhanv1/2B/7dgPIVt77bXvT4g79xi/LN33v4"
    "8uCGpl9a/kAtaz8gDWG/5dRnKr3LvRXwoLpUL8KE6tK5uFyo/jsTXmby/L1O5PQUY/l/YfTcg38Sl7QOVaz0hPSyISAfpHk90Ae5"
    "5j3wY4+dgRtdvKbR4aDenuQglUB/CsnrkSb3MbST8cjWe8hfN615uElydDMj3foeBSa/3uM3Ny+5veP8sFcG2Y8bfUkBSEEUat3d"
    "zCWYw4mDIa0YgRJEpKEKe5EUeWL2Ox76Rthv2kcff6p10kd9DZo0tfWlKuumKyOG1TDQ6S8aNvzq7U89k42GfIU2+wiLeGpSQc5r"
    "2jiVbKImiF8fxaSANkMVhXAotB6UUQt8HSYWupX9hcJaKCZFs+uin+/EkaHUhGMlmqqXa+8c1bxcl+hT9ph6S0M+ya9MfRTE0rKQ"
    "wBuE9aizBZEUHGNDoSamJRx6oVvQCuYJeo7JRdR7nIAxC7cqJOqpbMX5sC8LSNEcpp50CzJ91+XUWMB/7v+cJBdrB+xdAW3Xsl1B"
    "2xXwdS2X3ToB/GHa/aM1W0isNS5LbS93M5AsKf/XspuL+TxMDr9EcmC5H1nU3YoGtiI/dYlkLhnYimps7hui9pueGrP7WcoU8PN6"
    "el4sW+Pye3xqIXliNkhHus25HzYHHM3T7SGOywHJSLSHqgOkxVMGoylzp4EIhxgII9QbOl2BhEa8NkxzHB0RfomuP+XeM+HZT0y1"
    "QW2mdcRQ94DYmPQlsPTnCanR7FC6+nfrBScGpl/BRtVAFJ1qT39ZIgyqP9mV45Linpq84aiTcDAFJHFwKTs4qeKlrHq/tvMie79W"
    "e9JQuHfHS4Fj9ISSt24nSO7vei96op2CxH/I3Pam00QigMiqu9RQ+gWF8mRXIRkTGB6pyRwgVyMOeYCtpswbBm5F59IzLb9VIbfC"
    "CSPTBV+oxx6WsZoApj8K+tXUMVXpnDX/woJ9GSxY5nTzXQlmqwjAI44qNXWp+J9Z5z2ui77zHvhPfqBb6z1m0Y0iikngmBSbPgVR"
    "TudDtRwR0VtSLjM++kte4fOZhkmHlfmBupxigNCyJHjM4eZQQt9IyIOUCNAUprCK7HxOmC5qYPsgyVn5bZba3WjDsevvMVsSkjAg"
    "PVSGMUz1xC96+Czeu8qOUrcB1dHn/XfGCJo+2wMSjGkFET3IaSysSMsWVZq0mLGwEPSY7M4JKvyq1AA8W9kFKSx0RDpefOuugwVX"
    "fHgGJug4+B3WvT5obBlA2GSVU+2fqj1RUnCCurCBOLeewIeZw7oHJgvRAOhsvZmvJ0PV5yDHV9qUeoCBeQ1KO+5H3LsZNTl2upiM"
    "8qY9s23rVYfIB8N+RgPhEuzRUqD++4W7zUf0ufPPXVdygtzM0kTCRlIVxyP8jjP1Tyh8is0CfiieruOziCkD3n5aDbo5pxOAOOgS"
    "WJ6qrqcxbrwV3LCdVony+AZyw02Y4M6nZ1H34FqZCNXd+EBaffKj/HCgMqHk/I5/tHVabVct6fp3u87dkPdN7Zfwaajzg3nHGMl1"
    "xZkdpYvl12o5nk6L4fOb/k5dSmc4mcAYtiUHrOoKvyvrM9CHdk5VjZ9+3s8+n3LjDbb+dw8EJWekQ36tW2IXlLhzEAKtUj/jlJSV"
    "6hlnoOTbsMjUKWhbXVNaP9vqmrZSUwo2mMKwbRnKNNjltdg1Qa49wVQzyDUSzXnGaOSamBE0lBcYtr0gtpCryAewddrpI9Vg12qh"
    "aw9PkijNFzttRGLKgAqc5ZB94Xp/wsxIgCuahHjFTYFRiO01gVQktM0KMMiaVOI+2GIP1sJBWhwMtMBnVSAtLM6Ct6BqcaYCZ3F6"
    "2kGvqL3wSP+hXtuRf48q0kV+Af/b7Xxv1AUOBkNmcb0fTA4bNWugY/sTfXOWbhIJm6TC6tkW4zxqX0otjWAeNvMjH8iVoA8ZUPWY"
    "O6g8B/d59ytcIvTGpp7H1S4NcmdlT2TBNVg8Dk/nCxbt9Hp/6ux6hJdm11CHrNPOzkzk9i1pgkYZuIelX6/qYaclTBb2ZRqSHjpn"
    "cWywKqRyR6zeQIyeiFC9ScjUSYmEsmyoDd5v7EmtJPx7DeERmS0IwGAlyWKXDefISkMG+XFpayJzvhInQbns0XBcKvHQSenuROdi"
    "L8zupbin73GErYkd0U811kTVSigKWyXKqvZ0GCRhq+pnq/WI/FVS0cqhA4XFvEcyv1hoKuRWSuyySMmtbGcpaLvXMQ9JKfbX8fa/"
    "qiCrmu7KsvhZI87i9idJtD/Oao3jx548q1QJH/KEp+9n/kOulBsJspg6FDFUNSZJCfVXkjLvfCE5INwMl2z/BdI2gaL5lPM/Ov3D"
    "8/02CG7n7Ef/Vx1KAQ6no2E4nQoUTkeDcDpVGJzPPv0/+eyvPnj3HLt3qk9ZnupwaZDutPF0pw2RkGMiIA9cEjdzzpiZmrM4FJhR"
    "XS4zXq/dcwa70K2TylU5WgrUUx42SaDsI7R38AZJ/u1iOO7P3pn0D+942+6pqvTR+cyVx0dLlsZ7YlbuLxaTsYNSWBbT+aZIZDtt"
    "YN/GVHJdkpzxr18ydcS5GozC0j7BvLMUcyJiJoN4z7Q50zgRrHs2W6njSJCAcNGyzTOk82PP7p8X5H0cbyMdInI+Rmb0erdflQLs"
    "edrWZyeH+9S8eWO8aI67aboN0kEHIyIdvePjtcwab4oLtUwQPPof/eWiyN7O16vLngSQQmzi7M+UZdyVAWyGDRYd2BvuiA2wDntu"
    "JI0omCMBCEkIblVdzlsBqzJRAKPvAskgHD7+kCfOtFUdkJi3WJXfnvj8X+YR1XWddsWD1K2P/M3OrqWWrAOdNT498DidRnQ28fpM"
    "HeEjPYCkViQOf1oq2l2mJmzDO8XzOncTdxII9ryDP2ADf8KxezWnhTON/Zc7ZuYzPvTYyCw/Ejbm6OuW80WiE72+lj3mNuZjg+kg"
    "iC87Byy2Q3C/Gtohcdoa7iseEcdQezOzOWzAXu+kXPlW7TeXqvam9Tb3b/o7W6fAPu64bKYZp50hOVoSSAITMkMz1dqDyVb8GTrC"
    "nLssb2XPaTNzTdsUgNJfDS55vMsmLxgEmq2nC9iT1WpGKhwpO8V8mlsrde6YkfEuNn83M7W9UvIXfopwLHi9miM7tZkVg0KL+h2s"
    "3lyTdDrdhqePpX/Ux20p9r3Pny0IGVjE8Vq1PyDJh8Tfq4pUfwQKhwaU2yFsZY2XEsx+vsuKHfH06j2NYDgv+svzgh3ajhoED9h8"
    "ZnIKMcEt92FhME60RzZ1AuyJTu3DxLieAqMmRAdf9lA+1UBdKEDpckoL0GgrP63L1VtS4w7TV0j6KGidJFSX5XeHQ8ZfhUbmh5Vm"
    "5BUtSielzGyx9S+U4e/dH6A/PRa/WJ1FEXJ5aqcJa7tLjsC7upex+3In19SNbx6zKE6S+Dgpiau+0lJcA3/zXlmRILG0Zcuo6BYx"
    "hTtbYBcW2EU6SsG2yUhYCdH33xn0/Xc8w9RzWgFI6Si7HRmXIc4nXP5GYt+xmL5f99iaVjDA/7t65WKL8qxbpGT3rVEetqwy7CN6"
    "mNqJtjMm8zTeidbvlFYrqC10D9OJlZ2rveHqNrI+PY2JF4GPlDg4rkKA0IRVi1IUfYrup/JKQsRlfRzjb5ktUl9Kd6AZ/z12QVqS"
    "fNLy9msvGM+4O7nVhvdcNmANBWgA5AeZ/Wae7Yr+ssyT6AC1tGbFV2WNQN+jIB0S6oEa0v5Scw6tCGTKx9BbnCPOQRjAgtXmPVaF"
    "BeVAFNKMwxS4gc42Puovp+QgFXiwx2GO1uDQ/+XngJoa3dJ0eWY4x42YuGAKYSynR1aj8ccuSx0dUfjWuU6k1FcnnZJ1ObWaG7MU"
    "5isOwpeyhhFJiNzPC19yjG8iowefKVFLTsCSETQ8+SKAcVB33PHxIgMk3dP8vKZv1BxQ72eF7P9j702X27iyNdH/egpIERWFtECa"
    "gCQPpCWHJMqWomBL11TXkQ6DwU4MJCFiIhIcUApF9NPc3x39COdR7pPctb619pg7E6Asu+p0VEVVichh5573Gr8Po8AHbtKyF5rk"
    "fvpXt8nJ1lkl19ZY7H6KTHY/rbHZ/fRZRrvZ9NWyMMu4SQM8Tqu5gvbCu5I7ryphJzQw80ZwTsyJ9HXDO+ritBL4aeE1dUdY8EKY"
    "blL+WhyAdsh+zz5nkUdUDtogjkGrqL5ePlzNJeFDEG7Y0UVX2u4Ku7z0K0mF2pkpny6USrs5rmAXo1ZxdkE4lKVK81O22jvlTlDz"
    "I//zM6/Kgu0WXfZphCHtWgI/5ym63zFAD18yUatXEiBg7FYuX8d/MWCh91ov4iotxBd5/6zJU+u8ampF8pX8Zcw2KTJjt2xNENS5"
    "2I7PSMYFKZM9B3/0Tr+wrvagB4t2SQwrZzpzbfEBWAzSQhBvbI+9VSVLypqD3WRojstZK00/81STTt2Z8SjOVFEiTolvjXNoqbjg"
    "3JiFG+4eb7e5bLgre0I0Li7zxRI61p0EtokeFi6pFRU150omdhzL5mFD+XbjsmybOqXkGxx3bVvt7cbPOBLY0FPECG8llDdJt0Au"
    "CGSDziO//WEHbGep8FmuLq9TftqPu6TfTLBXE6f5KCu90D66RZymWcASvF7zfY2XTn2JWl6eU+vJZ23vq+9Qe2o2HiTCPTkykyle"
    "gKwvsaF+tzqTHqvxGvrG0yQ5ah4k3TfGG9hy02Pnu9L85W+kRm427bIYke452z0736U6HURVj8sRn4H2TbvEE80zYld/U6cK/Y1F"
    "8MQfZ6ShYpQZUoTzj2RcvYcBpY5bWvPg3jdZImq6BO1SwmLhb98T4erHxiG3vHOEn4cPjo6sfd67vaO3297tSadFKgzvcy0dDyHY"
    "9BHTBH36Lhsd2FT0KVsHxeIIymLlzdckytEKapOONioY2jQUkUstXFCjg19KZPgzYCOJ8j7GYxqkqRUCtZSLMtCMk9FgMGYP9NBE"
    "jooIy6DZvsV7tMwSemNPcp1ZiTFRJs4U+5OzoFaEqSRlBk4Z7Xo5//yQPdDFmynhLJcJ0BiDFtGVMARn/uV5X5fpD1kvLeqpbJcW"
    "61J54yy2FzvwK9bCPKatz1R550QZiDP0L4C4699UA2j0V3JvrwKMEfW5BOpQZR/wTKQe9/r+sKA928B5FTtHqfpvAtu1HrornbQf"
    "x6gcXjIu1g6t/kukuu2iiy9ZoEGUIW7cdzfoGruU6dI1HnPvXle/vwVLiXfTvHW/7q373ltHVX2gbmBMSPF+kVaHCEWasRrqxeqW"
    "joT1AH80Y5OC4UqOaCN59VMFLpApfeNFk/T9dQV4M6j95S0dKFb4lro8bvhV+zyQhvh3WRqPnxkGLhtnS2KXd/nt2PxFB+0PDYSg"
    "QtZ+Ilm/vtaZxMuMIoHTe5HZjPwHk/tSInFqKnyvO7WhEot9azTdr4Is2bcWzf0qiyY2oRQ0yD5ncO+vM13CFNo3cRawy/ZThtnY"
    "MuqMtDcurGKNvbaUGbrGVlrtx56CV1e7+Wpdtgyee8LuIVhcE1NO7JVxnIVnCslCp6+zeXKrXQlZvTUpaUP6nZYjNQ25Ar2Fb364"
    "o+iTsNyZcIQ/xpmkHlPkck9LkRaG6XM55OwX40cczJYNzwHolwXnp7HyiYHRs/Vx/EfgxotsKpGv6V8zFu8WTp5PX8BqkrKT8JP2"
    "24GpJLRy8I5btYzejqarcBElFw4/9q+/Uu54UQA0C1+S+M62a4Gbb6qN45r9wfeMI4C90ON8LmgWZwxUQH+Jdx4P7JrC+pcSmaov"
    "4HnWhyZMD4uEK9E4VJM9877dUnfDncgXsAUmWanHKfv5sWwkineGf+/BDi/+cnjFEf89lFS2O57t5sUvb96+j4lVjcedF6DkeHrs"
    "vZ6WZQqa5gvkyTVzerVPMxNY99Qn1Hv5ac6amonwyZfGDXI2YxbbXJl773ixQWoraAZBF6doC5LbYAszFOfU0LcoNV9gu+grXCaH"
    "EZBGS5phLpBrcJA4B4oMyhRwE1SzHtViYgB6JczgxO96VHq78VpCkvAxG0DmG7Uk3EP0P2exAJpMbodxOZwn/Dm+mS306uD2BKxL"
    "JzLspihDu8TlGD2WK1+hy2bq2dp1+qitFUIZnH5roi14B1YvmhdgZTdfXtQyZQ/mzPDkoz5jCefL5ag/fMVs3RwuRdLr8OnSnkX+"
    "qwnmpLDkjxp1fqxEBAA/kkeOYcg6psE/prmJG7MTzrOdHGuWqSDqUHccTzpBzKGlGTiY+8j8ORv5v2r0xLKf8z/8i61tXwu6T1gA"
    "Rv/d+zNEBbYaF9H2jBx7vnno9QiVto0eaTX8q229etRq3KxKONpuL1Uv7IiTl1lFXfrb6SXrhJyPPj+DPQcEBRfyu037K0o+pKdo"
    "q+em3ucnpIWthl5ue5fbR/QSWqBj2LxZ4Vn6h5mjvINA3Qg3VqyM+nrW779MwQ/almnDuF2Yr/QnNw3Z0LPicIl9P2cpjP5GdvTL"
    "ID0az2RhuWk6AxVpPL6suDC5nIUt6E+XpgWvpssHnaeLRb6yJ2mn3KLbn3vQZIPAFfomHXN0SB/55679xFgySdwrSPpujPlb8u4R"
    "J5BoMX5gi9QjTzaJn7alsdXiZDQe84N8Jw53/5LNpeoc4ltU7/v3kYnuGq01ZtTnl0Gy3edOISlKlH9pNAaSl779xQYIkYui2cC5"
    "sPQ5LSMVCy23TDx0eyd8v1f4oVjq+fRdAQZHEJFDrcZBq5GfkWxwFu0x8tg7iS/6C7Qt3zlKbTnAin1vfKpNLw4pdqXiaT/4ybg/"
    "33EnnMmW8V7+Zo8nX+55l3tn2DLiHWDdAH28E3o2ZazYwewGq6xxKrseS6ji8INhDiPXZeD8tv2FcQzl1GbB6E6FL/U+rP7IIW/u"
    "PB2lavFtHCLmLJCDIJl+MhjhmEeuZDtJn34+hO+bt3B6OHPIIrEkjx0LdAbDFeT3q7yfc2SEuVYXmHYwDeorHwtrXZFEfDAVN/jB"
    "HJOKfrb1Z0QkiIEE+wUHhis0nuYSN9oOLa+2njnOzvCjfBIPSIsKP80Xj3h18AtbOjsxYY8iVCSgoY0GtFhV9haJJ5QUWyKu9Va+"
    "2DZalio47Znu6Q9H42azjbYOuDq9IosBODQUHYAdvOX+NJ7ly28eyqY77ZWC83rD1QyRAunEIc7fLmg1nVOPFrTpn1cF4/HGzDvr"
    "+VECdtHqSiyJdesRhQ4Lkqd4GRR9bElzuyeVCy6M+QgAe9oxll2Dha1+htlhgQirvk0ddugT20jn4lzDyuWfqe+bwmk4pCerIsLV"
    "ASO9bbcDIMOkauTJp9uhbBp+QDfwiYNXaNqmaJ7/OR/J3BQ08tz8YfP9aX4h4V/UdEzzB4n5zArNrvwFpWxoRFMbg4WQAXGof28m"
    "/nW+iibc+VQ9LcDpqExTMZPPm/go3818TMoAZK/JHw4eMCdzMeHe+aEBwAj5Mi7tSXWicEmY2Kc8POnB4bpdPxueCPoudfH105Pl"
    "cFG7iHQNnU+1Vu59O1Z6qSVVyyqLoqpBAOPypj1TnqmCKw5XUqVZXg/jhIZPV20TPzaa9BIkWdYZhGQseqj5sXGz28CW2WqsdmWL"
    "bjWWrMnTzwUPbqth22Nqsr293bQF8zL9+ClrfGLBpSkCxxqGDQGTchPRuGSNlaDaOKA6dDStRePMRxLnaUohFdXLF9Z5bK0CpAbL"
    "zh7GvzAA++UUkfowJfZmg5WJl1HoV6fJb1nCO9oX6XhKbd/ciMdmVJ94w9r01Ntf2cjw44+cQs4yBjp9aoQzOgfNJMPm+AhPJPAu"
    "cuCP0Is/PFaMWfMeF2FrwIklcQk4gbW2AHChshQru3lvOsNY3atEvtbN6znYDJrnUydWhpstVnC/6W9qbveSzauZxNJkOcrH08zU"
    "VVB+yAPnZKeNd+rwLWo919K2zCTd6HZutsfqluoeCutO9JJJUgkjAGSmJMGcX1YB7MOPveRPrHFl//c53aXfUyf6t2uPdPQVFO5R"
    "MvRpAGd9QXNmYP30fSq0n0hhjh307KHXnh7t1QbXy2MqpjhWCy6Mm/FQTzS7ZMStoUZETIJ162cu9XAxAPxFCQOACiu/A8BuEwLw"
    "siIGwPf9v1zn/P+CTv+jrMrhLoPpudy51Z6/HT+ds/1l2tv+KV4tB4oVpf8Wv+SKHqWILPX4UUxeas0P/sy+DGc2f4cEyWKPP8SW"
    "kj0rPfIXM/PdQq+HMDCXRwK3HTsWHV8OGu/FAlBDnnNxjFlv71Ht+GI/uFg+DRhUHxbRp1zKLpcEXahPf/f5b8Xz5hrtSjcFH6EJ"
    "tSvt2cLabelh1pJz5lO8rwuLz0ND4iOKXKw42/WhxD5cybq9tmmOdT2IbdAf5xtAz5rnhbPTtxQ4nFP5eP3FWNcLur2nahuLBoPG"
    "EGGLmiNpzdnF2Yyt7Fn1Adn0eoYa7rLktnda9oDNpDN8Wonh1jctv1clifgbedz1Dn8fLV/XRwEqKQ0x9sAnevpHGtTzzDHiiDGb"
    "Fa5fECphdVG3fwVOi03qYac7JpNhlbVTKihbPFPim1hX9i2RK9Or24+EGQ0SWQAc/v7U1poNdnt3khiW9OSPDQWyPHTmkCMDaXkw"
    "tWiWbjV5QJYt6xYyv0UGNDCXjd1blx4WEByS1ljNZp4qxTTlIQnVU3hrT7PgrcB9Ej4eaL3Gp8I75tPw+KLZQJ+zEyCRdu22gk7W"
    "eLYKYr5DtysCh9klJqlejHfZ4/xa2vN6Y+pmV5S9tqcOS0nEHVBf56ezaT7mXaWAq4/2idMzPGucsOJ5DHGG1CPLRYhn17p08WVq"
    "XTFcLO1nAFRgHbxBOrh+hLcxTlejm/DTTtNeWCEh1+B69myy79ZC5DI47irhP5aI7t6woN1MHbjGyWg8rtogfnL3TmQ90Dzy4q+m"
    "WGodl2T3CnUwFmccpOplD2zBCe2K42wyTmcPVKqeKCzspE7dzkUBhUedk9Fyb1TpE/QsMFtRoS119kZe3qVCgJjyWfMsPC0QmMJp"
    "V69xTGuPKcO8px2aCURD5kqzXabjBaWDepYVD03CG6kPXvpMIpMBQ7tQfIAgj95iD2AucvY9rbPleIiG2sSObDtEvL2kOUiraKfz"
    "zVa7s9VuZ7Rm0FkcbDMZchyDiVwwILST/HzIbl6f1J5DcGiHNW/eQ8Lki7+/+G3t7BRlPC7sdLgsbP9Je7ca+RjABTrmfE5MRwZS"
    "rHFNijlAG7i93gbxP9Wq/T81xxGFzDD+1lcNF7nkGSzM6tDtxB9+zMFmztEEJ8MF1uzCLAqJKdg1e8Ql+29sGBOQdP3Noc+SE9WD"
    "U1iHk/lyZVIhMEXZZsz/StdwyIaTQ3ozhkAbLoP1N1oEYU02ul/bwNJIwkkebci0wfdWvHcfm500EJDjZ7FHHufHOgrHqN4xRuBY"
    "spZqXuYlT+/KO4Doqf22yXwrhr+GGADjWbE8SIduqfY0K16fgN+2K+bTrnNz/ghXTFcCgnY1HqgbxgOxDzcBVVBX5nJdmRGSvlXX"
    "eeqIKRF//dB4KH+FWrt6DboVck9c2f7UdpDnnp12A3fzF/LAcqg8fy/hba7wN6MenrP5wDmbDyJns3M3HyTdzQeHUpjxNR+I6+6g"
    "DK32xdpKVYGr+SDlava+05UWd+U9+sPYre9iSkPP7WaZTHDE+HVb0gXSInEm06+j0lzkYIOXwQJIAek3tp5INgu3yJxMPqD35zvA"
    "UQHUOQyiaIlHNdsggbMioKJUslxvhTmabAIo9QqbEw7WIvl1uSfkK2nSsrLjltZ9s5tV6BV1rtlbOWdN3nbgn2WriFTWc89yO9FF"
    "9LsVaAaRTcxG9Dpb/4HutKmCzTI42Kny8jZKBTU/Nt7sNtwzLTgRdqwTYQdOBHgQ7klMGOf9TWcK7tmSXe9TJlSr1W6CVPI5kMEv"
    "l7+SsJc4OPhQgi3IB1eGHYFlAWGckwhMOYtZ9LGhdJDAgOnmSyq7LjDPRwyy+af5RKRbG+t3crnAFwDVtMVSDACNsBZbLp4uLEyS"
    "wFimoyqxKVOEp0jnsNKsRb6YLYN2zha+sEMaEUMuReAS12cjEt1EjJw6WbKMK0GFx8hoJ/lif8ZIesHZzFLvS95oao5nfqY7nO6H"
    "EQJ89RcXX8Y/D2yImbvZDm8G0QNuqs+WB8icSwpAdhud59OKDWODLaNyo1AiMJSOmGleOPKLF+0F7v/YcM7ahSyXedbykExl4cwz"
    "Fij4G/OjLGUKWfT3A2QmgzssQUHtjg2XoK/O9wPfK79aBmZyIRT89GEuXhQlKMzF8YJfR1VgdNTAw/GMLRFHwKRD072obo55Gc9E"
    "BJjTgXNG5+e8ykkhW+e8bsssRbSUNswa38VBKQCnVeJ5O9iM5u3A90ol+eOmy/2q6Sa72XK2XJ8dNHfpQfPK/KC5SxCa12YIlVOE"
    "XFCXo+fmufIV//+6DB7kCYFPjvFYJYdopxJPKcgVCqGdNgJZov4qp/uWZLl12USQ8SCJ7ttcC/yoRdSK84kk8KZYdhW6l/78W8Vg"
    "OtTGc6wQ/pgIW+dUFbwJt5QWcb5nCx7vJbKY7spdqqa8YQyX1DvlMecTUI8LB8jDZ3JstxDftzF7WbNRivMcEf9omtDDNSYmmF3t"
    "PX8twM9O68Uz05VLuvf5JjjvJHVGpcgUd0++r/YVY7HyuXj0IA9OOw9Yg05b0tIHw5P8crwElXsu+fbcmYyBLjaFEzaViGVNTQ7J"
    "9G8Bm9BPBrY0xAalcr3lcNNucSccgOorFwlX3Qzf1OIfILtcBkmsZ43JcLlQ2QSyCp6a5KtycT2qr1D6oSdJEsiSa3B6MJn7p9N3"
    "Le/4sVLA143mjju2sqyCGHvAIemHnyslHKULnaLQrcGV7N2mTlTUlWz65krF+2c0+buhBESX3twkOD1kh7AQE2nG7jCy6DF6MOnC"
    "9wwTCA2A1/l+Q6OlzpGIyu9WvIR4/nG+fPde5XvpuOWyhah/03PLZSK5XpI4lmnGv2iPm0E3YkYPdjYhTvkRfuDvR0d1cAA3N+Ex"
    "LCkEVLsZ1Wx6pSGd5lTGwZM4lZvIOHBvtb239ipSsX9vMqvnqWJrg3f+tAIbw+ioqgZ3x/whl9F2PyLIWv/l+djJpNUtvTvHh+Zj"
    "7iPeSi6cAHXqqfccZqPIhHWfxnKwZ6j8WnOI2hff3Cjo2KjqiSR+bzr/HChLI6AJ8Xpbx2DiOFumrzl20OCpMLw472FcbRaLNBZR"
    "94SkLIESPC9wR7zAHRvZUt2DknsL7b5G20/o+Q2rjHkPbm9vywDQT4Zqz8rQ9aKquXcwCqntN1HdshgiUsjtZqzO1a6bqyglEThE"
    "z3BGWJcn6mNMVA6mKE1UtqjxbSnGmJk27NRUN6Kgo0qHtK2cSl+uA1wWglyHcRhQsOPR6ag39q/Xd88SWQLLwnuhhcSNpWLLuUSN"
    "pWLLhckYpegAycrY99My9g3AkQ24t09vvbNPeI9bJKkHLmgr3szFBmP4Hru70kUtmIxgLEIfk1z182I0qOB2bKQtWFmlLcpaoawR"
    "yrNBlewhfUiPLMOyxHavZWu5ASDRpzUGKl/Yl9n0hifakSGbPshKKdmBMrt5KsYb0VwPJsFFCaPEjYvwxn25kUjbmFTkbUzCvI3J"
    "IWzug4vo8Qt9XMKI6Wdbf0ZpHjZc+SCIVzbmSQlYvokClb1xtoMcxyubYGWOS775jHhkzT+ZJBJQJmEGCq5dJJ67KGWqINrloHlP"
    "/Vz3GBxrMEH3fVoT62JSWS68cWAJhqtIghoPbtN280TFG3tzs9SWZuCfD9FcDaNCf7Toj4cm+tr4Y0Mwdi1OTKblYINT2gynCe3G"
    "WLLWGbKswUy6DmDj88ikVWPRQkTEU4QlH9AyLzggvj+uJPX78lYgz8LD/oyrDUw9ztJTaehxdp4vYeaBlee/jZEnFq9Tn+8WguJp"
    "ZW5loOTBF0SI/hhPkOCJHfeqnmVZMxt5IH/EKH6NvyNU0E+JrZUli25doDcfly+HZcon7/3n+XSQJhaVh968gcalW/8bTUT96OU8"
    "OpnpzRtnVs3E3dmFlM8L+IQD1zP3UTnEu5EROraSWwHqVAQoyP2HGgJ81xU2mvbHl4OheEDL36j5gn04bS+mNnmm+BLPPKAAPYYN"
    "5a6zwUrYCA2WTOgPCXY5h/IQhdxsUeeNh4WG7GgEFzucsPsUNRTofYG9NBDib//jtdqQPCwLjgpRkgpF7vYwLAIDjUPQ5mgTjTMZ"
    "j87Fuga/V5FVyZoS6wBXRiBmTsty5rQkaKpv5S09VZH82zf3ShnAiXyBt7QtbWk+HlCJ6IoxcA4uAjm1/1YlUhfVylHmsu03nfSj"
    "wpINru8yHP4PkqaSMpdCOJzNtcvdsApCKebPgHnLNVBWh1hnUbm8eFrBerjFT0Ncbmggl35sNh7gAY6NStteDW7H5dKxwVTE9QGq"
    "ZR7QHK31nHEferEuXo9y/GnYicgool70NrLu56iTslUiVrVbywFsPsRbXEnZMDdbKi6yL4nFLZHFjMjv9TrkMu/FGuHM7WddP6L5"
    "QDOk1Ji7NnnIMAF5IYVKsu5JUeU4y5Rs8waxQW5kpHKl3Go8aeFC71ojgB8GYBqyNFGk6Bj6e1c+9Glds5KRoUFUaBwR2sL8zZfl"
    "ssLYzC0PCocpda5INqVh9Tc8ETDvpMCi88bJ6EQyuHPJ0GaADw5f9L/S4nQ/kPGE0TKe1X5xybHXkxlvpIMoB3xXsw4Wl+PhYssG"
    "m1oIpCBI4RRZKtsp8ZZE9+Ifa7Ae/Di56WBTX7ZOjdDkrMFGkjjmxSGtzSA7+P0ZZEW/49LHpnXpY/0OHxk/PPbOhC30Ipst5eaT"
    "x+54uG/uucQIeohFoo0yyLlTYQuietGLlVuRLsLLpRr3m5zmUqFX5P1+vRN4PPNS/NgoV0X9FxoYqIqSrqREcGUJKU4R0XScJ9xH"
    "60T+fi9EvOwjHfsfnJEW3bHlygMpJwjbGKgbBFCul7T33J1keKTAIy2mx/E6rcpHxH0/EXtguljs00NIHTzfZoshIv2Ghxq4KCFT"
    "EwlA63GP6jMI7kqVaB6gRTOeZTJ4tuC655/QyGYyuunnP6XEsxGUg+2ddsBjjVQiKmqL60C6aX5dPcX8OcM9O8F8ob4uTxe4tDG+"
    "7NC+qgFR9guVfrucsHcbZU9CQkq6RXOD4/i4NV95S7OnWghnCPau4AK/EkpKqUXRS4EnU2vtNClYDeWHv0pMvlSHFiBuWN9VNP+p"
    "JfwpMadXEUhdj6ZJ359T2/l7Ww/2+A/axvCHCbXk4vkcpo+RMt2hj1BxItDwLVkueiv+AD9ZzBbLZpPRWrH7cGLZqvQgtdh2F710"
    "yC8a+o4n5VmeVH45YRdBnN6oUrFcwcQekRnEXn7QVy9JgaYB2wXn6BrluT+U4N7flySNvN+ExFPSET2/vnDJ9laQtY3vfbdKzAk4"
    "HV0snh9XofDzFiqRRskXXyajgYg6Cdj4r7+2xXjSvaQx9maLAWuYJ7PxGBGMQxWOCnb0Dhcpbe8VyPpG06tOM6duo61jfvarB9pm"
    "zLgl8+0fIVOskypuJVdYJ/KkCuCKVslkE2irdLknnEhN3Uf9I9B/N2xx1QtA/1uxZELdiR48udLH2/Hj7fjxdrLZdpOkkrYYL1Dk"
    "F1+yOeGsa+PJNx58+/xW443Tzyr7jFdZMr0+cHXIKZkSbmjmCfIDlEmZf7hgtckf1Q7v5LddIzg17bVk+BxzXm5YuJX/XNnmUvb7"
    "JShgGEhLeSM0UEVaP7r0OR0cIBgUVNUiDV1wa/CCap7AaKOTMOO68C/Z9RDDXIShYC5dUfc10e/EPeDtmw1oSsOE+b9gq8MBWOmj"
    "/ZlG1V4zZkVLRjHCeEu3woibwdUjfQHEgR8NWgIH0iawxuTDDjTBab+cxXVLoAYpDDgN3BYtu5SM4sE1HGwA13DwrwHXYDt5I7iG"
    "g/VwDdVoBylEAeYfc540dkrBLPG0xhwBdSqB+mBY7WeT7gY6cwAMsQbMAWVKBIzJMm8xFThfPfWvBhExn5k/T/1g0+YB7pAGcKi3"
    "1wB9yWSlSrqphVYwaEk2cyjb/N0AoNglsG45I3YE3BTlPbC3sBDwhsXAZvNuwTAqn/I9jFce07u1jELsCmM5uXM5NAYjcqTY9Ydd"
    "1lUkrQ/JhRiqrhsiDsuN7KP+ocMO4F3g1wDnCAldUoJvTrMdxaSl3vxtYdLsNrxqTWg2+rXCn5r46NetFXzsKFtjsKyx8NqPm3Ah"
    "7ZpupR3DD9pJBezcnTuWwUSgoEYxdIP4+64kQnQluKDrC/xhHpyni1ibZ5ffMDJOYKfGnZYuYSymQNvwBukaWAHLXP0kPlO6Tqa1"
    "e44vUXRNhDe6Nt7iZTg1869i4iU61oYYZRWZpkLa4rN1Vz+3FX0injJldNBbpgSXsSMSCphfJssjx9TRx5BHjo3kcMzyyLHKI8e6"
    "7Fl8/8xX7e67V7U7JFeC6/zs9vnNKZjHPwzLRKW7kWa1ue1nPDxZuuwx4zFaDEE8CUJGRYq4jKzxIA9gS7qujWuDksNhDZdMGLBr"
    "M/tg72fPI4TFrM5l7PV1WghC1cpGFa+gkRHYbTmhqvhYVEUuKMVsqxsWbm8Sr8gP+nsT/2aZj1V4z0TBUmAnUXEDAfsQqmlgSbHM"
    "79ZkcmgkuZEnyfmC3MgT5EYiyI0gyEVGlXKHodrCg9N7SBXRif4BNfpgBcAPRgDU/vyg/QkZEJ3OC/mDnHXcB0a/4ebb7o50Eiv/"
    "djzJ25d5OyLz7pVkW67rZVYppWJsfCkVNXJSqq3glV9BSKlRFf3u2nH9ldQIzTdGO9laS/oMSRGHIz7qiuUD/btkprMduZO0oeuK"
    "q4rCt/37oIYSzu/vB9rfd9bxv5n+/3inillNY3wwONP6gHFvmV7JtBoNMq9t6Xhvee9WI8297oYaza2mblvHXsZf1zpmpX2ZvxTz"
    "rdHO7NSjy+x2CnqMGcOhCNfD6dJtxbyZW+wUYFjm/XNN9rkTpUSdng0Ll/wkhIOfvT9H4ogTiEzd5SywJlQfsckh2yi0i/yY5Ivz"
    "ZGAKxxJIVNNyZOx2XwYctHwU0BfMxrIcRdvf0p0n6ZkNrwmcdu2K6L5NTKNlY2jqTAP+XG9kIbOdc0n+7I04LAO1GaUC13vSUPc9"
    "Ifrg6ymLqRpLe9XWUqb9QAdTMTcrhmKe+T/rZrriokEzkviXLTfFY66wLcsLPOZkwjhsIJ96YTA0yxknyATI7IWgVjzxlqxtywQM"
    "S3IWfuQYaiwWv5ZFZoY1oHECmgat5GySFnPO5vVCTgKf0vDlXersKPPikZQ6r9rq4I5is/1b0HXt1Bv4w33gc+ayqa3M53BC6zU3"
    "q6sp/kyVM7/yV6nZTU1XWZrDss3DCujiEW6czVuN7x+p6vgtm4ntJzCspRP20wZwgG/+ICDAN38IBKDgaFQj962HBayHlQqfFWVb"
    "4P5gATEoIH8szGAyM2MCFzVix1IgEUuEFODkqaTSmGybUFfDQSLZcnfvTrY1uSV9WDh8HaUSoq1tSJO9gpqI/6NwPLRTTLZpKky2"
    "L46SAyx1ij/m1SfBRjCbHk9nxziOjxGsjxFkhZr+XR3DnhLr3Ld5Nalzw5eUKFEtCNPlzBYlwz9aHC+x5puf8VayCuXJ/ykklpEH"
    "6CBdDPPzKmjKT3cSyUo0kAXvgKWUk12W5hRk0SVHaKDudHZ9J0LBKDzNMiofm7IGWgNCKmXTrsO/CgQLACH4FmwOfmE8BN9+PTpK"
    "ZXSqYkvn8hukWczFpBpXF6yrUl1jgOWYBTF1eslEGnZM9zTaeMXWu+9uxQDmwVdxL2G5RqtLFq4BtwJPMFqgkiI/ELdgMew3P/KW"
    "fTrknDKg6ctk/Nql+HR3Db8QNm75XEtQtHYtmBbdvdltmO5dOlrNFkvyu0aacntjPaIW4LJSrVVmss9vSwDApW1CoWpe5BNKT7S7"
    "hljUnUV8Sf5uNRjyS64A/OtT2AUJhlHtiiFA9AQsSrtD1pxB6CMxrhYgbx0vKvcMDvKhwvWJ+Bpdg2StF0k3554wTwA4sGESPOUq"
    "wBnM4Ik5zHKknR8BJO6OT4iqUYI8PZ6Ox7qU/8douvxOUO/QTH123QowpciJYaZc4l3zEr2P8pPvixV5aazIwpvK7g9mKfMrb5Ey"
    "Kyqvos8t2lZRP53zcb2UOxf/SNXbewqGpjWzVx2N63McIM4garGyTum4bDQZ7RvhvYx6zrq/BSEtsl2BE/PYPwPsU9ZhcuUlZS39"
    "9a8v4BluNdQ7LgCu1JdN4XSFjn4n9KvbCGbjVTPhyzaqWqFOS3l3xdCnSy0E1DwHkKmfMgBftRddfTZE2LKJIdIQJY8NdtJoXnNg"
    "UXE2HNCst5ZfQx5rwM+gjXE+H9e4sJxYiH2648DKQP8QcZlK7YwrT1lVDwRB1Q6CtIoaZAlmwUBq3YyczW8Aeg0crDc0IKP2Rofa"
    "wV1hGXm9FAvaJFeeBdx8WEBtl2JuVwJaS4TKWifn7tiOu55pXYpsu/HeUtYK041MKFjmJT1gJM5OxXtVcpzCsakuhqKSWvUN+D40"
    "fWh4Db7vzsNd0ZLDtBCu64wDzdjzpB+Q7zNKrWs+t+X1Tz+ZxCacH+g+XTGcKcV7XCj+5ByfMaX58Rvz7xiUGrGj1JK8+kU/tuA2"
    "H1P0qf9mT13LnsqDXLvNpg8Rf5OlIrzzQ08Dtrfa/ZVHUcSsH+GKiBgrZWcpw9GKy2RQfU5EpLsHkVfTDzpXLgNJuHbmv03bGBFJ"
    "SpNraB0hrzrXtcqS4r2eqRGyDFAaZRTfbJBOvEpYKQ3SWGRijJOHD2zy8EFV8vCBTR4+SCUPw1sb5w1zmjBHFi4O6uAJNksR/r3p"
    "wc5GWomxc1QK+ALiDYZ4bEE5MEVF+alQ09HhlWZWunmUmUEZpfRI3pf5iNTcwaWzfO962PLOKA6QCtnuszupiqSqKs1AbQy7aXjT"
    "ST4Rq4JxbJ6yibW0HKe/n7SXo6WkAmOFPJGPwZQtkphfE3OqWQlDEidkx6ADSl5usbfzLNonXs2DmObw5skl780uRj6G2A533VYQ"
    "P288sq/mLuqXo3jnLuYXMbzYBl7NXayvPNQOH0rx3RpwPlSARK8FI9AWdHazvYD2A6aXuySpb9pnxLpF4zsq+zvN3u+NZ33rOdHN"
    "f8zW2e+oF64DmIRrDswfnyPc+1mtsWAlo8xL9Iz+CfaQG7kHXzT9kwIsx8o0CzPEab1rh7+eohcTIVjGeBuAO10ICL7loqKg82fh"
    "zrvSDuDTNnIP3eitvbI4QZ0lAajPIszZu3O4r4O507xJe09WkcOEFUgqF4BDz3hAguNdJ+UN5mypQI2ASZQad4CEq7t5O48m7tyb"
    "uRKr7qbvPJq/czuBa9mOuxGQexjFziGn8wxsQ1EUuxff/u2jkk+RY+dO8kVCMXDj5VxkfvaxSsrOymd6+WpGQjbtC8aiYCTfp7on"
    "i9TvEruFpkE1L2hHu76S4KgATUGT0WAwDt9oeWwzSMoG4wpYJk1quIMpED3HCeQtUExOTzVFhFlM+B3rbi2Ggj6dM1nmRJAD/A+Z"
    "knhDEbfY9YKKI3XkP9KVonPL5xhxx5VBh2RGrTnpfQMEYrr8WdE3BrPtStXk212OFOqTCkJXtQebL/PFnGR+49p2OqntSU8NlQ4V"
    "5M3FsL/Mp6eX49xXZSp0GM78pJFU5zevcpT0E60fjztZbKO1GospqFJdqT2RvE362e12aZf4+/qk+j7zl4xOp2ni+y+5v1fKXSJ1"
    "Ve/OLDONQwcLnPAs+IlRjwU2R+5u9Q4LsSZKyZr9v+m2fViuv0KP32807Z6P6/93bfwXYXLuRtt61MgLaO9OreGcE8w5kxl9IVFa"
    "PMvK4V7mX+5M2rRpfOBDiuaiF5WmJZUnm42Na6FVWgcel1Ga6uEDUiE+O36urAt9MAoAguOmwPyTWmgEXI2SMv7gFseHhFLyoe5l"
    "1p6pgIQPsjCKrFHCC183LxxvBy+R4sg9ZXEUeTzNwMjwcSLU+APbGcTflcC2C4X1wQxZ76XcTA1Cs6WXI9GMx+gmDvCM8rKoOhqD"
    "gJISaipVwSYApToSD5jARF9EGH/Y8zb+VIjuZhPvj5t6lZPPNvpD5s1FrtgHcUBfVMUocY/rYH/QwV6HZejWLr+8F7k+zYH884I9"
    "+cL0weZqYbpj0AyfjSJk66O5CjAdAYXyRB3ksA6pPYj8adEbXDjch87KzaR4z8SimUsgj5FVTDFx7BAbwAHdIWxcqIoUfMNeJBYX"
    "WJYpaGzo16PG5I4XPbdNcqEoXKNC3hPgHyD58Jch2hkUp2ev374ETomwdCgckJriG03BeHnwyGXZLDno5Omv+40xW9+N9dxYmzUN"
    "QZJ+rEyV90jqwjPfc75Ob4FXTTh3gWpL4NB24/V0vGoUJFEa6BlhqLbVmjnp7q+AL2d+FB69kRnV2clJy3kN6AnJQp7uAgiLvmzd"
    "IPmSyUWmOjQ68gWJYKOlNiEL7OTOqo1+fbsYTQKLLOBrziZW7nJPJWg+LOVC2fAo+6VPhfVFyKHEZsmfTFBhJYmwTEU8LixHhRUx"
    "YRkerCQN1qEtyRBhAecQjvww9/BLtjRfHsqnUkxYWtTlJH+KIHgNdN/Z7nzPGMqL015+CIjMI5Fuvvs2uCoUWHyn3X4Y3+nYXlEK"
    "oDfK8CwyvyQJ7+yt7Xrt9vg4KnYaOgIcZ9U2PySkLRCNlNKYfQI71dLn2ZUO2k/jWW6HzdAhJwy4aQr3UhSdBNGdXR2eoyQegETU"
    "3I/0BpvkS8KlBNF4YXCoF3JfmmdXNI++/z4Wd5v8Dp0+D7Pq1rKZrps6zStbhlA91wpE4X0D/goA81BxclTpZGqi5VlUN3lOw/1+"
    "aLRrxmOMfcVrON6l9u4kOcXSqBO3ahJHhT4QSg5g0oUtobVFVRJUaogocjnqe9yV5M9yw5iJs7wlx/N6yWHhlXLWyMASp8LgPBlo"
    "JYgKJgI4lkhvIFaKGd/9KVdF8LF3zsxPs9uIPR5A88Hl++nLJDGlnzaXM2lzOeentBY4489L4+a3vMdtNgUXlsqncOqwflDytV06"
    "zz9TTOTGeWKizKQ6jaUhr/BU/IBsCduHH9bKifBz4EQH/ynEF5PE6yTAAOpyOlMBjAWN0NlxFxVBpqJpCH488ejkv248SDUjntn8"
    "speXAdmflu0kL87tD29a4FChk9h+c8+dLmUboi+wfNQHd90LKroeL4YSnzjp7OoXJN3deACqjI8jZ3xkm1woPrMZz2ZV8H7Fj/Ss"
    "YQ7geo7iBtsE62sgqhNubJZfe0PFZkCudT4Vajx66F5mrXdvfROcZ3tTrFRBoHFgNtczxMvseuEo+Z2A6268QpgMp4uzWVMxAgFl"
    "Z3lxxA7Zko/kS6ETYovrHT8tUQVXh6spT2rKTBSRMxIlgkXkpsTVmLLiMBWF9GPQSI76MIZQ/wtcUktnMlIrZ74kS0880zMkkGPX"
    "mxSfgQ26UrJ91auxKaKZ3VrPToUjnOsW+flNgLIUCqOPdXdbAGFrHoopQI1LazzrM5MTHFszL7qlTxvEqefl4qkJlj04uB40JtWO"
    "LRsL8DCIBXjg3P+fYVQ1OMwDI1POjHgZdrHkfw2SeM7/DPOq4YsxWsjtbK2edfWPtKgaq+akyqw5WW/X/DyrLH0T5W9idRUHWM+z"
    "lAKsqeeZSifGVtqKLawnVyXz6ePQfFrVpeKj63k+Ov3sTvxZhJnsRN+9TEeI7FTCoblgENYDtjp7/AepRvgjDgVxDlndBrjnm3OE"
    "dMwzH0c8tmx26wybA9MI6xS0ZZZKGnDl2gLtEMMf7ZnmdveSUolZrZBpxtEI9SSvN5AM+Nqe2QhCTmsBv6qVI7Bn+G+Zf91xYKSE"
    "Y4RLMnDCyCQt8Jl3DCBZW21J7NHECn4qxxMFEnIgTnhTwWxfIlswYTodS5ywEz8480SQrFoGGRVWNOit+Ay0aE4+b2AolDj7nGfM"
    "W0mejwGVeuDA7Fpynk6G+bSg63hzBMo/hmXea9wjyeXF31/8al2XjLOqhiNBlGq83t/3LIJPcXwbMt+UbHInTvFzsaSAviJBhwGB"
    "PWi+0QIyjUPga87zBUtA49B8NuEo081QilPAxNajagN8uWcEFTCQpdJClJf267furw6Eq2UENu/mth3tGMbHlBSj+WggUxRxzCPi"
    "Qe/sIdclngk2cjeCWJEKQJ5DQc0KNAknXnGTng/H46IkYHlpDtN8HqQ90O/mvTaNBruaPGgyLudeSxe2hBa1rK8uzRmzgShnypdq"
    "VspzkxeKffZLq1GYvw+iyKZBhNYI8OJ9fw/N5ezoScJMLgdHTzljEB2ZkBT3/whJcf+2kuLtRbv9StFuv9ofzlvpfrVRuM3v56NF"
    "ksGahVnao4pLjp7PT/PRVCKnFZw8pzW2yFm7BVYVthGL/212PZdjXEoV2IaGJXtoq/HTbHw+XCwbv84WtDP89qjxpr1DTXzTbu9q"
    "mIgrxzKOQ2A2wKACLyqQ5i7eJPymi5wXvYwjMTyvw4DKOp3SSshlnYN7FbuvaY9ha1V4rzsBeLtI/RD0hal1TFvq5Zw3yg4yL5Vw"
    "lXtNOnE7lPQHI0CUHtLysMHTxQsbPK2X297l9hFdH5fIxYHM2UJ5votbHZD7QgMqN6mTx/v66I78YtYKWr8/V08rvo0wjOYyEY5+"
    "ylIiSpA0r0gCOb2wUFmnF6WoqjdeVBUnjB2w6Eeb67v3lvdr7q4Ybi9lAzNXt2LGL1TpIxVGTZvvNpoHhuVjB7vFV9Qp0t18p613"
    "2uYOeDwm/Nqk8rVJ6jUflEY6hLcJtpBclEMtXWd8+pfWrbCnwAvyp+tb+3+ivrX/mfrW/hp9C4rPIFZ8BmnFR7SzQaydDVLa2Zql"
    "FNjPm7JDBulJsjkZAcHteMwYNCN5nQRWThlSK1EjDNYG3e8JbwlQbLBVYY/yMXnDnoTAADnk2aqLIyUhL7jm/KybyuuT5tLw1nPP"
    "U8E/b5cXpHQM7ngLMsgeR3WpnK/osf5c7dJN/P0jX/9aru/y7NvFjQnd2DJ3JrhTlUZthRT6jODwPQhCP3EZEaHV62DKZi+uplTt"
    "jZrG36SWmEghbOie9jwNtcYxNLOix2jKe+uUhSymjWG8X1dEtDgWADAlkcHC08Y1WWB9LLDhjmcgo+mOZ7tGUEJitVc+Yx+ejYLb"
    "cr+dBQ9x2uwh+yjlnz7/QzulVsZymNLn/UU3X2zPb8ouEbqseaw4Q4TMSj7LG0Nms2tUFgZdeCF6h4dbTpvkdb4QYQGZjIsoPJe+"
    "09fvmHWgLBz7WTorYXK6b0lSUAUwo+yvoUYxQ1os10h7dNbAE1oy4xlewv11xITSL8xGuB/REe6X0ndMxNTyOas4LxDg120pa2mC"
    "kFBxMu1JPpez/cuyE9YzE5ZYCfcdLeF+JS/hviMm3K9KLtqUlXAftIT7//yEoxIX4XoeQh9cwYdt2pSBsJTrV8M8+Mm3YmMX+IVt"
    "QTKuMAvty9/nw/nymXiDd1pgJOgvNWwC4UxvSbvYLxu96Ry0ulNiqbAYVOynI41vq0UKvTOLVUslMZTSZesI7oSVmAwHB6ri6Rsa"
    "FPCj7/KXW63GIxxkO76ClyJD9WlPfU+SBHDl01UIjxwu8qfTVUWm6r8X93+Dxe2pBt4SL4XwjkuBYF9gHXtO7PlC8L/4aIeDLMLj"
    "E8A9uCetNYAPcS9Jxp+5W74VD8yFPoR2CKBtgNgmM4sRO5uWrHdWTo44KTkC8ybvL8crEw6qPuSYpRL6v9pOYoRvv7QoFaflUvA1"
    "PLKUMwm5Wne5KjOc1cV5j8N2TJJKlzmdaN6EF8+qgoyFvutNbjwvZyPzdykAxIQOaeSQCGUKVlLNuNZ1cxFvIAQsAckIlxOqjx2V"
    "RDt6kmXmTOsXc9wKOkbw7tnIfxcZp9Ke8N0yoD/NutdI3mz+J/Y7J+w0/1Pyo/8TgT42XVp/goA+Ruc23B+voZpoh0pyGOtTOAek"
    "tjgy5NtmlBgyXV7UUUm8OJ7FL9KYx4tbvs9mAC4vHpvPGlAfftWMZcsf4MskEUzt2Iaoo9IJeyIDm7ayV0okgdCrdZtpUP7MeOZ/"
    "hsai7jNloD5tjiEZzUQmh7MuMSDuHapb1TtnMcSzFXLiqe/kpPgOpAESF8Z2g6zYTXcNxmSYKVeigWJfSN4ohn1kCBr+4ZQTZKux"
    "LJuC4/I8y3B7u/HK7edl/86eTzBaNIaT+XK1nZVaa2oI+gl4W8BozEIOM2TSrcvi0hBj8rEQhNckWY35c+CYEVGqpcUFufD0NbZp"
    "n1yOx1u8MuOC5HNKUMOcXDlv4vCbneZz45KSmHIB6nSjkFXy/bxrNd63eOEjt+RQp25LJ3RLNh1ak4fmgnkAm8DRURoL+u5Mdoq7"
    "uqO8E4Yg7DfvPHZKK6cikcNKivCYvAv3x3duf8TrnRoKp41x3rDA32WBH/t9XJoVzaUKZZRQafM7bxkKylT183KU8jJ9V0KbliWs"
    "IIjl20YxqSdoT/VMRaSiI0lDGiokD6FnCyldW97qCT22gVzis8r6JhHne3HrkwF5OMTAkMje2ZAl9BYMoZ9xLLl0M93w44PQkTUK"
    "cWit2H5luS2tsNIqMYmyPYhPFnAF7icIRQtzK5a0amhEb0shuoY+tEQdelXHGXpVIgs1uOiWIfSqfNfjA72qCVT+fQSgG5J/bkb8"
    "+c8i/fQJPy3X535NdHevihp5Y4LPanLPP5TYcyNSz55yFG9A6FnqGImKeZwi9ORi04Se+7WMnmVCTxMw+XKE3mP8vO6sLkPkNntV"
    "SiOiacEzR1pnNpjSgqyWpHu9DNWVETLFZiXU2npBWUrpzipL+RRs6hO11EVg0/4iG4+KZavBYotKLFxJJ6+o6E0LkT/rxBWV/BMJ"
    "zXe5xFrKEysUeqfXpvE7ZZI/nzSFP50kTdFcjMQy88k48Hoi/2ETKo4kEUeSh6OahWMtB4fNGakk4PDpN9Yx/H1pjr8ye8ctuTvK"
    "zB3vYdU+sAwc61g8uITP5u+opu9Yp2uuIe5AvgcKv6wlxsJzus1qEgc8mnXy0PLcm+nIR6HF+U7d0e8ivJw4jA2GKz+ODReaHxui"
    "xgjG8DtZPgj0LNdQGORwU5T1d0f2DisouGM1FfvOyLzjNgt7c8Ao9J6B5x23SBSXd8LiRjefMqhw3WNU63Mhr0uH2XlTztT7ftC+"
    "yK7zDpEVzZp6eTRx66r1g/o/P1qvCYt9a8nfLl3SkW8tCVQs15rHfnP8R9Rrs+aBxCKL9TJnHnlX6aFHWVnSIvLJ85CYc+B6xsCt"
    "Ez+KknRvjpoN4Jmgi3u8j76pGUqY5Xzcqkjm8YIwOHecI4MB/ga9arT0ytI9x6IiZT78SL6w7jDTrNgXw9hS1aLi74o7ul3k0cax"
    "RzWRRreONfp90UZfJt5oXcTR7405+jOjjipD+M7j5I3KAKGsUgPH1tSpG8b3Jl1DY0jegFGyLlnjPc+S9wKrVztBJCaGi3rCRb0v"
    "lUQLySN45F82HuVwjBPr8CgUqfkZE0Bz2DmqS9otW/H4bBKIGCol5R77twj6bxH0/zIR9K4nEXxhsfPfYlb8gBUeqh+5ncTlC1S5"
    "+lpKWT05+OVVmmoF/nwrEYnB2gu8hy+E7c6DGbhklmHa1Yj9+aMiJAlQ1HoB3vUSFISamq97gplKcSc2TNYxwCJGwBe6JGWnJHd5"
    "us2S6QIGb2dvjVkh6Zx3G+Z+Ckp8m5Fomlscz3eRfKCE7HEgNMkInOzqH73RaZA5Qrd+IlF4WWWsGu2ok2VHvSw7a41U0f7ug9k+"
    "cWiHaCc/q/R8NScxx8JwWxITkqt4cSZW3ItSGMLF/uHFUnF7dva8Tz5unIdkXThFLhhW5WKZjkvgE4TLO6PyBPYicYAIOogBEtLF"
    "qn4iExUntdCrPxhmQu8aV86vOi6nyN/cKeR/7X7ya/cTX7uf/tr99NcuEVcUNew62bDrRMOu0w27Tn+Kzs+IlFLO1FTDrhMNu043"
    "7Lqan1FmGM6kC+bA6SskT5f/xhJRcS2lD4gxlpaWspuXoNV7kRGZFwB/8LDXO9JJh9eVKv28xqKN7eZvGxiXgzXjQHtsNftdQPPw"
    "XnRuohJxTaahD6voLmf6femM8ygOXO9V48dc5xaujI9qeR5x3n9LK6Wb4Xlhi5DVrXBe55belD8pcnpm6HTu0ufsJf4bgjvL66xY"
    "0W8I6ZkH9Vl1Np8jYk1akdw2WAhB77VCFUmEEpHq+ZL9qNCG7SXiFlxIGB+HOLKAnZKVRObZ9LVPmFKFF5OS7tejIbU+W3f+cvrz"
    "Jjr0l9Cj/2xdOo0iXqE2qzwpo10fMABZBJPCBmes9YsEMCBVi7MsqK6bVJupXSmt689SujQmtuMkmqujtGJ1lx5i41VHIk307ycR"
    "pDNdMiQc3s9Dxfu6qKsK+l6YCjst1aokl6aTYifcRDsTlVokpmWvdpM45I/2OzA64NNygPTRxB4vKhTQ7+xJieNO6jC/u5xVNTE9"
    "d3wlZzmLItmcrB3PeKffeFO7LJ6tV18aNWjAXghyRFWO2LkqivJ1rORC9s6VEfi7MnwwdAsI8FTMq7W+fvAZo0R3SP6R/OIGPHEj"
    "VvEM7XHiVWihx71qCYJv+xYu/n1reSGB/4lyIRSMM/cgeMXR5bLstKV8OZbnkszk+i5WcKtRK0ocdlk7w2LDS1+csbxr1AvHWh5c"
    "qp71PgbFR+cPP5bwA6Wk3fWcKi2d6McenstQkFxmJ8e0QI6Nbp9Edtl3wC54/Hh5PTueLY7ZD2PfLI7ZDxO/b40YtgTZMo5hZ6Cv"
    "G6pcW4FyFcHniw1v199wFGUGLpnj/BgmguNrhpc7ZkgBemN2PMFLxrwDcwaaK7TBTBqdgy/4WBIEjjVB4FgTA2wEb0tDaJnRtzgW"
    "BGOtI9P8Ui13XRLTp71qdt4kMkinISSonw0MEmJha87DyWy2FPuOUBsJGl8ImjNfzBj0rBieTmjTFNBrC+SiIIlUDwBmn+WK+bx/"
    "8ItFYeF44FkAiC2mmnVg2EOhg7waLjw4bC70WkghBeWHmwDgRoctyJQfQMnukNg0cWgwIDiUWEg2lhXCFykg2A5eGqSEFtIH0buA"
    "5AaMtNYC4nzROLtE73rQOYxlbXtT4LQNtAbHYoI5Ze5wbB41BGGVDxglQ4ygKR3hypyOsanFxJZ4Zc77nAhe9Uy6Q7qWm+wh/+0p"
    "tamjdEQstWum3ACnI7DKAStk2o7nZ2K3C/hOhGBUPmlxvxPYQTb81GCJb9/xmUBmS5mTPkjlDmfAOljKHbNgYrRtfrsebPtkkXPQ"
    "qn36AIl0P/4I8NsWNWb6Fom29oFf5Ao98Wgvhu1+WZe0+yXYyDwEbvoVAyczwjKdUMDkfinIDlFWMm1eL2+FLV4FP80FKbq05La/"
    "BAi4+XLYM1fU8S9TcNJ4rwQD/lJL/GIw4Jt3HGoKgPCXFh9cbsY9SfM02aSa8V4P5S2YydKF1Rn/iDTlim4Xl73cdSQjf3vjkkkU"
    "pidJcZ15mOj1Q0/429n+ntXH5pXxmJAEkWVHqSCKcnYpws+xLDmz/CFvq+1twOQYROelME1NhnQ2TV1ZStWrySTRDh/mpDLK2S94"
    "nWXcZDrqYqeaZ5Or5UEwLdr+o0jQDJ/n+pfIOG2Y+aKfZgUdiNnHkBC2vwmt/N88evTgERv6L+oN/XXm783TJJyMTj9cdudHrr4y"
    "iLhFwjW3KIAXF87A7guQdQZ1z5x+YczpQDjkgi+PQkZHg4v4hAaizkeQtCz8cVaFhEUBSS7chCv04cDD676SyBRahaMB/ajShs3b"
    "AHvkrsff/MflUdDVV+vyPtxC+HWTM2b9XLkbTBYzBZ4gY9m7wNnScEboxKnbPFG7Q3kwgSrEtyWvce3xs8GmqaW5M8he4PkmVRkf"
    "perw99S2bd4ODiO++JMrOj6P/mmd/PdD1Mx1tXdMxSk5y/pDSjanX/Nfb9P3cUS26W1q/XfrUmtQf3dwuVFrRUNaPr4aTN6ROr7q"
    "Tq9EDnu+rOCdZgH3txi15Wy07FZwPQdLTojNIZP+VAahID3xFXAI/rl8dpsCLs9hqJu/DJaQGoRApiFycVYvpMRTEgUk2D7Mjuvj"
    "1bREMv+K6lLzlSU8Lcsi4p3RiBXgWXqAeiXvBGesLmHeT/on5LZkeGNupCpSB6lr5gML4jyPZPbSkpLpoN4oGrMsJWwxCGtvkU8R"
    "ogDJ6JoUXhG/dhuqRA3HA70hKp8JiyjSUltSRJN3RpOJQUQslEtqBwryzIt7RdwsbSqk2TuqBA6SlVAMEuaG0ywl0akS6qE/+gq8"
    "qM2KAenUZSjWxh4Q9YDXPmk5I3ORsguDLQy1CCnx+3ArSAgxxFCuIMNJlS9Nd/F0+a4xCRBhG+42NXE4NlyrBkEfRb0SNZ9atdJB"
    "EoJQTX9mnfmA3jhrNd4MmSzaEYeiNJvlbNXfbZQCO1FxPJoeCzeDwL74MLL+K9T4Y9P449n0GN13LHU/ZosWKc/J+BYu4rcgqgX+"
    "eZm0VYR4Ui44nJzAHmeBTn9WuB6j0+/c4tyRMDTRYewelDotTVVYjWKpd/ozr0AAZbg76jjLtC5hyr8K+6Z7fyZRUqv8Nf/abQQc"
    "9huNkZ8diktfNdo7O+AC4X/DvYu+QdXrQEyQp6kv3OD8wiPpmSraO1kiGVKxktbBeATjypfuP+YQ3ZTvm88aeRz+77H3E4d2q3Eq"
    "9Nemk8vemrvNU/pm1BQ1uGTC9aLSTnAk0Jw5zWQ9Zj5xTqXsHdAl+vsyzayeBOpVxI3YU3zrMZ4M+++Wi8sbdYyHGrGrQ+vcF5yF"
    "KyzH1i8qa+36cUXrLn//sTmW9u64vest2/hic2pk9IUhmBElGUWBd3FFwm2FUMEudZwNkOPR+dAZhGFOdBwvvMPeC+ic433e4llZ"
    "hPelq2nTEiBix7Y5HiNnSE6ZklsNC41ceTQKSlYrLMeYgy0YkQEOVBTi3NiC9QixzItgAxcDrCvNWGKlmy2TIbNVizVVjiYbH7Ln"
    "WcnzJWyvrjDuaqApNRzJ4qkx63OPCX0Run278d4z/VKv9AJkZTVkQxQJ7D4ZyC/BISlw/9vxGcJjIztmTWjkv802/zbb/Nts82+z"
    "zb/NNrEsTRvn0+VmDoZ/ZYuNNuR3mW0QK2lco8xf0HJeX+Mc5fNTPODWb80abVamD31b36ksEAzWPjO/ebvZei7vt/3OZm/+OY7C"
    "TuQm9FyFnc2W/CbOwo7nKuyoo7ATaQc64TpJP2En8hJ2UFJ5Zf85TsLO4Umn0j24sSaLHggBZ646nkuvIw69Try6MIlv4cbDhN58"
    "AfLclqdliGrOtdNfgC0Tint8Ddrcdy2VP+MnnuKqPFOCSpcImE0Mrht2s7cD0Q6OKnMsm/bhD/4OdV8rzCL7w8zUxRjtItDSey5m"
    "4p5I4cBwu2atASziuks9akz+6/+gK0i8P58ywtvML6qPKELQnbNsLhxCKvWz5gCV5CGV0sIGKLauzva3GtiR+2UJezlyy6xiZADn"
    "GKtOqiz6FqqM2kJXKPxyRJWR0I68UeTzsUFOia16VBLUjeFQta+Tcb4M6QTw0c8x98SHljceLMWhXDX8IhJX5q3FtajAmwNkgK4I"
    "WIC+4/lgrvwgnR3MEOpsGJHC6eC1K9xAP0UTxXSfhvtHkLbQ53YZFWDqdDqYJk9mAbStjOZZzhE3Sz/up2WxD4shc3sth5qY12SL"
    "KE2fhzwDsxBCTgO84uGUMWRtr8k5ceOVCSRqTHa9mTAKgHLdHGiJRmgnX6YUaVIfBXj0J2GgB6MwtpzseSqrTGlFqpSoOW4TZ/bF"
    "hzsbFMB6GW0drOZRzTfbU3hCajOj+Wo1W/7OgfZELdWFl6MdV0dZrWs0SpuINHRkALVOPIN2lklE8XN9pyy88N3X55t1h7dMpTvo"
    "HxyoRRXar3e4FinzX+iDwkoOFzb3Gr26JoWhyvFjx3AuyjjPZfxxgrOK/hhM8FcKHC5OcY+z2nnUDou5HPzFnqlqeDz4Sezz+ux1"
    "Lm5rq5gf+YnalxUZNi7FnZRhZPBcehk8xt+WBuAtO914R6MOMHbxK+x8QFq+TmHsij/NSSuDkKqqebnGtXZZ6VvbMzyZGJjMDM+g"
    "XIcI9b1tMN/bFYjvbYP33k6hvXtTkp7iPHrGel+XQwIYdzR2wOh2XBFqGkO8p/NJAkB3B/KOvEuH8r7+uxfVXA0hhsPhxZFn8Liw"
    "nPLVHzBvoZ/CKX6xd0uQAAzeD7JniXSbnMqwaGPGB8hM8ddMMTwdqGDhS32uwim9nXr+9bl7gcd+Z/sbnO8dOewf6A+685D/bGJb"
    "ePxYRoY3C5tOdcKz8UeYoXaqM7FuJfaXbVfR3nfXNmHTBBvTJZkef5JkE21HdKBZscUcblX+jxDgT30N6rUTt8HP4blowM6XP99S"
    "av9XBSU6HcOHZdSCuCTpzNRg6ghU+aQ+OQBGb9iTs6JJdVBtZQ0aSyrOYpNYi9OxVXfMJV4qXxm593ccv39e7EW4/DaIxPhZIzF+"
    "Lil1n26nVXrLFhAsZk64BOuxA5M26yY8WEFWLMIwfVHRy41fLccGl/eXLvjBp8aEnyjUDqo8c7S/mbc4DeRsBc8NZ2MgZc5HQDda"
    "xr1s10sWANfzEM4jcGmIJsuTRUP2NZK3mQdagWQwtFlNDYHVZvM9Y7Y7uVww3Dk8X6odoAJ+OV5Gh2HMiPMXtkPamHw0rhLdtVPF"
    "51Uru9MkebupiBwwrKKxiKg5G/XPWbcHHIoilmikNNyeIOMb0Nymh8LSRlMbOo1cj6lxHVLT4L0biv3TV7XtpjidDhcprSMp1K9U"
    "l+U9WEApyvtwe8/5ZhJ78W13Y595Ru87PI3w8v30ZQtSET9tLmfSC8bfX0v8MSCFkx13w8GyibckVyqhiXEKoLXJJ623HqALrebn"
    "f66hV3af8XO16MLEiBqLFQMCDhorGY3yp30CG755WpyIQWeJLUN2BDUN+D7ydLRX48Pl4FQY2EfBVN1oj1WDzg8qj2nbsN/6tp+w"
    "4lvtvVKtVeQBS8PALMEHbBXhnXc8LArmChYiDF5h14jR6l8ueXe8dbVNPY0h6nHjQV0Vv4Q49HlLcCORqBap0caEWlvZQxoqhteS"
    "ARJGNHf3UbYOWw4BRqavyp/qjwQYZq1sctjkZ//C6nFFdm2/Lrs2UexvIaHiTiuSl8qV/TLSz+PGb1XtxezW7EXlEQlNg42vU+bG"
    "LNG6uRHololen28izM3rmzO3zdnZfrRJzFYsweFYV/HtbUl8ixUxE+gkIXgiORxjUkqWb1GKqhKxoRSe5RcWvK8Bsy6FV/ZGRFS9"
    "3SZJ4LI/bDZpZ7lCwhIHAl21Kohm3SfYdqpxg2vCv34u1zWO7+IYRK9AE+KLKv68URVLJdKmfgytASnPUu5gMZvPUa7Kuan32dOg"
    "z8OkO6T6sJn7mPY4HRiJm3SlOQN7qkCjx0qs3Wyqo2Dmu+ZnyxclsNgr2rzswq5dzNNzyQNWgU3XVRj+5qULM1gQRO4g1M2L7LIx"
    "b3zWXA1Ph5IjzaFu3WG+mGoKHL03muSnw10vJE6+HQVyX8453dqXKSWb2ERM2+Thh40JHDmZOM2F8faOJ+mzdVqDuvridoqD/q6H"
    "pJM4bGTncCcBh7UCVxqd8L0FqwFTnKYMocDVoAoOb5YkF7fke3wX5a+oZKov/dwmLYj+jCLrkBftObz4XJns+nnKrUbvsjjjf8XV"
    "YGideL/x+owkEurEBfUsfWV2LkGBGBTnY0DInr3m930QpMcCTR44LkoaiOYUU+sZJWo0ndMt9AWfiYvTXs4bKf+Lq9DG/dBtjDFp"
    "AzRHOzudb7baHfrvru8xKUw+uUbmIZk9L1y4pivpmuMoGUWyFYbX90anfpQ/vy2N3Wu8/ukn6m8WiLwOZL2Jh1LXBetpi8thFsf7"
    "eY+wDM7PcGOlL8wfxt7HT0zL4YDv+wCmwm60s935/ntm2aTeOnzI+ThHcuh8921wVZQEvtNuP4zvdEqRNSfDHK4R/UpZ8eNz3vtm"
    "C4Tl0edajWfxxc6RwGq97zdDEjdNOhLP+3h22p43efmYn030C59yNPYrQ5fNXDn0UJPzkH6m0/M3+t8zjhRv/kZ3f6b/PVNnTlOu"
    "8L2OfUjK8YNpysQm8+ebRhf9O4bl3zEsf0AMy/PbxLBUB6FgK3s2mtabPOq61JQQRdiWbf+aUknn4XM1GNCR0DSvZyXDgY4UbYyv"
    "FOoJG/GrKqTHSAPUPIwqJTCRppHQAkt2cAl+HdVC6dda0stmhwRWtIzuE/WyVExDJBXZVI+d7W9FnRJ3BrqtjKcemtFRFwwIF+II"
    "mtusY3ys0OI+a3cva0VrN2cgT+90hDfdtbMDxGiZCcn2VU71k5EcXQKqFp1ePEMA2Us3S6xRDgu7s4OcI7NiEfxub38tt/dQEBbR"
    "Ngt+zY8NeWBX7jc+0blzzJimXAn+oL+GOceF6neUJDDgsIOHrcbk0t8iv3koC/acltDz5A0q8jxhkWPYZ9R/ks+bONmzirBzCOr8"
    "uLeeckl+439/YGTZHNRnk8vDvAPU7QX++BqvpcC1P6d0e7unt3t6u4fbz+mT3FaaPz2pRFNqsaX1YpWaLvXMpR5fqq9idWW8r2mT"
    "28Oth3sJk/IVpFmSo5cHq0nzeSsaDZVx+Dma7B+pYjSQI85Rvdqm/7Ua44H8IIFnQNX5VCOZTLqsNjzW9W/m7ePGox1OGOAl0MSt"
    "jPZmlp1pMpngMl1TyXfknnkpdA3IJ9kx/LOoEuU9Vay5zQmd20o6h4wPde/YkIgTzMQmtTjv4DkG95xs69jtVQzIw/rZ8dDMjgse"
    "ogHmw1dU6vORjN9DnS1f0T3619LcbWmEJ71GT48HWUBwZ4OULicHqTXnRwxND76IvFcfLTTaMFrIni4/lDQPBWZ6uL3W0MgzDBtG"
    "kwm3eehohGUiYIi35DfmA1+I/OnUZxABPZPgVntHpfrJaNrkHwOmHJweiHRa5bPkaBVrluCX5McvnThzUycZ3e7eOnSr1pN5oEZ1"
    "06ivpc6J7n1+uUTYLoKHUBMbVaDVjsXwLyfJms95RN5JM6HtP6E5vbVE676T8uRWZoKqeUyMQsPBMVsTSuYx/euzSomtgG6e1Jos"
    "pajjMSxNx7DiMI4abAl89eQYQIG7wXarcqq5FW6rn2rY3vCxgO4NV0h+4MnF+wiCmJ+3dFzrydPCzNhPFqLwqUsAZeQBDXYtGeh8"
    "RELYfgr6zGIx6o2H9xRiDoWJ5703Wq5hsjA4A+I4YgOQ/M5NUReX9PRwEbh6wRBOa1XNSYgINZwWCMtG9C4Nx7nYknoWpjBnB1SW"
    "oLCIeCs4FXTM/SCl2HhdqiM7iO9EJGNMYW56L7RebQIz+aDRG56wBQ0fuw2+pHfg4FVMQ4nn3fX2Pf/vMrSf+PCpL6cHUkglrJ9G"
    "cNZSblwOL4d1MbiuJJ92g356zBuvT1LAvRtzbdQzbTieDf5qLbNGCJqfpNaoS1FFX5SYNcrEGhumk0ppNbwam7JqJEg1Qk6NoN4J"
    "Wo3bkGokODVCSo3oY/dTH9uIUyNBqREyapSadZ360maUGglGjZBQo9Ss6yp7i84sj1KDV4OFfY6JmoVB4/VJiUIDgMsJ/gz9wKHP"
    "oEGvlyg0YkhCBwjA9nves2UbDLIkhle09yLPYrQ08QmBR4Q+dkpb1m7jp9n4nFQdQWhp/Nbeabz5vhWlz7hsjv5QKEpD5AP4oXBK"
    "sH8KIKfMeKRnw9lwcDpsfMvos9fOIWu3ONkin61Ynk1GKdkNpiuiTNcTZbrpYElgOvkY0SXLED2BEFT0OcNmd7M6I9E7I5CI2r+c"
    "+/DhLfD4ebfZlEePeDDkZRYqAzT+3v71DksXlzhAyU3092rfemcQyMOpgknunqmB21AZdDR5QPV90Pja8sdOGG+grRfCIwESw998"
    "9r3Sxu/Dq0QbckwKnlosWFch8basGUvtYtcKaLtR//gqgMxYA/TWVaaVB0R+eUEhvlUeSMPWz2/SJ97tSF0SnC761RKri05FoXXR"
    "AXa8LtpdVcQuPhY7vfRGiA/4tSrCK9PxrXqSjDgK+00FXk4FPcYfSY5xK2qMTYgxoJDBikn/f1cW22exWFSFzTu6dg/sS/bJIp8M"
    "2bi1a29I6CP9XRTDwsTEZinLICZqc/wAdhj6N1AnQdvxQCSJH/1fvEOJjSiLWcmqOTbqGTbK9nGq3TM+GtgZzBWlnRY9y591F7kv"
    "q6+aF6sG91a8HiWi8BnygxKzPKLyUGl+WyT5WP13hnqdMCxHU0vedIw2ia2rXfWxj8HnjKpvfnwyH/eMD+EV1prvP/Y+p3kmlcQI"
    "SSXTwxmwIcge6rpTPFtWcgDKmynqtweNNw9IKdWpy1HXCPi4RxOOlT/B2OdoBoOGLP56JPmq196qcS6GeLDIGcqdY8VNNMhomXE4"
    "hflZpcz6hUXSErdoS5KQSYd0JI48W8OrAHe3yPUI49bIjRzqqN8UyQvVPlSCBDBxi8EjE25Hq0hzV7Q0BGW28IuwFNm7KsRZFdbD"
    "jaI23LH4RZzabOqiqPbS5mZSnjOh8vT5EeP02YLYGGRVe8uX8dfCR4fyO1MrYuYP19naHJqLy2mDq6sZ1hyeQxXoa/wJ+ClAm4mf"
    "QQBfAQ4FU5DJhzVUmExz0FCai4KPL8PRyS3sLTALZMKhdSYmV/2aqD2sQ/SHgOwHGrizQD7VR5u92ew88ERtrH2DZ2Qz7duo2/2D"
    "pXwWP15MB55KXqTFEui8ga77xVXzEgXmLfT0brWSfuE58aThTu2yN9CJX0xt19L+BLU9rPcfrLbHH/vj1PZys/5Atb3crCq1nVbK"
    "epVdqAdkJXnKn/xWrerwKNDx5Z7o9jF5ZMCuZSISOxqdt6t8K/mi4ANixNu8bHYcmwYQzQJZSqS/bAmsa7ApnOaS5299LyyDQnHG"
    "HvZzPv+F/RTIZ3YKKc6ouvde8wPlN8MNyYaB94ejcdOWhCrZb2Qs/naCLccxQp0XR4Y2uwgVEWhEhRONOqkdxNg8orPGYAYivQpy"
    "l31oykC7sE9kdza2CYB0EvHMfroCZMN5agP5F7MGSNUjM0DJc3E91eVVgg/gtNpKkICYLfTc9/t/ALcxb9ikRu7Rzx+wAuVHKgk9"
    "3oA/MAxfR/L7/4Id8F3W+OorWj1Mxekl/bPY9F5upXS2QUczsXn70PYMSO6Xrjnfq0nmTm0jQYdpGYUNIu+ZaJCmNpbqZnuBTgxc"
    "7XlXe6x3nZOq1ct4SdBsyWKEHUxeSHAjx6PEco5CY4aSkUhsJEgpaPWJXxqLsKNCTHHL2SzGwlkMTbYkr99hCljEN/cc0tePIswQ"
    "1OHde8Vitj4M7Dc7SAeTP5PcfnYWyWOksiR6MeLlnVmuN6yD5XLUH9J0nUG7FVLUMiQwKFMPvaep37fxdMsvgxamXGVBYBXhS4dS"
    "1FKlqCXvV/yvb++5vFRuXKkpbwn3DaHq1VV4r633aBNSejx6m/Q1eYme/qrRw4t6ue1dbh8xbpVPB3uzwrP0TzsORHIjdbNKWzXx"
    "stmZJJVFdjDetlBkfHOB9cozz+xnpWXp7SoLOnfOe+lMsC+0rXz5TcVsKY9Tewpac15vU6BnRCrGchIDZC+rzMCOOiIGg5JCjGkw"
    "ZQJByCQL+Ux4zP+STnnTRq/ThXZ1It4X6GoPqiVCatlLcr7fULegrjd7Vsi+aWdSX73GYaEreg5tWZlrT6gpmTRnVRVkchOg7NJu"
    "RBe2Gr/RuljFd1bmzo2D2x1Nm9dCMkoX78t7wd0zubvSu2WKcIbguWFe0huF7b3mtbriKytzJRXBSy/S2X2memNFcMv64UoM0R5/"
    "8LA081egvb5mcUEWSoZKG4NTORxH44CvGZTy+pobVjIbAudafThxbmqlScTn9qMLe8bIE0QkFGFpMAGorUczfiJz6nR4A9MoQicu"
    "l4bmEc4o78C0xqEFE6Co8YRNJyulULBxFlyIhD6y+0LzcWDnCgsTo9doea9sqWUT7294H6ZNEiGcRH5g7lkagrV8zHe9g7FMz8wF"
    "BWdOOhPXBGLzkruGoHmXR5GvhGm5JiQbuioHZdem5jZXnJihcww4Pvx/DFLVWRcG16kPZxsgvOhQEIKk6FTEstJaQ8d0G6h6ZBCO"
    "TQXRDg9tBob8prH5u5tGj2KnjYwPDxx8NjrVOfdnr9FbDPN1RwI9n27Yl9uMkxmmKXtyqbvEuEXnHP27zXbjzmH3aGtrTy4Ul5Pn"
    "7+gCswSIocRdf6/X/X2/siMw07dhcwvjBOWGmLBTYnWWgE1yYuc6ITIO+IFNz4/4wYXmxwaprMtdQzNNQuJwt3H3LjdVzIN1NWvx"
    "/nXsnmK52T0HKdo+Scty11ubCBTbJSWxJQLbrpHb6BSi4mR07QePZK+2Od6rXZPmXXrQbvcuO3mzMDQDFmZ6uEo5v1YsUJimwVRL"
    "W2escfhqjdnnjT4TIHoia3vL2uYtfWoUbIa9v5jnfZR5Ijb7AI8F2C1MbbClmZK0dwNK5iwfNNggjb08ZNPVjMEQ7rEpjDWN3x41"
    "3rQ7gIoRFMuWOCNcjiadWtMV1/dULBKwVvhFdRCmprEYxRncGlzGdOWzG6ADs1JWzckSQbJN0Zm2Gt7AxOsCLkx5geE8dzwMia5i"
    "SHxMLQw80qUXX0/fYCACPhyjSDDEAWho9BNP1PEe5syLRWTLvAX1REwg7ppmyFvBqiMwA3Dij4fTZi7brF9zif+QrULSqEFp7edD"
    "94fopjWPWK9thQvP7IY2LLbrARwhyQS22h/krNfw2eChSqdbFOCHmr7h/dAPfrF+h6Y6Z40T5DlmSm92o9zFPPQFtRdo4JPh4tRw"
    "Gs/HtIoCcmFs6uuC36nkqmwY+xgyYiC8HBqTUavh/tpK/GkMCDYK//m7dTXB0VL/kJT5ezFFSoHZNp3syOeKupvADJFzUhIy5YiU"
    "OPkb+flef65Cq2oP4S+zGy+f0qhGPdb6M/knVIZ6PSwY/ONUIlad6FJH7nSCd3Dngdx5cORUpk/BXOJ9j5EAZXcyPCe6PRUz9bLl"
    "50OwqLA8riKyBFtbOu/mKqRWEdpsZ7WaFSPEJg9v+sP5cjjQqWkHSE0rbFnR0K6lxZhBLy/Fy2ERj8OdbenHsC89GUeinvuLHOFo"
    "xrM9nhmIZ9EG8DcgCUqx1SObF69Z8WqbA8aYeZVTkgxLNyT/XYtTrBHbjrZNdQ/VOi6LSyawh19V9RlFHGo+fEQHvVL7ZOYwbMPc"
    "5+prWeO5Iep/NY3K9aS0x6+HYYSXW9bj3PDo1OGc97SlVgAGkER29vcZfuWAO7zEYp4Ocfaer4xwHk1fTU7rkl5/L8YXPuCtfGGd"
    "Hg0Sm4EqIS8sjBa9qdmwStzTpqn5tZHOwPqDY00vheWwv+JFXcKRBme92CQP5jMzUKqxkcQQ9sISgGRSXw91y93c0UipFzZPJgw7"
    "xFH1Is0KWrf6vVXN+a/eZpBpmeKPC+6EnTwZYrj0aXU5/UgTetEfUkvHw6bcajUe7WR+GrS64GbT4Ub9r6Z8rPizfHrqmfLnZ7Pl"
    "TFbmVijRjpbh2r4TWCVkASouCDYEXtferqHhJBJly4G7WL5mXXuEYrKghZ+xB00By183iQTMGaq8K9EsLOY43isvlURCf3V7A/x/"
    "VivvNwazpfFeuNJ0V2NBXjHiQw3C7EYcmHNiYle2Q0dp/+bFOpmiv1r7yPTFJtl/X2ahwYRj14y/7KgtKjs0fWCvPW6BudH0Mb30"
    "9vRFBA+h0BDT19fT/RmiWJZJSnmu7DIkwZKY1BmjZKGivtsFtifxPgio+QvF9DUSkTmnOS81MzmakVXwy/lobuuhWVZ4Z5Z/mmdG"
    "e8SHGdMx/1oG0YcT01Kg5OsESD+lKhWdPyXSZ1HWOWqMV49SbmjEmDGgls91WoeIPjVCzp0AqVTEKOdp18l2cvLG6GG3m2xrZ5id"
    "SeHw6/oHEl5FL9b3XhQKMG/5YODGAcki5iHfOrKzxT0EzbEcKPDqVHLJO828BedvMDv6GNb+YTsE1JuHyY+vTukxnn5fNfoyC+VK"
    "W66ITn0GnzJytMNX26VX26VX20dJz9Q/aX1G6/LiT1mPOjFz5OKz7YFOUjQ9F+/omMYvF1/oOGf3IsuRfTFyaKEA6tdOxQf24tX+"
    "UVbMLr9NdT2TNgxW8oPNgLLadhtb5om2/wQ9/im5sG3k46UQa0JGKMVtCq9zjw7US5qseXAk+xhupNaYGFmNDFXeTSeoaNRBJNm0"
    "VAFxhS1Gk8owUhY+EAYFT0pKPtm1hD/G4RNELjSuZ5f0rLB/Vskv2423LmTZlRbELjd++77xptN26l7DuXpagqQGwDTj8yHtmD7s"
    "5VINDeT2PY5IRk2TEgsGqLeKBUKanHe86I0CXW3gokeCvxYyZTudaZuKPJYo2mMeHTVzDRi6cAncQnzoGB9KhYYuETpE4l1Z/K7c"
    "t1ukxrP6c7Nc5CRxb0kBRwkMav7sSzpshtPQr3XXF+vx2wgO/INKl3+2z+Rd/cXRvNWBplFUlj6/NjTLPJeMz1JljyEhNgjS+pHU"
    "Qj8+yxzOuzE+NxX4pNRDGo33KOniD/0XL+gl333Bv5sfG7RepcOeLvnKLpxTLZ5OyIbHJDie0P5zIMp4JK15fgkalXpHQdLYAhJE"
    "VpZKkKX+hIVBwPf+fN5srihBXEhRy/ZKvNP1iuemEkvtLE5J9iHvuerSFn2Cm/ErXfTIzjuPjIW/E4vYTx77FpTRP4beaw/xGuu9"
    "dWGV03zBu1KPN5gtqPa0hZ7l45OUXhqro35pD3aqNdPxNe1cbA7j8dluvMkhabZsuD6/dif27Kc3SpVXo/SFPTnYtDy/KE4rCJkE"
    "bFqHnLSZaMCiynIihyqyHdMev7TAVCcFbX/7yCWOFMGJym1HpR0M6nbs19H+f2ytKuJOefjIH3Jr9FB48Ac6sNFUlLISvh3V/UgW"
    "r0tw5UQpI7k3l6UI1buz2pdPTiSqAVtr3iuas23TwYxPttOyUR+Pw8Z0tDGR/4heZ0mp1QjL+fZRtUu3ektM7nTc47uu37+2T9Dx"
    "TkvJe+NrVLBlZDdbNSOrmSoGu2dL+8Q1vH47Nb0sHcl2bX0v1e2f1u/CiF2O/VNfdqveaKPlepQKTCZ3V9ATax2NHWUtJM4tqU1M"
    "F2SuIV4XfbqTanWgYoW3vmq0EUzf3ol8LSyEqtJN2wrDCZsEMrZALoY2BEr81JlkDQxGOVWQNh04G0xZ7L82sCqjIBlMyyIpa1wE"
    "orBJVqPZOLUoKcVZPh9qMhdvuprBRcrBwLfnTzhlQSPnBfHrnN5JJEKVDkk5IrVfre5+HiU9sSRpnWf+Ouyv9M778E70/igckP4N"
    "WLGji6vMr5Qg6/NhurB/0TVDVLbAn2cetRhdEaGuP7IkY3FzDPYt1SANw99fpaH3P3n+3af0Re5K1jmYshRDi+niXDlID7wWpQyJ"
    "iTq8zOpg4uSoqJMRzxwMMn1f5Ghxz/XzBekqRsnhs1jT8CTFLrMJyKYoiaHQ+QsFEcjSgJJWbhzGfBjOg6OQU/xm1/liQAqMKenF"
    "L2/evne6oMPqH7kzvekX/sigWBQCbDEz4XZqHycJd3reMpKB6IXLGZ1W7LMslJFTQuaFPcD8ZjUULkyZ68L/hTuDLtOK2m0A8RTJ"
    "kHP+EweOvvhs9VwWYKUf69UisAeFMxkQ8d1apIXN/STGYiWFIgDZt3zea91ju4qxecb+EurlorvWVWPUxlBiTgrGnh059OBUKXP9"
    "GwbvasrGoL7frwPvT2mR9Vd4hZea7Brp18I1GH83NNDdTFBsSSE8YUvVq4UzzFFt7+sFMa6tJsYs12qcXMnT7fjpdvx0uwThHRkD"
    "Ty4ZzCm6dhWltl1gAjqDNvW6Fcw449lOBEmub1ePwvzsrdcdQpmBJumf7aNE17wN+8a+FfaQLQEtf3u4U2o6S++eSHlyGVQ9En+b"
    "/LTyunEoJ35i/zCSpenAt5lExmZr9OzZ8gBJ2UEYFF19zltQU+0gtj4tbzEprSKLKroz/G04X75WQZzdM87T4+QVWXTiy4Tcyrbm"
    "VmO4IDk16oQMZ0Yoo+jrwJxuMl0nTuibbXqfY7353yyRpAfNTt4tq73nQz6CJ9tzu2NMtiPLuO4vyE0YrpJdqo8MhrR9DLELTbbL"
    "+xCuBfPJ27q4aHfDPM4bFFWuxbUKrK1uG3eya4x58KuLaRBh6yRfTIZsnbRaHGdriqI8GBaj06mJOcwaBam07nDkM0cJC3AObVtA"
    "BUOVThorh8+E9DReRr+NovGcrYojoPCI/EukkQwnonkD4ZJyJs/zwthQF7x8FiJLGJspjtbr2WwgKf/wF2d7YTmjIoyAN8oLsIdF"
    "eS5FY3K52jG2sAYWrwgnRvnOLI8EXTiB8Zd+iL236cgvYH4wRmQpS/r2r6qACwMfhBQPO6FlkBNy0gf6Z2wWKDVN1HxV8YN2BHaL"
    "zIoTBtzBq4vrGwGC4eE0MIOo09VszMNH5UrtNHbGGK45UjSsmAErTIcjuT6Dt557LF+whAO6E69iJ7BkiLu8WclSNipWfmgPsAkw"
    "e/zuNvNoOB0EEU7bMV4I840440rvcmktLjLDm36ArJd4mC99QZVL0gnUMuEI9kkqermE1nSSSaBDwEnCSY5OgKO+foO7vgMK9fUC"
    "kX1WkRxkjqi9Z6UPQ8BchofN7XDMKddnI2Zsl6DeUaLcKETMm9hSgMdcaYlzjObm3mw1PDyVe5ndYJIC+tNf9xE+3Zstz3hshXHS"
    "B1tJr2SrX7oFXbKgZXQCDjWEGX6XZDjY7h3rzJC+MbFjJ54A7ij2GOMSHwsDsqFLWFASTAsdOa4Np1MUNlTcC8pz7pLMzQwTkvJq"
    "avCzN5fuqQ9+ppPg+RlDjgbSAG73SLo8mI3Gv12O6yT/Iin5b26Ivo1YLfeWogFUS9i3F7C/uHzNhZbdLVe/+ILfq8KTnFmILDzB"
    "2cjNTjZsx7IhF/eDmtIrBd1by7mDq7cVlQwEXlfXQOB9u67Kb2uqzIICKGslmhXLxsRZDVyEqlmzJmnBKsjZHyPtliuq0zMOB4gW"
    "Y1lG+10Ls7TyLmp0biri7e8NSTSrsBSdyIWLPL8MzE+4LlGIZZl7VLw+ObkFubhhrJyd4HuZFGAWY2DZtWxI3Xo2pBZkg1rkdY1K"
    "7f63Z0GHOfBssiFxCzoPxsylBYQvE5Lj4zIMVdziJuC/w1VcmT9uxAS5ZS4/kSx8gMNhSGxobUqBDCbEB0AtjiSRbSTLdyRgiiAP"
    "ll8d+dXRX9yxeoX/TNO1S1z0B7oZVCmRmThxo/MhkaGJTp8Yc6rMp1quy0/lmVwoLJbkwVRQDVWYrCqtZuWV/FE+UA40toD0ZiJh"
    "ZuiDmCMmILlU+8lwwJC3j+UFx+PR3glDk/m2CUwWuI3599/f4s3vvy8TgdgaPOUgTY2Mrg6MLsVFO3jzfPr/pHFDAe7VnXm4Mq3G"
    "xUtev1tloJnfYeAs7xFRkF6rwUZX1BT4TReBc1OuM+bTBT/4o3LXcULaQg46w1/HoAELRGnNM4bN5M/Mj0qe0guGHevOMm38Rfn+"
    "E+6HTDvjIuXW8/SYj1DHJPRBVIVj1iSQT8EsCqPpMdRRXICCewytNbyRL4+hTiJwAleEFAFa7zHNE44KkQnZ0oyNY3NKg1jV8J/u"
    "liTpEqcNu9Q2OxZMbsdT6NO6kPnv//F3f061NDXTRJWW1njpCPyYJPmKAjhScnDgZ1or/4ZPV8m9m0m+fjb3qwvPsMxC5IVnV3Zm"
    "5St5tB09WpaNE8wqV77syrw9non0KivBOozDdXxWsYy9hTy4EMwR/uMHYU258GM9wzUZfJ0jHi90R13A3zvzATjGM1qoEu56NvIR"
    "Pc5GfEP22gR8Ba+jF1P4Mu8KBB6Vu2VMxJdcy7ORjnmCJQ7xDbpn+0C1RhAwzO3ySLmA5Wz2cnSKOSDbd6qQJ+bm/cbDeAyuz1Lg"
    "RAYBmXcbbsyDRwqFjP3lPq5k+u695FZyby+VAWvPdqpdkxtPpZomMNSEdmZmyw62mHSZgys/XXjM0Sr6sr+T1b8L5O+7Tljwo2Ns"
    "bqBmEev5Zr+S2h7vlQQ3frhet4dqdOXir1BQGLMFUG/Z2KwGYPY2nDbLVuPwktbwUVYlzN2iMl4S5Ed/s/y9n07LruZ0OqQnIrYn"
    "3vsTIlxlmMqGgSqffNX37VlobTfqLnfPVkH9Y+iCm74SXDAPpzEt+cVZOBrHM6xplOgzZ8svO8HFrnYnwpGpM7GVbGuxiXwU1G06"
    "U7OXxcfZNUq/NT7ngWVMiBdGhaPD8cxnfy0avUU+hbW5mDMfcsLqxj3KcQCFwx9mjTVupUQSOPO1hJHw0a/U1CVfhyIzclZxXJgE"
    "AhqPvU83bo16LuCFZ23YB8kum1oaihAX2bVSrbZqUd4uSV+K862k92BsZxwBGoljKTiYo/Fbk07Ffbv/OFL5XAWgDR+vLJrzs49n"
    "J666vClTdQ0uwk5Z9gJC+gZsd5sQJj00hEnSHu6IW5ImmS+ZrVM1Ejpw/F2tbDpxxpOnt+KL8yRH/SQvwadJ60n5Fa9Oda+5tOii"
    "lmLhdxpIbmsiqSYd5KZUGS40k0wCgx3GbS4Ru2VoL0svzxsVv1MM80lWhTD6ISCIGFUQRIw8goiV9+y1vabJ3/qsXo9gQ/krbX2z"
    "E32lo292vK+4Z78qfck9b+5VkFV8EEjReoqKGruJDtqEx2mCOIax/OmNHw7hCZwAPJKTozDhYhLCh00UE6aqSjzzhsh1p/krtBdZ"
    "sk7DTJ8BU0aLREh/tmell4Z4cMIPotjJ7ck0vKwtL3g4h3bE2VqkOo57vqaTi6rUE+t7LoqSYG5wYldCaePF/XTtshWHEv1jzRZF"
    "yWxRWLOF/IVlVsiOwT8xbIUanOS76CF5Iw6XKI5giig239eqGElNRk80xiwk7pCUCCASIz7yrWU0OB7WJ8d5DwJNsTctw42xy1cC"
    "9iPhxjlfrU/ZwDnTMUUnv8ZTLOPiVAbZ3VQGsRlzyYLUpe9XDmJbWYzYta7NLNG5FzthnNbVTlbef4dZAJlNy+EciNnD9P7BHEsP"
    "DNbfxEL9sTZwsXZfmU/UKDZR1LFBuHCalwyIOZ9gPXyFnEeqtFxqy6Vecu0PGKCGU0jaw63vEX5lVxxf7Q0yegD3GIuPkWmm0JAw"
    "WQZ7MkuYF1qm0aQOrrkE5SazO7ogEVQ3q93G4UamnQ2tOpxnerVrV0ZFboGSUgzZmri9vT08krBpGVwBTuI/W8FYlMfBjXBpPPzB"
    "13E5YgMtiBq5Ez9F41SjgW2og1mgQAHEjWcBCZKi+PH9eI5sKlGHymSFVF2ddGAbi9tckSP/aYPRZG+YiWHQmoIb7w/HR+llZPGb"
    "8HyrMSvjOZn/GCAna7zqSbLyrCcGLAPn5N9vy/223u8c+TYuXMD9jt5/EN9/IPcfHMWHaDlJvUZl30hlqRmvtNqybuxqWLOegi/B"
    "xh0Fp0QVfUxT9DtYR8rwscaJOVIsKH/DNweFho5L4JFJVwt0axecAsw1jZihBUUyMBxUoLsZmrwxp16Pltub6hZ/1NHtaF9U3ohs"
    "sZeQxkToCA+yxEkmDDF3kd6rIl3XiHR0aFUdTl9oZ7L7Tze8sZluHE9kA4Ca2j66yb2jW7NxRNtGt27P+NfZMb4UtbkOTRakbenF"
    "vdtzltviUglbRj91GTMuTMykX0nAGs6bKMsK9NOzaQwNLYYns0NIRGcZPzS7U3tqBZJg4n6cObahFShVaPrZ1AdCtFc+CbaL2WTY"
    "bJ5CSjnNwq1nk1y9z0rVu0WyXs3Qf6qIItoIZ1M8/B3BnXxn4CeNGGXRiYMet1f9vnUxpwDiUlRZe74kGfQM92678eZ7nBC/tTuN"
    "N9/aMMp7iixo4DLuterQyD0AchDk6bHlca1rupgFKBsh2ZohQ3xS9cY117zJAcKOUy/A7vKRuwShkOTwIUeygjnQmINGS829sowm"
    "mmpI2pMYpG0o8IlndTb0xZ6t3Q+/9tf0lcVWrAtk9WUGSQc7yQVkg0tHwpnPLtSbDZStmGu2MKHrzTBOXePRjbE6eNkQ91lQNhuv"
    "i1i7eG6YWG9L89c0o+eTGqaI7vOpT0qo+xip2Ajl1iHyRmbbp8Ljqh1wPRBsgETAGrRGfvqZ1DtwQa0jZdFYvKv6WDzFxue0qxX9"
    "70KyTFMOdHmEDjQfSQuBmFfWIy5pVlfWI+6yrOhf9jB/Ciuw+DXJl8VN/pVWxi/i3Xvk82yJ649z582TTyNn4APEaQSPdOm3e+BR"
    "BDaIEfoFDBGOrIJ5VzpGC6Xv0skvFDtgYXEp7e2oBR4UZdTbvZuy4d8zldO3HpajlKt2Z1LlSZThd3hPZnR4/WkM4mfBJUgoHBzg"
    "XXtgrn2686Vs4hsg+24cKehQElDh8H1A994czhhsl/+JoHvpkpr17J8RhK9c7rgnSlC+cvmBe8KH9A0p6B5u2fxakILRqTldFpLm"
    "svN1m8lABo5G2FFPFv/Ba29SnFt2jxR425QnpnKVtBr9JPdlQH5ZLM+Tj9Cdf1RF7IV8lQnCSmMHZ3FiB8bs/hoySp+OsvhHiYtS"
    "0wTmYsUsYqGSGnFYzD3qyRTzpOWeLObVVA1c0tZWMWdTkmXOiSizi1gfAZeiJaPkVl9aOqx+mYIyYqD0K5/gn7TFM62H4aCUb9wP"
    "vnG/9I37Fd+4X/ENxLde+224vg4acX1dasX1dUUzrq/T37jPn+Bp47cj+M798nfuV33nfuk7/t80kxBjUSQR9CzuG30D070M36ab"
    "8ej0VGyfzeIfeujBrq57ol0Y57Iu2AzsJnHj3EjIPYNmUPxDqOjo3x7vGdIyrU+vdPL99h9ppsfFr3qsgOTxQek86Mp50PXOg25q"
    "D+aWKamGR8MYI4bVpLeYABcBVprDI0yatDtPtN1WcbexQDVJHyWqKFMkywe//UfWKlNGeR9t61OlUlNkUmFl72vpKWIp78kH+mT8"
    "hU0opvxtuhT3m0DSnibD9UNuoE0pgSR1AyduBQuQpa6chDQ+qXyF58ptWfwHOwtLvFPy0NtaSk70VKvxdi0xJzqwlDDxivvyrcN/"
    "e+sA4N6+k11Trv6Q6Gxhj+QyeDc6fPveNPftO2aFfL7N+094ddfsB83n27Qd7KVpKZN5QdAQSfVQVxgDL4MfnWT/4UBpvhuDUQGq"
    "uUU+GF0WJPaWq/zLplPENwX4tgBp10gGWhCzqFTR/UtDPEAPM5o6P2QHGaaWF2tqwpXIpwB2jvCFa+v4URxXr6aS17H4NTOlCKET"
    "bOX8eVPlmBqHn67eWiw8PBfhNUgH4nd2rulKjkO0+Ou/Zlp6RSe/dutInqtcTDyB/uYmrZYaz9zXtTP3dXnmSrE/1HGFU289S3ZO"
    "mRRvbSe99mcgvp2hfGN/ikfsmRuxZ4mu4YxdVY7Hsx47F+zqsgnTbNeZbvXy/rno/9DoQXalursD1IuVFCryly85LZ65eY2yKyZF"
    "t+dmBZ6rnBQKEVQhsHtySbe3nRJNcBlCyWPRXjMt0iBenJNassuhwL3hPRIT8tNddpHmDH9B77Ki8SmaUM/dhzg+JxUQRoP5+nq6"
    "pmPXdK2UIR1oupgUd5rsiTCvwWs3jV5fT/29jOSov5Vr4jVi8yp99JQZs9PuaYCAOZokJZInKc+H17pNiDQnleHReBxL6qkhfZ4c"
    "0eADpsCKUcX0j4f1eWlUoz1WizLxfuVdAzLyO408ea///ppa3r2XlbrmLfYPf4LRd++TMijqG39d0Pq/pp9Kgtf7NdTjbIqYGb4r"
    "TR9sNv0Xs0BiEgIAMACQ3CSDHGcqXpF43nspXX6V7dWkzF34SPcJwJ1nAgPJPIdNauDX3Jv3RcxMBEw0qdX6yAqUouEzF6VN5IzL"
    "p5qmMs16L/0st2SKz7zPYovMitRqfxON8QajPO9v01w0w0y/aIZmjTfSl6NSIkyhFNfFKrYQaA1fpqtgQjOp+m9i20Bx408kKjme"
    "SCUd9w+bRPPkJEoF3TFWqDdXqA1fU6/puNbMGGpe8OC6eWPZYzREGt998tgYXlk8wRVM3qq0HZp2frbN/KU7NbBVerNwrrPwB7Ha"
    "fkXvljJEpC4cs4cclpStiT0GnickiTgCfAsv/H0mnoDZPJpz057yOE/92Lp1U8ycR6ANlOGnjn4bMGEH84VuGi5sy39Nn+Si8GGm"
    "vkZVRun8qgLqND3xF5x5BXTnJv2232gBI7DwVWprtidFaouLMNmWuPaer612sizO3ONuOUWtdtbEYz6Wb2pAZsood3oTevUKzN2m"
    "qxFNgoJt/igoUxbb01X01krfMnUuvbVKLOTTG3tcn67cnzcGVvxUAowx1UShPjU27NMbOmupD8IjpjwsOgNpKLjDvpI6FxdMLTiw"
    "a85WNO5kcSslCJ117+TjHTunnvBxF6/d/IJRCLYp7ePErhYHHbmkQ35hi+Yp/UEj30HHoQl8KTBdgMABj97gUf6jPEM8qw4/f8rW"
    "iwGDq/GHTlfgZtgrvQGz/o0xScF4gr9ubizE6EqS+6sjNu0G5rElr6z/4uYo/dUxmmxojHnpmgGspCkux1eqnYFfzPSNW0Rjw9OJ"
    "k9TNDcj0dNrrXKSWOy/Xro4QItftfY/Cphzy+Yw+4Ud8PhNRk7l7Wypw6ufFi2mPG0vUS0cG/v9ZS5C1sKO39Pst6bSWAngxA2/5"
    "eEvw74ZHm+FX34R1V8+VHtpVyRBdt4xuv4ha8EZ428nncUf7VNE+S/TpjRcZxb9XVduU8T9vi1wX7mf2pgQPRiMZsOb0tzXzHFM9"
    "nTsIyCmSewJvvTjc+4pehkAITGLgDzby63yVQLxnx+vkv/5PS5ztMKw5IiTdHkV7kYiaeR9mfVNLFjpKKyRLybSTzuba659gr+3U"
    "GWytybbj2Ww7CZOCHC5gZRcPx1qR3bK482Zaq6Xxk8875rK4A82X7PXNNe3EMjuvKsnF6GO/P0el5NvstzDGA/qbXo+tIXWU9/9t"
    "FnZpxcbLtIoXOXwxEK38G2WAdRMKsxX9x4b1SUYtLWOgYA3nzXv7i/zaBP2++PuLX6m81/v77oXG//e//t97AWNxPj0dg9DsCqu4"
    "qXLrMp92mltXCMC80ij99neoIB5484q9ON/Qhb/wdb/E03z+lqMJmoPhaRDlcurnK9FNOkjORhz8KkUE8S7sNjpt8XV66tQFtGiW"
    "tA1slIBjzbdRPWM6vNE4Kw2rwgXJwKEN1JRjymAMkUbe40Cpbx781//mUgAK+nCnQZuns25qYnDHXc5aXgyVUXJQkeuZCdRWJrm4"
    "IvdmvfHo4pLtgfi0Kejho//63+LhKPKJyUXOBQR/ariYuDibXs2RcJfL2SRfjvq7foyYfkGxGq8tlD4ax0j7w7xYbl3//+y923Ib"
    "R7Yt+q6vgByxdqNMEAYoyd2LtKSQ3L5ty5eQbPfah8HwLgIgBeIqFACSS6H383z+ZD/t9/Up50tOjjFnXisLoGR1R++zliMsFqqy"
    "svI6c17HZNCQjXrs6delqAco3ISI/YvFpLIpVUwrzHfLqZUDZyVQZWhiUAxzhi2FqPuo6Kcl4DsremVI2Mjp6cwnPxPH4JlPe8aM"
    "Zx0Gl8iFL32Ylj4MSx+aqzOFDl5atyuu0DZXfhvWtAIiYnjzDW/qPiFPbdr8an3LnSLcmY6G3DRk75PSTMInHpczmpLWslyvRyvC"
    "RJYY+NV0TA/b8ZzwkG5yViPB1B3JGCZw8MEktH2kuhO9NaGh4JZqcprh+OLCMLtd5+oW9ISyDVpdRP1jq0bDL6eIJn8a/exWLIN0"
    "YqY1n4S7fuFmNJjf9Gt20ZtqEX/ajyjR6XY0WC9WIkr/dbw6k7FGPQ5CW+VxU+AHzWcnL0UVLcfrwes7x0ayspNofUKq0NaIrZVl"
    "DCGUW3136+wkAGhdzUo4ZJ0emgpIN/G3d3bm3QylDKqkqSh4xT0xK1av+/ZNetwGYLMx1KtFWZW4/Uao19B3FAkS5qM4GRz8bkPc"
    "V3iC26rNl0hDOuaOoRmuohS4NcqnCaJKX3WBJpb2W+jokcojPl8HaJKFukj6FK50AcXoBHAH6mk6dhS0pJgDGF2HNkuY2eVo9RqZ"
    "uEtDWefAjC6JZi3N+4Tt+ySGns1mF6+Ns2RfiiAYzLAgl1Qw5qJXM6eEZn7C1wn665BxS3rORgnJjwN/WWZCCcmBtMND1r5GDr6p"
    "EOU2qrp1mZLtSJoJDHA1PZAt7UCMFTINGo4GpqvDFr4XUm0O0E8XF68UH+ItK/m9P/vdiBb0x8dA/D4AYuVoSDdbuKAv4+vf6XqL"
    "Xv7Oxv6uwQqRN+4ebEy25Lu5NKQZGzPNT3r3DJjLLfekTVz52m9iDw63WD+jT5M7U97+p0wuqizbzW2D99foxqwZMvgRJ/jS3Fpd"
    "npenD80Hx6bmb6IbdEHqtJ6nN4/OHJPYBsP8DdyUzP/PQcfbL02Jb8z/zyVwvO6INv+b5qvviIv749bnyN81P4+ZclaNAqgVbxWa"
    "IQuvH6VOzaMbs1e5FPieFPR+1OZWm1/OuyrPypsfjixPwYXNZf0DbyNnIqShEr/xbbG0JrHXffpJs51J0hVmxU69U7EVSGTzjwzN"
    "WwfP/uIe2brJDclmFjftj4T3HLnBCaAwL3OYlKZmDlyxC0JYAiiE/ZqNBKLbpWwntgdH0+JspwnsXg4iv8FHgbe5oeyD2N3K4yIH"
    "ZcBFCFbHYaZsNien2OGsp+6tXswTPJ5YKRL68K2REOPloBA9Sd0Dzzw/sM/r6pOopoGt6eYmqkm9/szzA/s857+c0euSVq/FBT+n"
    "EUDHYR+8SZNMnXAoDhSg8DbNNXViBihUrSWW9vlyB1A4CCO+a5iZpYw4rpKk2aD2+aTZeEK0PxwH7SyG9N5E2nfJmx1/54MyaHc+"
    "LHt2swfD7oy1GwxtW9NIa7LaIkgN3davaH7awuaETuvZNtSz3DbWs9xG9YAeJGk14WEd5f8cr5Ns8JK/QqD2o257ZMkBE9K3PeV+"
    "YWr+ZTGVVLe9Yld2UrUGxN88FrpcMX5mPBeovxlTmBrO7XNzuY7gxUZjGheSfAoaAsa4sSMms9ZyRhxUZYSWjJqljKECh9n2mf+J"
    "cCRhpkymuplP5nB69LlsFmtxYeshBte03f1KfXNvdAnLzJkVosvByO639lE/fFRfDi+v697cCo3Dg7fjDm4XTpSQ6tlN+LCBRs9u"
    "M8S5mezOSHavG8nujGT3+g5kdzawNeXJ7mxga7rZBSPuqW7Nwi8Y16KqdSGsu6JKaE6sE2XTntmNpobP02WUuE2/7/V/+UTxyIZq"
    "eajmNoHBZQWWDLCCZOM7BNHHrUPye4Ie+liXyO44mmAxmCoOYn4wfMUs/9PJWd0bipwv2F5gdvY+L7g1kpLvdnobzs/VI408mXi0"
    "ydc8Dqhyn09bh0AN009o2gLzWIs/JaZYwEFEwlx3lyAXNtdSryDAnBTrPNRHBCRopTpPwZsIgmttgC3Jk+ZpVLhLI+wyr6KEG7F6"
    "U48SnROVko2gu5ktWzF042YJFSwnujQM35pENBHbnbiM5PWhUUsnvpd40aOy2pxzmqrEuOOt7zKBQ+uRKA6Lldh2hjlWaQIV99C5"
    "SOhs86bYfgy/xO/JvSyG7AQuGkMumqiOg0wdB2Ed8aEu7YRkGa+QWFxvSvPmvDIY6TocrxLBWIcOrag6ksELlzWD1clJapzCe1co"
    "jMaPV5SJ6nYdDVG7ckN5lQzIlYyFeKKYGr6wshV50rf4hb5dgdc0n8nFYF1ZCxi/YiqHbd9U9cRWhQil6GMunSo6HDcYQ3F1Ykfi"
    "qsGYlJ6BE4QmYZQlCHHy0v7sJ4sUu+f5eF41SA+ciBekNebiZeD+6gmOrBxbUUgM6PZuP/CpSNdfYEv/sdWzfcFW2RoPuaE7rS06"
    "2Z68tAG8wcO4SYZfNPOyfSGI0Zhoc8f0b/tSEKObuDIGqK8DJDRFQSvX4IDg36m54wP2Tehena71JHd6lq8EQdN0bqBDJHCHrSiZ"
    "2CKq7Fze4AfpjR+RwDGwYAlm4ABhQ461zh5MBunhNth1unGdzCXQp6eJ6J43+qZdJdzMBNzMgwI7KuRlzK4hMzPBp/k4XnhX1rb9"
    "Vr6NFRM91X0lrcHTGsJzWxptquEa0Ha7c1FY2N0JyGPHnP+B+fkrJJ76PUFkWy/MmTjokI01fJHp6DHXHhbjU1wd4upYr16GAGuR"
    "cqNjz9fT7QssfCj0Bnu8bFKkoRhOKNmOqr0JN/M++JMA68TL8LshUJyOKJ6fqMOZfOTZptYAYbwCShVCzcZz8QXGiHmn1DgL5l97"
    "ffPmX3tH3D02hyDNr4PFau6sZ8jx7LKb/6nytrjBYjaqfH7on188+/GX7378pvXzT6++++W7n35stcUAodmgQy0+7LfHjFvTulab"
    "ubJSgs1T6mtiIVQ79xjaraoK0lIuIN+pJWA0mgOJ2hTGwSRGmur1+GJdOUarbjx0hoqMDfE1MG7NgC+q8doiWFetttiWqj+ZNk9H"
    "Rbf1y7UgS7rsh4mACpuTNlut5OgTUZX5hWDUffJqSu+CRA8DqiEAL5kjhNZQ8JXmdaGui+mQLRGYFbGTX79emBsY0xCGRWzq0tFL"
    "mISqhWKzvPbdc9+TtsJuY/5G8CKqyP9hMXRm4aiVovByLluqhi6r0Xfz4ehGwhUEP3EpvhdLhA2IWkZtoKqKEcWMvdc700iCIvbk"
    "mK7pUOkapVvqqdmpnH+YYswnOzI4x1kwaRjvb8yaeAWXWdpltJZjPyLPIJ+hg23WZomPM9x2ZCwG5nwZjvHCD0jCG5hqwlaPdSxM"
    "7V1t5UcZEzPXXwpOcw1CT7Z9QwLPALlGEPI8uFBz+s7jDEZfCPAKQ6gZqCrc+pLJ13l48IAfc/sCP6/1teIMXSzUbWNuCVlH1mvN"
    "j0XzcSo87ED9RuQ1fGixCO15cBRdZFC7AwMc1tBes5oZ41fL3p2t7eP5S695CoCIh384V53VyWp1aXY6VfiOplPYmo6suzg4FbbJ"
    "9gTmkY2RfNfVNzls5MBdleOtX8skmK5bCCq1ELARCfxgVKrvSyUwArZpkpUasVH2BvCUJx0zhMEr7iEQCydFiufw7qNYbuy4N2mC"
    "z2+abSXSxw6o6+MmG0k6Dhr9CNNNQ9ibOMD3rQN83zrAJ870fetM349c6IPJjcavfS4u8n7i2ufiJl8QC/I0wUVHC2XETwM1pV8H"
    "h60kGWdlM2i6xJxmp581K+D5geYAQj5OHJ+W8uE3cZZ53YY24dybqjkT1SmahKGR2qeGSoDR/zzr3ytnnJvuw5brvDlkbv2zfvAs"
    "VuDZdHMhUHhg8hjdxAaPUZx26k38dt/bOaK3+7m3/VgLoXTpZQIuNIytkkRysZUleP5Gn58VuYSgjiJ/P7rl4He7Xf3stpxuRlW7"
    "sEDLTAAnc5meiG+i4zA6ZCe+XlC0V6Yvjg+But4c7G1QjzVrnkQhZcF2N+2vrSjBG4u7YcYK4rrU5hfApy3vAHUQTL673/ceT2DK"
    "H0MbOFrNFuo0SAbZxpvZQ1qdqJaL8ZyG3PCMg9lXUo5iAGQEJwEGTSVS7UDIXjAiixU4fVPYjYmAKkzU7zkdF3BYUBpJ35mWaEC5"
    "h3Kb6n8qELMTFxRMgrsaMYCp789ettQnPjxKD+DZxHbHHOobs/3aZmlJp4CYbxpMQSioBvweE3xxMMLXFu61Rf01u1BtG2vf7LTG"
    "7v32BNr+Cd0d9EOQBM29RYGqT2qrvRpfEj2EtUuiC0l84ZZAW1AXAfaHQAPxWy3NGrit4CgV8USmUiPmiCAgTP/FeDQdHocMl+eT"
    "LhehiOV8Yq23VZHsHDPJyebhWJgCg3LdvjD75Gfht562/I/33q+Kca5U4E5b7WK8ouaQYyljqO091b8+ZKcPBtk+jd0pZRTFT0dW"
    "UltqPmxxRlm9C1P0Trzcj/kUO9rMfZyFrUU0FRQFcOnIz1PXtrZ9qMk67cQiS7IRvY3YeNzaqH1T8tFvrYiHnyFVML+/LdeB/5fy"
    "f+oCxl+BY6fWAo8weZNeYXoZuXdKScv9ksjprb5jiKleD6p073Rah65wNDtkSwXp8wOYbN1s08VSnPydU+unvgvw/HKere5+n1VF"
    "b/gOxm+4hker81f6x3m+I/7iMvlY+OZvtTfDLy+Tj4Zvrhf/BqyENpLAiV/5Ju1pWBsCSoI2xI+TeaCyS5z+ECYZ2Ta8N0nAxIaG"
    "5gY7c93MrGfFwJoZVvZi4AIsV5I8WW1+qoNbqcV3oG1+FzadNt9/XNOt+WXlrgY26ndlg37FDO1bLaaGqO1md//NBS346ANGM6w2"
    "8+OU2EMTIZJxTM4jBN6RniBjoNzgaKHOB0LzXA+YldUBjcQBgv7No+FJKHJLI/QYkU8Cpd5+gs0pQpqDF77GXTOY7Lr8gEUav05y"
    "Rf+5Jsw1a++klakipEHxqoMVzCDdqDELDkyY2gxRkVxjKdg5TSczPLKhgP9pzoMh56D7sdxz/9mdcxPX3Hfp6f3TxQuQjv058t5T"
    "F1OEtXtNf3DUu5Xy7eK6NRyNlggohUNmgbUDRl6AsQPzvfVbv5CYAtmgx60y3JAtkm0b/aao0ZJuUaDydadKEIJklbgXZ7GD+5Zq"
    "cvXnCCDeLvlpNIaj5fo10d1Oe4hKEobvIrNXs3GudQTiuycgmB2JmWVqUT7CEZ8K/8T73tsmKoCIuyNu3gvnG5KuGwA9McC107Lh"
    "rZBcwgG7WRvp1gt6caex7H9tz8ZDaockpfNv7nfoTcwcyFtNvbytDQv4JPEn+gy7Cx4KR3JoK1t0IrKXK+OH7RTEU9xm/u1/kCeA"
    "p6DmX9bzXAls4JuqSALSLLyQAW7+uI06uHOjZIzwQm3CTpE9+vU4d/4jaCeYJ27k0E7rLLNw7C28xLoGZgqc79sPHplvrnF1+JeH"
    "9vLP8Ec56sHPCMFy+GbwUbsbv16siJZCRl6ki803mxEs4NvMulHPfKZ7DgfUnGvc+nj0Z8QDhIrkIFEbSLRkigL/KV+qramNe2R6"
    "wHpPJE223jzQjx0wtReeHeC7/UdFEudhMShy/hV0EaKHgqC12Eu7LHIqs6bFkc36Hi2W1P9sF22wc8HW5x3SQFPp9+Apb0pVoSjX"
    "GC9xtwK1psGQLFOU7ne9WLTaAjxpAbxBqIWPQgAWiPJQkrY6O+BlWfPKHyw4ydIM62d4oCZCrrifR+aQWd86QPtPPREEsrJMcE2t"
    "jrUDJhvVf8HVIxpLTL9mnqbEiAJnJ355ndRivS0QMUq4rSjn6GY+QDRj67rc3up+6Jihw9+KZreO2zSdVjValqtyXTPAwBVkWdWN"
    "JUGCJa1S1bNFqkdQKrw8Q9Sr/niDcNeaDcOSFOD+3axreZasXMShkXadyp9Q7RAPNUsDu8b2j5YMQ5gECKhad13rCS4h0cFR4VlR"
    "SJJ1bCq+YqhieNj5Y8Y0gAW24ob5IKIo8f6Lvp3YjtzzTetxXDDQh82cMkyPvdlZoVq16JUMPDubeKeqf/uQqnmSORqvtwAPU5y4"
    "8QsOBL2FmQ8V4uJsqPOrEIj64ePWKbLFbY7jE/84OPDxOR7x72rmJ+dPqYsnDLcLljYSndjPy8ruZ5bscjXa0qvwdNKwCpUnU0eE"
    "OPLrsosDH3VgyXwWLZbDVs7d843ATL7BWtQ6za+8a/YFOf/PWm378TTBqXduliaYAhc4aKNmpe5ZG1t844tvbPFNcZLmmoNjBzSr"
    "kKJ8ntL1a6RnMeSYiV1IhkaaJx0v4OwypD2uK8wvL5TcBeO22i6k/RZycqBrHa9EoCs6cW3VQlPK0InlzWY0+ndI4JflmM4N/uDo"
    "5tCTJOn71+hNJiQ0xs0TtfPoV6XB4oy2LZQDjR4dyKM6EoqpJTSSmDftz4IzggIH2EFkEKPXndNuWIc5fKI68lBiDFUMX3uKX8fm"
    "1Vzu0ujgm58LDXxkeSdpp6nxQLMXmEurg8exGRS9G0jWxJEFQwjsQSaaOPAxeTBU+9JljSw4MBGyfA9jbjCx6k831Rrqf0NDzL4H"
    "AclRECKDT3ZRD2hVbGWn9qL5MJtwXw5OB2ERc49+xUVrIF2bFIq57SoUq/DkrNbnSZX3giA4qH09NcgP9gAFz6gIGTTYi7pbPUkG"
    "meOD49HER7SXpDNvDJEB1REdMxVIbhkVanPrtMZEIqs5hAsJA8VDKwnCgQ2DNYnLT1vcQO0ysmQUtaTLpYbxi2jf9o496plD9cCy"
    "JE0DkQkUCy7gP55YPdnovI/z8dD8AceBmKqCDXYH6oSHpTs+Jzxct2keSZcwo9vtTrgfInfvnZvDvDJo2B/no8sgn5JpjbswL+lp"
    "yTnQvHemcbBSc5PgjDuEy3YS0Twf1nAscdFQoaFxUmF84KLyg3rlG3H/D22xE7OAzIDkHmzrWhJ/4JpXHHIzT9ztxPCxYdN5o8P7"
    "YgGDC3jvkauU5yHXBqHOQoOgTb+mCieNHeZqMewO7yHTR2vmDkUcYVMsqyjIzuYDV2cx9fMK06nBRWAlCBKlr2r/Ke3XsMCxlktx"
    "qCyci6evjUlJPIzQcFWabVKG0DGuzU7RXlbqTEY3d1+X2WdAFxkbUlQSpGO2EPQIswhGS5fKDm8V9qj2x7R+8AXZhSjNmpvNxOzt"
    "/ArQu6/LGQ9Xro8/pv5CKVfASsT/Eh7Weia8XqyoSZbEsx0d+WxsC3kLlCMnsWlGcI11R4/1mL2rzgh6F6hPeqo1ui9NirVHRazJ"
    "kpcaANE/RpMO3qdJOj6xIqtRmZUNg8ECe7FQnyX8+Hac+C0ZauI9Oeo4HXbKOgn7FB0AeR5y4YD36Q3gBDASL9Gyid6uflTliYwj"
    "CIw4ocdLr4uQX+So7D8y6zLI/xiG7SoRuR4P4QXmfNCFqESlA2GeS7q98dTR/NE9ZaqjkD0tsgmVVTvnDhnRu/Bjz0F1qHX5vENd"
    "GZgCnpw4chKkPq5IkmsN4tEVwVsHSVxPQ4Lvu3XovqUbTV0COiZhQcL2ZprrThXb7oBBDlSo2giy/6Zq6EUD8doWkGDa9HVbOenH"
    "ob7ehC3K5S/8gfnYodr4P5XuMxQbW0IKsLqkwL0c7+F8c1qPE4r9anw5K21se6KZnTNw0h/HkYp0JY+4NbZ2F9oxdG2qO3ieRy9G"
    "8DHTsWjjzk7i2KPeiYT8TXoaU+SgwresC7FDh63tSRKJvGUk/wPxdClYu7LoVzozo5tl+1AmzBQH+hcKAlC8oMnNhfiZV0+iAc1b"
    "CeOh/Y6yC4b2iORznVcfzDEgKxmP330G0cCR7VrBwUOHTdOF6ytx2TxfYeKtr9r1FWbRDMkJ3uONoCdwVruu4r60OJdzbcKNbYLP"
    "180Vx/Xrc3BzmfLeTZFHk4hYu56wdpxCMnUbZepWsmuiRZxJEfkz9IuggOLBRASDUqwR115T4cJslFkZjlcj0c26mOLEaQx1jqaw"
    "dF6Y2aLAAbbH8N9w20/kiaIj2gxf1YgYDhJkCEYM7J24LHYyvFc3xvEpx1Omz+u0rLdvsBeqXkhc+simKgvVJl7xMwrEeAhn7coi"
    "uBOyqGJmClhCqp6c/+8CBtlw/TY2u8nTAcB2FBvGHulSjrYiAST6yrzK6JGQn6oHCvs46rxVBZllxebW6/WURaGyf69BpScBxOi1"
    "LiQyLf5ukQdMcBxMHTUcDa12pEgcCq1vAMgys/Q8EVkE0xJyXSccMhwNPTne6C0WMBeuqq/CqrAyD1Hcc9aHxNVKKt0kjzNv1L81"
    "Jh6157YQbjMFypJdw8d+jww2K4Z3ecYHryNXNh07zOppvTrERgqEjLUCnFKI7+wUVDyyqUNL7QQ1zYf+bcAC1itYWpqBEWMd8Qac"
    "T8LTDaaZgbKd69LygWrVn9QF1hDRYSIpSgXVYaT6IczBxGZdxLU63gV3t7y7p26tN1YOTTTi3WE2SxtwCpjGC6gEt8KuoGzSGNPe"
    "04muh6pvbyQasQrWYPP0C43fdd/o5et3z/Gmoe79RF9qVxukvgcuZseqOXB6V1FejQorNU0fQKzKBSFxqtdmReYBfaQpwB8xnyt8"
    "yySrxPhy7kp8ihJ5dYwsddMdVZFts4mGt8IuCbfa12sFvUOWnS1ct0Aadxnq21sWwoB9W9TYpzV8TmClR2TyA1yD1Af4AyGOnilw"
    "yOFdH9kAe8ultvnsyD5b49m3+GXGQgocag0HWoN9W9aurUHuuzf5sIEkejw+9PpBJ8D7IbX8jK44md3gU6MQO6WKOEABf3wODg6j"
    "C/4GqHYkRcrtbZT22qNhqMSWSByBZ1X6ihY7yyurHEcje/9NLonsAAW5dtr1zFLV6NKFl24X4+FP4nPgdCdPxRRwbFjyzXrkDMux"
    "NLTxKyxYbIM3iSW8AmT326CH5vjHvZ2QDY2rudaTNEdONLltXfZFbYaTOe7vSX/jzWhbyVzjKg4T10R2ND+jgzdt2itygVfxXucJ"
    "2LhOv3K9MIP/QmTb2kn7QkYrPm6z69r2eT7KLGz5nnYOJcIV+iLgmof85kG8nLGmyGQGZ7k/U3nSzzYVc0F6HalFUhSNaKt9oWg/"
    "ZLYxvkW4WUT/GOh3nQ3Ba9qftk7jJVvTu/sQXxuz9HyxANORerTimykOwNdQjSAEnWpbZoxn1wLMeAfV/VoNnxASxAsmBMxt9ogx"
    "wuHtvJyNB63lanG5KmczIjVsRyvFIMLyF+/yBATAcKHOe2bGaGm6oli9sRUdBN9Dgh/x5qbalFMHVyzc1jVi6WX+AlhfZcvNB4ou"
    "B/GYPjnmPFytBfHe0I5u7KeS0BNl1zewiJr/Sa6+nqf+KRS1BWR1uNHLhL4nRvdg2w+9HoB42WbeH4J18ZZMlN30cErj2BnCP3bu"
    "EHZC91w1N7yIfB82bL+kZftzoH6ZRahy3uRhyx9E5dGEFwu2dxPl71Izf+nhKhLdcke8RpWCWxfSU3QKbyUow2ZBMMBGRxoDYTUh"
    "FGT8aHxKF792wBK4US1CawclVLLpwqioUHsNo8B4rW6yNl4+XNmhn910AWCwNHNW5MbaVzdWevXoC7WsI7vINM1+Rv6JxTcOiJDn"
    "Igfl+Ucd4tWeeid/eD+RoUO8dUl7Yt2Ji2C8wuw97+6F7mdSZMc6Vr83SBpfTxfl+vOHInC055Zhm2kiYZtEjzC/g4l37+5/Xn8l"
    "/shVgiwshga/1Dutq35aoh+V8PVV69Or3lkWH9gvkMet+QesihrU6Ffi3mpXR4ZrCJSDM6sarDEMdAp9Ab3tFUnLyR28MzPuOx9n"
    "Icb5w+8UDoS0vbtX5aFdlSekBvTahNPO7cJiwtDhHVY9FKw1hofKY+YWtyGbmCO6AOPesSTqEUe72O0Sc1RzXVKvSrtkkTv3shFc"
    "apLIQleQSwqFL3MUfibePFdoVlGTiBNPD6zS9ljkYbMd4A7hNfPt9pUNgASZZ/bIerpS9RYNfEQHJ9qNya5Eo+bLY/0mAK3k5QOO"
    "cJQkzGzhuKCpu5kxJTVJs5/yY3NbBzB9d5yXVY7KzCNPtWgjzzvcXFfc0E9Ew314iOHYKDBUtKVYOOmUH6YNI/xoOMX1nNf94Pya"
    "UovjLM4t6Lig6r0xxDMG6MeJHvahC9NYe1MVO8+rGjWqRYnf27sux9l1Oe8Igr1bk6K1NL2cnNlgcVd3NZOhk4jxupK7NPt8DX6T"
    "zgX29F4Z8md+EmqvyvCmhgUcTBfVKFCzWdTfdet6sZkOwTAKqyk/Wf2snASSwMZIgcPbeLDB4FqWpr25yChzFw1jt3PsP4RD2Fy0"
    "x+pw9nckzX8HLmGRd8PXjbrA7tk26EsWX6rSyc1DWwYB82APRdPFxc+QbOJi4geG5RYx3lL0iVJy/YA5a/TqUOv6QrTujdRksVnn"
    "/dlyLADSnIjIyvZ0Guf8LBX3zJuptLcb+sn7h1UB8pMAgI1XrTAFjDVxSuEs+BNzkIUYbs+/+vqnl195t1gXGGlOT7reWAQn862s"
    "9xGQvhfHiTuOts5FsyKNgSLKKSjlGIlvLgIUMw/aFoa+VZogbRHIoLPYaymMi1uuRs8q6D/Jw2Yxw1xAnw/8xGchQ7YFRItAd63D"
    "J5JtwYylkhlFtbPvuXrs62OHKywQmMc+mDQFzmpLtiHIx9dpshwdKEBezGWkKIwz8VtrPZ6NToIqvRPzeG71HPcCtyxGt9BHo1Cc"
    "vRDV7k+V+5p2D9S1dGunG2FgrEe/1FGm/gD4FWskVo1LRuDgilxOAgR5nSQBsxI2XwuWDS3JK/N09Yam5NPTBx1qsE4/77SOzs5y"
    "fviN6EzQdR6u3pzgyux/uYrxmZYssjzBFYrwKoedfN8UgIw5fLML0FswMjAyBHJCNO5wGeA4QVtpaqjR+DW1rEiQahhUyGfNn5iJ"
    "C2vlwlsVwMhCQM1Uj7z0aeuGb1yc70xgHPRpP3hK6xvkeT4boukIyONT0+RmeKilxYaC7qwZnYug/CGQkVr3xb9tJJkjHsHGQoz+"
    "HSX7WjLNZmKTmejf6wwrEEhXndb1mktsuSq8fUaws24Uc/6WyPJ02tAwQXVof4vPwZMBhg8k87x1v25P8Gn+yuQvMo+eIhEIdMNM"
    "8M4L6BtP8cHZbc3VoHbmvdsDn0e2TbwQ8qcScvJWMc1Xr9OIOlo6ayhM+0KyNJybE72ThQosMtsYIFZEpeEwC8xUuLFiTBaHv3I3"
    "uClbwf7wb9kd7miRrzle/13g9eWcR01bEdX/0zzxHt2DUfh3RBsUHCgHXPkR8Acl2Og/HwahTk65Gq9vBYlo6J2L6KUVOee6nJg4"
    "sK2Ttk+OKTr2TszUVGZYMXT2VK68K1CswTbV/MKKP2zs5VyylXCU3OqvIH37Zxiw4FkydL7cZVxOR/FUw+sqUN5f3fXZ/+EAj8ym"
    "KfCOh/1Oi9EIVkX0T4v26I1xHwr2mDIfzOYwxKHGERie2EGJPKbjQ58lCDHVNFlZTEa8tgOWUR7XzbnLixi319WzD6XRnD75V/dD"
    "NNaSIaCi5UXtcLqITqc41ZEiPIdu104mImS/pGyWhFGpsnmd4lqss8AW6lwOuBpZxiuqruR6OI20nsPV/0ErPMD1qBhgvQHafYDu"
    "IXe36+bMP9tCkPgfRm7E+CZqt+5KvvwG5r5+GLmY48O5ZzYuJGRj9sFwhe3D4YXu0U5BVU8YwOJ88VDenPJNzNMhXtWJbNh6Vpob"
    "8sw4RWGd8DOHrllpyB0zGwjnLLfsmRcfEuk6p+cHxRjzEcvZI7EJf9NXzkJmLzmGfEA8uKfuOsBX9JpEe2jS5F1OEUZ72zKHlgOb"
    "n0vYESOSqBYUtPbrKBmZ5K5uu1N1YPWJYfTv+WL9WiPyLiTTheFbacMOchno0T6aLde3GYUCntWTIZfr8P2/MYUx23E9nhJUP0Tj"
    "Hq81ggv3zJq3Q/AnaXtY08UC0U6Vc3cgw0Gp38n2PlZ6XLl4DNETzEYRCIaLzhC2ZTz3WGVXG8bykYOHYkS8jBH8EQx/0Q1r+yXI"
    "rQSthsgPUIQ0KIBSgsYMzhpTXYEXvxitVkDWNEMiyZT6MBF6TomxY/PRaFhFoSh0PUCCY3ZB08bB344qYb6J5WTquxxv6YLQvZda"
    "gb6P7YqTi0IwXL7cTRkntdfgyBbq3v2DAz7Iq5g1oCBmuJzoM6lrBu7jjTwdki5NmQRJwGgooNWS+0a8JB2qpc63NSPTiBnDH+Oo"
    "MTseaCWo3ZBIPngiX5M09vbDo5N8LU9cJdIoW8kX0kipxLZ31BR7QtiBZ+tMl5gViG2AZMR67IX1a5a2mi+maBxSoxQQz8G2vNj3"
    "L0qGx/Z2HVRVSIhw/RtFLVWWdZoa2Q8x8HAdt0tOmuBgeqplj7M92q7z70hZ8ViSiJOR7eNI+me9sqQ7HPz6ycQ3HCxAswJqELqc"
    "4CWczFj1bTk6rI3CHTfh8uYXpBwDfGjJrVs8xNb5pTV2finWTrt/J/nDsUGfwLc+ttaghjJ8fvtXU8VHUbGqRpUSUdSCAEdA5GN+"
    "M5b7WEofRELfOhb6tMhlXKSIlQnvYhC2ht4FlA2sn1Rs4cSLGmiQEB/A/CjSucC7tddBQg2rrq8bLeypFhxqUK5vgfsFX7P5Ikj5"
    "EoI1Em1D8cHygGBKm4ORMUUja5US44wZqo4LNsxhizUBKSlBToW7GsbQVoNeIbKdU2Q7V5FNP74mFHgdIcrtbO/Eq7w1ntpl8c7D"
    "HT+HpxB5jfl85NKD2Jyy16PVMZ24YrxrpE0Emqm9cS8JRcUztQQrm2BOcXNstc7NYhHewjJw5kaH+FWO/7GVzYSDKbqtr1zghpz7"
    "ATcS6zM1wYpZaQMJHLd1ned6eWyX39wwb6vpmE6VpgAqsmzrerGY0OpIhtgZ8UaDhUZ2iOMnVmf7vNVt8f+iE+VDAsNIrlIq1pw3"
    "zoYXapSASQd+iaOCUUSw1DP5kECXascHr8v55YiJhujd6WbAO5/WtL7Y09Z0jzkQnS+Mtx2t3JkA70VMuGEWyTyT0y41VuecnhLi"
    "ikoht122Ls3+no7oMJqABlhEzbGKsOBsN2vP5HNi7Z622AjSVotBYLo6X0SVMRGVBN5tGUJnteF1XwWG7VHJK+mryGN3Y2D4V7+8"
    "fPbdN9/+ogUPZc2PLsrNdN1phTvik0ipXr2maHLuemqjgz7BIezXrmKG7l29BB32a7eU1VtbvGbeuaCUDgYTL3IKG6W+FuU6Gjia"
    "KrkNOdymid3WTxa7+BMzs6bpGLFPJBD7Ex2RoWS1ilNWmSev1rdTl7DK33j6tPWJGwoPf27G8OVmGrOvSiKlh7/stgrbGMbJaE5g"
    "/CBuPozUMX39ZNl588mxP0okhVc6UiEy+miwfRYff7W4n09wrrz5BKZnu8mDXaEyE0GHW2/uRUHhv+2oWISnzQzVbrEwKMQlTvOy"
    "aYJK/93MIfOCNVVsKn2DKk/fSmh7B9zau7OcYYkIeB6pmAwKJ1RnRQ8KM6l+hmEw8VNcNBtQ0JtfGrXfH2ooCRmamqnijaRDE71j"
    "YnBgc8hPvYHvGn+BSXmT6MvlCTiEN0Vqfgm8p8wIjNaD1yNmkQPNl01/hASbYlcrdctdtB5in8xtuOssSrtngS1BO22W0IcWrBoU"
    "yt19oK7/ppaj2E3NNqUJz/HU9BFcyJldZJGlgZHqgsrkYMIxiDdWt2uub89iSYh7ekPYYrwegu15OK2F4MVmATPW14tqp5NmXwIS"
    "zUccPI/LLIsWmQenk7OgibzB0BfeBE90VPA79bTavlZINA+xrtggZPos/HhaJDIM3+LYfaV3Jmru12N/L6jRNkHdfY7ZB0W/6kCf"
    "szym/tbsyuMYXIbrWr8g8DIRolOD6kJHitMYDVVdQ0E2Ek3mpNWGL9OJdOSU2zySDMW8fliwh4IhIfVmZWasB5CqcN1Mzs4alKFa"
    "OoPyOP/SDKH4AQhx5yV84F5Sa6E/ntn0GL2Qy/dza6Pg3+a8CLjLXNmMx4ilwiQoVRckxd0CVTG3ErrS8gUupUBh1xcWV9UVao0r"
    "pdm4NH8aYL0ch3scEIDxPIbG5YnCkwoH/rRcxqxnpMSdQyc79MC5QoN45pIbbrsnIv0XOxO/pgOdccyM5uN0fNbF3tCkvTkVRb3s"
    "Y1kMJ5mFLlELp+NoBWtubz7NLIDgfSjJ3eek/HJhzrCzWCWWiw2o9/yq7j/unBujD12d5RAYF35g6D7JRYFjV5ZHaOVYdIFRhrXF"
    "An0pP120nnBZQSMit15zjrrEfOnnh5tpyxrHWSaE44JFfFXcDd6R9eS9VG2MymxJ032Nbdi5QVOh27AwhAdF9LhymFbNo5+wGoqK"
    "XSzqEakX06PEg0CszkNCWNXRbpDSdLqj4R/ui4cUTHf2xrNYITBNkEAA2KlkpKGVQw1lEPuJSOXAihqN1iKmIPeUz57hfE6tfyRZ"
    "EpYbXUP1AHpwqKJNYAdoN5IZQfW2jo80BkQtEYGJ2FVKgOjhGgWQJfFMgWv+WwUsOdZT4l1H+Q9kV8ikK6Sa4wNruLs/hJ4ZwULc"
    "qYNdMqqEa1TAsq2vleNuG/T/AyJ8SiIJWVRts4gjHSBcxwc+c0Od/VgL51FwaE4Hy7PTweAs5qBCznJoGjY0R9315Vp9OsHaoAVg"
    "gE7D616HbE9fr3l5toP86sK/u7OlniixuyXInRv46qyJ1H3kUazsKDJsRkeRjoOX67w9pEYHSQTxuph5BxZvtT0QA8MA6n8Ecw4s"
    "u8s7gBrFzE1IJ548dr/6NOJCKR8ByqmhVDTqzp1BZH/R1MDhvF16aZpGOIqtmENEbEc2XDzBMaOZsAVBCfWlKPymYOUppk2IhylH"
    "h62Kv/gH7Dg0ucFM4EkN0ZOwEKA4xgL46eI02qVnCfCj2jvwYgIS6dZGU4N2bHemMofaZoEsB6pFTzR5kbV9XNFMDiQdWrzjupK8"
    "1TLjQoOtxdYjTvn8OLQRJ80in++VcHAX6Pib1s5+K4hZagmP14Wzt2zo6NuezzNQv5TfqLMh7z2fO6LwxsekhUGytQ2+pFB+upQF"
    "vKSZSDa691Pdm2eROve5OE8IoUJrlsu7tUYfRLHPiYyncvJCzF2V/YJuvEKyGjLW6NjuuZoN1Yxje70o8kRWMr3jA5LMg3U9dfv3"
    "2N6rk9iwPaYWSbvAj+FXIY02lxnE8tyaD/lDr+LrlsNhOxzOCEJOFgBZuIUvE3NBqdVwvUif1UyFcRGKl3lmVQ1JDJP7g5zeXUyC"
    "H8UseGfTYE3QpNRnPd6oy7dGPFFTC/tYZx3/XgT7buzQUPZ5H3zHhzIab7Icxv2Iw8DqD1iMGmZwyBHs47pUjREzXO8a+vfmvfu3"
    "vBsH9fftn2hmmrpYS4XjTAe+gytz47j1iTepRIEQqn/1mXqBKA0s06zZ0xnnUqucD62rBA4ltp994jNPUFD5fTz/Xb7wu37hd2u1"
    "8RoBh54PO7U685Heqrzq0OF6QWILbKnfIXg11W/5J/+dwDOQyqluNf73ka+xqR5IPGm3SAR/Xy9M6dHvMKD8LtDhvO8Lg0T8LhPy"
    "Owfyd9Ps30kmfi+l4b+TTJhfIBR4fGyXe0M1XCd3rkeWVScOb/XBnD8x7vh8tYA+S6D8DZdiF0nH+9UJx6o2bA/7KTY6Z6AT7eL1"
    "a7jFGQ65FATC8ay8HBUhlCexLcNwvc1WAk9qigJT6ysLMejXbmCVr/7EhV8cJ4EK40qBgeTlyOoXulbEG6TqiH8FfQS54B3E0Hoh"
    "Zobx2tuYJU6S1l2PwCgVMVtUELxY6WAKrCeBPs1o8petDje7dD7UKuDm2JTi82K8Bm/qmsdcn7YmTdqqKVs1FdiKOkp4E5qJHW1H"
    "zP69RIyFuBXmzMGJIdObuDqxTVidEWRKWsOVmUS4gi7mNVOwzICnKrXxdz2iusMDYbn1IGbZY18jcqWdK0aq8x2l0wTQl7gs1CJ+"
    "4gy5x/eC/BYW3Ok2Xh40UEsKAcTB0JTl2oOq2K5PzFILA2LJFpjxsF8yBU0XR5Vp8WI6hNsmfhVxOr/r+d9ATB8HRmRYFK3V2XBB"
    "6RP5dhRrGiUAeNxKTJrtpAZvm6/XLoZvYKHYpgk7e18To8bJm+Vz8echg7vFwyaYOzoQIifoD28Ox0d/WXwp3jIS0ahVjubWoGHv"
    "/LgxeyW599wsgR9E+YW7Ev1g6OgrhcbrcW9XP4tU90qeB9bBIIitSpStefN0hny03gK6xnzIiFChL9mlOUq/H8NP5DGUr+P57THa"
    "A7wod/Elj5se89Sbv2HYYzS2UeCjc3Oup/x1SZshBjdl970XCtDYc1jsc6GlINfHARYxidasxC4ZhdA2wDJbSRhYYJFaER/Mh2Ks"
    "mETgMHU5/gNa4Lf6DYcEYn52vPYXVrVvo/Rr5mf8PAR3wbn5kn5r86aqgyLiUZqrPywUZw02NR5S147XDh6n4GYQIF9hPXa7Xcu8"
    "4FqlE+iB2gVsPPNB2aQWMs+TVEIQ6N+EQGVtcdL6+cWzH3/56q+tV99+9zX+kiKbc6F72W2ZnTQfrdd/qjQcAFN7LCH7cfITf9TB"
    "Xd6cJ0Ik3SF8tZktPVEUhftF/Vyun8zxOeoWuarcDxn9gPWqaMfeVUvTkcMr05D268X5+TRA1OaRiePTe/kAOGIRn05V6NAAZwW4"
    "BSUgOI66VJHXTbCemsht3UEDo1TtNe6A6GCgsUpyZmxY9oRLO2x5hQiB94GKsUxAA4KdR/D7F4sTYKs8xuI0V03gTsyp7dOAt9sA"
    "Ul4laqBQS2Q2fkaaMtWEic/TVNuF+USQ8exX89RmPeTVKgHPTz27zdsuQv/RTmyBLbvjRZAjQyBEQgAm79Kl8HI1dgxnseedTfpO"
    "qr+qbuwBd3OT9ffQo4g2u6UE3zPevr1kWrTZlq76kiRstjE0BhUlzz8l3HxdjYjGm9ICMoZ6P+PvY/GZh2/qY3Tx0JT81NRUH7OV"
    "HPdLkac0MIpNMaTlgK+ZZsQytCnt8sUY0jQ5yugwA4ji010W5RARanJkPvuwoI05oNZ+/qnNnGBeWMqeKFeU5tGM+bkstBUtzZml"
    "agq4tfTAai/rxe5zF4u+s7syK1h+00LZXdVUTi19finPC9+IyRG9TzwaxPyc4A/F/qRmEaRIp3VV0frED9XVSleV79fDnXtkGKNT"
    "XFUJGEUShDgbKn7E0e6oQqWkOBkem7a6cL4rb1smNvhV4fUnvIEPhOqWq4J4Sn3/vcy+I1nAt57YNNdX3t0lIOfUsK6yw5vnHgHj"
    "7F/fc/7GMflgqF6M5knGBkMWph8ta8P+XA25RA3W9z8gz2GKBk3McPeEDBYfNcLoEGgOmLcRAzS/pAmttIoq6wItKABhdIPzErm4"
    "eLbeAyQgkByYjASUI2ErC6lNtmugX4+U56YXrw3nNIR5XBgd6ZAgjhmmuLI6jgjCudVWNEjxt71XyzCFZRBmU/SO3Mz2thg6RGQJ"
    "JeiQ/WHM4XgWw9oavm31A9ZTO4uOz+d1p+J5Tld/K34ht8RbI776bRQZfSPPbwjMxuc3ef86sMi3itBmlpFLr14lfkiSWp3Ot/JU"
    "Egti78e3D/K3D1vX+dL2diH9FwDA/g5MuNFw3WbRTuu603rtd2/RTkBHCEL3bP3rb9zDFP1eZEd+J77px4fZ3YtpCplfRigAz8OZ"
    "+MIZ6MJ4Zr0l6yuDt9e44xcrDQxRAC/ZER79ixAVdnn7BCfjdcCEY8PBrYZZfehsY95n3lrWTB499q0p0hrv1ZLE1YV3m2cV1BcK"
    "MUTRu5gWUW1SOxdsYNN2lX4C90KvphSVmjoZUh0nqjhN5ghSEQ0XXHpYpdnn+jK0ut0Er3g1+lHgKuipZdZStc2cGVL6BXNVMNey"
    "YoY/DMC5h1uBFH+YjdmqBXllqAT5Z/CcpqoT8+sL/jywP22CwxxdGDD1yYbRmgzVhJNejC3pPoOmDwCZDMSADb4y4IHFX/mPuC06"
    "tHDg2Kduk9Y5OFNQEQ4QB2zeBGrCkEHA1bo7ZAgwh8LIJKxkeIzn7/a5rgRBabltAn0vseK5xAUhX5YolEZV6xuF33u7tYne3yHH"
    "7Xg+gIKdkEb34jh472GCGmyYB5X2JY9Nc8qZjrYH03K2HCHHlhSZmUOojJz5uTfMxOMALjfrbusl+1JpVNJqDu+Y021HKz1Ls2tt"
    "1q+kErNWv8muT/iYfONEq3KNNaH5bx03fxlnAb6kU3CvDuSgmJin3zABL2trfyMwa5ErPiZ7xiOhX9SALtNkvaa2mWbdtTXKb+C2"
    "JYmrsVKX2BGmNsFoMZLhtf8NaXgcnz1uhV9uypWweHr5BdHoYAZ7qLfS45Xc3w/MUXzo9WzVD+VNpHi70iLAbpZnuDyX7mUD560T"
    "/Vic6Gc7wJ6H21Ai648OP++0vjmdnFEOXebSu0uuJFVP5P1/wdICf1hxcq4lf0HOC7iCD6/pVGH7c4ouogn4e9Z9Pa45DzvgM/DL"
    "GL7wXSQG+4Z/z8wqq71by1AWqx6cSnzBBY9hoC+x7YEmr5UnzMCR75tmsLdde7ujc5Yjf1erQJyZ2b+3O3q4twJpga6q12ZJ6CLK"
    "vqOtlo/q2pwuTuwa3IHbLY4cI4FlcoC1+H0S7tHoHe61b07xFqJDuubI4XY7l7UTDqqHwF1usSllA0SphdgK+zbdiWu+Q8ThnuWJ"
    "hm9Y3Poa4PAmewwYwWcxvSX/fyrHy6xcXZpZ0pTSInD8TzA7/7M160QUuCJ49/Q2zHENT4WhT3l7ZHacU+q7iFQpBwKtPozCskFI"
    "OL+NUsaxEqaoxYelaWYLOWc7GG+s912YMD5wbiuSQDi28IVku2v/3JHUNrkzQun6z7mAKsngRDTCuk5JWaCjGDrs/EgCfErSZ/Or"
    "L79I0idHET0LMw+ZekQhXBSNyadtLqHJkeYS8uuulDUVfZ6qUlPr5Kgj4KTy3DfIPT/Lxzzhu4MNeMGfo7ikXCzUz/sCoX7rsZ5J"
    "TSoTkv1zoFPj9h5dts23O+a9IktGArjan11+u/mN/oyzWAVRtPFs/dbTcKwVp8v87OtPztdUFkfwwvxGXuCL+J68wBczwOUluRPR"
    "JQ0WlU9Qc9hPksLFTaEGNvoWEUHi9mmZoAEg9+Fx+a8ddvlTdqQoikwLZ2hgmnnA1HZE32VetI4zUD5up4V2rKMuPPbJ8E9xFOjl"
    "YkN0+kuggZkz3NQLZZr58me8e9wy79WRetorKt56j4r6epBV+VtDckK3ODjdp3Zk60O8an0mDbUDWx9hLZJZTEulHFLrQW2+9F12"
    "Xqo9SOcrKBN9wHXW9CAzZ5Mo0d5RSEaOtMq7UpLzTBq2CH0Z9OHczB4SyDABHzMJ6pUhcH0FRV2Hdwd9m8QwZj0CetWncD+XoTvH"
    "LzuOAz4SppYfloL9sGA/LthPDtpoKXCpLBtO093HZjvrv1ZE/vrlWnDVPOpaKb495TpWNFANcOz8x8fr11hAZYCvIrq589H6eiQx"
    "OjiJNVhnNRytQhtk0IZ27G5j31iaOgR8PaxS3IXi05J5OCSS8+NGjkchm940XjdSrsIoctjpfokNgS4MKzb4kU6YwjkTAJ/ZnrEB"
    "sJu4G9DFpoYT9xB2E2s1OY18e2Es/AVRVA1grY4pMDPkqvPgPS+O0rBvpRm3YbA3Vl59Fo9jb0kNFKBbBmACXVC6XVq1bCHRKrhe"
    "WM+nYCVlF2W5CvRI1RKALdbBi2rkseGbPYKConKuF5sBRe4Axt9c3VLllKy+CEnIzMmWRp2cuumIVuhokpIJf3GUxRNSVM+FwxOi"
    "qJTROgWobqgqNWsp5hoM4NTkmBo9nNt0IaBm/EwN4lILuVdNCzyI2+uxvMpmjZqg4fVz+irfMUuHnzU1/6Wh53aUy4EOsn2H8GtR"
    "LTWlx3C8+pWCGSjuE0hbuHjKWAWwMIbkzEN0JSl4KOXqAZtRWlwxbHyG5Hq9br9o1At2NHxdrqFoovOM4TSohqKTDNrRZL2ySUdR"
    "RIxXKVpfTokuPT2QERAjFpZlhqe0Fgdrx6pbHWgfWICTYgI314UqX9QMohTFQnF9fCxdKMJe199/IumbFXEhVjcCb4CzI3gHqnu0"
    "KH2ElPBqSFPmJBj4mL1yWo77pkRh4QWAr2lEfj7UbzVkWP84zYsWTNkDrxBTA5Y136jVI2baBxipsqdJvCDhCJujxcMuRyCE0Cq2"
    "Hc8rs+kWY2FB2bHE02eSJFu+OWMyy/4j/eiMxk38rDEnyVJsl8yvU4LZKpleB3u7aEoydHHx08WPjLb7GGf7/b2wMFwW9quZqBn3"
    "aHfcjCu2L24mc/w2OTPtd2WqBStXmjAevEjVlBnlLi5O1unmcWuvU1OdxqR+UcvU70kZobwrhLjl5dGtGLMYQCq5uEHlMBF9EFcl"
    "Z/khvPVSbDLRG9EsMFbWGHWdIGLVYY9lgiFjILIwkpKfEYv13IcSBH58cW07ed6Yl45Y6I4tnTQuZvOHi4jTD30G8F9OhFrhzNXI"
    "OUVAdOb/nOeaKV8LBHI7cDU4a9Jp39we1RlmU145ZpBXohOaWzVECazsne5wCNh8V6TvTdKXjvxbuKyC21Vwf31sRqXDQTlmmGam"
    "7nzAeE4ZPp7/XwvR8UVQLyuLhG7Y7dnIIXaD7lsEDkoqZAwUpSNphZLP63mUg2i5c/q0NTjWgqhKCj/Be4QDQb1p0Lwjc+ap2MsR"
    "udw05xcwW5J5dpwzZ6z4WDMsfsvajimB1aNJv9iElVR6p/K3zFS7/nU0JNrOeIPixmVwah6+4g7L411CF4IwG0ttLCq4hPuY3TH0"
    "vrwUYopArMkQLUOhNAKns8Psn8YW32kxZVJYke+PXIpQlbgV7a+qHlxYq8o9Tk8OhxY596LccQwCaY+QyPdKyXhcGxUj9AIvQzB4"
    "R6uNVGojdQSUvaqo0TCHYznsWLTGiEAvy9Va5tTHgGmD/uSdQIo9w2vGJOJZchtPhZhtjzkTdNH3mFbh5jbZPZRh8glQUuwLdRzz"
    "3M6uTT/c9jJotgOi2ZqWFXDEiEr8GpXY9LK7HLVKUq4YDJv5GPTRv/o06vZ2hJm7IQNJYOl3d92XbeuQt9isXfgeA/ow/cuSs39+"
    "2zETNR1VMZp/XJOmE9ATXqpw+QA7HhnDRpoUdVz4Bm9xItXdPZ9ctbELAqTQrpTYWzkmx5WQ0WqbJcSThqLWM2fd4K3LTk28E2q9"
    "xeZh6k1Ku/qbbmhYl9beoaANbSJfzwOJr9ZxT+JYPc/LmRkPEjokoU+RrPfMyHrP6d8jTuXqIftbLljCuuyjFx5/MFHtYCnGQRrH"
    "LgRyHoaLKAIpqaGNEIEYVqNyLuOotk11d+1c8EuBxZ6EUMUVXozX3qrqoGUjWGCu/JIQoEWK+E9QSA5BzWc5cE1GvHKe5Clkkwyi"
    "daQWa+r9sAbnnp7xyzBVBOMfGi8ka3c4Q4WF1PE+5PHjlDZKD/FGSt3qAQ9Yk7W+e8d6u5boqR1kosCS/7TV7/WKO8Ku5QaSASGm"
    "sfsjQlAoCgnZ+dam9lb9NNoVFlIfpw3BZT9KZEhL92pzWEjclGc9GyPyvFcLEglc4EQpw9KcVfhlubfcnW0q0q9GzFIniPXPoErh"
    "C9uITrUHNg9xhr2JQqUdO2P9ybHrI8TIQA61QWer6C5oQEd2r2G2QDwoQr9eTIfV8b2MPKqCd5p4OEV7MnPoQJ6J9aQgBRNBtZpM"
    "uuvCbec17yWsYsYL7uLiqxtDKXOqkF38TC4xFbNkoI3cfgOWue+4lT1hVZ7zSWmaefyFOdw4+dAmRomqzMMneOhORvW+A+McpDTJ"
    "fdx2PTiPzVoynxNZarYVGcjdq/SmkYIGzMqwKn9C7G1N5o0P7SAoOjmifgnCF7/86sdfXn6ViRxntHw97Py4fqho8Pm4inypfSTF"
    "2OtO/lTzpo6r8gkcwaFFHtUSeZCIVxpowAhiLJ3k/HSixWKIA7RcjkJZrC5+ZXKtxvlWIxx55r9YzAOhrUBQqpdAFME1HS5mUFec"
    "Lg82AT9WJ1OKf3VbEbhKb5JL5SDxunIsBx1rdT7McS5XHtrfuYLHldzFL/w4UGLVfb79nmIemJg+5A4wrpLHJB2JAOXyYFgP8jYK"
    "dVAUrCr+bMG1FVlULtb7tMVNheuuMLq83BpSfyyPtLKtXG0T7+jiLmxqoLZ9I44Qbwy5+N55LzGh9fenb0ATAj5F7nTwxFMMBEFl"
    "cOs4ewweam8bR3LmGCpPh+psk7i8u7PMWfiCA0/PL3Fw9yVzdT2xdc3qdc3ydc3qddmhSzgIBfrFaM6sfk3qeENvrC7IsvnqmxiF"
    "yMlN/hx/A3173/+sOXP59M89Nrpd9Xny42fh2t9DHz9L3YdNUfe0EQbOephD9/e93RSGzgga5PdBgm6cKWOf+1Auvw/m1Kzq50CA"
    "NCtIYovY0u81/gjt/Sx4tg2fbbMOW+Bevqd8OuVV+LGcy9to/hw2ZQkGbF9gZ11gJcN8+xwKA1Piq6DEFCWmKNGv7Vefi6I53ruy"
    "24b+SPz8ZwjXfAR2ERyg+XN4GGfnqcykocgJ61a/iwvPzQ3ZZgRopJm24vIsdta823vY7TCs1nZ8Fq2vxwF+c6buT9/rUtS0maWs"
    "pLKHsaoUBiTv3GnK6xhklcziZpqGJRPdWw6ax03oiqk/F5uRdelKnbpY0jAnR9ZTy1w/wPVR3W3LMZQgaXz+AOn6cHEkJu1PMQzc"
    "inx0ZB/RWWwIyclsJjOSKHGoNRxoDXy7H7wtt/xbmf1vW8R56HUlJijX8Ch2GOvJUmdDmiWw9+GffSCxG+4aSqR65elSwxl0Vuyy"
    "TlD9ItXVZyJEnkmpoXxGt3SNyN5l2nMTfRI03s5UKUSzVKIJDUM4kulOS3sYSoyC/z0yjLPfj8t1sRNQL+1DRDO+CmhG2KlGYjH1"
    "p9eQ5Av9yBKLybxuyW1ZiDCvvCJMakL7EpHAV50w6g5T7C5AVKuR4UnVQ8uy84n1QjWexwxHTMOmHB8LfZTYXq0/v2Fku3FVX4PZ"
    "ds5dgal2pNG7dMK33KzEF4NVdmaThCdmswurJBOAtjrKlUYik8kLJYSEV2cAZix1UHXfsZzrggJAWQvPBPtcNwwECXJ3BGUuYjY6"
    "RGjxnURENB3XujqCIfZaXVSww5r7oAswPfId0PDsJJzUVlYTV7qtv1EWWsxTZSo15kb8m07d9FadHSNjrfRRLeLB46DO1MgPdz/e"
    "i6tTLDQRVVjIiJ+zDUDRKvuwLm2gYQTByssaYhlwPcLo1az5Mnp5p4YyrW1erqxaJcGtM9Il5z31mEVkCdYifQWKujpz0oU50/HQ"
    "b51MInlrKKjQwaf3wJlNDqkbYKlC8o5IsYNdxWbH8dN3J/8IscyMmWQDXI4QLRzY4s5vIyTpECwR6ZM301EndvLwFlNsmtEQYaBR"
    "pj1RNsBldKHBPWvraDG/ldjbtLoQCGGzlnZYg2JVLqeYUa6Pi9G11CBKdu1ErXUBgRBNBbUoJN6yjL15KRNZnlbntSH5aHIPnjoA"
    "jfN4mNUiV12dPhFt0Urz66Kb2TwuPkoCsCQtNIm7a4TLisdUjoFNNjt51ZvNaPTv3GQce7P3xpe+bSHABCLBRs44UR/syGbr0nvb"
    "Eem4gLBe9/Nw1BBHUWWrcznmOrZweV0iWJXhYQSMLnK7BmP0DWg1gt0zdCjyO9Y49xn4Kk0hmmM278/WYqs3w3B0+gJhNFmv3EgX"
    "IDbDGUInrHIT1ytnya3eQLHh6gTHbK6dePvzdzWzbmNwfY172zIR3ilUlbMtaRaTrPb488D9zPge+bxjQnyqQIOAmoSGndTe8qnM"
    "ck0LUw9mk5nFOebogJqBTapF6ZtWfmF9S5/ai0PcPsY/T6wD6lP8OrS/jusseBBQ6uL4v9A4fsDHIfCKEJUelHmovqemQIGs0yjx"
    "3/5bg8urBO/yaroIgQFwskhJOT7kdSOODqkT227T08FCNzcPdeaFGBZhyhXxuT1/LD7ClCsjum2BEpirp3HCYqwEgCWYwpKA6m3d"
    "pdiU2dRcijcn1viDJdLOLLB3tTtNJUM3YcBVIHh8W+RCsVtZPyWugbts8UtCYRxhL7Xrk5y+FLIVLKN8hZY3g28qFEZBHitD4Wuu"
    "P58dB+Bm3d4jc8cIbMkCeHeS43Ws8cILYgP0xxFQMhUK7DQwlTpA0q45ZoyE69S8l7mw7vtkX2DyBf8SG6Du+MG3wSeBf5p+s+mr"
    "d2Dgju7Evx3tYt+Omrg3nNWhpCQymD0dnex0HOSpfNT6F4fGWt6mtTlEbQsBrYHchqmH5DgAlCqDqQPk5nVN5gyMMBQPLoG4DIZ8"
    "vZ6OYs6hyPAeQYQ2tItVJUJbeQ73hgetmcLdRC5ehtVLpQvvuQewZ3wxGB7lF5WxL1vXZuoZdBc4SaR1SareyXg+ITMEp4l1pv2O"
    "+/iLaWpg6cGQHgs3YUOfImNWkIY5qE+9NcCIWCmrDmhdXle1tniEHW4LMh/zEVHhaBYZgmr2zeH81MffmjZ3FBlZmvWD2N2ePiUP"
    "CjWPvFu0jsO3+o+sG4Y+ri1TcZhfzKPoM0zKaHrR1J/j3HhYi1i4vv8UTS2XnE95I+x2mNLMeSZa1nGRUbEY4iDiaLiQh5CljTCf"
    "ViUw3sQ8c10L1ubabaPoxbe7Wa7OjoP3ThzOfv4m4G6EFOUYHHliiVXA5lgat4vTaeRz7sSW5NiL5kF516jr3LgOHkYYU8qNeDIc"
    "P9rHkdT4ET0AXpAjwWb7eExJyjzkS6VRSxGX4B2ngBkgofbBnnXvYJocs6Ga7YZjztZcP9r815PjLCAbD9zHOzmmRob93X4n/sGg"
    "Jj+o5dfKENDHziANmaKHCcyYedKXJ8kKaBSLxYtvVEJBclGuUlkY2j6V3MvWm42hScitZcTK2uF0Yamc0Ayq6pwubTFPAafj9PNV"
    "jcbWVIsn3t9hR1b73Ck8R4qOMc/Jaj2W4xjErONyGFRW6WzldU9Oa+qWuh4zOQk061hAKY/zXMU+fVJd1eaEKPELgMQ2EMuNX98A"
    "A9BN8F9E+f/XRLn3T0eRs+CAHyz4tQJBBhSqbh5s7aPlgWyYJ+i1x3eSDOsDFrcUCSbS1r6rGbQZG289fBjtLj8abNsbVwCYLHbZ"
    "YBkhGN0cCbg8jFdUfQXJYcIl9IUe6wooxOZsTnKmzeTzB/Hnv+Dn+5kF/T6f5wDUPh/Or30XE+zOabmp8+rOaHeXMqc/mxMvqZOs"
    "NaYS/y9N/2BdHYvYIcyWN2XFgoMnIoRD6O9OJiQJTvSG5O08TJ8vFlgmd3TS4hZnw3ZEMNw9FYJNSPXjV61Xv7x89t033/7SevGd"
    "+RWYL45bn0TGseo15cVzb2T7pOhkBe5M1iWVFhcX9ZCHymddrkmozl7gYW0J66IGjbsGSbiYhkXW/U+yQNN+mORDcqFxWW1A1Qk5"
    "mvHKunU6W6E527ut79b6KR+jcJxWV+6IkagHQyD+YadkbyOE3Th7i47MsDAt3oVU2BCZ4bQyM+HntzJtOvJjYtJNfDQIORXN8oE5"
    "qzGGkMBtY5AhSGxIYchG6XptRsJMpYYom17WKrNfkWrV2PlckYkWgUvsWoO4ybjSNFq3loSW0m6TQwcXG3cftnXl4Ojv36/3DNGE"
    "2PpOSejvwETqfyHil06BNsICXt9BhAULVS7KIgLhl2cbpXRaUh14jvIMv/TkteCeCiWxvu6CAOubaLgo30L+0DbCi3txsW6o4H77"
    "LlUkR3yaOeqgqXH2/WxAh05Tz7aMbN7lj+5nSDlrjoHOeeoZyvdIf633H4e3x2Pkshe5CW7hRnj5Iz1rotI/Sukf8y6DzsctQIrx"
    "3pim0kPTDpHvwHVH6+sl1TKivCqaxTqfmcoag+FHg1djr3ilxFb9BJpS0wSJ44zYEMWdxUZoBHLeOADQF4nSUsCauKMOGXMLsl+N"
    "fGrKnL7vfDz/rQaSA0H/qDjZuVuxTnf5/HF11tzjLrsknXXnQzwakDsCIPIJfpFZAVpyjkW+U4RkFjj8HGB254ub0xd5e6p5Dntq"
    "+/wcqDiG7TMXRILZ/QXtVybrUSYTgakSeC+3YOvM9YOzXDoCfpcpCXh9dJbJSRBwJYJ/71ITOPz7pmZHWB+n7Rv1L7cY+J1WGzv5"
    "Vgy07vZZUzXbrY9S9niBQmm3cEfFSjPPFjZc1coEyLDDZ001rwR+R4AWJucNRrX7q0JKVSzVaZ0uzMfgkadYOii0gGxM/BP8i4D2"
    "E71vJGIG365EllvUUQLS36AEDqDcx5uojwiUy/QDcQB8AzMUZDr8Zq7XKLuba8kq/uu+J6IxUuZF8mYUzeb2Uw6GYK1L1hBUX+hW"
    "tMFFF8ctPxVCI5nzqZxL+IN9ZFHba/ANOT3bkl5CoBTC18tRo1+75DkQfgcyh8ChQ84QnHS08Vjb2lGvRCEtCcjAu6JuRGirFQHD"
    "HaY4Ec6RTOk8y2HKo7pjTLnKOVfm6GoFWeiIyN/POq3R86x2hy6pA5Q6hBgMid1xIKNnDtmJP58TzClzIjkFEJ3qcb6Nnu3wviDx"
    "Xq5GzRoEosk9gz/rV6ZFl92Lhg13yXzGhdtaT4R2E9oANAsTWLB/zN9ztAuCo7Wzjre2ln4fjsQubwgGZuE8SAilb57znUwkhitF"
    "CfaSvg7F7kYF40YFqKxDbyReHEVjtTJjJR05Qk9WtidHhGlKutLzKMN7aY0NPxkc7bSe7/TByUHiifIlNMwJY/RZq18LHXBn0whs"
    "3KEpdoJLUUzgaB0d/ivvKOCdL//cl39eK/88B5AXtJc4Q9xMdied3NuhnTTl1amlCpSThoQghlkq2G0hCKb8Qlm7UzNMR7RY9vqN"
    "iEgDi+vWePAPOW4PT3BhRoEX0aE/fG4LPLcFnucPfEWNfBbOJUY4mEv+GvS6sjqfAbUNQmTRkfnY+9pzvPbcvdZ0ON9hfjTy//0n"
    "prUzHkBjZoKwN7ATW1BNfoYdFw0oqaLedPFa/uTJ7ROkLmH60tNy3abAsH12dpYz8eRdgq3Y7YTlFPhsPK/LygKnYNq2WNUchMdr"
    "y9zXXZMPc2K8TyhdDiYdq+pRl0x8RppKPQczhOeOseF/91l2cil1LNUh0Hw+QM88+oJicSOaAitALNDkKF0Ato4HGkUV1APKip+n"
    "8lBi2fSGBP9BUB/+98LUXddqK9Nahltha1ahVHAktZmXzbyfh4jj2+ed8CMHKJMjSKbmJ7KITvlvKBuT0ZS7GiFjlliJT5VnzXLD"
    "RAYI4Pfm4oHFvQ90pNIuIyaEdYv+gtsic0xGiWiQSqKxxQIXWdSjdLS/5+/Z33MObb2/XEkypfvinYww/37ffE61Qi4tZrQ+w9Td"
    "6crh6Q6dwXB0vrmEa1jRin9LOE8S22x43srHE1fekLLm1dqild2/bxU870CqRa0S885bMMBbzy0DSUDn2DPO0c2BFKV4nXfWl4fR"
    "O1IThfDGd5LvrC1rDiijF+abBLattVH+vbn9duxKJBXJv+X6Vzii2Z6ZGcL4NOjA2Pf1nm62tTZhM+MuE/lQH5PxjHtXyITIiuKE"
    "aFAeUSxcFjwg1MNB80RJurmmKn0+vd3hHZCG1TBwoRIwSo0ECFwGUtiBGCWzZn9vNjiMs75JNgLGykXQNClayLhSN/zlanE+Hc0+"
    "OU4gQvLedHMF6zy/1biArL1BWsrUPgL6XTvQCDERusLlTjFe4cizuvMkN3fsKKc4XURgkEADRkUkGBex42Cz2x3ldjeVrEQUdVBB"
    "dFu/XCfBX/rZ+ToXZOCSjF8tEAaCQWQAlgBtqFKvmzu055vh5UjSGkXqzR9xX9Wb3p3lJdQrDUe76ggZkVXX2enTzWwpsVUgSuNq"
    "3SzqHjUGmGpVjFGTOuzBdhOCy+FQPj+SOPuXImohY2e/IDDRYzwbMlrzkWSHUAHaZUL5+Ttz/6bInGFWwtotYGHbavpTNtQatEL0"
    "nlHrp1++/eqldZux3Nq2l2PStn3hzGSXjrejuYw2tEbcCrp5wgSsaifMbF26krgdmXiM2tYtgLKvrcutHj7/acvMqm3MhaTy3fYb"
    "53W2M24YesFtT7MpbvuaR5HBto2STQyNjqObbD1XmltmoLed3XDoCVK5RZH+6eIF3jidnkVGn/hR0foXw0HefxwsPwIL/Qus7jPb"
    "h5O7Se6zvV7vbtMSUf1u2nYawruZKDwosFW/t8uaHUy6wIdccI73iU8XJ9l2iPaV8Lcr1mMqba+6F0WkC7H3rEakuWXYbNeIegt8"
    "oq37rjWrhNFcFnbIxdbV6/P247k70QwbUFl/sqtNtQ4VrrA7neSi7sR6Difr8Txj3Bbf+eZ916lXprrIkXizj5TsFvnZMlT9KGtE"
    "aVRY7dD12SnpiO9QoA16ZDMqtVfqmkmlWZMuwIyuZO+WN4S9otbLSLQdDuZf8T0o4fH0aWsV+A8tDIO2ChyGFk2fUad0n6F9LCna"
    "44bb/YSsUmjYsXw/Tx38Dqe3zBePg9c52FZNvkUbJVkqm/Fur5eXvK4+KIbaL498OlB8cdmHF2Gg0FwedYdFNrxuOR5M9Exn1jWz"
    "y3MedFZEOXL4h7nclF5b+G+NqLFZpDXpz3Q8GLXNsdA/KvKxV/70dgdKm0eb9fkBlJqRMyhov5SLg9ZLrpX4hVwhCqNmmXlnzVoQ"
    "gR+MG3VY/DeNlZMUktLxmxM7rIOcAvjdHUKyvPj3nAkf498iDlq5CN8SWUaEiNci1r0WGUfGhw80/x+Znb3ShOpA2RGzKPxSMjew"
    "up54lhB5XPB1odOvL+PF+FqMMnwPcpBhDg/q6p8dNFu8F9EL+cB5strRn+gDQi1e7qhSqhOID/PaTrOTiFXsrNB3CcFJ+CIjShnK"
    "LOTYsvdEXCiHoxxHZATLv42JjtK+DFjczIn3NiCr+05RQ3I9T0Oiwpp9ftDo2LTn5UmN5EQKIhmsAOHL3H1CHKIJMZDyxwmGonJv"
    "W8eQ3zutK/bqilzQpMizDtMFdbm08slYBO4uGSjwiC9JnG7I36MRzLlbqA7vJVV9MgmYAWkvJfb7wW2+WGS1cWhjod2rlqRdZhv2"
    "d66lSGoaUroIBrfROUJkGGmLqwOE4IdFbHtJn3WiXTLMIzdhuXiFt2eI5Xu5N7LgWapzXTbgsjq2/Zll2587g80O7t0qa5eqrE2V"
    "csyAQHWdFKFakRhtk2WThvZ0U1Ivinxt+ioyt2zOqT10d93ZLzV3at8uGgCdILhSd7ktw8C2fqAYNaecGAwY/w5NJ6+LIucsrztq"
    "/nNJgrEpTXMuwA9t8NqmLHJcLkjT1eKyGWIEFOpiMZ0ursWBgIEWJ3mu1OkfnN9P63IkHDIJY5XnKe1r345otPf2VenKYasUCCsG"
    "k39eY088MlJU0dNWKLzh6lgHZy+i1Q7wpLvAJ+WTerzbg8sY+rEpUps4uKX4jP5ux5bYh9O4lCXh88hLJerzjLzzw2tT2Vh0iqfO"
    "moW77ivmcXdWx6D9P0sl7XWpe1ibUBMPuhPuSbzuN/hRA3IhSjnwQv6I34s9FcPts5hDFSobRx16FJN94cJzvb/wKPLrzUMhsh0X"
    "jIppBEOUtrLMHjjEIOV0+/T0QsJ8GMyG78qHkBnP/DCVdbvdJXfd6VSyntqSX8nnzB38ODvrKA7ax4ExexclzXrnE7lNy/kokEvN"
    "wL+Q6PCqxUfHHlXMem1D20svSx/7Vk/M5IX8JO3KicuU6t3HJUGUc2a2McBRbaJj9hZX8W13qR584sxMkie6pQe5LC2kTXlZjuWY"
    "QNgwncjwmbWAcdsMVHAU8wpfwgF3fWWv6q72GuUuP843cybEnA91GC2K8UIwhTipSQ7z6+q3xrRtdu2J1/757V/H5WWQaDQos/ZK"
    "XMy0JHDbk4I1yarJprgcqvIrl0BVnoTZUxWmG5nf0oRtavKN886emo3BWs6UDCMfaGVJsKEyoxUQHA1j096asX3UK4Ka3bh9P7rl"
    "3jCVof7uxPxuF2e10BMEntTfFu15qjcPx05FgobhMgLNzwvJKbAuXGG9i8FZF9E7HsrSj9aObJgNaWVSVZMOQ4yd6DX3PoMq2CeN"
    "4hkmOV1OXLrF2CtKuxS61yRpB5F7T2fAws/jWtepnQ9VPVyYfv0sxNywpNNyvTYSwQ+LIfgVFH02nXI1zJmm/KcLcC1m3d1tQr/f"
    "s4WCZIH1TTHLuxCnu0u7tQvsPvCdxQprr2s8w4pKY8m01Qx+r1BRukw6ybLptK7XCQqtgEbR2TqXoR5H1+hmreuyo+Ad5p4Z+5Ec"
    "WZqj9qj7yIx7DRk1NJ1GCaAc+BgCeZQqQ5XqExHT3sbA5nu1eGNrrtl4ZbKDb2gNR2s8pCnmGEdGtRxPajl9woUUp67c+pTQkcRL"
    "scLvDIkviXMiNadYnJomXI8ri8uonafG3B1PVS0MnMBr1HknOI2LbC5Gm3/LjYnGhS/cuN99FBI6lYNAPl1ib705k1xjnn4huY8C"
    "dP/b/2hLoYwbR7WMhvdXcwPkZqMDG+AT7BMOfOrOWS3xs3s6pw/bhuz59bHZCh2LnwP4ZF3bTJlUX8DVyFQyDLOa2WCPuTf/kh2o"
    "WtsxcrgNHSjmvIaJqV4COu/Ckq6gU6jnPuOsegiTOJjf4qstmODmfjiXoWJxMmeAbHsCgtllXLm5UxSa1CsLiSAJoorWzJ7kk3k0"
    "po41NBTlian1mvn/5t2ZYE1Km56ab8odTbdolclvweFOOsRsPQ7dws9AvOOXTuI25DMN83uFe/NxK/4umY2oB76W7z07PKtxIbAb"
    "vR4ja3p5q0I5DpmKoeXi018G6DO0m29mr0JNTfPJGx3iy9VouyvpeHwQBSv+e3ew2KXvJs87S5M9MV8opHlWOENS2/ZEwqfNU7ph"
    "fWbT3vIOsn7btp2KYNrdBMmPY3atgkmKX/iCuXwOkQm8T76M0YCP44VmRlcElbFS+yTDfLDR4pzwY+Ib+8MXoyIcIQ9YcINsq33u"
    "xyhkCDP0Tycn4/xo2vpdLJI4GpAIJqmsU/cCIpyxIRLjxTwA3BDUU1NX28z6tUYXJ+C/Npb1XgafNAYH6ewOPu7uX2M1QiPZTv1Y"
    "du6YLNmxN0xrDnbuJQ/MeajD05EXqdsXYfjPcSt8umJ281w1hqWxBeOJpOogrrcf1Zspnk0TcJdczsrmX8+dSJQ3lnxgzuda1mcc"
    "sTaNbzscFihwTROQbORpLT+06TyZyfqxfN/UDJeExpyHTR0isXRpeEL3qepPrfNVOad6s11za6kxOHFW1tFsub61DJHbdIH4H+9J"
    "6l9rDl808Qs9mXX0eAqPVYfGW0KZuxoG8NuZsb8oZ62Mp0lHHLYzPtidlk8FCg+dXObHyMDzTMJLzdrYbBpdeQZ7UwAcokEKoW8v"
    "D/aiksQOPZsNW3zQqv64A899pkK5ixuPGWKzMOqGhgaXnYENebxTyM2vUPb3xPvzS2v0liFv15KgWoyXLwNnHwaAbCQU7MEDD2Az"
    "3ChT9SAAHxJTzHCjtpjGmJRaQ6BO3mTM5+Zmzm42UMv5l4nl/Euxl/uOs949+Rt4xHrWQjkw5lliRYIp2yMr3XecNOU/ye2ZTd/9"
    "rkHXmDuGYkn/9IwUKyeG18+lldUugArfSb1jVVm7XLDuwMlZWR2HQ6VeHyuahs0ZEx0vmuZ75xnhIHFEtcMQ69SHxC9HsYsQ3e0h"
    "k4zfN++CkL8eGx5umD+m7ovF+nub1hhxFIXcsRnpccc1k805HXbS58J6nmVOE9Pq6AMHtQ8chB9gJ+MPHDR84F0yVMuVG6r5TdNQ"
    "6fzR7ruqbDzkCmEv5iRiFZgWfu7IxiNrkSdmLiEkz28K+UJUsi6QMspaBth06yks26dqdHo95hVR8FoE73nask+PpbQWMT8DpUNG"
    "5fMTl/9yJXlb2vMb5edttqut/NoWwtvfdO0NLI7Yqk5UoxqCjnagoHZJGimfkhbia3oXHzSXPREjeCV97Z3lpUfgAG68G5qv3EgS"
    "nzqxwVVqo2LQ52x9tpVan29gUp80aXd9zKuaPHAsTmyAACkgDG/ZuiyX9Ziv2LhQ49tDYSfkjNAly9EQJQJSKMxciX5ih8Wjri54"
    "b94ls+Seybp+2komTNRhdpiPWxsHD673DB8EI1uwvt3k1N89iN/NtKMMPSA3z1C7of6b81DJqbfTZe5OQ88F5NzqPNgXl0N5ggtD"
    "Yc037MG+aTrYG1i0P8CgNbJn27uyZ3uZM3MSOfVAE3/2WPiz1lNO2vHu2C+MgOPOhJd5FDIzmw11fvWTw7EzTXxMwsKE1xt16fo1"
    "mstGnkYB8nPMTDYXa6AeCtMpBRuQSbEFpIC2xo4H6abKLYylqXxtJTGO2xIoihS/Wkcg/dC4T9qDVxmGALpQ3ItB25YvWk67l2yg"
    "O/AxQbhuQyLfRn1UOsqhUmpSmDrV80SUSXGEIsqYAj6BYo4vUt8qQbhqbJ+tn4LcOqfOuB5TTyg63aeAlYJmtAve1fx80EsXtnzR"
    "+hZXm9kxqjCnDMmXaNE47p+2hAuFknlsSL+pJ2GD1fdKa/SOv4SR5M3T+Nlh68gwsBvE+jc/v0bMdv5pf8/b5vl1XseP5F6PXd8X"
    "yzY9X6c0yzZWFm9mFuf3D0Czlrg80bvX9t61vTO3d+a7BQdNgThM0pWHzn1MwSOt82uUiD5TNxz4cD0L5Bd4MqdPUQffAPNcrk/N"
    "1ZkcWo/l0GrfIjZXJt0+74VrOqAUX0MfZ9OrLbzNZjGX3G2B50DH4+lXa2RDC/wSQs2i0Al4DVxAWkI8nYelulyVVVVLJR57EUzJ"
    "DND/CI4c8G6UkLNHHdCc9ajchM9/1lsoEttRX+WM4rqClq3YFyj022tDdahfItPY1wSR9l7oWamyPstMoR/4lDBR6MSn+Iz+03ZJ"
    "JpdFgwEaKtBnVN9Dw9KToKnheJV0wMpV6fqyp7cZJ57draNer6dHN/GX3uaPakreY2r6kNkef1W3onet8j7SveEcd6CgzHF4Ure2"
    "D4WZrfWXemvNyRQeUQkcta4bAaz2+a6sP869GNLS8cCj+RrWkDFtVO6uOee2ROcnxuTYIT5CD05cpPxqFpZ1nrFtRkyxNYmNYWhc"
    "uOgcOYtVQa92hLALnTr+o2TBWwLAwUX/3IvszIzjk8+mfP+JxqsCC84lclQTIHzTPWaEhoiG+BDproSN8RpJzRL3oiLerqXVCrod"
    "qXpC0ZgFtnelgIY0SKyYmD1zXisZp29Y/J3d165kxaSKHAKc+7t9epKQZ6oLtqq62KZnuKD67RA4os0WIOxiyxGipqrh62b3HRwh"
    "Dv3uakcsMtV6MeYvS4d9+ZgNObhbQ2TIUDqz2914p9t9vzUnMminZrbUnp0xSd+LwFCdBdt7LqhlK/BCoEVcqcSiSBbBhLm9G7i4"
    "CRqXcpTej+0t3lbrbnESvUgFT2QF9mXF/AwkG4CS/obWeW1lMNh44Q54xGJuNWX3qA4T72X/hvoumxs1z2V7ryNPm7yWgU0JZ0uY"
    "U82sDBYz8gWgz0Y0Ybi9+XEDWBrmUV0E07ypTcie+TAtqes87yttMmOtYK8cV5kjO+zwYO6KtOV7KJ2z7ONTc32asKbSX0iah1ZG"
    "N6QfLE8gpDVAg2HQA9olFLHNVsiXnQCA+JfAGSHWGCxCTcNE3KelVYVu1bhDjIzk03sZnL3tbwKovbPPQW8zKrkvHmtFCgSZaWH4"
    "PK2B7QNEPXQsjZOEcZNhdrsjWw7Yf+l01Pw0sm+yocmrGVY/iY7p0Ft8Ujlf8dr41Y4a8e72rm/gcB0XGCW+L7yjd1PxKYpPCWkb"
    "8qdKdyP104NOQ777oomnlFNlfp5Jbs33PxUGGNm75+fFSZLkHk+UtxyyS9DPx1J2/AILncW05LucPx4suuRVHF2fCTbWukrYoLCq"
    "FcxiSPWrZev6033h19HJBZTNMVy3V7APQa+iAhLuXBpyN6WuZSaeOUjwqnLVKyTzXRq27V6C3GEOLnPovTIbn8nIbKzhQrM8Ka4n"
    "tC6rIJeq06W+yClT0yXBKv8K1H/4zeLvd/NTTCIqqK3VcfUTm6BsW83828RZZGjNwLbuYrpYrNo3Zs2IarFDVwYJ9DoMi9y6ImFt"
    "zsr6RO23K3cFNd213PqixRBB39vTlQLcDs6cBvAJ99Evi8A08y4dgYpozzcapXmzQ34kPIi27gZwIaH8d4NlfxJzPs0r47h1l8X1"
    "PuvHrnC7iFggXOFhXSnGh44Em0ZoOwrl/bPEnTxxYKJgwH37EmEwXjAoarHhpzazm6AlPhD8AMn1xn/47+f898/89y+PzqJqroda"
    "zwP30p/ZxkIVuNQodx+BKTBl8QvgL+ySEqBBxzw5Kxo4JepiJDxxkgR61TdE2ZOD4I05E8q+XtOxuaPo+k1kuV32SSfLnljkUvrs"
    "g2epMAhKQ2lHG0XeXEKaju5CaGe3ARJd45x6XZyANC3yEwC3Em6KgPgcrlhJ6CiOactG2qJus71HOTPELhNHrDaVCSGKCT+cBwAc"
    "SHjsbueTvupG1JWpSg40xiFD5eMKqFik9K+NTsHOGPXRFJ21qTUaYKquVe8BBLIeGcV4Mj9trWlcN987UH3Nu5pRxT58EGH6DiyY"
    "dgDse80MvvmwZdazwwPDPD5xq0HHeZcTRjb60Y/r43hQ7+WB3THAUq4RcdKqfjxuCwW/0tPHyCO/TWmisTYyBrUzPvLuHM/Ky2zo"
    "PjeXboanrR7t4mY7PG2BMddmPnXzz6FUW7NcK+7hIzi3vUpiKCK2p2FlXTYvorNinzbawp3sYv6+2sf82amdjzLcn9QALSFYv1HE"
    "+U3FCOs5v6ngXWY4PxsbCPnTogdIkKmVhSjDwQ5iM/yIS20oNNFZPhyU3bGFUURhYqU5x0E7G9GvmoQnCAWC/DoeZd13JITyjaD9"
    "v43UXtY6JjmBefm1YW3kW65NHPPRslxJjncbiBQ932wjWdjNFZTts6WQQPfjC2iE9Ee8J1nNdbm9bSf9pQqi41rZcQ2qSRVISJtp"
    "ZEy8CXKIIdxsd6mgRFjGgVYzF3sDMVxx1t1yOGxPozWUGTLtjFtNomYE2oOoEXEIR4p8Hnu2om41/vdRklTbfi5ZVRy6jWV0pVAc"
    "UM3iYUQ1b7Q/WZXXn3S4srRKG0E4P0eNGkIoP3YhRp7l8V3uRWGxQYDnscugrJqXJG9IxmRs6wpjVMcrG3kQG5JjO7KYj7utv4kv"
    "7PXCViXe5Bpxeg6ibs3GAQDWEmvwHHbJa/jtIoRlXC3Wi/l4YOtZjS5XhocdL+YnNlHCajOfhwCUMfodPlPxO+B9VX5Si9EvX/2s"
    "ye8Qp778VX7EwSjKBJez5XSUSdhBXIwfxvOAszHEScAUE+VJjuhs7GbRVRNTkUnPknKS7w2CIXDEfMamw/u9H0tXpoRZPAkQr5YO"
    "Yw4m5Gd7dT2hj+FDP7+eLsr15w+frVblLd45RIuwkzSMb2eZkIhd1cJRHEJxzyIU9y1CcSbudGLmBJ3w+1ft11emH2GPj8CamlG4"
    "ivFCrkIv3hpQCMrHICHmjhPxrgQgJBrXoiYxfzxckM3phIN4tgcOJEta7buxLN5Eav1oroOPNjnnSPQn1i19FULnBEssdZtExPKt"
    "qRYrtQMnF7NsvHpN941XGf4AcDyzLE/sDvIaTfMblUR0VzUbJFLibGu/fweHWyxAQ7rmw1ebAI8yXpumPXZ1mu/j0jDpD/0SbYia"
    "ii0g50JC2cz66gZJsa2+dKOWHFSmCS3TqR7ZIjM75rrf7JdC14CuLAW8lYjrEoTluh4FYmXCsND8IBLLVRVEZAklO0s4rZB6XmKe"
    "3SfDyKwTd9YYSg4o4X3HVSdATxgbtt6cgYuVOShcmjtVisiJ4g6SojVbbEczw80hSn4xbZXDqxKR+q3teGG4/cXKBTWZChjYcjn/"
    "j/+9af2///f/g7PhP/637ahE482A/CihvgPDNlQqTegMzNfl/HLKNL2bavQ3tqGKtGh7FlqOEO7xhUrW2Z71pevqyWNZWGa38/Oy"
    "skIPKfa5+rs6Seknmv2k6Calq7kjXlN+WCGPda9Px2fv4S01hwxjtsj4TDymfhWPKYzMfzlN/ZM5TdVWQ919qgmkqdGRygkmwep7"
    "bN2nTmLqKaQg8LQKFstJYzjJO0fYDN0Bd1oaklZeKubrf/yvfmsWOG24+FKrfKbaw1CPchU7BOmRt8lyX6awNQCLcv1hjeUay6iM"
    "zaj40uZ3TG80iBhlO6n/sKvqKtGJE+/VjMhVhK3qv4IVhlIHUkqmQVeXKWVYsBNGWwVDavp5SpupzPUgZTcscslGUT7e1RhtKrst"
    "/Qut9oZkoF4OdNv8gCeJmXYw3OGYduENY55v3FRb2t6GPVKpQx6giHcAbwGXBjmwyimA6m9FdCHmGhtAuVtKTEbLdTpp4rDDiZPL"
    "L1TexBdeyVp5+jRWxIvyqk/bBN6JJ3j/CFXiYWjHJ/SOzo1A5Gb4rIUDOUB/AOzGuanZ4p5Tfyd3HMLmingFsIFQdRc4JAdY+dw8"
    "ZQyCEIcrWPT50mbBuRfA5lmXRzMnK/FiFgR/yTJQnmNf0RcokmkLn2kgwGZiyoEkx4CTix+Y3b2Yi0MEdZrtUq039LEyk1LeC1xY"
    "0NCKU+8gG1ZButwIibQGDR3AxFvWJ1UBMOL1NpC4F5p+lPVMTYudXdHpMujatV2M6Y0ZAjtkot9QDayQXkHyT2I0tE78PYmC0wva"
    "EK9dYNxrB4FUw46xno2BvbQdmlpxBhDg/exD7YwrTMQzl1nWjXqYWvZRJrfsXXbwde6QMHvZHhLQlk3b/ZwmOENyHmYpiRwW5fz2"
    "B7MD8EZtDJuZPW1znoFheuE9HaiH1irWd1O8S3D8+Wpqx1+qfWiTRT5ojQtVQ3ScjDXO54SVHRFvh2bEYjS6HmYchVUGDn8Mr5Rl"
    "gx+J019DPDWIHXZorWXwzZDECCjyMlvkQIo0pHWUqmE5ZA37E8hWl8Cil9diMTCC08X86+l/CZ1cG3a2dq51wXP4O5H22MCgXg5+"
    "PlL03iV3HDsqWO+7kBTWi3U5PXqvRftBS1OU1zpA+1I1yEn1fZxhN7QPPQhjoVytRao3vBMDqB+rsYG+S54NDMruylq4Pgr9W66Q"
    "s4i6Cdsv0Ude0L6tS0b9k9b0wD+K/PGPimIPpD/yT/jvyZQa5tQMiLvG8n3/1IOLuXOqcWw9idZCpv5OTDrP53gLgHken3XqZMo0"
    "eQGG2rLJJykYgQ7wakyiiTmi3cGQqzGbh82lnR7nsqBpj9qsgWk77J2K6E75hRkcFuAgP2Q/WOH9sTQeZFjwvNyeUJXA49ZRb0eM"
    "XpaT9V4R2tAiJRiZ0Boxu6hTq/NEBt7ZccjTlTF0SDlXD7dFBPy5i8Ntw7zhoEx4DuBLLmiB9RVhSEKNJe60GjjhVtvm23qQxFw4"
    "XrhrYznCwAbl6NcpWEqlUGO3VWu5iThxm7nrohyOGI8hDDSkYkWwBkwK+OQMezy+iPj6OzDJbJ/4/wGM73W5Mv00e6LbjMN03/oT"
    "yMxGjk3CFweOTVmO+Nl/ccQfwhGbRdUwcs3jlQs7tk39Y0Awj5N8TrZ/JxmXQS6rGnUX/UkQnvp5QuonJzwOJ1mdjHW+gGJCCD18"
    "QnABe42h+sO+fYI63FMliEOgNg/7nOeoqz3x1XoU3+3r3UI1Mc7r8mSH5CJeSzn5pEGSePCPlSTmR3q45TIx6LSQzW9bW3+gKMee"
    "ePuuUJcVBfMLXFImp/2zfB6FxWDiEOJ+NeT5L8IJzo/uwAHOj95fKMmm9TF7yW0kOTNFFJHWyQlZY75TFxkJudgWMZ80IS6vgA39"
    "mQGHcaUuW/munBl5GfX9xsgd9f77ueBpnhXDMZAvAbaVql+L6FD0E0gjVC7T8bSh5SJVuyiRXR3pUPcSeQok06+xFtqvwpYfG8lv"
    "Kp1uM4wCKhy7DnIJyu0nzV4g/631hJ+VtC9jpn3Z/1nH2fNGB8cnMfg883mSZYIbxfranL+fON+4Y5Ke7JaV/oC0/+yfVtp/tl/a"
    "f/b3kPYDCb4dS/uFF9eP/inE8z9GlD+iOM4on6N/gEBuCcF/LkE8Gqoex4TTehXyWquQvJkhMhTuCl5U/S48U/y3P31MxMxV2K1V"
    "A9n7MBn776E3ePYR9Ab7ZX9wSuSH3XP9+VEVAwELkKoD/q4Sv3oRvw39TbjmxdwnRiHk7SCH4XOQtNUGpGkKjShquErI8Sqv27Se"
    "pRy4cIdpXW7KFfKZqIirdkQkBLmrrTMyHQ9H03UZWfZq6/GQhlCSnF3245pWxk2Cvo6TBF9z05EYUEV2dnbyZ6nFcHcqYpjUnJnR"
    "Y5tZ2NYyMDh2ImOj2MW0kFodi2NvcxuHjkDVZvDaqWMQQ7iANykUIEzm2o5wF2ospOcdObOSP9ZMecdnb7XaDbtmThqSwxh52PnS"
    "Wl/tInKA4pKhHmbKtl2P5wq1IvH2Gi95K0lr1wv0LMxLFHb1OLFD0nvXueBu5oRNR4/mVqD3WXAlCwJQqNXcyAzpviPQB7nhFeM1"
    "ktvAmmpaMVwML6HPUkSr8hK59GT48aXQy0rI2XqnlmWvhuXjaVf+iGblo2pV3oWOy/B+CkfIkJ1ZuTJDHA0Ts3Ir6e2916bPeeve"
    "kYMOeOf1fuZ5J4MsKH0WAXcHl+z5475nftdNDPJRvkyGQ0ZfpFYz03w10lLLo6dSPxIWcwoUYhCMsNw4kUnA2VsTnt/lfV/4Qt37"
    "ZafbSAn1pfIUVoepDiNHOX+R99K7qA+XKHEbnWniRUAXvWCFysZqdiq80yEmTYiOsfc9yFwVtaMs9nJtOtL0uHdOPhgyIWzCDhgG"
    "YDKeT6qi5v2zaxKPdk/R+zr0ZBv/zoWT4FS5Nq07vsOZ3DWHuEP3CM+TwBcuPD7NccnDiHnzbP50sQ6oaQJF1f8G71pc9SYHHCM+"
    "JZ43ktFMDjI5f+i5a8+mez6bTeARg4lxh6z/uiqD6rCI3Xt3nYP3c8n4Q1v5YW4r71KxfsA2fz8njfe2dX+AUub9DhXhjcxs0wTG"
    "hJsKwn/Umh0LSP9QF3yA/E+TVnHvjtobJ0sedXudOK3QPpVOVp2zvoM+Z71PofM+ypzQiX+X24YC2wF5p/HkVFfavK9GXF3kAeLe"
    "kuqT3tQ0Rk1+x7O8beGD3DfeeznfQU80a5B/76I7IkGAPIGwmqdPWw86LX/v63JgxATeLvaol/TsWpXDTTlV23G75t+YXf5/V5cQ"
    "H2iV6pf2KKUyS/+PKJlCfULoZpBZcpzxmWgU6tON5EMacSmnWyx0EbPDnFcLlzckD0rzd9ESrf+gmuhD1V451ZJCpMe+JW/vtv8a"
    "vEL6ebCuRg3U+/GNqRbq3b1d2qdmzdO7RE6Gn4TkPySgQofZB1WfYf0/akvkD7CSd2YDZk2+4h/zyN97zFcztW8ys0X6MLB+ek3V"
    "LGIf3t1hvtycOEcSsvCttuxb9XBHAAuxdDkPlU338zoAyn5fC/ndNX3vOS39dFpAjxuOL39uYAgljYhovnVMD+RCsnly6/YfFbsP"
    "iId3Ohoe2kMB9V/p5F3dZfKyco05HiojnZXnU0IfX0N3dTFGfjMvrbUlIuA//pdhBhEXZgmzTfPp6gpzgC5UOdYsJZ2kwp4FAx+O"
    "lHozO9YHRP38kXCfo39EtM/RnYJ9jt431ufDdtF7UTfMTpv/VMAg+UuB/9MkyKrzMMNTXqx5Fvf+MaRwF7GTZsUW5+w7M/cKWx++"
    "kYR+snNm3vuSSEE7Do6+1xdS4IBI39NyMNt1atY3cqymQPzodHocqlgYNRSCLftk7yLvu6TvgXLdEHCHYKEAyxWig7ZWDTDGty46"
    "ai1YbpgL8rwcTKi78GQBB3WipiC6sgNglyyJpctCTEUIlfKKjBtYhqDHMIw9OMZx4LeikBvmN06YnQoKF9tjKvgSuDbm5cbgnvd3"
    "4HpP96wgJ+4dHa/qAlEtJDpO93xRrkK0cEejsSpyqW4FTLie67mGLNxRQw40Y4bWDWGnCCdFJmudpI32yQiprVIjC5ZJpSFoZmJ+"
    "KG+KevJfMn3SUjXQWE/dP0uewDBiraPZiNZxGkLo38ZVRbvkemGG2gxKPTmPNMEFJOlPCURycUhQ0c5faSZutCGTvzdcDhPANm01"
    "wTGXxGSeF+/GsXA72VqxVMNx66Lc2OFAJlxM6Nk4UbMmpYAvQFHZ+Ke+H8d28IPw97FptX+xCYCr9UGhVpbvX+/AbG6hKTtQpzJu"
    "wovVak9TSHBG8TA/yPmWfEBoiszHFwyl7jEPBVskxF3u9c+s+kE5CRq7bHkrv6OJidjuMmxxws0LHoGASDe1jyXP8x8GH5OvK9OI"
    "d/FuAuzDsE7RW23CxwHGAkcMbjEHvGncXBKKrjI5tFHZK485mkMSzc3NROZmohiVrh81DInAGjpGpomejhJ8iE/HcHPp2ztk3nd4"
    "X4xlMZgLKyb4cR/3DdM/Br7HEBxLe4hRhrfxp9LDNkd83KOSZtyXayDgDHsn+5AH33sd7luG0qK7LcYdq/FDF2PD5/cuyWJ3EvpQ"
    "7EMb3n9TW1muJiDHVH3sIDt2igkP7iTfPfDy3bXIdw+yKrW90efCpDhjFTcdIJ4v1pEZ6LLMBkO3PXg0c2STndLIFpXtU+aq+Bgc"
    "016R3qqPAfiROyn2ifyt99CXiZbMtLq3X1eye0beOawljvoPsY/B/v7fuc2xYuIscGJymLS+BVa0MTP8E1gw5bgrYaWEgYMIv1m7"
    "oCZ1kmH6M2TFCXHkZEHVoOHeH+9tDxiUMmhryurAvYmt6p2WV69aR5ec0vZ4D8BgCNw27ok8O4a7BL4cqojuRag4piiPBAERDrIH"
    "4TVz5pwRKt/9YBbvcc9LmbaaPo73ca+hmn5YTd9W0z88DLIN/WzNyZIYHrw4naMcKGAnBpWYW78tn5w+iFXzyYPWRs6qAMTNtaJ5"
    "SrxA6WoourKsHCSVuKWBnV6vxrNfyvFUI+MWy8pKzztRLcQ/Ks7EMxmTyLSX2ZRXYTzUUoYsjlTR7C+Cs2nEqwzYW885K/VqGbA+"
    "KGgKuHFIKtGvJY3BWrvoCW8Rr4eLYFmhy7IOLnAcKpr3RbCIWE+ffEhaT7Cugnr6QT3BKnKisp8w85605aJfo+H26DMF/r/WrnS5"
    "bStL//dTIPozYIdiSCWd6lDpuBxbdmvatlSSspVKhYJIUKTFTQRIiXGpap5mHmyeZM53zrkrQNlJJ1WxQODci4u7nH1h3ekHeRdd"
    "IJyCU23ZV37AgaM37vc40KLrexuP6Kh9UGJY8wAK39QDl6aEFXzYB4MJd76p59PmUQ9v2m96k0dLf/GDVknkJUGXtqimqqB7R3QQ"
    "Wn0Hn+zh8OwR21eM8vVUHB1Rceq+WP0XXBLLcauvHDM7P5LUPFfHmIDwcq1MHEauslWyPmTfNfTRcT7Pp1tmxLlBGvfDOU4H0I7M"
    "ZTiE2nO90cLhR+Y5STy98Dqf1wbER9Kr4cUgTrOkEa80KkjZE9UplJ3kRdALzssCemZgB4gFy2KQYxCqTeKccpjmjj+thBn2VF/A"
    "k+Cwm05QiOCSVDxhln5qF+6IJ4m7Cj9X5vKeeJtCsmO3VY1mxhsiH8aApgiYbgRgEVl//xQxJE6YvnpX8XSDxz6Bvz4V1emSVDaY"
    "IydzJiY4cvIBGBaP2GOTnsdDiZxDWQD/pH/oUjKvqovoH6teQezPZOg7emKcvTCwoG9GGZDIJkQvGiROp5bAroEKa0Jz+i4HsFGQ"
    "0QZEh3RWWZIVdWe1iCtOcAE8Rgr7XuEub/N6WRtncUEJYquwd+jPz80pL4PFEsjSLYtZRPwEj4CnnXIxK9J002UIS3p+Bsx+gtvf"
    "qxHZVUkAI2T6ChX5N0KI2slNSEksLbnxWR3avoJubzgP+E3XV5ybBj5T4xow83LjkR05MtT9D3S7gfvXnORayB6zxnGXtQTVl1c7"
    "qlE9OsHVnQAgl3ok7lA4PxCbm25DFsQPIujjCNLs9qTm5NDmEx1vl4vK0CERpuWHEWeVifvAwnD4kA86kc5wyzOp/OCPZGiieGiI"
    "vcYhfq+r9MkhSr5gb5j+EG0y4X1vzCKvRkPshUMMAkU8DzyzwfJ4g9mh57zFctliuk1lqDlvs7wbWnRMM95oebehGW+2PNhsas7R"
    "V1l2JIegxWHlvcNGTypGKUSRcdzZMUhrSgblFcAo0w9b0iGk032/sxxEtajEHuNCCw7gy6k9gF1eTkHpbMDus1hxXRD9/SYyCHAE"
    "/nqlNbtQatNevS3mOyx0t6rkujXM1W2zbW6pQtHlbc0H0c59q0k3RW+3at+maEId3Q+Sz5rG7yUbxTLpt4qamh7jtOtHHvpn3LUM"
    "quYwv0XvaHHX3MlNLRrPzNVh41w1JLkxXS1D/VT9CNTnQN8QHUw5jvTs0sF62EMOZNPjWkg+AJrGtsPAGU94fbrjWpbjxUp3oD0E"
    "+XzrmReFzSvbrFTgfIhbk9vEVny15NXJoWxoYt0VdclaZK+6iWUeJ2XjYZBFS5cDzxvsbeQNdisOIEg+sRyEuuO38XoMaJ8rihxw"
    "flSzEvygFz7wmbW3AS9WJ1cRM4Y9b6bcS7L73N40VR70y2jgTP9pmlmUNR/PzwkdHtTovnYU8hyBSs1siPpgnYb7khUi5XQyKNKJ"
    "KEngbohExJdX1k5tNU2j0T7yARk1ItLW8Go7iYBNuI1265mvbxpPqs9UN00nZcUKp6momzwY2az8qKyCJxotRY8YJlZS7UwjL3U7"
    "vme9QXNdASgnMXhm+6a8VtFHJMksmOx0FtuEu62gugB3hxbTdjILfAPsFtcaKaiOwh6HdOmjczHDTSeb4sV0eknThR20KOmq/hma"
    "P/1FiWzpxZBhPu4qhuY1f8KUjATiROBKHwd8WHAdZJbrsBtURYRAvFyF8EObConjCgUr5CXHexVDvzMgG9TBJnHPept6jgMtrc0q"
    "Cqdg3yFT1KQKkJOmWsq5ZnyEc4LVrYJVkrmZ4WDPuNgK8yczZmTN9sdkMn/mfmtW/5lfhGdVDNd03pxBNL0D6vlB6MHz5A7Hu9VC"
    "lbMkXCp46R6G5ZIaj/wnvyb6lr940HW23ZRPE4YcV68aCqn9Bec/KgDKIJYmlFHxg8SrC+VTCTS6LB0vTVMiVMI86HkPairJodYv"
    "e2UKl+FTh4fm+61oH61ZOP8A/mz0qzrWxZJPpNUCKZgp9Q4cbD1xgmLrqYn2Vf2tn/ZXg0mgjAlTCvvonE4hLSMo9TAUX4deJU+2"
    "KxUyVt+Ewtir0YFHVwfI4q0aKLAvhaB5e9MQ00vdLqpVKKudXoWfQKhPoVRcfeEvFp5ECHVnXQu896eUHYIA2E42uPOzuxOy/cw2"
    "QfvZTlassJNrTtzjavUMV41FCZvOg35s2eQYK/xLxd9nv7yMvre8esp2N1x73wfQffpkGuDG+0i5vakOd/nlDjfM8nQ73wRMD2v4"
    "16LVx7WD56KNvY6LSWocIR/NtdW5rWk2hlxlgqdvuD60U1xGErE01Pxj+9Jyyi2xDvtoqgtVHj5R1Q7HibcwgHVB3d6V2holf7mm"
    "55JbcrZSfwVqRcDQs+EzkbaCf4tCaallY6C/5Ptshseejfqt1IzggOqz+Hlo/BOI3J3n+h7UQRlm6Z+fGE/yn5ODHQFrfx1J+JNk"
    "4SnhDk3qJJtJhodhfc3OY0RKXo4LdfV07NxqPUUWCeviNzGeeqXJAiIJDYhgIADVdDWGF4IlPRot0HEYf3F/mk9WpWwZHOd8Vjjk"
    "r7HW27PF/Q554Al0zaofD0dD6FK2N2CNuXvm1OSxmFzlLhhve7ftpJ5En9/4z1siP1d1Lt2Y0cWHV5rWfSCYJsXecNT50mysBSrv"
    "+n5xTVKuR9lqeh0I88GK9jW9KRH190fHb/7148lPZ8fv39S5eMJdqvHOn0X+lsYSxAwDKphLl7zy7F6MJVUm5HpL4gBIYeupCsv4"
    "UHwGSd3ep8sdFr75rlo16+febCpfgeihD3suzCsEkzQ/ldfRIunedH1GDtpNZwbsGJ0ZNyfgpHxnHA7Vvi4Skmtm+dwGazMbp17Z"
    "7Pucl2GFQprTbZSbRaQcXqIWEpJ4UTxW/iZJHvb4rXGnpVeyosWdR0B4B1IaiMM/d22Op/ltYf3zOsBUnMJaWM8OyQdU92/IyB3D"
    "DDWZbw7SnIjHX8SUfbFL0A32HZGoBQts7ICsuOKLyXxUrFY1IdgqsULHCGGOzYKytVP1YjwRqXLK43w6Ckr7+svdco7NqDmEcpMo"
    "2xEiXe7P9801Sxbqy5Xqjd9BhUvIrXhRpTRiS5rMda/Jy3YETu14oF6Cf0tcQ5IT5X7Pvy/kbfzOHVYGbuh4Ix33dnTc29Vxz+u4"
    "d7WTOxytTTilzwOONjbtK+/ocKZ8h3rRUOnKTuTATre8aupKl8+To3enF7+J4MSL0Q87s0Z8sRLglCpuXK3nt5yhCDk6hyxJTRgP"
    "cDecRmhSRd75wAwr5OnEQciT6WJxazxzWIuKhG33+Qr1ZmSnsdndj/lwm1aR9EpNmclwsb6uYmd8NkEsiACx4cOOu43I6LmJAWCc"
    "TjPSt249qjOZbsPuNDzEZu+G0l0yYOl75DXBYWl9anW/4ay+wAQDOrDVjqy412C5ieu4YCqd2l1pio1zQcARQm2/TPbae/Svo+RN"
    "cf/L8YV3lnwur3qq2Wh9ER4m2zI8S7YX3vEXTxwlmZUUH0h0az0fFiNWpwWi2fz6qmUjBPRTL1rOc8l8fRBFwCA/cOICD4sLA9n7"
    "lGHBZ+uHtH+Gd1Jq+pJkUkzT5YH+hR8w/vb07z5fXDUZoMrdazhcuoVzPBge3LVqYQjlU1O1S2plvnypMiWkwjtxVABz7ZE/cNJN"
    "7EW1g7Eo2U5pyWnNxBrRJRqqJUv2WgRvj0IFP3d90JOkongQY19djoGD+5J2aK7XdwiJ451fbF2bUMRxbXpemycwt3dAaCTBySi2"
    "TUjdoyKmQS9u0IDvH59k34o7pISwYUa56rMLsHGEdZ2MI3jRJC0EOnwWZ2AW1i3NnUMVK7FHk6qyqRNNYr12UK3aRsUDy4b9mXQ/"
    "KNEpji1A5zpIyRthOwch8tIugn10AVqp5+Bd0tmdTuWr6J6tetByjKHhaWWe/HKw0X6N9XM5srNd5uJTpLFVufgO8a8rsJIA2c/H"
    "LGPRn+7VVWhXwZe+q0uAfxF3GB+xgPHbpayD+ly5lEjfwoOtyZNyd7c8mShEk0R5afEe8W2y5XmWkFdNdrzOnXk4CB/iZFw1hRKE"
    "OxOHeQBn6kEveYA0fi2JFInGj2jiDf0XqT9YH9rTUNlAxftrO/mt0WGXC2r/KrorBuhF6syBumIPerviinWRJ1jlb/G3KcF+ea+y"
    "y4P+3Zrf5sbDNjb1/9qhlxyRXJbC4ncbeMfdoz/Uj0bdTC4Len9/iN75CoFLh3iH+fWbAD54zxXmYRvcEsDHBu57yGbtEoDoZx8v"
    "w2Uttm4IB89aaiCev1Sbb23zLcJrqMWhTHRa4tGAw5kf8Ki8b6AJbsnsvFgEjA9AF13Tz0Or4WNub4OImc43bVXGLosVyhNPpkVK"
    "rO/fozpWhVuRjVsRXgYUIudKwrfqbk0XXyWbcC4fY3/uywFvrXbtexo+46rmvm3SEwmqopN2v7jWK6HkL8JAXZ8Xumsnb5kT4gMe"
    "46S3rsrwt03YBu8ULOC4NDlt1JS/RFIprKAXojeF94B6+J96cQuwVjt66jX0dICeDjxcRzPgjau8W1UpdWotgaXJVFoSQtnQtNIy"
    "clDcyiqj/VGZWVSER3Pm7Y/6UHjD1FGa7UW0aGy952BD4Vy2vu5MPYXyZVlfuUilZrsN1GpoGq2MAbTuIu6GdRpBXKAP122C63pL"
    "piiW88DO3BGUwNYUdWOJX+9+8w9EwPS6PMf0J9q5Vc4uFamsSboxu+45napZQbzpvE+vSL1J38ihhKZAnlkn/k6ns+EH+YP3gE63"
    "PEge6UyCP4i+gBVFHqfQgUqN8+sFwe9KXovhuebe88a0KoOd0GF+RzYDu05EfUzm/x1EH9D4iJIao8qPiwVImppT1BISHJaY6fkY"
    "0OqMJaRi2JczKhPadod7nhFUNqr6MvspoFptv4uMtpAHgA0VAdAhu54WGSp703Gza+ZNCd2X75c5b4dDVIYwY4awT0tgLUqrEJnr"
    "XCJ1q868mtkO/u6L4/70px/xDuq0c4dmPNlfItqReUfc54u2cKX8nbRZGt9kTXOPreBt8THGlsE57jDPbCGFic2IucqutxlxJxkP"
    "zN9rAsLBcT9C/c7O/N12iOddMJ/ULxuesOc+EY7F/A2UdGFg35/0vdmpk5SXOGGFpfzIRSNwKWo1+Je4kZuOnF3nAgqgMVeVT9JX"
    "50SLbL5WZuocuz/W0vMxoz8Yz9zH5fc5B3kVy3TP7zrsNPm///nfvQgViO2DevcC/OC+h+3dl4nkeO/HdiK84uXVk7l/5lE1KevC"
    "VdpCUVNI8O9Zfd6ZlK9hkizwOZIaUAZ0Ob1SF0i57wRzNx8CKeegAZnaPWmQag2jEmX7rhvf/w73q8Wydv87b5vPCnS48UnsgyWx"
    "D0peNxEissi45q93ZOrYqaVHC9rNrUOzkSpZzkyvi+q+KIzmUeMOn9lS4JwMr3CJZ1YQ9FRRKTYMdY+GkhsArKf0/VNGz8KMJIOi"
    "b+oN0mwjl71IqHOUixmWycmrV+3k6Oej921cJoTcSe4tF0pLrS9LaKNKQyOV6l/5k9mXlVOecbBiVHxalf6iY/XmYgbf2PvSi2lE"
    "un3f/YXrBZ7K7DpOgyMQFlX503xYrF5KLq3A6SWyiT0hYvOYODFrnbjVKOJxjSJy65AIgv1oN9PPBuhejVlZjEbndL6ME+c5oa9W"
    "E2tckQi8hK3z7oo5ZGp3uihrptuW7bCTD4fpcmkVf3d3rRqLPv8zioLPMBbb9BIY8JVMNwFIhBTey2j6rhXw7nMW+e8A9Dy5tDO5"
    "EsUxTbJlnlYswS/Fu5Zesayzt5FUcTldtJPxRKYO7/LcGpZcLkxCKJeIu5rQ36Z89reiw3MzGmozRPkKMnMLrRryDpqlMDd3ZP5M"
    "J/OkOSyr7YcT4nQgh+b1VkwIDIrjSsfQ726+CMMONVgwMByUzjddDZx+IpK6dvl3rNzvdF7BENRWz3NfS2rhviejFOpNEL9Xk5Uw"
    "+3feDY5hsc5tbj7plbS1fl+p/4068aB6TGfKNsglJwAYT/ia3sxONx26apzn2IuIVRvlclGdMC8hfgSRfopgwIVwEB5cnLe8F+kP"
    "66ma1zJI3Fo6i7IJme2bPAJM9/2ISzWCPQtq1GlrNYURcXBZ0u3WiD3+hzTx1hPmM6ZfHeGmNu8WOojngkDYgW36RJIisQ8Srqbe"
    "J9MpWxFWmv4Q9i8JUag0wJDm4YZAJcG6hLv7ebLgr0x390E11lOJMBrnyyXrZWDMgva2BP2BcNEKFGSEr1RDttiEGqz61l4NfLWL"
    "alwQq4kE3T0EDNAHpznQPNf0ZNBBMZmm1LKprqqa9rtRIZFtFCzabY4W5d3V2K/LLI6tu79aHuIKNeH4CijLgTxYkAcL8tCcHScd"
    "Qus1hGWA+qOrbcvWE3F1Rehj/0b/PJ0YfIuRrbrcEx2UB6MmHT7UrXIEq4VRCE6v6B4qo+hNlEvZ9T5a4bhynrACzMputxox+/DA"
    "0sMmhN3tW7gOeAxsI/VzxEZiKQ/bg+6Hp8Nr1op5Ff/VHoMj7PPH5KGfKF7Z9gW1tNnNQQSzSF7kB5JFailPjvWJwRT9P3LsediZ"
    "OZ/+tz/WkrcY1m4/+o9o+3RLr5aD6ws6J+uKUIqxg6sHnCfi6DmR+47dc/zXH1VIOF7sz6sy/iNxNUU+gYNLlj/ZnID0Aog66vDu"
    "Tn2nmQAUmTdau0JlMMElp5KmfXOqs607vZ2Q7FDJFrhePGh/5usIFh/opH+6oXoJjn6KalAbJ89yMltOJ6PtGQExZIcGMsir9BI/"
    "YHNqATd+24p9Q1jRVkjGpenktuCqWkS9XNGmNqNxplyMV4imTVaDvKx5MnA6AcleJPuoKP0q27VhCqhctpMDHmD3H62GetUqkV4O"
    "SA4cbMXH/dLTEw4ePOzntITtQJcIxD0I8KSD9C1Vj60wtzev5U4KqvrLaX4Talq1qTDZ/Fiwx97J69fZm7PjV3vBWwKrnA9+/P71"
    "0dnZ0avs9dnJu+z89MXL4/dvwrZmi4YNfzv56f2b7OLs6CiErrC7mRhjS3M9hkvoq/jWVdM94teGbIzxu3/504UMyXpWhq+RGD0c"
    "HI7B9Ju+Ozp7Qx90fvr2+CJ7eXbyy/uwaT6tOpy6oPZN705+poYvqM35efbmxWnYLvDpiEb7r6OX/85O3754Gc+G8O4XtRYX/zp+"
    "/55e9uPR65Ozo1jFM74BrjF6E5ozvdTDbIElG62QDUd9hv1k7yXEkfMKp1OVX8QGD8/BL6Z/byd73T1fBYgt6H4CD/WTBsTlQBxt"
    "8RRo7jErY0zghbvtiJjajp87ryGlaqy5irWxPo2LGna14XFjQ57xvk484ubSvUP/w2VaM1E3QVGMiX+Ofztyr9ajtlh+1w3B6cYu"
    "WJqMEBaOWztgoaWKx1EbxWMr1riyM9sp0I46nAoBd3ciStao/fM7+fKfmmcEGsCgM3oyy8tbfvDo+5kXOXtYOjOJWnaqfH6Qbpid"
    "2bAJhxDjPxgx8vNTrNzX33Yh8NF9m3rtwvcFNtlz5q5cpleTUbS2ZUMGZ1uUkDXfTgXlMv6K/KHyxHUhkrQNxaJGRtNm8zZLA/gg"
    "Kh+z4lpdGBEKHhq94MDosagNx8w6Hs5j2tqmeOQQCRGwyFdR6jir+/qMgF5Bil/7MX1RCjnOScA9noya0qtIzMtSNO3Smxf80phh"
    "pJliLdZcELjRqCvZ/JZxkvnxpApU5nEMysAGHZdfh0LLk/Hq7I5MfT+R83STcxCVDU9H8Ni1vdUUcYIWxHoQFJg4+oWMghuuXE33"
    "9McPTbHOcbWalEARtJWzbZMb03UILTNz6cfV06EZ4W07wu5b7SDYPoSux+LvrIiLb6W376x4qzuGQZpjmqrACZGIlVWWlZ1VpFGo"
    "nnI0FIbaj8v5wmZzavJ+9CPRaXyMgPA38jTF+D6dLoqQ8ZQF874bXtNsYNurFf5LeSlh+9eEOYcpGNAvZQDBPZoGj/bh99IjaWDl"
    "w0l5zkck+TwaX1eDOpwShNJj4AFZUdb4Y8BqtL3MhzfryZCrY9RylrH2UK0XbP4w1ou2pn9yudGeBUEBDGzyWYR1YQfWoVqykEkq"
    "xSi+l0h9YxCrcPcxlhQqVUdpbNYPgU1OiK/bij37/jxGOQgur9hu9EQfOnXIiApxwJvVYodZqcGkBJqCJ7MCqfp9w1A4qXZ5Up1Q"
    "Mc60TPoRPySCX5+ZT/RUE2aItGUwMHr4MbbVK8kE9yKeiiH7tilQYqzE44/ahDaP8QDqJ9fJY2i99/pzkaohiPIc2bC46RsGJM1b"
    "dTa1GVKG1ATOeteM89ZKE0lhu7uBN9jlpBqMG0BY2OmblCGT34umbqotwsrw+xyXHk8OVcU8rwrxRsD0QYvPVR7NI7bMW4nYtZWz"
    "m7HMk8l8w3min1hJKHA8IpRjDaPphhUTHg4WrzFYXLtNE8HCXcbhVxks0/zWUl7Fz865NpVDmKNRxvtDB+liLIlvzuyn9b3gS9eY"
    "JVPmo8osJxmSBB8ViYyjhqSA+coJq191qqKs0kGHZYJWq+Z5AhZPj9++zcJR0o4ZjPtsHIC/71oCUL6ysS3Gpmkj/qIx8ieaXvDj"
    "nK8xuT7lYrBZzlXfM4n188E7uDy5bbvXaJ/4cg8MJSh4kNlinlnYCOQ1ANrey/UbmrvUh6Zf/dkEIv1iYeFSgmOqJicPlEtsBBSb"
    "lfcBjN5rN62yB8Z3XF+P8e5gR6B8estY5Be6iAGG+erWLg1+SMeNYNIRLpt6wmbIynE+LBSQhJEmuGmRjxQClyEI6NyY0E1G0nPG"
    "Sc369t6/i2UVd0YrXBKhW4pDVV/ugilYxpCoO5AtdXOhdzvr/Pw1PY6blDkNgNA93sLu7Zk5G5n6GDDcyZypRNwatIgdiiABS/WU"
    "7Hpyo0fdtL2fXyy8sYoyKJOEWNlgXWUL/D8KWgrQOWbHtcQncbPMIBWkxKpOcctTTYhGJjNJLqnHs7WPaW9WOeFHmip+WQYVJW9e"
    "unuxmsw8nIcdIbntzHkwWAw8TMY5uQD0ZhUeNQVCha9sYibWOl7RPz/m8xqWK4GDiX4GM9GwjOcMV8ORk/k2U/tuprqGetsLgqrt"
    "GmI2CSuXi+kaWKSPOmhFM/ZqwkoOeidWCkA+Ayt58LuwUh1kJ1byQHdiJQ/mKazkgQlWSq7zVZGVi8k0HJK524i2wCBkUlpASTYI"
    "ISo5Z6bqdN/LVh9yRC5GpW8juXdBZIiQyYSq9k2ItrdL+UEmge6+P83zZM9hAV3GPcgjjkfhadlrRw7KWTxCLw6sETYYoAv6ijjL"
    "Jdp7/qQmTisG06FmHNUkcB6MUFt2tJTLaEWUNTNBH5I053mS8kH8BeH6NC8DrpvFk2EA9+BcukfzFUwId8nFc7G6K7Du1uhGt6uL"
    "hVjdXAvTX8ZLj7aVa5pnWvfJQL1fE9oaPtWa+IxFWYFh9YwYBuxH1AlGZdnA3LGrN3B7GWhUJnx9mamkYjxo+ya2ijjUiP8TG9F9"
    "2RyF1dcSa16gTYksZFF27VmQLrT6E4q+Vuj5G41fv5MRthkMn5jyVADPBS7wr/aE+laE+4mu02YtM8nkli1WHsGQR9FOuaFDRfOM"
    "UlQCzcFElhzi8b8ntJlqe5bzpvISyaiLueATRBFnHBPn9gyexQNlUxa48lxzMMFHOOYBVsUN101obntD9AgsAOhchrhvFf2m02LL"
    "WpDQ8JAZZYFYIH4qIxRXegD4GfJEiqeyEdgmz+svcHeWwSu/FLipB/sS0esTVjqIU5VsxlE+m0y3SQrfSToXJ69etaCDrhBavkBG"
    "JgkvdOnhtbjbvXPOMooyJySQSJJfTydIzpe513l3Y1LLJMSjoR5oJ3zWFjIWwcg9n9gpflP26OWUFpwwmv+zwyDGFiG+np9owO6g"
    "salDljFqCSVt0FbUPFGHjCnq/cma1HtsGD10aVa8Bv6eLYYHaQA4mJaoJgAv3ZbGLxNqp4VmvI5136sHDDz6sQtia6VT86EYAH1c"
    "80zh33C3BoI5nRA+T+DwhCUUWwbOlzqpfmkv39KJb2YoFz5DOWQWjzAzNnx1v8CN0naIwZzMiQF/tfAGJTogAGbsspWFLiGRK0tt"
    "EODYDc8mA/G0c7h8WUynZQO7DfQwWiyY12d8YtEb7r4BmEeBBqt8aZuJugacesjU4s45Q9ZwE4q1CAJUFjyTgQTtJWjYNr1el2Mj"
    "x6AFuBwPc+PxOT3zZA3g63I9JzEFOHvjWEU8eRFKrirOjXj1HQVi2a7Oqp+MRpGQZ+ZfQhiAp8Pp75s4jOd+gMZX5m5kYnQKv5sZ"
    "KiEL7+/F8Nxc65bIZgd9/JT98O7A20nTYsMNvUHmxHNARAYJ+JisGY2zFmtV4Bic8yNPiZUIcCaPh/wyuXUmd9xQ7QXrhjMmJgD3"
    "7ZqhHVs/wEIGhs4QVMTJj6j0iyiL+7ZabEkWbavDh30/W07NDxhL7SdCpX5GU4AsRM/5kW9QME3Ej2dHI3nY1Ex9BBrbwV1tPMPS"
    "07+1thzBw/5c98RFLO47LDO/YDo7KW3sFhPe34u2JnTneTqfyI3JUK54l3Jyc5g2C0JT2F1tLVx1vl6NOFnLq6OLF8dvs9PjX4/e"
    "nssgfj46Oz8+eU8o9qB78O1+72C/9/U1s8w0vMcW7J7/D2w7vvw="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
