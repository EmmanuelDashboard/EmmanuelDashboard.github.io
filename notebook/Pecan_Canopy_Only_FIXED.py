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
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
