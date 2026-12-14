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
