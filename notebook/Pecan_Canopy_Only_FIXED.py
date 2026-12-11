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
    "eNrsvf2S20ayL/i/nwJS3JkDSCRFdrdkqam2Q7IlWXFlW0fyjK3L6OsBSZANNb8EgGzSOtrYp9m/N+4jnEfZJ9n8ZWYVqgCQ3ZJ9"
    "d29s7MRYDQJVWV9ZWZlZ+XHvzlfBneDZfB4v1sks+D7OL4bLOBsHk2UWvE5G8SL45SJdLNLF9DRI5/E0CeJFPNvlaR6ki6C4SIJh"
    "trzKk6xDgADrbTxPgnlSXCzHQZxziRXDof+Wq12wWBbJcLm8PEXhIOh1gtFytlxnwd1gvp4VaTsfxbMkKJJtsc6SYJLE+Jv3pfhR"
    "JyiyOEV/glW6TWZ5cBFnmyQvEupztpxzg9LRtMiT2SQIpeFWMM2W68VY4ND/Nsk0KeIiXS5aQb5MZ8G9IFvGY/pxEY+XVxENlEYQ"
    "jGZxnqeTNMlkThRcpB067gRXaXFBhYNklmwYXjBJaQTh929/jE7NsC+SdHpRBGcBvQ3aNLwMw+gHy8VsZ7ukZeMimCVxXgS9gMYT"
    "z2YBzXZMA08I6jSj/nDfrpJknAfTZdQKRrQG1IHxNMktMH82tLsnNN0EO6OmCL6MlACn87k7fw44ajBZFLPEjPd+R77mQb6apUUw"
    "pO4G8zi7TLL2aLkosuVsRqCuYhphfkFPIbpdLFd5CZ6moGW7SXMqzY2oHVpomc5yFTFBpvEHnWA1ixcFVn+apWPCszgn7HC6blrr"
    "S4HVMk95SZaTINkkmTPXaBTzb4a7ohW20G29MNbPtAQLQAhG64JR/2ppuvV1J9gRak2DMEsYQjKOuCP5KU1OPqcVbAWMfIRc6wWm"
    "TWDS/phSsYVuFNs32TC0ToTYVKWg1UanqDv0+tmPr39519BT+v8wph0jaF5O8DAZLecJEEgaDSezeBq8+/kfP734/Zc3z54Ros9o"
    "t66nF7RjMEyqTcM8Cub/+T9oTxAO9i0s6uRC5jFI5qti580vpv+kG2yDo24wKWT+CVxO6DYCJmD7xBZUHhP+YM5izO0MCE0wZMwY"
    "i1lMGn6WroDjNCzsciBEcEUdcXtVYoLgRVxQk0J9xkmeThe8Y/AzB32SPtE+XdAOmsRZuWmSKxr7DFiRr5YFqMtschXvaBaLK6yU"
    "GTBtDF1qMxJaKaJtFhLvzqhP056teXoERRgtDkDlnU7rVOKCtoIqwKZVPGJcmEx4SFTeTEyxXPZ5hVqYHsIEF6WWWTpNiXIb2kiY"
    "l26o5XC5KvLO6IKnmIm17UpepER6ZJ0JsSyoGVFvai7mbTBZUxnatsvZGrWA8DJQQTYat6Vm3c4x4xQ2uAVGRDpAwTGREF1vIUpD"
    "WrYxiHgQCqHDaIX4zVI6F2ZxYfbfw07w7J/PfiJk/fn774NxGk+XNNIcu+oq3uyo/IJxIWMktwSOFgzrvF7QCXbpoBOKMzUwkAhH"
    "Z/kyiKkWtX51kRYJJiTOacoS2Zp6Fo7TLBlhHsp5n+gHAdUyRASgUDGJCQ+XVCRrBZdJsjJrq0eBVC+hoaA5MHmRAazg1WbMmWAG"
    "V3FxQYhHWDzVzeoi1AIn0ZAApGaVqOKMsBF/iGoviHQHYS8YztZJi8gANlWn06GxOrNgoRHxT2UkWDwwAcHLxWpdnAZvXjx9Ys5o"
    "UK4g/7AW+pTyVv8Xf/sXeAWQ/XCxzIjwr4GHsRzThJopJo32+79oc0/iUfKvUz5Ay6NWKQXvaoYc/hT/RMfsYkkoVcQRenTvqzCM"
    "grNvgo9fBcHtdS40ZVTc7n9FL+7dC9p/+n8BISZOPII3WS8YBYLhcpvkz5fZi3id5yERoXlMy099O464J3QG0TajXTROCMfOgh9p"
    "2Tr5h6wIw94RDZ9rmL8RYfeCeKQekB5ImhTBla01oT2ZhQxIv6fE+ND3v9ECnp2dBd2ISrfbfafZqzXVpiJ3gyP39dzA5GOkqSvE"
    "vizomaryP+3ghB4W5scxfqC3YfvEFogit4k8/YMW/CwYnMtbHAwhBpTSy26f/jwO6GhO796NpGxntc4vQryeB98C5Cn1XkFmCfGH"
    "CymHN5++qqzB6xizn41awTgviDS2ggs6jelfIol/EMdCU6bLgTnLgsc8Wx9RupMnBaoSGZdm+gS+HAdhLGarh8FiljJnfQCr3oIz"
    "1p2MdUeDos26w1hNGQN/SUV2mMO+/YCa8WjEde1LC/OS3rezPv2lQeAvoKL43bOAhjFYUgd5befpIryihem19He8DbtEgKLovAHs"
    "Vrq6pa5e0R+/qwEmiiFvz6kcWrvDM9N3ilzThy29k8k7pxd+KenZlt5nbuc+feX+/UQUgba16ZVMn8zTIrkKns+WcfHg5Anx3Lvw"
    "Kup/dZN5a1oN2/GLxsnz1+rQ/FHfBjRfzpxs7eA+/TWoopMwHjf0e2cnHHXAlQ5tKRnNjif85gM6hBAYaSNOOFOAfnINWX90yJ2T"
    "2oLXdvpUqCz2uWxxJZsupV2uIYExNhwfMTZ0IDjIFrfb9pbQ6uCbM7As92lZlcZQdZeMFfOVi18KEcA6s2QxLS4ih7yVlA9nX8PR"
    "EEUV9M0IeMgV2linb74JemY2DFWjDrXQDYeqFdk6iarluAgXtuUmdJibgp9cQqqD9Cd3HufE8klvNzExBsQ7XbFE6822efl0ts78"
    "mcexJxV1btyJXGXLcdNMLqLrzwfUHaTnFjye72g36NltZrEGtRY8QTUfUdyS4wT9LccS/Md/aL2GQd+gk9Sy9JEA44GWMmk/oKNM"
    "P9wzH04NWdfFoO92MYhPebaNR0XwbD2a4agnpjmFbDgidk34rEjkYOYp+Y0I01i9sx7JB8JLAtKCBKAEU18p1Q3C58nsj2SR/3EV"
    "z4bB34Mf1kWRLGZLkqcycFMlUiTjIkQlmQ1/vV/+9BwnY3LUded12kiPab0uDkwif9eJnMo0olU8fcvt2EkrUc1SMu6Z+3XS1IUF"
    "8ZzjfR82+uHlwkHMVvBHY3mHA1DchsByhkEtLAtqDvJL9xjfDLrnMug/5KlNY8OPHn7guXosfMAM9+nPY4JGqPbBp8Mowk2Hk8EH"
    "orNU8E7wISJqQi82g8tzvMNfeo0/UWT4mA9U5si8LSkwCT5Qa+U4JP/AJ2KSLomn/EtasfQ9wOnblypnwYc+N0VPOT9hfivzYSp6"
    "s+lNUnf/JOmYLOTH6Ds6YEuMMSwaH7rLXaUuOz/uBjpMvzufKvh84MQ8dMxPBjs0Ph3w2e6diECs8KLOyzRAcauDCBFQl/C7Z2ON"
    "BjfuzgMMyR525NBETAZbGeSyPsAGZq0BAvW9ZDhKMWpMgK874gwnj8GHc9miziAwH/9IF8VDmY25PdkbSZX5rNRqqdRKSFWXCFWv"
    "b/vQFxwpqSmdSIlDT1tBVpFLiBu5b3mRslPCwqCif4ZRyxUK3WocEn1v4FcqI1s2j0zp8N//HozlXMtooL3aMbaU6XZGO05ncfE/"
    "Y7i0kvLxf/aYiSXgMUNiODxoxaZVwrcWQDNnyIRvOheKAOW38qlvoYxmy7wZilQ389oMRc7+Y9o7x8E8GafEQoSs5T8VrViCqwa+"
    "NfFPeil7XHLXN2ery/PTIyuPmkhKT0kKGF5DAN1d39NdL989Ilo7Tm3FMSC3qTw9PGYYYyFYzi4PIQ+Nd5Ghknz83L3Lxw6LZ9Tg"
    "efVl7QWfIOVBRjMdpos8yXgK82VWgPN/pHxqVO1nLAOMaYCP6I/bRczuZhATbBSEpBbLFOjpNWRRBbtwMxhiFxaoS8/mtMTrfjDE"
    "Wf3JfV+UvQUJ9U6JzeDk/BraSSN8udgkWZ6wcna2nLbHSZFkJGjGCx5tHOS7ORR86UgVy5uEykzSBXSol7Scl9DVZ+lWwIXfXSxn"
    "SX65IwK7gGYZen69lgCNNjACA8ND0xSdKd7u5uF3EMc9HH3VxK5d0oAvq5gYCwXAQlzqQthvQ/k2BCbF9LeKguCEvhtAUwZ+Ynhe"
    "w8b3AuA9AR/SH9ZwBe2z4JWt9B6c0itaI/PTwABZjFmZN8TyqqRKq90tJVTMWd8BFvsHIu4jVFXyyuklEJi4srLRobfy6DetLS1t"
    "ucEOzZaWJcEe7B23Tq9Ct1ce6aZlu/HiiOaL/nBzozrnkTSConEng9E5bzGv+B97ijftzsowP9oVT3hvNq1xfGCN/xjQ2tK/cTn/"
    "5QT161ogdOFS9r3oJuhvu+324496P2JsdenLpd+X9yWK3MES2BcjgoHfsf19oH8ebfiIei2z/p9cOnGCy+FFMsI91Wg5Xy0XyaLI"
    "O8EbrpljEPGQEPPUEbP0yi/45G1yLrdX7hQodYnNZWONYJZRF6CF7npaAtwJ4kiIlRdUGivFsVi3aAdCrxSUr87Ms3113uf1sr+x"
    "73SW4n5NOjjAT99M56YbyXDdfIbZj0wplG2JULRIF+ukqihcr7j2tzqFg5RQ7Yo1ErSiyQQztfW/9hx9hW2HwNA5dAs1yjkS/b0+"
    "Ww7agCrnT78JkpcCIRMsQBfgCttRJaqqk+Bg9UK+QxqaX1zcVTy67VrFaEw1vFJCbm8JudV1tGoFLn2ovlJZtynqPPGM6E2/psq0"
    "Or9kHq/q2FuZOUuVZX/UifKl8BKXhCteVaPZdjSMPEWgj7x63P4gO48C80RF7t7ldvr6jqVx89ksUxP/LIP3mWi0Yicl8uZHQNo3"
    "532ftMgHSxPqOspxtly9ha2FJ1XQ2rxW3ZhLJ2rwqAM1ylK9s6ovjFQudT43nQZAc4Zq9A375c4/IbCUc0x7p9IwzhE7Q4ekGKHi"
    "P4A5M1fa6JMYt/AVdAwt8VYh4Z53ksISyKPdeMVLxID8dTJ1b7pOVUHvcxarxbZN9Wneu5xNqpkbEGY9k8pFqKtxeNvN6mRZFuq8"
    "1ERxwS1IyK0d/t0yK8iyEH7u+OeF3BVgdFS5ZHc+VdDrgDh9A8T6WB9Yei4UZMbU37RvEQ6KNWeFFTMtka/hmsWYPJ6vZom9c2Br"
    "hlZQJHnRJIIeulD2bx/oFfGnDE6I0i3AxETib5hGrFSSc8teLPg3zlYScrq7SjKYsRHHEM5S3DavXKXGLbwz29iA8XTXuZGjlRWV"
    "1UG1qAMJMvTQ/NI9gHLn8PQvJt3b/BUsurpdVmK6NaIoqtynE52vDW9Z5GvpjY5KRAPoYxcsj9HaXKSsu9bftRuwDVt5CQielA1I"
    "5DISMJu+vvuG4EQCa2OwRCQeevcNKtgJnC3dORmSyE2Vju4/QFfyoom/R5noUM9QcWBnlkGWsyq2FiF1ss0dJ6n1IpVnTCsDj+zG"
    "xQwVy4INPJzlx5XrvOHkdhAWgMxxQWUJXVMwseiauddiI5CnqMLw9GmY8LDpKS5u3IQhWQSOWvJa0Zm/elqnUmpJgrseGSTxjE/9"
    "Ws+jYJgl8aUlbOhn02CsAQqGwaXuETA6GZ7zRShNQZtfY8avnvt1jB3dGfp/Bx0i/CYIbaoduc9u30ylb3jGgI86c/qhL/OXNso6"
    "M6h7wjDGccGKynuy8mjMoIPZP3Ryvlpe8XXbMhXFCNsszZew5xrzNCynWTy344BVXHG1JJqZ0rG6HBPhcvehrfBPnL47pTWzJQ7C"
    "dErIpbvgQdenkny+5V+0JXRbnqEV1jRBBYLGIoV6w/1ypRtmeqE/G/aM0kKenpt09gBWW9m426+YexypucdRhSmG1EyHA8RljPm9"
    "1a29V9CQoAl/ddTvWbSTvsqpBlH5vm8otCL832vw1Ct7LYKPZZRLqNQH80MEL5ysjV+h2YukQbWaciwb5LVS/cfBka83ck0blpBC"
    "pDifOyLfQCLWlmK21JDn4TmdTrN0lITto6haHqrKodMHAo0rzTbawEXnY5jD1brBCo+CycrKCujetOkHzJ38gO61Yeoe2x4XNDG6"
    "o/2dfHVoK1tEdRnhv8BgUAw8rWL/+bMnv/zjzbO3wJLb7263gtvJdoo/cV7EGR6G5qHoHt2Xv/e7/JcOdPydzX6f98zDMR6yZAa7"
    "WoX2e969bx979y1M8z62P877HhNmfDDCbDqkdSV+KLXGE2xAULf1kEt7VzGTLpruAeicPrCT6WuF5Rzx7rxHX2iLEUzZciM22ut0"
    "T7on90mKGYHJOeo8OiJphknQankVhiNe3u59XuAeHlrBUeck8rcqDpuPn2qU8BKU8ODCEHI9F9l4rx2LzsRy+q65lDGfuR7GBOxE"
    "WPAGCwvogDvd7sOH92FTwiMeDWkT0vfT4OvO1w+/ptVgueYBht57cAOTFV+EeQP5nBZ/AJPO9LwVvPBeMNVpBU+rL48qR3vB16xv"
    "6MsL+u8p6ya1wPMOTausJlsHvKBd94b+4+Oe6vmAMIHdztGjR1TyjWxbHuQLfu710IGnJeh3AvideYMlcPQ/9LO3Ct9Z5sBaD4lV"
    "UTqu8SgZc3OLwRsa9VSfX5yL0gnPTyvlf8Owup2T3tGJ2onCsuzrB/RjKl1+2L2PgxCj7XYe3e+efF0ZsQ65d/TAQvi6d//IQuh+"
    "fYQfQ7/af5OGu71Hx7Zar/eorEZN2YZpUzx8+PDYhzCBfDuZhb8Rek528vzuHX78IT/+W1RONO8Jmbj73S4I6ASWm5OdU2ZYljnS"
    "MjA2nPzhXdUTkf1FXMBOablGxFrmK2IjxUlkOW0PM6zRIoEvVAHbfngOwHMsD0LrcfC/9Tr3g9WWLzMtqxjniWfr2DkiQoCCd5SY"
    "eUzIhy81TMs/qPpFce2OearRlsEinidqTPbjOROagSHy6C3h1cAQe15i+04I/4l5d17dtuA5BCytLg+uwrgPrUFcxbAtqvDksDY7"
    "88wAMZqaESA9DBuqvv1QqZx/uEnVg4Tw8OwXzvbmqy+73tIffG5z32Rt9KmFyzSLqrwwck/qiA14ycoWmX8i+x0+eTFEguIisXw5"
    "vsHMHXe6Zom0/ecdPb2/FAEtAJkK7YsM3ENFJr049yv95PfVjhKlrXVUGYqbVO81VLdMSA0Af7lJD+K9IOKbgVBe8HldA6XupeHz"
    "z2B8WuweBA6azSvvuHtPUVvdW7Eu2NoEFd5O/JOwqsUnHB1crYAm8RXTv7NyoTxt8dXi2XZq97GZdZ3tLgxgrhZPnO9mRmwJz0IT"
    "7oivlsu8QTt6E6Qr6/vHJwQWMxKxFAIr5mucdWbessoPlEt0fzpVreDrVkDSDFgerxVXtpC6pYRzDFUXHL+ueDDPsoxE0du/LJdw"
    "9FPfS3VRKpY4NLJFzWO5E7yE8xjcqxZwajJ+qbBukHLLbERYMv72tjeVxc9FDhcbVpppz5y7m0Jk9+CsJs1r2RY0ON3OQ3d8pg5R"
    "HzaPgDbYvtU5pZk2bx5LJ0jGLlvr8knH7/1rTyIW78pZJ8w7tvNtVtG3uCLS8o6lRKvzFCBUE2gnJ/SeEve7zlQA0t7Z0P4ImlPF"
    "Wqcw4Hci6XGXqOk2MTmYuxNn7txGvOlzPvAMHrM5W/kShmhH8ALwukktHLGUpKs5/bL9UijP6+8bLKFgvewVs3reduEm1aosLKYl"
    "bTuu0DYuWN6OlUUdxfAJnz+gWr6r1mjJREqMy9xGHlQaMQz+L5awGWu8Ylpe0bicFTt12ksaO2cdXBKF7d5nyCisaLQ4ukdJSQj0"
    "IhMdoeCSTK2zqMxF9zD5oJiCUe37NSg/JesiY3pcwnnswmmzKOrC+SZon3Tuu0yE2wUq/bCRPj6oIAIw8SHvXm2JPuPYkG9Cb8xm"
    "+Eb3JyCYRRFWR86kb5j0yyqY25jG/j22e0Lhmn2Nix6gB8+5A+fIheNuTJ0RM3/76h+79bWAVpUF3LM7PCDdfpN5ChdoBYaWQGrI"
    "L5azcX5KH3n+WgZaS/psyVjLXeFPvnHLv6/jcRYX6QgOGaMsVfu3EN7FzIfA0BIOxRxLAgEmsvXikjBqE2cp/Dd8a0sOcPHv4xgs"
    "h/aYKn83E0+CIxKsKmpdsIhGf9TgXjNaskWMLTGPVyFzsUxGlcv1dz3a8lw0WY1KfQGeHB2feBxIFovFjBrMaLGQ/94Jer3u8X0S"
    "VE/uQ9xH3Sj4e9Ddfj2R/1mLaC5/z/vyyTPYSUeiRB1A+LH/Hbjy48mr2x9YNPmGPT0Z7sC8PG/QmnKB7nnJVtxv4ip+WmpoDWUe"
    "xLP6Cq7ZE9DYksPApV4n+O4iGV3i4rwQ7qJkMJSfsPFWJHCB7Fu+2qaijJUdn+NApJAGJbNjM3dSsZnj+zu5JZNRjrw7H+fCipmp"
    "Om2tlvrGoqproeOZpLnF22Kc9g3by4kxW6lgcW4PgGIhK2Tf8/V81A8GgDN4TzjAD9k5tv1An/Xl+/Nz145IR8odEH11t9xaUdWf"
    "RDeB4AP1qxWk4+2pAPlkS9OcS4lOp8M3JS7hYQqmYFytew13vluuZ2O2cM2TVZzBA18DANjAJhLWQwINAFuAG5X1Vym9wZ4RQUTG"
    "h0wdHXVEyqztbOaYOEz0AkWsCCfAIBaYJ+dyEzLL6dFXbVxT7d4Zz5xLrD67CzQk7UFYdsFI9RM46twxh9ENwHh2svLqntPHCMxi"
    "z+d15Fa3Og5dC2KYmOya9Weqa9CIEMh1BtMq632LRyfFfgvZFlugXGfE6kwstX/N2q4Pz+s9nbOaImYvLFpuatWbpj39aiAaDVC3"
    "smLX9A/v1k4//4SRN62AazBNc7MdsOXsdjDc77j92abk1Xb8eeOvQ9e02y9e0jpjDDsXSaX/ZR3Dt6bRn1lDdFy2ON9iOPv1kvYx"
    "SSlhD3qmeA6q7devaPkOWeYze2V8Am5ik11f6UMm+67ZfmUqnRJ/hfE+/lcxuS+nsEFLSTwfzeOjCDc4zbb5dZ/4Zkv9v8pW32Gj"
    "iYbNiVN+BTuDmHjntugUDKwSTIm7comDQBjK032KKvadQjBbvIv5uGrxwdKiXjQYe66yZJyOiu/4kAy5rtXP5ZfpqoUYJL4h4aEG"
    "oDbEZ5eCv77+Gu6PfQR7t/cYVoG69lF659t4KjMujID2MO/AYvflYpxsQ/VXnHdGGuPlC0VmHG2YtEbp+RAZ/uNGZLjvYKda2FTs"
    "w5xWxCiK/jwOvCmhV00m7x9dTCzXMR/Mz/2gKR/2hEw5SEQCz7VCjpPY29PKrRI3hw1NW+Y6wlHxCMnY+IDJxm7gk4ud6xki5fy2"
    "P2Db7uQY2nn9KllexjeaDFg1YYbaqv/74Jvt22LGFkrXybzvNxAaz4Dt5iuotmxMI5Ltqmy6LU0beK+dG5yynGwGWxg4tp43yPqv"
    "/2prDZbm/JAY2+cp4mW5MUcqUS+ujxDS2ud3XYsiopi2BocfTpMCugEYfVXiCtBw85QV6OPkwzoJSM7hAGXUXe/U/VC3jwYod69e"
    "4LqV7QiLOJ01rrVr5p4g+EFWoTOCXvrd31rqWMOwv5HG/v73gEYWfhjwyzabMtGxjXewyMVbE8NKtwCXFB/MtAn/XauRNvXO69ZI"
    "NQANvfowQIeguhpJIBz8dMMCBJj+kBZeOsylo2hvuJobOPzUXOex2KEqu42DKa4ow5SOOlW2EIbpe7WUJUyMak4ZDSbqDmzASK1h"
    "ug8fbqGp5xbKbVzsMYV2N4gNASpbt6VRQnEC73HeajYcMh5dJaYam3UG59wjEI4ftnddOFogx3c9N1rGbwAiUjjmrdeZZCOd6XWP"
    "TmofsDNlSq0tpFZotsk2lpFor23bYwNJvILAyeaRDpTSTlutGdajy4RNOp2ZgdUjKMep6S+tmGjnBufRzWbH8dHRJgYMi8ZX0ZA1"
    "yQ3SbIXZdjuM40jBNjjJCvdKfx5rKXuCFPvc3qTcoDgXaTgN/gb88h0UKtUW6PBgC+UT8eBsV0nMdpvDkamTOb+/a9+zS1yLX11V"
    "hUpjPEpy7GLokxQxI31MzdCKsj3pgm+eGAPfM/elnXzf6J8XlJ8xHveDmUSLWsOWTH74PjIL9T7aLzCUixCcOdaXvqUzN+6epz+v"
    "aWcHQ+ij4myHCK7jgGW0CMOH1pvrBOlCQ3jmiETVQjzO1XK2m3Kc04XAYq1mm1B/wYEtlxmdVkQ48iDcio4TzPSYDt+ajnyUvFZg"
    "ofERwpLHNAXUmk9ZBluENEMcOQQ/Y993KuNupF/h3wiRddstzdLUpZjjIMtx+WO88n0wcJleuJpyN+xaGGPUO+oQ/R3uGnQ+l3yZ"
    "GIPgh7/CYg4RZeJtv+bT/DHwYbWCdZ6MTyWOlzlflK/nDncu4jwk8JG4A+Ucy/ASFxuDUqSTL1P5Egm+lOHDZGz+W08lz9a0IfVH"
    "hrYFbm/ZWHqLc3vLl2k7vN115ZHe7vhtzSGKRRh623BS7uSoRNVD3rFbOeLQbs1B1qFpTpO3pMn9TrEjhstYQdIi94V+7KpOr3HB"
    "kyAEGmsfjrYo3wKAu6D9o13UUEe+7WwdU9at57ij1dq767Tnlkf9Q3U1CKDXV7detN9DlY6sVc2U3ZgQZDk7Nwje+MImf+wAZ/dd"
    "0K68bSQnesIeqlTTmmYKe5aIm5nCK5dZ3sBiK3MXc2WweJB0sI3o350b2UoNGrDYSWeI6ZFyHDuE3uzkza5aQwLUcvircidxeXc7"
    "AySrj2nj4XYbMkO45B1zaylDqKyRwrWqZ8+BRi9ovSK8eXpgIhM2CuBvbB5v57rGFK+yZMLXae0xbjvB+Q3GPGh+ondtenkuOjgl"
    "xTnuJvmJXcJDJc3l/HvHSNXOcUXQIbwRiqDxJh/ui7QoB8CqDjNVS1mYZScWz8fVli+FZXHorZh1rHY1J24CaSaGHvs6mc50fPIn"
    "P4mqk1g5NPlOsHBudE7qKE1TBosLaJgQThq3gnD9yT2Mx3XhwsP5JrasbKomW5V+71RoEAoPc9epEREfVP5SA2WUhRwxKutxJFCv"
    "qI9t4RCuGu0gpj/MkY7Eh2M4gIjWDsKh/I75N3/vyneUvyUBiHm4ug8Z3l0mq1z1LhHV86hppqVWeQlZn2tW44i93UEJ1YVUcSsY"
    "yOHKKvWZMQUdyElbviwnygWFUA9o/S6d41uY4gIhh3giglFqTEA3zV0izfOpwBBLwVOBcC84snpRawUdco6NdDqVcI3JKBGKeGok"
    "I46cvy4kyDmT3jKFgqYukJBOvrssiU5snYxuGaI0450263BvEFhGnXlWLYTFo08f5FM7WPGDxwkxB3gY5OPAtzYEN4gq0h25IpPd"
    "Plh2aJLO67eTaAUERPlNn5uyFOaMvwOEs3+tBU+SlW062lRpWZjWkNtvgcqwdwHAqntQFFQMZQicWhJgOAN+o7y36UVTFDouXReb"
    "tX1EZyd2lVmr0tcWW5Y5viYprsV6RlT0rteB+s7Lvni41SWzwZbk/p2EYqDisgW27+nde/vOj0YU7uCLu5MNHu7eyw/h/ujr9j0Y"
    "p5TpAbNNqQR/3L2XH9j/9C/GdGvUMEGjBndwqLbSye4NbN6EoraCYulF8JbXlmKcgTzbKcenarBQr4LnX50kq/1mffgqkTr5aSGO"
    "eWe+7ED7cXTJp2wXsd9RxJMTiiN2ZYONMP3rmVfiC3ae9aTzl4u5FYcsK7fiEGI6pAFjDFI03nKEMzztXLrJ9hBHJOfSJvdJPNcI"
    "Vz5dR4y0e6jgBH4pKpGjre6D2Mkiqt4ehbFQ/kKaIEoi7d0h2ncXX3v2646/9ryLfBU/TChSzK496irojHljBToXWi2t4ObdRBgv"
    "6Xav8ejQ+EmpXPl5ZwbYzPGRohvvFn2My0dcdor1ad3LeOz4F3snHn//hlCDA6wCt+JCwyXoWPgIjdFz7NG4aPGtagO3LsplRXBD"
    "kn9vBaKlYtgNYQ2sMc9ZcEyoASCnzt4xaoAnJseHHD4m21OyQ34VOgrSQsIKUqfTbAS3G3V8FksmzVbE3CVUCUjtMpkgBFycXqaL"
    "wOgE1kXBtBChD6lMpuk29NiLOsEvF5KOQ2BRa7u8PPz+TdKLSJMax4YzyHBWjiymb9x5JKphP1FPzSCvmNoIQeae5i5JFrGFCay1"
    "KWJa2T1n6nCmpLNCl/kjkUpTtHeoaA/xQ9tQQzmfXAu1CjeqS4nCDZGBuhIZSIZSCXavVDHZFn8dX5o6fOc1vCYaVvTudr7GRZWS"
    "C5hgg7diQmc/9bxPRFppN+hPW+9rt96RV+9rW6/Gea7UTX5buAeTlSOFsfA3zsrfHX/BpRPymXiX3rSP8l+JtyPiag6/LB6n60rQ"
    "HI7jeaafWpIWZY/6SvRPqgJgojDCcfH18cP7D7qPjoP/Ds3AnaD36Pjk0YMHappr6MkyexaPLsJwADbl3FCVioKLz8dd6Ci8t3SE"
    "oIuRpwbfmbdejIZb6LyosqKIRyJ6LE+Lxa9ZiRX5uulPlYhvaSYqBpq2IztB8Ivkh88fHKuHmkfGyqKm4dUDlG5NgNKtCVC69Qxy"
    "9kYwrew3NW8sZ4OmnfVCY6PgoeO7qmqQ6A51/VdVqe1GffHU2meYmSalteout/YAIu5RWAxoYHbea2YydlXJPQEqJhhBAiRMePjZ"
    "USQrqXSCmNb35/sv3ip7FBXrbKVGw/9ew+nnurtcMg+R4aQa+7IokB1LLQj0x+Pggf1x9y5hWnDnDHqgyjVI0hyaxuNF1RfC2Eo0"
    "GfTJ8Fmj0kQcojqW2HQgF7vVsggrS2O5GSaYlQUqP/bOK3g0BoOUcDSXyDwwj9Nc6r0p9d4r5ZuvaZRY72qLeSjDyfy0ng+TrJPm"
    "z7mkRzg0PKw1S+52HsL3wZteixWufxKqOf5JnkTyoBI2fMbuJOGmvPOTSd3w7G3MNCmx4OxhVHxtrle5RjzMwzUm/w5XoGle488d"
    "TgjA8hK1Eq7BfeNhEzkg08WGpYRSRLAJLIBdsYAdGl0N/4o5UIYOaDDgj8g/QUxkm4vwD5yk7dj5FpefztkwX045s2Vs5BokAz21"
    "WRiRnuO9RP3U7Glgu1CmL5xgtkSuTOUCk1US07lrU5a54UFfg9uFwdOnU7bMkgA6cMfAcE0vYE3vA2OT/NnOpHAjiecq1YK2WmRg"
    "Q21wBSXncjGlOspRWuhzCzXsdjo9Yj2h6zxF4j32J8S4OMsG0XmPjaQPr5MsXY7tzpTZoFNl8QYhcT762VDel0w760TkDNI7ljta"
    "WRicXfm7d16JM+GGB+t0OgAcaYAuK7CV74ccoQM8kicgD/1zzAY3kigpUXlZxr7RuP096e4J6FKNx2WN6oZ7Qg9xz5xoXNqFjdcD"
    "GzZIwYuf6wWHRFoMW0HPuKuhsGMsILrXbnPLF3zccZm7MHrgQvzzHg1g6F2Cjd7EV5ziI57qJmwKOmQ557sB8m8+BhSNFMCm1hoL"
    "Sw3oNPgMXkkF+6H0lwFtoAmHle00qjjLxKMu516iroVdL7cRvtRjRruW6/H2VTx1cYcb8cM5PezqhHoot4lnedMCK8iGwIozbqnb"
    "lzk508b5J6YGAAc8ejMYnuR7GF/9InLOuqBAQsHUsq0Y08O6oD+rpLybY/J7HKJoFhk0oz6hgw3l7lbLWSMKGztqVo7N2taVd/YJ"
    "UFWGWrO2xUdP9YEOv/auWerjGCXpLAx7nSMO7fxGgm7ZQZQLKz3yFvakXFgZiGcxGmovTW4sjgRWvpJHG6Gq/oWjU+27ABTKLJbI"
    "zoSR6EvUWV5yqLAWe0zCMlobcM99AWJSd+HggIZLKlbufirOgXzC+I59P9BpYA4QN7kwpnwu5D5bc3JsVI3p0IC7FvIAx0iYkEen"
    "auSw7xTEwy5YQZm1XpUHn83yCnRnbb4xlyChFSdMr3MSFOncz3DrHmcL8SaiXnHeWHhXFLhKMMfjFTscDRM7rFybkeyzdDB1Es7M"
    "vZ7TMKqH2VuYKpVnGRQjev77R1lseJ5BW2zcESh5MTWC32iZ88/zfYfPnz8KvzBApRw8nxug8q84MT+KHZiE3Y6n9Nfd+P9fPUH/"
    "Vz0+rzs7D6+WEnpbqF0ioV9470mE7X6n3Fv1k6h2PJusrZ2TesUqSTerxSOd6bHaEorB7xyIM9xORt7Ra+84sHzAKPcWAEA8gYxK"
    "iQq8w7MR1WYnH+m0KLW2niJfNRyHGlbzFzfnslEvqwhykRiKXOC+YHSxh4QLpPlSL+RZWOh27v/n/0mCQLLKW5L0PEPCkWTsk0L0"
    "hk7X700PLEmsUMNrkIG62YQMY0F5CM29h/xwV4w8aqHIaiQ5HBtvntcvObLXw27ZKXdVMlmNa5ZGS2lPG4HzymUd7E1v3bzRsBLL"
    "6LAwGo6sUU3byumNuDt4vNvcXuOwvZPozw1z/4gcTLRQYUHK0E4tX1ZJoCnp6V9kaSkDyrH9nIgscrB3OfBgxSBaszSe7dVQ+X74"
    "rM48C46Z8dMqTRrQA4rk/r571OCI7VdF9XbYE97E11EXeOJXdPgi8yOhPZgbVlT6HsxX6VhDvsrAieacNEujwuIeWeUtRwVG7ahq"
    "vrn/zMQkNRycFZ1axdrQRFZDmDYiuu3eeYOOje3HcQYdUK9FemNbKXdI06a6w4rWOeSr2uo0wHSlWm7XUM7X0A23VmYZ7srHLR+4"
    "+vYxWzjz6cpmLgvkkxrunFj19YtIG8y3ylswf9E5qmCBl8Pz2DvaStQ4Lpf8PypZN+dbDgRmPXS49bJBNIB8um44Jo54e8B3QG8H"
    "69EkyjC8ABIpJPvaC7LELvwNIRqG6qGhE40H3ydXHUZ09vFQP8jZDt5ZEO/0LQMUn9HMbI3ng9P5bqfHsWWWqzpCb5iHVwJzl9FE"
    "Y+XekSWgjeB83VW+VqzJRI/JTZ6UhCqS6TE2UptWQKd42cFPjUapzJdJPaPUbQrMkSXT9QxGeC7t0eVIF+VtcV6hR6IKrMjrnU5H"
    "WmSBZMJM66STRw01Ya7DRc3duy1tJeg7ZSMOOsYq4cvNaSnrsxZdz42axQOL+vYAlHzDUtTtKrXaPYEyfFJxxGYzxTPtTqXHVlWN"
    "tZt0NjD6U80CAgT1rKLBi5RIAGvWGYGMDZ+yZLweJY55WfgBExOsOshF8gFGB1HU2dQcN6ju08/pqOXGTFeNspp2AMuLUKBzWa0P"
    "OTXk22Gf7XBvz4Y6iqfmMPxWf95wVA6r0IjUMfuIDGuZVbNxkrGJsw7fQ8JNzWIP07DCJODhQzkALILCckzkhuVbtWboRWqFK1cW"
    "droqk3XUbZgsjMAdI49r2LBDf4ZBBvxG7P4smfpDm7QMFWv0KfO1OkleXSRZ4nP8WRLPqB3L+HeCn2djE2wnN6DEdnK5Hl2gH8rC"
    "XMSbJFiYAD+A2C6Wbfy1WpeWCdRjAEF64Kg6UPsMlxsO6SLCxJCEkoCaxaVCOdLqDYkB5CqL5nky28A7BlFiZrNkFojdJybPVRzF"
    "9J0IRCxzsHBBEfLDfWe6Tsdlp4UgptQG8bbJWHOFzzvl+SjvPfNDlxixMTbY2M4IcY3eoL8wC5Q887XbT5OuwVSXKy8hTf2mm9Jr"
    "Ra1+xYKqwR5lMX1i6HhMa3YUipVcPOi6TBYLK+lkYosOWUv1RH2OIZTAfkWR3UkU7dSBWI7fLVOMKuN3jZeDbVKzIPOkPjRr+U+z"
    "PE6Ga+qH8yMUy7LvE4hoVny6w1uRdqR2RNKDvBWBp5Rh5PUriDz8cga1MHVOoPHw65DouwKiJwOHHhkMXrHshCgejHsEF6gJ6ys7"
    "IBg4iznWUnAciKz6TA+XW1Y4V/zljFNmuxmTe7uX3H0X+XfQWCYiyic1gqVB5lSoe8w6rzuunEffLUaYWYJqRbGZUy9xIPoeK8Zd"
    "CbEq6vrhT0CbY89xAeR58Mp0EYpSi3utwL4H6bXvvdgAdrv6jjCfGk4bQz6JOpZXne51bsuIb0QsFz5JDa362IDisKigREapHReG"
    "shPYComLOsGvlk7LqlvqqYuviV+vcF97BQdCnBDJuCUpyMp+sQUffGmEZFVUCpA8BnqFLZPdCvR2W36et1xldXwhhOGCalQjv69k"
    "v+65zxVoFcYKVxAZpy7MVp3XFa+nhCGGFYuAjV7WO+rtjdDIqoZbsPo1oIe66nTshhYSGgg5vPtrwVDm9I+0N3FhCgh3BHWjvH4N"
    "V+MaDZ2kbBjXxNT6LTI7ZduUXXF0mOFq5CF82ofmS68odg6jF5/NR3JuRncrmuNacUBP0z6bA0xw4hOysVEkMBumohfphK9zZmDy"
    "XSqk9qxXyHJK57IN38a8guhfzFnNdC0IR2k2YuGE9dM1+pBPF8bQ28eHYQUf2MNYzUR7dUOsNG4kNOxVkGsKqYUfJOUzLI16HeQX"
    "eB35FE4P0wYTMN/OaNxgDeaqQPo1mKuVsWx3p2TsXQH5tViltWIXlOCjGt2Nt321rhvv+gKzvVq5vmGmZoncq8pOut9s/VbGZBQx"
    "UPp64fZTiYxkcz8qcR/fUAt7II0rQHMbPMXcnvWxbualuWFza32q4xTQ17cDGyEu6SJSXWboMEn5gs5eVhi5neTABIRTpz7CsE89"
    "UPYOaJK/OtKqzgJiIdWK9SrFiMg1RbsqE8IqwYMz6Os6sTrMZrb+9NZyBmuacuCYAdY+9c7Pm6S+Jhvto27FPtuoT4aRhFTBYVO6"
    "OgyGLSdGkKrCKldK1iiMRxrLSMWP715gvsbeV/b+8I6buQac8j1TeT7UJWWuUFrG/GyugM7rGSlV8bCfrljVizm7ZQqiWjALtcVM"
    "C4l1mhZ1LdlLuFwsNkd+xl6+cux2lQ52e/rQ04ex+TQ2n8Y980bKVK7ECvYc8sltIzHF2PcokP8ikql8ho8GL9U9Qf18XqoLAnv4"
    "tDg4kFe45xfulYWr7bC9Lzv2hKsSkT4oxkVq+cu+PVqgVxaomZU6BCphq+HIsNKsN0s4pbLFjpJIGwsD/PgQgaodSbB3p4gJVKdl"
    "msg4MIIoK/pJpwLQQn996DNu0K8PfjCtcVmDD5eyCk4YII3W4a8liNIry7eBFUPOnPPkoMU29+IO/nX3ox0IlQdl4NiB/uZkiSIE"
    "jDvcSwOJ+hQZI0/7ued87ulnT0k0CNv6HQPWDnqg7Pee870CywogLxdt1l6wyoSxmB3LmXOSKMhhvlwXF+00x81GtawEQ7Y6CcYp"
    "3NPLoNtCh9oO9WElgWSf6wojOWiLj0h7WJayl/wgFS17KeWZCP1SvdEKSOIUhvHXH35+9UwSK8h19BW0SJZlFHm3VBpB98QFrIw0"
    "96+uxdsKlsrUDfFaIvnKv7i2oJC7z1yIH30fPF+usxT9yuJFzhow/eYBRUyxOBshJyXTZAuNB2alLdFmsY2RlqqI7CTX/bxIjJJd"
    "SlzBF1ag8ZRAGwbJbpzRcX9KK8Uc8oOuSIq5zlNsOe4inakDl8ihaaE39+zexdJl6CnmRhdxyqZZ+SwlUXW4Q74OLse6QawSh6pJ"
    "F5fUgC4AVKqlUmycxtPlguRi1tq9X88JjnQ0Km2TrfZsk4yKJfH3ajYceisdMdAh8h960oQaa4npF6Pzv+VmOCzPCDAJsSPCCJ1u"
    "qUoWMOpKF9I8WytElXzbxau4KKDHtYIqo7IsVz361l5X2CaDcss7dL1LriwZpSt2ef0i23IvcD3k9vCyZso50uP5Oo//RcVlc3UR"
    "OIFOmdMOL2VM7umK7J8yNv8eltp1me/VBXhvj/XmV598C86By2UjtRYNddFy1ZDIbl7jr88b4u0YpQgCnSsn5FN+q87wU7sURTJW"
    "x6d0MVk23UBebWTarmDudoS/ddbpEiwPL+/gakOw5l3lcS67jMbTrq9eveyyhEN/HAUrdgbTuQV7bwCVe4HV95w2UBOOjA/zBsLp"
    "IItq1i9a+ltTHp3DbMp7/mV4/shl4HV2Xnl28j0O4ojyj75uBZMfPGN587HX6Vay5IkB8gRZIjxHDHDfc5x9E0wQthBmiSTAuPTB"
    "mLtqvhhpIOeugo/enPfLCE+eLdFIApNNTmH/NY7ZDm114RgTlfvXWnQT2rNupTHAK80Gh3g946FzMOdHeMG2Ot3ukeuWhsO1Dfac"
    "gPfx8zH8hfmn1Owd8eu7lmOjL3VedzBCnyWa9UUYFzqLUS1WoyhUR47dDtXkwgBQjtjnoNiSr7Sirox31O1MJGFL90gHzq/uyqv6"
    "DNSngMqPY4ZhxmgmQ77cdb7U56X7/8LECEGQi3YCy7UncgPQcRsArbDpD5Y4NBcjc2sASoZYI6fcOSIA4jB2EeemBFqO6sLe4HJN"
    "JGFzLso76od3zLC7qLpDXao/1KU6RF1uKicNbnMGUopOj0s6ZLgI/9B0pIO21JbvApk/29u1JwjUszBsZgrDniKBGfSMejcD05at"
    "iHqGzGfFBUezY9f16NQe/QbWPN4FOZ3JxJbRMR8HH9Y0Q+AzoBRnhhUe7nRgs0Yc2j/lwpgjYk92Awpg4bs+meSSCjleKH/At3RQ"
    "h7scHFFIzQ/haBRttzjQjM1EI7nwcmFUiZdbF5xr3GEiaG2XJV8zWc5mYidp7xBlsqbENRLTKcEYMKTleGwYSmHu5mAU08LNv8n5"
    "KN1j2Mj1T7zT7JKTXcl5drkB3cbTU5LTWsa/GRAYWnNAzIq/8+c6LTe59dL2vd26bQTHPY69csst3bCey+Z33XnZfLnef5mOjn/s"
    "t4avsjW6iSCwmw20i6rw/nlzeBsH3qYRHm/+JzYkIIQJNiRu9xqmeLjfdXp4nes0s4Br5QH172ijv/Xv1b7w1F/sbl31iHYXTgyi"
    "kL/CYIgYQcHhWiO/VYIRvmcNGsdl2ht9UEPAVJyny2ApVf9pN1CKve48ovOBN8wdxeF9rV0VbrjtNlVUjlR2rP51jx9aAzrDrgqf"
    "f5n+A+69fayM91VV0/K1hLFphPFPhbFphPFPH8aVxhS/KqonHcfP8q1RhU62AlpNa9AhVPa0JMUmaggwOnL2Nbf0mLgco3ZStn4N"
    "RFT7IpznKGedBAY4R5E/isEJC04rJj8r2trV2mehkZFstK4JB3TSbir6e9jLbSpdQPxatzGTD11hb7BtarAdRt1oPFRmNVMjsEKa"
    "PojEcrqxeM/HR9RkVAZZdtVlOrAC/xuG4Qoayy5MKXpsswt7QXqWEPUVL7gBwISrtU6emctIlDLhalOZ1UbpiaXqpxzvQgpxb2rU"
    "r/lIGKwu/gH+5p9gXLi6Erm0ctk7WTssjEd9MV4AmWDpGukpl/hnBSN8XexkXdfPTjb1HB3QHRAHuD5Fh9r4Od6couk21f7UGB4D"
    "0/OcVTNnZq5CpemRZZeeWR+11F7GI/IP2CJsGRMhUvRThBoJMUEwu4JwBsMiGAu0DDRVYpiq4Ih4QZgBMUjFt6nxgjmrmLfyJEnM"
    "zRogGGgAtABzQzxNlgfh02SxSAra15N0o+q2r9sPg4nW1dBBymIZwwWHzcmSCYw3Kje5Skeo/C8/PPmFexda3srhqdCoAebptFLk"
    "IWatHvukK3sFDnGGmQNHJTyn5n8TRZgBxb+gOBIPeqf30I/5vGDObCxWY5Wly0ybNZDGJMmP4fjHJhiiaaPldoily7e9fYOk7q3g"
    "126Z41H9Np/oHeceTqKZFfFURjT+nycNPJtFyZJvW82qG9S/n511xmtjW2yotPmgRsfHhjR7LJt0gjk2KotbA30Dng1vPLZNv031"
    "2x7GzeEZODoLLZNW3MSzdZKH1Iqko2OrTdwKSUh+nlLxZ9Pn9753/5+iq3bWX38OyzZYraFe2HQtCXxSONWqdPAgldt0D1ExL56N"
    "M9MffCZbYtKYI8L2rp5EvhED+17SJOEa2Z/TSVBYCTtMxR6z36er3sHbu/wWLgXiH6prxkkI5+ecnZVGDeXI2zfqSTqXyHJ8lc3N"
    "zvteehVmcH/tunyRz5LTeCPlf8tiYJDqxTzGeXMd3A3D3VwHd9OtxzK65PifcnftTqN/iW2WxmSDHEBaH2OhLK4D7yuMLGLimRls"
    "CIh8E4a6yuJymMHCMEBE4Rj6/3Ic7qc6i8hsz434RGf5+VKCb5dOoVEQjQadU5PiwvGdDKbxqjztLDvM5wxfVpTQJvFYovERg5iC"
    "TbxC2lL2vJQcuqpGGK0Lz6JQg/TN0/FVvIsc5Cy5WmgFCMVEr+YElcS7u/KuNgfN/CwThahqkzepKH1d39XyNBF+KVLtHkCzxY+F"
    "xf2lfzRexAQEFz28E0yqHCyY19VmL1/q8FwlXXbYLjr7MHX/lrtsUhBP45SJnFkp0diEwm/Q0HkdwRksJy6XJMf7qSyG4eJ8o7Yc"
    "103gDDr+kfFWbYcaAsAPPkje1fPynKtYrnj5ZB80h3Lee7lTj0ZWuZBxdmbVIErff/qq0bZArmUea24sp5f1HpoZMHpRGjKztKdu"
    "tZbM5WkdRZtueqpCDbvWOC8qalTWyjoLYR775VdZ/h+JGR0/3bEpvmKXNZVcEDJaRmrByoRZZ8UW+yXTRfxHhy0swOE0fPtgEtLT"
    "ELrVfH7xaQAT9tPgaUuqtZzaMuSW4SJOnSQSJfbru4bsf0Dy10uSBxChvXK1WZDIkLEN85mweje+42yyDDJxtt5whjfXnsfwKAuc"
    "eT3R8O+zU6rcxoFpkEj7DVwWqPsB65wW++IdsMg5KD02CI97Zccky04bbGtYmnRVtUIiy8SOTalTmojFQXtSzGtUvX+cyJ3Bn49Z"
    "x6bEHRogGDOLL8a83xvupOMNdsKCwWMon11vAJRy7YlQTCxQnNwUnCFCyQYGT+IYiabcDb5ugrlMeBAkzjJUwQLh74c9XpGa8IVl"
    "ijI7Swc5jXadq0pQzCxZFA3ptcokUgvOH2WjBqcVdJbk71u99lROWcAONMcKsvEE5asz82xfnfc5g4v9jZDIio7bamiO8ft92a4W"
    "+xJdmTQ6UEfw1U01hkLMmEW7IemksC8alr/f+4EEJGtr1pAzRjufcdbGbGjtrsbvBwT13CYgeY/8Iyv886HESCn1vixFCNLmYm2n"
    "nJ+IZcTpp6+dCTpLu77siFTiq3r+v4XGm2y7ftFc1jmLzSXOH/V97YRtycX4Iq+arjK0QX6uAfOb40B9WCfrhE1rz8sIr1rvTDvk"
    "2W1SZ1xmwaTwA5gG99OSzEoJLzJ4wNDcRH8uySIGE1uPqRZWbH1eD4kqXd3sG2I5mk19NJIogtZVPg7kea02KdS0fSFGk346UBkN"
    "8GdzIOUXL50Uw2PkTXFuRu65Bs3ijH2gBW/S3A/jMKROXfaDJRRmBl3eE9WFRHDl+B6CFxruhAlQPSDxr7DUEq+iFDlS5Ex3WU52"
    "R4UNJPebdUuIacy4PY2qRI5LDThBqDxuzysZJ/Ib7Bk4rdZ1o+P9uQBUG5DAomVvAzo3n5eMT2EOBGfS86bse04OdVOcZw3eS0x5"
    "l7mEYxX0IVokvr3EEMvA5GvP8McsiSWLsZgaMSjrDVxSBvivTis+Zrr1zCc6IhVOPUi/re04lPrT/bow0Zrl90u+ujsclNzNYWjH"
    "xnNgQGoAb8MW2Dkg6HZq/UzuSjSZVdHR6Pw1BEpYFk254iqw1u5STStEpMkPoOziHoWKH6rBFh9cnjc5pbjm5Wufi9rUzcvXPiu1"
    "qXvkNEYWVg637oWDXAhHKmkRl3fQfcawfHuBCf/0zVnJxx0GqAHPsSU2SleJn+JwaJbWOre4Wq4n5T645TxjdfyP175MsxfKb5Nc"
    "D3JUlxWykP9gFD2Gfw8HTdjjrlNJTKXwQbQbhmjswv4rD1BjR9gcF5x8vSEFtrHJIV6UTzVuA/tFKkA1JRrNq3oCC/pSNnjpZrFw"
    "81icqR+tpn+vO8AOlsTrLDkQtILr5KsZrTktQcQEX+I8R3sc0+qbiQneuuEERUv+EUrtWiK49oigMnWWDJqtb5wetxqDEPyt72/V"
    "RBgPON/+PJmwQHvKxr2ssJEbGShq9OBxbrVW66JiUUP748emWOKGn/sp/qnp6mCv2OUHXMq+kNuuubgA1iAtk5Ly7/fnVaLblAV2"
    "Ucn8yttBV60435tQcGuOj1393HAiFaIfRc1Aw8DfnB8w0EiZSuZU3RDRkoK+L7/1nG8u7VxtvdPIEKRxWnrOEBh1nXGq7arVek61"
    "nlOt15xT7dZqu1fBVQ/bbwdXhklHnq373ciP428H6pTbOaHUmzUcia/hSGoajsTXcCRWwwG8HxTn/qmjbkI15xhfh+HpLyK9LizZ"
    "BIFKyCfrZyLwNMeNpTKGQ2nJXvz0F+cBSWbJJmbFV/j92x/VI+CF3PGW35BCJyvjuYo1C5Un2ohgtDhz5mwChDS9mhFH3R5Q8s2L"
    "p8FoFud5OoGjCBHJWc4s64KHNZslHIWlbEXvmoc7DaC4nhVpO6d6iJSSzeMZHVRjLPlmOVtL7/N4btMELeikGS6Xl5W8vnSax+ni"
    "x+U4mYX5Opuw4tB0AynDW9JzX6+n/nauobaj4up1ENRYqkXVpL9lNLmrQLzACTl+8D5cmA9NGb9rceV+JST9IUJ+3ng4S/aX8K0W"
    "J7UUwjbXeE3IHmk0sBGigf2Av54B20iDiY0QTOxX/HVpJzVlk4Y2mMcBNKd8wYAlQ729JqG5DzWprBaIKvl4Kxl5OZeMANq6gK4A"
    "aFsBtK1ytGVUM5uyt98gbC/GmqZ8olKtYE2Z2KpJCmb+pJyJilOh9snpDcpWIiutWO/pMmC0XgOeO6R+HbGii+oN3Ha+CVz6LyhS"
    "rdOrwFSRpQ5/b0Q0rWZvWnrdvdHeSfqaDSVHnUO3BYBDu/UuXXbnfpxuZjjE4NjKz3v3QpNAx99VqDNwVJjl+UhxJug8pnUtM9ss"
    "/ijBGpHF8bgVPGgFvaNWcHTSCk4enldVgTmrGrjSPSSYY2wQ0lFx8V2vVoQQNqSh9KEV/ErUA9dJdAzlRTqPOYOJFDH9LwsdEmXd"
    "kWNRbbYTmt5QV4IxH3H8pDNlIL8oKEsgh7F2Bb/ulWSyrNaCX8KDqDFy6xf0qdK8QTJ7nSlRXxB3C2k2FrtgiEhVspv55jGnpgnp"
    "acmTcQ5bzWlGR5O4yTF3HLVce3SDmOU5xXw0GOr4Kt6x+dgsRcAY9p0UB8ZCo96UJvfcfIhQXEE+W67YVpOeL9hCy/PUYw9DNhHT"
    "UOozOspsj5ZL+n0l5mU4gSUBqw5M7OrR1Cmz+DM4swrNsolbLSTWkhXxZbKQ5HjzZbai7iynKbS/1EX2cGSrs4fBXC3azGws0Fdr"
    "N5Y6A48LqEfWOW7IUK0hZg516zuxsz+415uTE/3pU2rfOfUXnlR/6VnlkQ89gMpE83W1RSV1UZhH7gl2I33ADY6vA8eWWd/rD6yj"
    "837t+JTBvtnPcj1klsunn1UTjFUs+ZDybER83TJL/yBRJJ61GN9bxCAuEu9+1E9qefAk8cNrlbCDb2mop6C9P1bf/0Dvf21AM/Ei"
    "CGD2/SP98XB4prlL6NurSmz1iqseBtPfp+RzbU+QPeNNxFo/x0DllUR4RwIN/nhI+UfTOfBGNtcFvqQRXurz/AY4CcFIu48VMXlK"
    "9saWoXVpbngWSFB3abjijufCKFOQWs6mIpZmyzHzEcCdkP9RPG6xsqU0FGrZjA+wgoGKufFbJTc00dMKeGnRh45k4e194P2PX3TA"
    "6/xLb8wRX/1q9q9+toX5LvkYF9sOi+CdxpWi/euCNWtlw7X0mrZ2/6tr9+cVlb6ocnp6RoB4X1QotPKnO9dQ6wcn04Ex1rLBhjWG"
    "V1uydLeCXdf3I5pgrXa9Bni7LtN3WmW0NuFk1XXRSA8snA5XtSNAe7t1of/a0Nvtvt5uq73d4mWvAd7W9hatTRBrZesckNiG5dED"
    "AsupjHacE0Oet3yUSWjlXVd35lbyMm+bPvVYJ17s9oDo7QfRc0A0iSv+lnejaoBxMibqv8LSPjXBF+hAjhfL1Q5GjLMkpnmHaoNo"
    "DrzHjC6Djee/8gzdf/3h2ZtnTtQL2AIAahhzY/k8ibPc+VaJpmBVLW84F0SpnpjH+WUL+YM28Sw9pKaA5MTboMUJi0FoOC+xbiMv"
    "MetCQoPuuXDkowNFvkNEDNHxc+v29/VXi642lesyqSihlLfgbokmWuSI3JyzGh2zd4plNwlgQ2j4EbhXODqcuSNypJSyRy0bsp09"
    "n03Fx7KjrEZO1mN0MT/VexAYm53SB8SHPDXkmhYgXy5Og39x0mqrRkM+QulTLomi/8tHV5XEgWxMy9Gnv3kevP/CHQinRnS4aF+y"
    "zuP5aubgztdEEzQbt84a4fB93/os/4EFR77AvQKz1+5xUjH68diqC+RKdl5Oj6nm3rmCmXGJsuj0tTNG+vPDI+oiwU9OreqScREu"
    "lkWIaY4E2yvnqEpSe7H3MF5apY7BCMW61/iLtZY4kqZHogKQjaS3TWqWWHEEsMqLmysZPXcDrfbFiHbbeCLq9IgGltNjoCeuIHtb"
    "EMldtnr+ihtNJlWWmSz3KMi35Qeuk/jdC/VbFkVLsCT4ewgv+mFqTvCcyrHSRXEcE7aHhgjEyNnfDMoIImxKYHcRf2oFj7oc7Krj"
    "2Nl96doslnK0XKhzvKPnlrPGsEFtJgqgEupDKtbXrNpmIhA5i/fJnZqhuJOdcdesJW5ussEidcKmNKQ1xJE4yWx+yPbk4Oqb6rJY"
    "zvTrAn5zxvyct2G8W8JxOouxOgaQ2R8wlb7n7RJ0oWT9PrOjYFqqXeT8AXhG5LYS9by+SoPQRLxFMtgflrMkD+ml6aZDuk+Yb8W5"
    "a5BMKqsSxa0FElMOznd9VHRYxcXoQsLNczR3II/ocx51i4t2iauKUTzTwdy9t/0YzOIhq1k5rBVhzZm8KbtSza65TvZaFwkMmBd8"
    "noER64u5H9dsTG1/YAvr1a1+97PKJ6s6Htgeern5rl5jJpO8gWeZCQPB2c64ckXGRjPIL3kW3DJ9Ozf0AlbrJb2wn4VmNGG9EnmF"
    "GTk9823iboTF3oQKSDtrTQg8zpYrRuA9uHtUw91raXXJ0dle+SlTJwUTavp6LS0yRFUnCnv0NOCegr470WJOHYlI6KzIzUwYfzds"
    "06lloIgq57/LBvk9I0Y+yU4tu9Ny1AKIIzL+fbgzZedHHOOe6WlbhgJ5BBMEC4+r31eydL9r1VNnOQ3cT63SXt3IHd9xOIBRzDFy"
    "4zExWEWWzkF+ffdfNWwPOQIKsijkmqFCwNi7zdNgHGeXwZOfvidsz3GfChcoDl1PLSGRAz7FlmOSS0UXFAkmfVYLA1FYTmkxTCcC"
    "vvXRKnYrVgtbPTpG4F+v0mje8uswmw5jI7qo3MKHtcP+SEvvvliGedfMtrSCZ4f4mZuILKX+EcMYIJY/7jBeeC8426yEAfJeHlnd"
    "1zvdF52jR4/o4xuRzR8iCPoLfu71UOmpKf9MyrP3zgso6ui/p+zPg6qo8tShb66Qs8utOuWdc8qUZyiui2yRZ41Fqibci/Gz7bRk"
    "tRC+seS0XHHtlnOo7nLhomVlPVaDD7YDIG8EJVks19MLtWzmHlpVcnDc5RwLtiHvi9cVJooK6lt1ywodem6B8xUlbKPLbxY8f0Pk"
    "IISe9w5SOse/x748Y976W2YQqVxoW6wLbLsvmF3p3KkawNXnSknMQSGfRjNOx3HReEAe2CHGGH9f5/Ai0RejUt/KucIirilTo3yi"
    "+MadWhhmCvtMpEgIUDbnlE67VeED+6gDtRqBckxVjQCfXGhY0ERLlaNCqFgOigAm/NTSRWWxYqG2RFkncuNHJDiYpZeJdoD9UZ30"
    "I3p56CiDYCMTsYW7kH258jO+shyaELSXno8DI/qXwATzOn5StkWejo3ULNTWE5h1jane6209jjRaWyR5fmO7Z9+GTRc/si24jg28"
    "OnZhaMKlq544LbKVu3zdPQAi21fhCne5a4BRCckXr3xdZ7fThWe36aUndluwllhQ9brmdZbO2bEOsCWGvbOHDQzav6rAAYh7QQU2"
    "9molMfRNWC1vEm+FukXOpEvRnumr68HAJjIOfIH4JHVrEtStsmmP6SxFNSP8CIBm+ce1NOXr9RsKXL3PZloFvnbeIq/lX3t/jmVG"
    "w8oP3pCWHuCk3f3FUy3fItNCSdk8jYSyzYajBR9ruiTs619uPMiZRmCyvGD9pvK5YrvHQYiLZZDAu1wceEwGeKpzBR/9KVBlxY45"
    "UIvOYIPc4sA1GphYolXHwTzNc9giiCDsBsqRcIdMBlVZiggDHBqQPmi4avX8MTEEEMaQe2dCMLe0f9KFqBO8ph/opxhhcKKzq6UJ"
    "o71jtdoYUQkkTM7oYpmOEl5teMNLOrUlDQ4wjdUFlHMJG78WmQZx5niIJvuc6YvkPVq4VWQJZcR8gEjaumQbj4qZWkgOd8F4t4jn"
    "6Qhp2adZPJ9b4w0bDzy0osQeC0mzlgmHyoBzd8gWqISkm6TFHf4+zaBTWGbjdCH2R5DCKhaT6uzPNsriVrWS3Dkr0E7j4aJZCv0L"
    "PrOFKoQKgJSQVoP7NIVjdGIxrlpBUQvpc4tdz2/xuNg+e0/MHonYwykqJK0fx+vhyMOVeD0SrQcl5YwqGsMsUsmXYz5xO50OV7tM"
    "dnkYnR8yADT3x+yR/nzJoXnUJ6El4b+d0ZV+YvpkZrvWwjIfrBzT8g/nriG4dne94M4OjAtE9/z8vDEwS098iUybezyJJPVzbsFd"
    "njsdsC9xEykfkEaXO6Guq67VJV4P+Jse3qgl5Urwe5gEohEYF9eW6eki27J4hIT0mmMx6yRJQyzwYfxlh+kD/nPbb5jDyUwilneb"
    "fATY8Qu9ibicdB9PA/7pQA7+exBOiS88kuwoNjpCze4FCewWdnRlhm2qwUDPqRo/tKRJJ8enhBk5r/jsG5C6keVXo/GMSf3T4KDG"
    "nbF70pnhqk1LXk0TxTgjjQ6y82bTFASJeZVIxArm0HBo2koyf/QKE21+2pns74H3Rq/F4MdfQbMK+Lse+L2gcw4BoR3VhD9lQ7Ke"
    "mfKX9URbn5odlCTs13oRyeQzfSpc68/AceMvXUvi6bV+hAOAYR8bhhxxLYYfll4pdxHb5I45GMRFAwdn+YpzFVUyYDKNr1wmN+VA"
    "lyGV0cxU5iuruyKHZYW4Vou72wpUQ+e0WEasjhqCSpRpnUJkvUhxE4RLiqw5T0BT+p1LM29cr4N+SNcVIL/R4L0sKbuvJVIvO37R"
    "SEflAHV4o4Y+C/+RS7gWOl6UiunBUJ4boT2nJDdEVnoHYkDMmbxlnsSOjMMSCNCak63eIbEN10D7gLgy3PpS00Fz4Illh+cfiRDV"
    "HLxWXopHBw8XryN7wn7F4/fxSIJOSHE6BAQn+Vn2PjZnr7opmNVTn64s2XhSsbfAMqFYYDOIy/O9tnldcZT8TqapLv8FJRA5wFy+"
    "ZZXWSKSdd47cjvBmXG2wYour0A7/W4PJgCM9Zm1Rg5friKbW9NF4YGp/R30zjlXq+y5+8gBxKCc+u2xlG3VEGlcMcCthlstKUZPN"
    "HkYoRdgsu8/oo/5pVHvP6T6LpfOYHobgHKOuagR5XPk+hYqki3Gy/XkSWnso4s/woXa+Su5XIZ7Cmvr7oxGBvSLoBxD6G/HAbrfZ"
    "N4zhAlnP+LlveocR0+sBfjrGshxcXnhlZKRGcHgWepJUpA76HXIgeCP7zHDqUJ8y0aQNSeIpQU1TDqUuQT8dUagMsibCGcdWM4KH"
    "vZomgellUQJDP3LNSbSrRDW1oggtOWS2VA8D2xBnnC5hkZSFS/D3SwnGKkLZUuKiktCYxezxkGgAMxuyDKNDc5LHx8aIMH6urWAN"
    "3Q1ASyJudqrNI1+7NlpnmUtJLFltBZI1ptz+A7t8fhygUk6qUypi/DksKR/XJR//mYdrlYqBU2GwTUdB3QGqlBa8s+HLZIYbyg1f"
    "KDv81fLD58sQVTZMj2TUP8RtEfIqOUV0fmZ980bWd3QgQ+olJ9ySsRH+Mc/ZNDuXl5xPkoTbS6YwPuVxY9aaI9E7H8+F9egdjnPA"
    "5le6PQCAWRe/YCOL+tGLk8AboMR+bV+UX4uxMEgJYtyXgfjQb/pkwx60wVr651J9fUbO4jQoXvMrMShAZCF+fBwghwo/Nxndlx74"
    "3f41kTUOMyyeVsDlV+oZaXFA/rwqvNgLilN6ytrVOJeTdu9q4LSQ9SA6wQteHtlnBlctojpghRlnCkFyb/c8quwlC6Z9xv5e/eD6"
    "/xFVZnMOieMp5Fa1aewoVaTJvnEMEbzwAA92I6n0wN67dtqqjdnmOCcQ9a4+Y/1aFVY05Zw1+HqhrmuyhFVXiT+Y/VpJMOycZ0hp"
    "U62aw9F+9LThSzvvNnS49ESiSo8B81uUJNYy79ZLf56gatuw+x2M2OgJOlgrVh3lSFMeYTPw7Ddsgzq/C3LK6Sz3reZ+UfmzROYK"
    "rYuaB17nvGXTN8u05ShdutY0O/WU0wqbSbLd4uo8Q+/7hsqVNw11SHqfyuVqUZOrTl1KCksNUMlGfTysfaiSoMi9+mU9s2GXSGTu"
    "y+RIXAUv3AofjpyY/rBYGLly8N0zK0bZbnBZlzJGNYXCV3V9BNhU5XQd+H/1fUy6WK0Lgfb2IkY6zeFOb5ZzYn1x+WHST/7XeDqd"
    "lfcAzIAz2xwv4tmOaKt3vWCtUMWuWLOZ0FnUzpLchGCwWa5iMcBCKk3N7iFATSZMiSMszq45MeQjhRtMlwlfrhgJY2kSfSK0RB/a"
    "smRKwkm+niOd6LLsmwRyA4VJJGz0GJA4SxSr6aIy72Yl4AXn/2QzjLFeOokYJFlLOaoj99N2A0KC4Oj3z3558vLV769f/vbs1Vve"
    "phOSGE+D4+QBJzBbjGnCT4P7+AmnjtPgUfJAbfjLIBscYZCaKfOEyVykC/UobpWZLJx7l3xHQsC840euBcDXqP2WgIYfg8sURufZ"
    "lv7bEf6lC/wbb3cQgNLieYycotgohLq6DTPrZMQ84pZOlmznvdo5VtSXHKCTts3taYJLp9VFOrpdVRHN4gJHYhiifXjpUQdwQX4U"
    "OTHfvayBZfiT7Sl6dCfo9XrHR15ceUBFyNLdKTqIEt37X5+UttH1Ll4lw3mSjWIac62P1lPSC1mPuMqhDele6z/99+D464e9468j"
    "sKLlUI6i/SO5dPp86Xe3XrhcJaeWs3Qe/Xiie0wDPhnDkn8N12PiQf5lXAKWjl0fbYGkiEkSpjOq4Ny61UjIjEhX6Rhxp8UShnqy"
    "RW/U8PJ5FnNpYkq5Hf8m0IQGs6e5FHI9cOjMvl+BRevae5A88INF0Z7dJAZU/oHk0hWmaOVn+5C947i9Sr2WU02Gg6qor+Y9DCi4"
    "p5HEYKXQPW42UP3VCVz84MQzC3AgR2VQGGMT+sOBipVeVGqKwWTdolQS6kx01ox+hYnIKSxDhH7puvNFdDxbXcQQi4++9paaLaAZ"
    "XMhFzCqy8YKxMjpg1cCVrKBjbS74tQSOoBYjBWWU2jqx8tLDZDk/8toJw6oje6j8GmyDHxhLO8QMLeRe9U0reNEKnp4H4d3gCeMz"
    "AM5UvfT85U/Pgl+e/fbLP948K2k7yLocafkKBwgcUIV6B+Nkk8aiPeUo93reDFmNxtZTfMUO4lztrMx7S4cpmYxgK9rBWaAdeyWG"
    "ujHnyKHtGqcjCUFfGBteHFtseYbbpb6Eqmih35g4Nv9JWgILB5k414YaBuIKJs+32VLNyUOZ06CS1Wx329/tIxp5kbyg2azud3HN"
    "/Yj8PU8Yf86Mh8tiOSYaWYqlKUfVfMjeBh8/1W17xSvZtRTgRHqDhvByreCmL88rAN+9aw5Y55m4LpeukYFrPxzbuBT+F99zZmZT"
    "CjlBjnnequZIIw1FAc9efO/jVicSEIPR+T6fXjFeC0laUZ/eO8GvIA3Shk8aeSi6FGeyGFD1OK/gcQS0G+O9F1hFfoRSNopKg1X/"
    "QyMpjMdjthHJuizV5C3Zhg3ZZnVXtoInLGWgVIMqxled5A0akzIxcwZH5cu66nG5z6XbTGhWTugPmFDB8ognuFGhs2cB90XoQBQE"
    "OQfuIlUuiCRy+Jj19iW1mJ3s3WtMa0KHybA77tvgCUe2BhkNTiuxHw2rs2T55patRD8INW4ZjKCfbzjMNV5w/NwX/s+n5c9I2vfC"
    "5zpS33JvZFVsrIYRleuGLrQCyNQv+AnR0J/y086xls8ca/mpYy0/rFypr+cI7pey8Jf1+XfP/J7K7yPze9gX6qA/d26epuZYKJ9a"
    "NhrgIs0vwjpig567xkrfzUiUSMZKM6iFk5o6GAlz/yqa54XKTw47ct7UtleDn8k6VtG8aVMc64bAwAjBjUfoXJ/vGZxowoi5u+gM"
    "QJfTrj6/7NmXggb8khe2ouekWZD2S3bPCUili297RNRhDjSY71quJU1Nj+w6eBxzZHWtj1yp3+gmpj16dP++6/NVC6qD4/Gb4CFU"
    "Fziwew/a9OoUaQ0TOPzh1O7lRfvRIyIepYUxS8TdNgGvmspwPMR9euiGFWqM6hLP8spd9yFcwc75Wpi7yrSwD19uLk8MKlTDGKPI"
    "NbHuXAd3ahxVBr49NyezYFDltU0UsS+nybNWr8UotqdW72aDr2F56IyUwzdHrmRDHcG7lqgYccDQGlYIGC8hzSlQZ29V+nJ80BZo"
    "T1/NdrhzJg01IebB+gdwyVv9ko0ReaZx/S3vK/kvkprpDgr0DzjQPbOam+t0NBoNtKYuIRb8Kz/PeNShv9N743wO921ckiOe9Qpc"
    "e/4b//uOuNmQ/+JibcJu2Vlx0V5LyE5cUudzybb5MQCv1Aoq/LPyYZ88dlt0Tm/FcT4kEC10pFYXvHfFuHYVL34D7hlhk6p10Fug"
    "CRXHd3DApUypBd6hwA81xpGa7jQwj5XXJQNZZRDLgr7/kUaduyaY1kEB0wng80NjAJ/Md/UIMVJaPVjC7Eo2T2akzUOir+ycQY88"
    "JYcC8fy6JxDPqKFVNq+464TguaMLJc3is9PubxWDuI0JduAeFxx5Xpza7BOMEQFD15a/yRuRCzwSv9HVxdoMMniJmXK8ZatGlrfq"
    "MbqACGGFh9xYFpE+bqj1di+5L8/EniY09NpoSmrjhq/71cQQ2vjjbgoV5isOguZgyTbahiLUX61dn8cpXBzifLcYOTbzULv9kYSs"
    "e2dbq5yl35YY4ouDldi3VUVijSwsAMMi2aqhuq0p7/qIM5kWvJFeZ8t5mickxogvdVL8ks6T5boIM+FhjEoRfg+mfZ2PWPL7cquh"
    "zdHI+YSXiL4SEzjq2DgSXchKYhypqwLcHgjYijoOPVxsY2kilR9iYbL6BKDTvPTAj3Pq3+iy6h9eyDtn4C1krVo0pCxb8N3490TD"
    "icpchZ55Db61y0YeBw+73aopv9MFKm5TIvGEorvhv/7LR3TgU/B//e//h4nHA9nx0SNfRSfOXal3wvfQ5yj6FPztX03GpB8DcYTm"
    "PXfKbkTqyGi8oFlTwpjT/zI36HGSp9MFO1sVeUd+PS9qJHtwRIzRSRe2315BF9RFuigsoDRLGL1/oJffJ1NmknonZbwKk8sbfkdG"
    "w2hUh5wM2nqVi1+iPXBxC7HOg2S+KnYG2HAGq9B7yPBCR/WQL3PA9a5HbJ7FtzbjqSaLdJbuNlGIsSkhCm1axNvO0cLuVYedYElc"
    "/hGD8KTdw55b1kP3rCYbfFOa5verHl5lSyy/u26p5hNNM2MD4Tp+1wLWzeLiSyMfVU+xP+3gHnB3lBF+A6fEY1Yq2Ken/CSHyBsc"
    "YUf3j6RE+fxUn6NqwAzfpHN/OBP0oTFOFPvcXhsn5JoQfAzFxNfYnuutsvsyFDnCxsSrXDwfDEboAeKwek0tmHh7V2LXtgd+w4o7"
    "aOr5lPshWdym0vNqDJxPdsf/jNBEK6SHde8ZgjDpTDtBqXBGOt8ZLmP9HF50psQ2WxcRBth5llec4JsQaw9KIOauy5AYMwBtM3s1"
    "WmYLueV1ohgLF98XCUDMOQm8MS5NczV8JVJkQXKS244lACCx/8jFqNcGMGd9GighE2CaJomLk+aCRvZTJ8O1mQTJdF850XOPa1yr"
    "5r7yK1Qz2w+Uv0aoRn3cRedevuVkO5qtx8mpO/hnv3337PUvciku04xsgLpEYttbWRn/IjRJVi8NP36r7KI25ZpPwxnfWLhr8Knm"
    "kP97YnDaKztOmoRttNOIlf5Bd/M4mTcK6+8Q5CYVpozF119yxDuelBBL1fLYfI1mgos7nLrlBEY8Qz4kjn7n7MvufosZBy0/BgsS"
    "Z08djMFvVvHzvYtEwOELv1OzGN/K+twzv2lHl2ZCGo0IBkDFBawPQSWfZRlJM7cRHpORvlhaWxBrTYHLrlkMgz3aWbz1Orcjj1K4"
    "x/N3bDUulhfEYq1dWV04Gue4lqV7jnM4iVE21zAyDYEv+/W2XiVxxvHKrxCAfJUgRoOG08IFWC6xGtj71XS93jrJEIgJT1z81YKD"
    "fNDsJMTmzsY5Hzk0w5skL8Lne3rlurGO+R66QFi3fx/HqMKwm/rusjFez4nDNTd++TKdwX5fvO6jet/zy3T1ZQ7+qKnRe3nYJiZH"
    "l0/x5513coNbzkVHrj/fyeeie78rVZwSxT85S3s9NMBrcLNZMk5HxXc8yJCnyk4oOgOuukKGx8lwPcWRWf4Kb/OE3rYT6317Te9f"
    "QxzSWBzIUoCzwUToeG0D4rzeH5mAndWEZfuCeTUe/P7x+1pD4yHmiTc71Mt3xJ1MnRQ7aWZDwqXJSC+KcwQmMCGajoL5f/4P3mF8"
    "UPJLAw2Ba9Xdm0M76R24uJ3TeU/7HoEO8HLOwf13DJ/pRiwS42JsgAnjxPEJJYNYgfJ8T862ugth6cvDpSnfJnfdHH07DPYXTkIA"
    "wsncd6ldGs2WcPl3wpo0RizyEYTTVaCNyMcTvAKe8Kf+HozQhb5hw1raxLiolG4uXIls4dY5GEtQq5dRKfbU/FOR3Eps7dYynbDz"
    "wfNnT2A28TYKnouxaDXdC5Fr2dI/Hl0fiFJDUjRvc3fxCCpA3ZZ4Yo2rZ4Mo+qZ9p4KuuoM4MQXja16P7VzGf+64AW+tZUNpNHh2"
    "KMqnH+n3tjlwhX+AWGei4ZZX6M4xUOu+GzRU43pgzJKuBBtPMpg4R4FdCpX8z2qBpb1+HA4v3XdC8kEMFJgd/Ozr7Jh3CA7sTZL5"
    "gMB9ro3ba4s3dp7lRHtTDZ6imiKJlfQErmR7ibBFHwl3IkHoWGnJa9Q8278AMqZTI2U1BuFrmFoTtO/sswPeOcejG6/r8C51JqAe"
    "gkc/dsy7igw9N9qGslS/Nt3maxk2pir5cTgzjftn/KMdtz7H2qgV/LFczjlJDkISW3ZGVYIEa5PmKacyurrYBXQCUB8vWVK7ypaL"
    "6W24EsLxA0QY9sPZCHl8VLwE1mv7Xn4ePkI4BU1qkj2zXZQESGwZqyiOjyhJbEpMZebDQBtn8SpRi658PbqgjiCaTJgWbFecB8dg"
    "iu8HcwkMo0bFHNVmnCzo9GKByu2b+E2KXhR5LnI2L2LPRF51oU2lm6XM6AjcPYussU2xM0ynUzcuo5iHyXA8nlFTaKv5GEfHYXZC"
    "eDabsYfjmM3W85VaBsrRbC3N3IUm5kDouhcc8iKeTdyhuiZxoiDI1wvXkE0QCMF3EMXWueCuSPQ6jivOHqr66ZMuYqchnqXMNrop"
    "UXJ5sXp04s5NuKAS2UzUbUgu0gtdsVIr0HeGbNXkQgEWccZIXQ6Sp15OkZ1AypciG2G4FzR+qyBRw0IGFGoUHsI/A+vDmspxFPiJ"
    "rZvYOIlm7MclA1fB2Kg8ptD/FzYmel2Bwd/jFchdE0nUaJrTL48C/m7qR7p0lIqOHUdFs+gYc+xRL0rHnnppgB74jJKTebEVDK9q"
    "CRef4vVFLd3i0wpFJ8R/V8alfDd1A+ebQGGVGPSz5TCevX4Eu3bUNtoeLzAcPkhI4Fq4+BXXrM33EEr/YYMP+VDVKEPoUYYXePDu"
    "54eqFhlCLzJE7uTGi8sGWw9PUTPccUDSerqroU139RS5rthgIfKVMsOt1K3ltxpu3bpbrfuxUVXjBxYs7UkYxTxPT5rBAXd3iJrD"
    "rUpZuaN3O+pWIvXhu1kQu4JVfTP0akzGTUhsOq0WyAtkCKJ8FNODPKou6xP284UWrzFCjp/DZXhVT+KyBYKWmVv8FDXDi3qFnVuh"
    "ahbWmPilMXeNnw3G9Mymg/FT25h+2Nw2sZMthn41ZLqx97Sc4iV2MsbEnO4FC8o5YXhBJdlLvK1/kGwx8a6pem9f9Z5bvZb+ydph"
    "nzrR2pp8m1qWPl8Qe+IZk7vYUx6Eak6u5FxMVnD+G5Nx2MlISFAcKzD8llPKjyFq+UZ8zhZFRYvlsmSW1TESghdDVE9ipHfCYcOp"
    "lcsTKC84bpx38rMjxEM2QCMR2FU+mwu+tLCzYqWqB93gb7B2l5kwSXk9dqAEJHyBMDJyXtLIRMWg/UVyRWYIbVS9UzmwOY9CCUm4"
    "ALf7ykf6cR0gmLxcmHtXsUjCFRXbcsLGwtgpRUbD2v+qwdRSwVAFebIJBWEdYS8E8O0X1X3ecrQcWvu0AT6zZgcu+fhincq8WbP1"
    "3+0S30hGHm2+WxceIyBI2YQ5p8Imjw1vfwXc5JSWpSykekhmpJ14IWClW4b3AkOsLmqRDcGB2uvVCqFEVEzg0l93G2Lbfjb305eQ"
    "H+MkH2XpkN0cS2jYWOWciOud1T+Hx0RhjzVtddSSkfBeNbouhrFLkJUT7/vgBxPRECg+Wv2XDu3ftCMrlfyp/dSJh0IIWbicuzfp"
    "/2aPEF3WbFFdPgleSmOQzBoWtYADnGamia2ztkqbN/HVnzEMZgAVLea31rKQMEvYPz7iPdtX0/6PHIoQ030cMrDKba3dVgnfbYfp"
    "nlAlX3xfLZbl3M1+PTqEGInOltPeKtyZ1O30k/r6ozE67uKIuzYwOxWRN+IcaAoJ63TeGIRC+U9RbhxKfeTGbH43acz6BL71fi2I"
    "OAE67tbA/OJy1UceU33s8tRFnaf+hdOg1XjqX2ptDOfxtgnxCjC5xUW0hwetXBYevp1v4CFbbH4mkcVrgXSbTMs+Oi6gYbjjsQT/"
    "IRrKAiDDcFu+FJAwdcP4JH6GPLAhG7LzVOahWK6OfZ7QTNCWX1vYLWHznS70AydJqJ2JMUq1e308cIouevCmarw1BbamgDdfvwm7"
    "fpdet4J3Q2H86ddOBvebtTakb+bxN1zvXOlL3PTgkUdOv3WifsMtEYnp6HDtE6ZGt9y8X98DQg1fagC20TJLXh6SVBwsaRJGHEQx"
    "8sZfeknMRayc0mRW/xdY15iGYlX9uYHT7/NKTJ2Y+xPOanQdjeIM3t0jkwftpYhXqe/6ILfUTaaYNl1P05ALXD8C2wXV6wMpED39"
    "2E8Q1e1AOVCsIlnzxv40BoYTTqzAtIazNC8aIyohQS8+VtfuVRnwnaTEbrfcG2qSaQvckwJ9BtWYG4m/c16k301ECzTpOh9cmqzJ"
    "55VoRSXlOWkF83WT3yKOgu8aP8CBvCn2loREfsUGJThUoz0hpSReApV2Nk98JLuH/j4OLvGXLzLXg/hIfKz44Z5EC1N33z8LvdRi"
    "6Oehfh7y5++oSfaVJzFfOhFKL9raL5Yks8HQvBri1eEu7u+M05oOuZe0T+qznC42LEEQT1u83c3D71qVxbDOzRsg/EfqGK1jioiv"
    "mw791wpmY/lBvMY4KVyK+Mm3hzZbtdRs3NdcJ7xjvNdNhG7+gqWV4oWBRBg1f2XeMZCoukGoDqLkv2re6TPxfg1JPJzokYYZ/aBe"
    "IsKpoAExaqLBxkfClWCFOrps/T1rcXIYMU4MYnzA6owZFe4Q1O9SWboTRZQ79G2I/OK6Em3N9PIBIRw6s3HUr4bNue6ytCT4hv6o"
    "sQoIluQ6o4kJ5694WmhB5OcL/IxYZLNZSj5V/D2V7f+owsHvslK/Q/DITwMfA1oidpiPHhZ8qjqSNomJv6sw9LvcTvwuzd++xhfS"
    "kUakgosbKmJCOpLg9Bp3RkfmyEdG3HFOGZG165LLnxNb/ozM8tYah4w25a3+ceVWn2uovG3VJ2L3YphyAtWQ5QjxJTjLYeTvdAXm"
    "eOHc0nd8UnYf8q7nF4/PRCMT2R50O70TH5yVElUBUZatfrl5PhI3y+PmrR7iDNbH8K+aUBArYJDPolslJawVHxhdOYqR22F58S3y"
    "Nj34nyRB1KQGwRYap9unO6LtFV5nz+52dcrepZpuFdFOnWo+0G7nIbHOVgOpW6emEZTCoutie86rNE/0GusCdiXVeyyp8IANhSQJ"
    "SkXlwDpmY/aC3wblvQukX9lxiGbe6JK+5R6foiuRiYfTkNlWdrdpRlN+8s/99jL7yIybKeZV3aDGg+rItA9qdjE3Txjzqpoxhhup"
    "oLlvrH4l1rNfZKV/pVmS/Ht+22blgl8VxPv1Z3qVQcJYOo9FX0ev2R0DBaAK4xKeFop4+J8kQWtVDUV8e305/n9lwv8TyoRyUZpu"
    "l4Kb6xQqItJ8rwP5X6xnOKBmaNIyVJQM+3UMnoqhzoDPG/jqTw6y15I22UAifFKWG1jkPrFB++pP4tpXN1JFMPlUgtCkh2CZWtFi"
    "f27dmrwNLlirmdOrDrua19WfNORHF/OyaxMc1wl3nW4ruBul+frMRF8mc5Y2UaHb5ThK28r9nTn6zM7UUnx5nWhI81V+R2Un2VfN"
    "CKznEgdruMq1Tc88u5CPXlYwZ0x+gjDEJQV38/ty8rscJqeeVad4t1W8InE3WwED8bushp9c7hQESRia34cE2vCG/HJixRJstNOg"
    "wgxbw2CndSlyh4GbRlrKOCkU5VU8z4d9lqaYMWLTbrPDZrLXTrjB0eHtapZyAD330gy5XczlV8UtMYfQRlI4YdkqiS9/TBel0Y53"
    "xlL7sJCm7QqdDp3U8cwe5hPnxhf5waRV9QznezL/3lO/fLGdj9SvMSf7yI5N7+nwKzxuK1uZGAf7kr4TZo8985/KbizL2wo6mwHn"
    "4FY7Rl++MGF9OcrunryZh2YBNTWmhuej5A8NpRzB8fNGdtzpHhoZ4NWTAM+3vCzb5ylyuIWKYdKD+djBPQByrYA+Q+JjoHqQzLe1"
    "l6aPkbTh63LlVSX0i9T9AMWdPK78XO8wmVy44ZdbchdLzY/9nPDsiuYNyRytiICItqsmb5ivNPgbpohZpBQOyMo0jba+hQwYKjSM"
    "9nf+p5355F7PL62TbxWjqjwTn1GXhnPay3vZYhUPOmek75kiYMI45Hg4Es4L1jK3W7fBeo6E/YrYrmFw3qQrfI/uvZdZec/T8t5O"
    "S1VHGL5nex9ibREGieC/Z4sf/f0YKH4HqAenndK9WgNFX6NhaowwhlWuXhC4CQV4xDLW0c6TQWVayowC8lsDc3up/MoJREm/NW+7"
    "sSVsXo8BaGgpd9aGu05tsGtTU+goJ3LoV5IEjpbzlfVvrpEnvadIknFTnkTU7ZROzpIq4ElR72elYAdcU9jufXaedElERLCsC7E3"
    "86P6MgpRMZMQ6VAkFGLPLSRdxwdNaeGQGnm0JTSNgZSmfV1fMD1CeVk0u0lDoMYeBznSEfHsaLgjCdRvewq5xLYHthpYjibKhEb8"
    "jZgIM9Syr3JNVuaF+OTEy8AcIvoDUofldKwbQq5QjI+B4oMxJ+aUq4S7w1niultJKBJuixXxooQc0AN2eFTzYWUn3NChhFHFIden"
    "zty1phbMOlWwWvK9uUN3gaV/JHkTmvr++gf9GAHCcWWH622NVfsxifN1Zr0tjbcah46q+VQms3QKd4V9d38ajEDu/uQKUjpRiJGz"
    "pt2FMWqn6wcgpfZe8/KIlRgf2iUU0zByk1arveQzBNV4ym2dIrJw9gHBxH0MYkRd/MRmOZgLifmqHWppRBHEex1dJKNLBPhUz2P7"
    "G4WIYz51uGfAqJCx1TK/ft64o5wFtu/sAuKlR8nLxWRpHbAmafFjbtKzESFPnhTN5u5a+TkteINZFIIPLKrLDpzidFVQn4ozNTdY"
    "cAR7xydIjX4drS5rcLNAAxLTib+4LA29/m/23nW5jSPLGv2vpygpvg6jLBAGQEntAXUJybLdjpEvR3JPt4PBUBeBAgkRQIEoAARa"
    "R89x3uN7hO+82Mm1985rZRVASd3tOdMT0xZRl6y8576svbY2yxmcZYYoDtAjcHk+eLjcxry87lZe7pqf+GSzhHbv6cPHck9sxfw1"
    "pbQL29MpuUa3J6pO8vfO1UhlxXN3QSjmacsTdqV3IVWOrJOvvGVTszGpT0Ufr9mjdC3E0/mK50VLKtWmVaBnu3klI895dkK0pK86"
    "55ZFyJ2SrziszZmIrzryd1zPxOpIg9WC5cClDqTAtqzMWs0zMR1pBItVNYuGrL4pV2sKui03pxBqZtj8F9POaJ2yN+kBTjXvzkbu"
    "HKcJZyXDAlQ3kJpw2rl2CsVaABGUmxqO47JMhLDh6PlCM9Qr+UuQwUpJH166hS2z0WRd0mzd2ZjoNqDEk5VOH656PA1bPbatJooi"
    "r+m0ifAJTe283C2KVWsxVn2ArZpzruHnBnhxSl1qb/b8mz0nAZJJ/BFTNS8WsgB+kYDo0u61GG9TSsPYMg5gwe0akaHYDAguF5Q2"
    "ysk9prdLZ/dVz+GqJ8tSFkGKMmVEO7jzKBIW5gwKzKIcetWg7qQle9nSCSgj+gXe2STYjTKNq8GlxOccHi4FyFBS0cPcRJnbHH0Q"
    "CwlcDjQxQPRq/zzP8YVZvrygEEMQVNg3WPDx+/6HLoM0+i3q6TaL9zr25o2S8sP0jlSbXz3omdkyOVut+udxIqLhSouGPBokBNIX"
    "Otlo5GXyY7VEriAIQX/KZAsPNs9ZTrkXfKinfsfZR72Ns5087KYeoansxBlZAQ9vUzVl94qIUu86MgVJ5O4+/Jjj5L/UdY/ZlYXg"
    "jD0ZXnM4J96puzBX5WmpE/ytpC/biVzuOZep6eVZNV8hv3yN5Fs20fejwO2O2riJsoH6V5dARUw5BI9Vk9Tt1nla36K1Fk42ZX3m"
    "2FOd0wjFx9TvXCQ7mTZHiemCdkIqrmmvvdfzIINr2d8wZKXMvR+60pQv8QH9m8TT3Mfpbfy3e/J2L3i7F3s7BOet/am7LmlyskfN"
    "DcrS1xc+hexaXbr2L23SmlNsQwzChG089nIcrtFNfONhdOzUuuAWq4WrqqA+qTp6uRxUivhQzTWLd3m+GYfctqNehhEE/6aR5NCU"
    "3QFvRvOBQpXuLKwRo3MdOHt4b3EyI1Za5Gw/V97wYEiHHT7ChzjBh84B/mEf15dki/FovjjznpBF/sRnBNLRKgXBIw3JRxwdQqHI"
    "k5HLR6V2CwQM5UtO7dFJvrVEVouMo0h0WbPJaGRihRNml8nGHFmRc87fIQ4xKsoj/gKqPqgRxwQz/ol/cebZlOOQCEOZUZBHUZpv"
    "6lPQhhcr5UF0KCPisBLB1EhGo0F5/5k7CRzJJ6Q5FEXDUf9VytWbBdHD22u/YJMs48oO1VPHg1APsjbwlN2p9jLzUfmHo5B8vVkt"
    "yYHnP9tZFa8wzt8oqTY8JMsNeZRySnZ12msn2J4QUaZ+HclPYnFTv9V2C6BzqcZBfh6prePDKT4ShPpmAAKckhT2Fe23cEeR3KV/"
    "etmbM9hrTo+yy1N8QP3TPfNMTyUBL7Mhb13lhvdC9bsnv/nESk1BQ9pmj+iJoGrjbMicbarQZ3vKdNwdbDTaYEuSEh7zTmTXvjMz"
    "3svqoCEchGOqmrhYTCcR4hGq099MZmVkqlwVN9lyxPLX/3qPYj8QxwA9oLYfTP7z3F+eHNmuHv2basI9pcjOofLiwj3Hcx4Haw0Z"
    "D7qwh+6X0ktK5uHOoU5qJ+vYk5f+k5femSbAht3/FU/DeDvpjAvDuWJEMaHpVB+gjfVabav4G8bhazYN02+YhK/TqrTmwK5fsVPp"
    "tNPpqDfOjDVGHfurkkn9Vl6Aciqkf9f2AfztnI7ayMOynurmFksAaSqn5ioi9VyLfHDaO6sAaX5yw3grU0waEeYyb5qmP3Hql7cE"
    "+xwEJTiT9idO6uLcDHHO1Sd8EUnATrFzQOPqsPP/RHGv9Nf9HtAAZMfJQH1cLYyz1pRQJJR4CPeo6vaVl6l8AjUU0YAWN+dFILwm"
    "gmI1UhVIjvh610ySWA7l37W+sI4knQ0zpq5KO23x3tpOgTbb3u0F5DeBKWZ9go/dpySi+BouIW/cCX1Sfg1DELKoHbDQlmb4iOIX"
    "W9saclC5pj9jqRqu3PcwuR951oRRSuTgR4/UVtXiAoemwCExo/tIXDdCTzVGHf8wTVMgxRqPz5Ru7Am+H6oY/dMhUmUjsaeMU0um"
    "1+lPRKV62kcnng776ql+7Cl6olrucM0eFSWjYsgFVz7sISERIs3XkN3gEbsCHn0dKQEkka85TkMronrmGy3lJ9kdmOh7Wcm4bFBK"
    "co7LnkrzIcUmiFq2aL74L8JWQzlBJ9lFMQclBLHKqYk/BQOO2vQhyhSGdlmvBtc8Gq4kJaBfXPoW9QXLLe5S0hKZu448SYh++O4Z"
    "WRauIHQaTyV/wAFgi7F6zupMfzD9lGKt6Ob+eiYKLXZb5zrrsYXVXQ0SwH2o5z0EyeLU/HTunFVnxUUxP4j7+HamgMAc8Cy5q+cx"
    "nZy2qmAZ53lpjiu1iaFS2lRAnjZjwiLJ1nVXWG9xXfJhTOKM/f5sm18iIhzzzhivtAKBlSAE9jSF01jjPxrBV4Pia7tW9Ekkqo96"
    "Y0pCiaVjpu+4RHwsyTKjIf1jblRzOt9tUX6Gu6Zkhr/RMJxGGGujlLs8VB5D7UdUyMNhiujQUcPwFscLb0zdtI761qqh32ZLJTxA"
    "wZvMYVwcBDuMNqhqxLvZaDhCXyl1K4dzSbj/WufY7oTyQBLJ0F6V0j5oZGI1+kQyIBRePkfV6qYw+yeIqKDCKvX1L/RdcGEGNVf7"
    "aXGVcKYFzQp2x9A4Qx1+nV9MSs5UTHkZ+HuzRJJ4knTO73Ev2N0bWG5dFksq/LRUy2Y+xnZgKkSpltVGT/EGk1XH565FwFWLjc8t"
    "der+ASG09/Ef9Zfn1FV6d8kifbnaAclnpFC+wKl3i/Pp5HqtFIlnVDgOqIH8pYq9Th3nn1IjM/U0fN8VndfxwlSU2UWxEtVCV+C9"
    "l2JlQdqlU4Lag9lp03a9O2r74qtqh93uAgi8636W3XKC7bKPf10PGtm+oNFc0k4Pffmaf0LfoHJPHZeDdTc4rgbtZjg74bqLg6m1"
    "3dGT6p+eH04q4tJ2VyG4EVFhOHQN35wpKKZU3UqlCjM9ovvPjH7lAIqHQzaKG/PWdUU5gU0YlRJly96mi6KRLb1DdclHqXuELvl4"
    "lANT/XWWxuM0lst6DF6r2+k9FLtvlqZVPJ4DaqB8LwT3YgsHaiQzXl+Ar1updawrVDqcYhyzCIO69Cn00IUqZwH6f7UZoDuc8wmW"
    "00WXkUQLNVYL/Fu14mME6Jx2RqDeoM1M9DQgWFm8rE6aMyFtTTe1aSyJJUpnxrZwuTCGjlCvUP6WsJQszV+U9ghEVPrGUy6Sfwqu"
    "eikn7jAKkSdcDwNjSedaFStf5woQd8ulhtzxX5F4B7qxNY9sLdJ7BL6pEcHuIAeo/zxFXb9U/3HqhjoA022wlZSRdLTTKSSGBNtD"
    "a6jeeNRPIyjteaq9Lao8t3gxc27USaTUblh62JKjJPrz3Mm7QmT3mU91z9O5g6l8Klt76x5+3ZON/SzytEx1+4Le7WPvkKDCK8GY"
    "W+SnrO+9K8k1avObYps5sNr+S7eovRPO92sIF1FzJCPTG3l3xCWJc5bkkZahxvraJsKggiqCwizbJZfZBrRe+TwZFZwmg0ArFXu8"
    "AwwwcgQd9DC+aqM6XjHCRcfdcfIypBoypqwfOJl2p9OR3rrKd2UrPWvO3ajD3+Yj1m1PTzkxsCrNybl4dtaEs/YeD/MQviPM7v3k"
    "jyfqz8qz7ziAjr7O+t3ppJ28O4s5Ylg4UV1zqieKGfiz1Nt8qQg8KSWngWAx7PLWMuzV7CxXBEhEVuMnyTud01g7/NgZpucjNwj+"
    "/VOqoDr7VfH3nyS5OuZO8An6u+eFOjEOCRNpp2QqclqADVb9B9ASRmGQQDia5CTxLpVAWMygYU2JxVXNI7cwR+o9Sf5OMZvjsdpN"
    "kCJMSdHIqUorP7WEb8edh7QEHlCrM7e0yqwF9e9EfWHC5LTq1iyb7xDi4hrYxE/8LfQFHG0w5ZQSDKyuPrPn9pD6Hie0uh6J5v67"
    "9waMUarAI3nFpomdfxuNBedFjlkHQZa8Ku/oz8q0DnzK3+K06hFPC9f7KVI2UmnPiPVkQLFYpKX93bupOlPdfEB3Wndplarj7u+I"
    "ElR/d/6epnrpvk9E6B4SEUCXYrF7KB9hudJh7eTvbd721WnwLVtrB6oRR8xC0+YmqgX9qhhIq05BWHP9p4n5rRZAJXjOF9Tf01ny"
    "1qhkA/otVmKQsLF5mCr+IYLOxfaXj77BJoy4DKdspCiyPztML/Ascm3gEouD0xFqdXKZT9UCK139ZpmTxg1lAZ4PSAWRxHOzbLEf"
    "juos8ynvYVOGD5O0POUsEAtA5J4k05hoN1Zfp90FNWGD31jDfuhmoXYDKOUoZkzQ4UPj4IxZIfUsDFQfg5E1Weus61ejHRduqiA9"
    "sAMd0STuTsqzWiJtG8Fyqina9pQXyWOiCqs4iQyAxriG7MNlVaT+GA3G2rG5BvoB35mH77EDPk356xxG4AUR8HUKIrAeo8qcV+Lr"
    "ps5KJ3j8ntcz5KZjlMmqcOygAl3iDCHxKRuU58xAcBWRTkF1Zs7blsPwRDPJcdo8hhUgFLStVVsIl0ziB8ccQGhxBPsIQLw8XcCI"
    "eK0W7iKNndHMiErcToR+IEAvPoLzk9YL9y2vR9Un/JuqwZeoi9meqGYB99Ap7p9Zsdog4X4ej4/IpS89afIPcmIIfYjRIxJijwOM"
    "7imNjPy77wp11bemTOas9bEm6UU36Q/Uz9+PNEsebpCkWT2tjmgYWHRKnyF97hkfHGrY4OynqjnXb+j6Wah8vmNfe522ObN1exdg"
    "Ve/OcPzN6NCdxkpwt1O2PqC+p9N2MlMr5VTt79Ozs2qG+7u6+1kpRlSQvoAVjSRE2lTi2cvNU1jfi5SMGtcNxkz33CmLqVnyhwQ5"
    "1J0pUpJ3rtCCMNjRscWO6of59Cg8pOihxv8ABWjWVQAJrNsZBO8HfaLl9R+3WuLRzvj8m7LDyzbxSOKTyJleShoZTRnAUDWCelCl"
    "yjMzEtoB+RFoQtUNtG793d8BCu7ZA+nJ6h4YVOc6Xp3rWHWCVxfxVxfVV6s77CfvnF7yZUnDqQUpK0k8N+As2VApAoK2S8jD2CoB"
    "var69FkQJqHB2O7Ze6N5d3nPJXv+wPDcMIRZiqJ0IAQ9XnIiO+NT+PGXX3/zVXSy/kvYRkGgZMragD/8EA4OsDdZLDdctsa1WdBz"
    "JkBiQhYoSeiCge76MrBzpF45ALGcsbCsSsoveE1+nv98M3/pWq00lf8wW5kAQAfJbLy7hYSc+A5ZLbeplWYdA6ygmPMN0vQdh+ab"
    "Um5wfpDhZKlUTSeXB5ML0XtqwszdwBaJtC5Wf/0tapf/XFb5Q23yoVE+bpV3zfKOXd41zN/SMh/Y5T8E46S9SNL9BEMUPzzlaBvQ"
    "BAOeRfKbcDyFOK10WYRvUQsfjikdz2TdLmztOOIcoHOLyRcvPzI/n7i5XGi6G9+9qaL28/NMkhHF1CGb8gwQWnSomuupOwVOUcCP"
    "bSrnDWULbkX0rWx+Mc2h77c24ndihV2t8n7raENGfQDuYCftfd012vsvPyDz8qMufFPqepCoI1tQkaP8wuPevdCGawKn5Og5dIIu"
    "Q4+ZcTNctHFdPXXh0gY6pqRvbeZs7qw31OUahOlfhRx7L1uvCjjEIvcHmBqOQvzM0487pTzElqvA+jZDTXSVAt9bH2aBE39ans6+"
    "VULSqfrHTnye83Klx1fUdGcop/voUeXRI/2okgEr1kKMRovHubUgQAt61LlIQP00ZXi61k3Tlic1q22BN5S12ik33X/5lrLuBnvK"
    "pvsv21TMlvsNHU6qk145Hll/vYHjkDZnHh916gw9dxihmgQq0O30AGVikUg9ufAou5bDGr6fYZBo5A1je42LqBv3Eb1hzK9fIhOT"
    "ScLhYbGJZhsWJ87COHEWdU6chXHiLIwTx1M7qt4cg5FwmJhV079U/6lXbHao0bJLpahR3Gp75ijgedrtdJD7dqv/UtfI48UX4QuL"
    "Iv6LVehg0cGbRvlDehy1F7zC+5uqQ0MmE7r3GfXtV/S3TQIedcFbhDmLKy9231BsZX2WqR+WXjjWyWeOf1VPzH/fEbLlXP1NpofA"
    "Fe0SnXhhaYdbsqwKBD2MeSz2RqH5R0exCfB1twsTu1unIapm68jeunUy3M5IMPBigue1AcHD3UwnDffCgufxmODwa4vLb5wtVn2b"
    "SqympMD+/sPSRE+hkvflAkHVUY0jlEZ79HjDj/fCx3uVx6sA9yD8aRyJfxqHAVALWtV2gNUMuHYvxTsckiclRvXjJ62KwLKkgKna"
    "Im9y3t+5k7jFjcqZlIl2QVFqxIHjiep2HrEmQtzqkiiGdSz6nlczug1ELX0MzyEmVWfQkxD7VGO5irmjVgFjVYkHvvzVGehAWfbX"
    "gB30X/1Rt/F43th7oXiXv8JBF87pKZs9jKA5pmAyPVwp8/E9ouRD9c9Qb2hThp4cv3Ky+UUaYfylCPPXuWDaKpda75PtIKE5vxtg"
    "SlK284F8EzFH+N+vOhqOGiGBs4PEEum4KJLGkHWu2TWdCmZeelF6C7/FeLBH+wZ9u24Ka7WfgcsmpRYuQfdlwKdMxsmKERElA/eK"
    "Vdl2y2ItfcJ32WF65DK5iR5EbLtUOKY7sHzjMbbIOx4UOiMB7AuuCRkqhAtbbMRtVutOOENSiWRW9zibUbHyVlaezRGK7Sb3vJdG"
    "hrtYvaE0wDa9FMxiQk2g/tTiIJt72rarXXSxZCRn3sGK9QFHlkWYWNcznRh7AijHtRGU/PZtQyhn5DLGq3UxlDMnhnIWjaHcH0Kp"
    "low693I6PWed6vlJ17zdQywy5sw97C17TlfDNWcSrjlDuObM41vQ9qJQlnOws/Fs7KWGBmFWaopHZ6oToYmxDOjCjLfuPB8Ws5wj"
    "9yW5KVLXakeG+AYzmGrnqjeSb//r25/Uufzzy5ep6xO5mheG+4ZsvuLqC5D41sf3KS4+XzBCaWTg9718INHxmH+2q2XmyELE6qY6"
    "Th1oFxIIBXLdbJnbX8RUoRbMr8UiNNcJn4WrNbFfyFdzZIZP5s9BG0QU7zhpbDzYx7AQObZzfdtIZ3CuO+Z7Cio7sdQQPMQCks71"
    "jILtp1wiookSqOERcz7rhHHk4Rt4+GtN90gRhCALGcHc7EC3+d3Uigi+9RVGK89IxSZWN+GcJ8zIZPzbqJgXy/JvUlOd2m5iymJw"
    "3KI8sd/DkJTJeLIsmYBC19DSU3zhk23fMSkIH3oOwdKJHR7mQHlD0xLmC/oK4WZge+h4NE/FzQuJaXuiO7udcEsiuvxrn1qbdXee"
    "c4GMbxOCSvrQEnFYr28qGUAlASgCyfj2rvLmUr/pJweV3KDlkt/0v09Zerc9ShTKxxEl6N31KFkoYVh90PKNqxZxB/CWwZiNgvS6"
    "4CNqaeUXnIfeHiyqJNr2K3pb8LK6bz10XweJeWmQu4SqpIATODCOejrMoq3kFrxIM6+d9DsdZ8b4yi6d2K6q5SDy4FbFn7DQHClN"
    "G7yquwYadlWlv+isATT5eKUNjDy0YgpZdsOZ2QgRCsyY7VCm95edeAB6AJvOOG7e0Rq+IAE97VANJL7hThBkqaUovUfw1ydlZUmd"
    "L7O56tNyoEM3OnfCoDXzLmN+TKJKtxgsZo0yA5wSbptB2EhZ9SiK6YfUkbhecKbTR46rSnv2kYWLdSGGNLllia6CsqzLydZWe5by"
    "CQmQYd+FIPjrRlT6I2OHc7n1rUWu+hKNXAW/HvAiVlfWKRSc4swx2bFS3SaTndzsBTfP6pj4Td12suxp91heUzrpx87uQTuB3j74"
    "fsUqYwrTewhtYvTw1its23N2Mb4fRm+JybTPvPlHFI2qCU0RHFUu+XfIfjoCG7Yaqy/xHygretOp51RP6lMMaMbE8CsbwPmF+Vd9"
    "ZIPW0dZQn5dOiiKkbYKUS5Y4k00jwbWj5CbyHF+r/wqxOJZKFmy1TleqEasdx6+3VgEp7MonhTVDR4eUnpV0t41R+AqoyH5a03+a"
    "vzhg191jAyZ9iEhnP8IWHJhyd64ldxsYcm9nzMWf0ZCBBSbVIt4D7hh79l0arfe6d+q4dv3QPJKR1RN4UR84mxN9DLU4gXeqc2e3"
    "OL13GuXujfNC7NnLKHwh3Mz2byBNm8fBG0fTptG4YZBzoGmn+Oh9obQ7gWNVDpf3RoDAb9xRKz9y2AK2XQZpiTvAdYiRvCKYejwI"
    "V6AZKTk7DPaoqOUkDGi1KycMaKB2cadQ5cBJ/Sif83MtOQEUEUpNMtdp4W0ZN0SDviVm7QWtzV1X/n5M8qj6W0TFhR6NhfhRWOjk"
    "T7YWYX8vdIebb9Pa8GbzritTd9eLzdNtVybltlczAytSLJl/pGL1U2ykj7nF1p+8i13NMaemxDlxeFO/jk6k1beYZDK9zoUn2ZtK"
    "522iwHZoFj54Hj9itTcycDuZzSOD+2k9i8qFa1T7eaIL0iTtmak+pApuTsxhPZunXMlNSOg3zTfM7dx/+IhjL7FwZ+i42TzC2aee"
    "t0G4ZnOSUkiqcZUxZ6W0WrOtIdRneQsxvF+pkWJSZx1pRtITRfeqO5Qzk2pF+TTtd9RZHOpw6+FVvqol95VXDbvvaTQA5/RKk+HR"
    "hNAxdGpeE72ltTbyFQzEif7yqfqE6pgzQa05s86mjJSMkWpIuD7q71jqnXOclrrY87Pm7GDnV35c0vtoKtfzK4qfuNoSvzs6V/0g"
    "Ln1nEAwc9/TqrCaD6ulczcb5TuCsV1se9KsdMBhXWxZ89S/6whHjM+QXZL2zGH3D3MgkcyOnzGlnPL+Rq/j7sk4A0ajgJ3hS1v88"
    "IgWhce/OmsQY52zsUiFttgHMeQ1yAZIIIWZ+ZmZeeWjql6/H1CySc2SG2bTepXrevNubZdjOiwAf8iGSKaredXvFM+gKM4gNCRIF"
    "Zic8HStq51ZFkTH44GVrvoY3sZJoc+aX6USve59uUhHiujG+Nj5dfWiAKt2DAoQofSB7ybKqAwgqgRUSRxcGhptOuqBwGzXQ+EPt"
    "z8f0V8TJTJ+BIacFPQVP05mnzezv0ro4YLZfhpqDqcA1f/4aH1elqr/0EPlfvPa/pUtliduvKt2r93kvJR8PlU85O2padHBtqxvS"
    "mECOnH+yQv1C9FQLAtWcul7OMU4AXKAahkjj1PGeRh4O8MdnMeqhAJOqpl4+HVtjDkIsKFANTgryQRvo7zL3i+MowkHUBmSMPxzl"
    "mAnNR0WS8hAt4jhLI0xen4dC4rb4MppzAcTs3T8BYWZ7SH3Ch9LTGxAx1A/7rr7AeHXPUiWTbLs7qdFEdUIJXz+Q8h3toKyhFZAP"
    "R3QDrTCbHCJLm03EqOElcws0Sc7ZymJ+Sk06UA4j5EvEcvVEkBgIi1mZ0MTw0ZvLncGNwkX/3YQynQnnl3+d/famy3cD3dtYHcjT"
    "pkRnIEdZ8/rQ5JAX25I4LOt2tvcot3VPHruXemewte6SlZSzv8EfvrqcCKm3seImwbI1ln1OoHMqfmneDiG2GIcVh4JMqSeDRPac"
    "JYjKsGyBVOMMKLZ71nWv/iC7K1nl7wE3C7ddpT2qObg+SGaTspwI5by/2fwqJDrsFpuUdc4vxwgfuLuCzavB94WCq/4vx/HlFxX1"
    "gpUVnxfti4SHmOXCvj8LCjLgn43PrWgo/dVmN7lCeuFlnk2lL4gnrjVXkvYyKC4pV8uMRna4XqWaIsl1CwBaVE6LBWDvpraZX4xp"
    "EodlaEdB2jbERhoMAtQHxyrAVg+LPBwWAV+d51pwfDJzouo3vjfjeDtdyfQ8q56f9K0nyd279D7CvXPklgJ3+2Ptyg3OwOdOUgPM"
    "UD3eBGfSy4dPylzJrBm53imjX1JeanplO4u0l6dASIcOyads0m3tvaEcdDpjoHg0HEYrG60vPlUJDJEhGk0WkA0l2IMpA4SSyvuo"
    "XxZwSxQTBC5aZhUIXR8D7WXxITL6+355L9/82MZCwiSTbndgCAY4Nvs//zulAvSjJpdBlf5Tix+CDuoEY6sKfjlZaOFOHPx/yomE"
    "IJD35JiRKTC8nNmZAKFcR6vRlu7iBDzQjp05NnFQwBcc4GXtFyhlGyFkW/aizWhXXhpThrkdYaUrL/mbXwcnfskWBfqCWDrF7cMJ"
    "QhxDrl/XxHZiaLHXvTw/Z8BE1WZXUYkL0jXsYqx8zBwumkg/6sAqtI2xxot1UlMqAIxlzKJNXnenuwrqri19CQjV1A8hdbKvFw0N"
    "d+TEss9yovr38ROuB35UXRVhhkPH4F5uSSuUumEES0rNSqWlbWtll8d3/Li0IHj8JPJVkhXNVN+Zvzh0mC49hpBFjbYWraJdsbFF"
    "iv9wJ/a5EqOoynMcSzTCzMlaXioxxl/EdUNbDPebpovl8va2aZ+By24Ey6X9e6g7CFepi/SaML1EF3RHFUstgBbDal+FPeXuWtIZ"
    "YBapbDaPkaSMpOFL5ilXN+izwReavElcfmpOxUqfM3KTbkNoCg5ALWsgtYyVYiRhQMaot/lq4JdHJKC0/fex+fvIYQEKO8eiOiGS"
    "7Fzt9xLbFshkTcdVuNtTI5u2+9iGjkxw/5wNXY6w6NZ7m031H7Glfv4Nde92+nGb6b9iK/0HbqTh5uBvoiRs8JSJ7JZVywCleqpd"
    "6+HmwBIyNhjmj2V1ja8qjU1piw5YiRS1VVFI8ZTANlxOyFLxnZpjoxYgYDUmYpvjSvaCCe8OLvjVM0PN1iVlR7hBpmFW0fzitJpH"
    "nPGQMAkt5G4WPm5SOLQzGOraNTK3/jgwtpafts0KDFU/7YR7LWTJyXycL5f5iAP+PGnyrt6MY5tNEOxX8cw3OuYN9RmH4UVoFWOI"
    "jKFBZAzrkBhDg8QYxpEYST3RYn0kXgXEUS5dFEc5jMA4PjUqLxqb1xyh95QJUjbhG9Vlh37HYv0Pzf743iCRgdQnsw3PKs5yw4Bv"
    "zgGto/vs2unXr51gHRmUoVLFBqy4Z+EZ3kl+MItLnSglEenom+FRu2AFVZWizmFz+iPDn6Es9k7gE10wdM9QCsBRoj4I/ZFyw3nv"
    "V+CGX1grgl9QuVA7y4gUZG3X8ZDPtBw5z6fq1pSMKcIurppS1TFtFRyDhGaZzkrpwU4gI8GUppTiUT7O1lNAOecMzR/ZHqgaBySz"
    "y0ptXGFPC0Cfg1uKMbEAsIUqyYiijwQo23bdN2QL8Asjsw8XdFOspyPslapqHqs/x5ixDYH5s5tIsdvaNu8EJzR0pIMURX+uy7U6"
    "IcxUJLPEjerYZU5WyUGlpKWo/ETdy5FtPAkhMNqZXG2PenIyD1nGaSDClhGqNJ9XE4YU8185lJ9MRv4e/hMc4RWjgMcEAGFTiEqr"
    "lABt9hW0k3ccHeY9MZyW3j4CFcB7gFlXEIv2Druad+/6VcHMh4/DG3+apLG0FHPVFNZg4i2k6imhFN8zXRJaU7RYDZkGf0ihMdfM"
    "5YLdxHUy7lqABnP26F0u/JTia5tS/HKhJGAqLprn5BInhrpN0jlZ71GYFcsvudWmrKhEzs/Qo081vPPjxXM6ieeRA7ipB+QAWnuA"
    "JlVK/LhC8Y8lGsUIYfuO2n+9wnCpFYbLT1QYRF9w1YVbaAuXjrZwydpCg7Jw6SgLl7vg6X+5rkCTlrSFp08qNhckv8EDqc9H7XoD"
    "1Dk/cC3WwSecc2OczSbY1RvPDZFBONLW1+X1cX5JufzobGBhn+wFjo+E2JYDT46S1NNI681WBZHLLGQB29YhVNiBUdhKJq3G87gY"
    "r/I512quLqeDSKMo5tUN77BWj4CyCjxY4mearNrVohDXEAmjOOGu1UFORK3llzwpq4Xd6MPVeJd8z40IhFXxLI0Wd4DAFmPzlxio"
    "bq01jqzOHJsdNQrGgcdd2vBBP1/BHUvIEy1dkL1D+8IHGjHIKG+ry/MhyBJ8RRsH327abq76bkBBfIuQ/Z7yXOkNn6pJ2zmFw/aZ"
    "cdjsUg469NIA+J9YRvv3ug/JuhTDmtdtIpz+Nlg/e3Seu/w4LTwnDtPoOyKWyLZBvme11O4dpNpIWAZkMs0VQvGfmvP0ftKrweg5"
    "p6pzoqqiKh4/uw7IvgCNwRC7gx5v4ASbT1YmvLyYVw0GY9XrtKDFoWfdn+DUK4Nr7JVNKM3p+XQdOo6XkuvGUJl67A9p1U36OhoH"
    "2LcBh+3kdW08YL8al2hL/iYam+iV/E1tjGJNyc5YEUy9WZjiB1/peKhw4D2qXeIojiSkNGghpVWVVaFMxzT/Pee8OadnNVYT7D2v"
    "NZj5dRTM/I0GM3/Tq9ki5Gvdpg3C2R7KLuPIX0E0llbS5lB203pxj1paFRxJcuIU5t06aS4b0uaFD1dKlc9TrDaSn+Arla385nIy"
    "RTgylRRNGxnmpJZHF8UCOXDW6Mc1i/NrEufXRpqv7qRoTrWh3izb0AxTxT7FfH6WrMldxFy5awhl3/ToqmXQXcN89Vo/e2OvPsZC"
    "4mcjrLphoJgW/GQoN0L5RJu8O5Qbgva4vbsxnWs6B/jYTXoS8brt299lZp9SiQTbVhf2be68VqLU0nGjpfW70UINHHVNfjp5vtZX"
    "R1EH2QQmcN1HlJlBe9xgYvy/K5ODiYrVa6kP++1J3gdqoIP6pWdJ/5TuuiINVH7g5lmqq3EV6wqSIA3dt0Mfzl0ZIj19YPkayTMx"
    "T6WFcSvrFU0gblSzpmcXUYMC6iyM6LrQ5NLe0sCCaPMKOEuDiQ4b6Lw64yejVPcOxw30mmZfc7dwN9yVbiBrjCm56cR3v8GSBK0o"
    "64l9hiVYlIPkVJtskCRbKa5tmgQDq2UL6mRAUlabfRgT/Tv5oDrq0JK8zDli39YVSl3yCn+H2xRKMAKmcX++vt8MqqlMWuKsLQnk"
    "Myxmi2wIYgMYeEXSoW4WGBHAP6hjsfTpIpLlekp8qMViAQlGtx+CkVINmc23mlWA3C1ADt+xOOHMQV3BSm3ITDKDIZpmF8lvP//5"
    "p+/f/vr622/TtmUGEoOtoVuFfZrYfonJgT04rLdayhPDg6JqZKl+AW5+QxHnNs37ZJ4Hl1SF/pJNr8zvUba8Ch7BJe+Z2WTk/Vb6"
    "5ti7QO1HvveFf+m7aeZSmLxhr5a98OtkvnMpTuaUQ9We605OSL2RuCkg3GmhxiavY6ZxUkEYxsAoYWAAofuiDAHlPK5GqzV3ibvf"
    "w71BnKZcSi0LN0fa+TKB1LwTzif+CpMfGISmIdGFZeGOzwAl1eJ5FYWhW5CdgwUke7pTlJphrg1d82MvC93SjtdbVJIemxZvAkUQ"
    "iXko5F3zpzlAcYM91jBvd5vQdLI/GN40jd6+n/xgSNM0TvtIw9l/MGx57uO92ONAOnc7Dx6endSEGN4tKOC2ULJdGY1iteQ+kteO"
    "YezqBW4XsUfZb9L1nse6xG2kLzhNo/rnW6+l+a6d8HM90yb3uZ7zHAB0Z/VZG9eLSYzp20nX9Vppw3lMHdGJB8afm9cxJhLoqlIE"
    "k0+v5KaSV5Xxk6LUBglxFkHdPpLD3vlJ6fkGhNh38cyQk2pmyAlnhlSfmlQzQzryAOnXdHqn0ablNM9Cytt8Ov0RQZ5qaM13yZPe"
    "pgwg5/XBlPE8nE6QFXouwnlWlYlXIg9TZSyov/pUzz4VhC5JtUyqG/27muzGhMlFE96EsXL59oJzp088Pu7XGOeL8+z0AYAHapC+"
    "9y5QVEA7eRFe7J8Zqu4Wevx7MBKp/72Axbz1Wj3xvfrfC8lpEKys6XqWuXXpdvr/AY+6Uw/mHf36j95VZtHAnV7vQXinf+YcUt+T"
    "tAML0Xo+nayEyk8dBRsygjLYezLLgJ2fFjfqoLleK/FdabRpJ4gFzmqpWYPsT2Ca/WNqs0tOiOSL24qGkmtPnVuXxXRUdiBD/JZK"
    "+TxyNELqyZAWSQkT3J4n+nGxjj1zCcr4VjvpP6R0ap0gqHmIQ6+is8zTQ3Ja4V1OYWUST0ML0Kmqoec6Lb5rc17hlxJ6ZrN89Pwm"
    "2+HSM1IxumEy19lCB/kgyyZS1bWTy5All6yEs0WHN0y/hPmqmt1lpsmJ17O/xuiJnfu/7bn/qv7+IT0Ybh1T3ZRInvK6xEAJGiks"
    "xmiRkBtPSPujNsiV1sQaUqjuct1MxfgGQSITYiYw3emsIE6iKq2dxoAFo5NthTvPHATHXecIeKCxwc6ctZ8k/rvUlTN/VVP+CJ8d"
    "kbwmCxnMWaS8iMw/BLS0vMxGSoYk1QMAVpLojFuDXFH8AITri2VWlppNy0qAwboHqOUbnpXBkpnVJ6HrScKgmSQL0oVwtiAePS/A"
    "4BHBCrzreF16Eh54Gb2v9FORTSS+pFbFtyOSTPLRqkVLNbqmiEutae4DQ/fjZF7/COc3057c8IwtliNSaGpWJin1dbeDhBLYAr3T"
    "ug0zUoPspfSON/kecu/PslZJPnMGuz7weJvIgmXns7tS79TyYsla13Mg4L6Rde/f9WvIjFkYaXpA/wVje/Akzxrs04/1yNMr9m/K"
    "ZCUPBf3AI8RUf2TqlAuQXKYsuWDEvN9Wj5CHIcpM05oDMaH33UcmaTQdmc6cxhaviWPxqs+mZp+9OTzDmpNjjRJnO/PkHVvFaHbo"
    "uUid867Gom8egqjrcyTwOuLNP85HA74HWk3BQx+qKZSNcETUygv1N2NeCWHHaYR09Nryx2SWq+2x1ImHZPvtVFba93p5Us7CNt5U"
    "G2KnG6Ujakj/rt6L4F7J7wJfyo3QYV4Ka2ZXODC70WkwsXkM3+9fgYLoeAw6Hf7aVl97qr6W8hflGuYGaHioNjt97amqTco12rmT"
    "u0L+uUVKmyWxvJxUCT537t0oO6i6eD9ZingdZQHdOU+E1CsHU4FWyUCdk9Bwc+7pevXyaavl9HQaUBjReKRUncBsbElZ55QOeZqt"
    "8hZRfILb5VzNgmWldUwK4nr3wNAB4Se4vJ8mpJK5kGoC4zbQc/TXPrrBlk8loprLLb9xqESIGqRCQOiK105G2ffUnGB/NE3kG0bS"
    "q6GFCrlFKrYPnaE8qhjXiTuB7eKgA/F5KBj5Z4rNEm2PL5sDBjYpC5cPgU+IF2Djt5b2Shhg7wTwOj48WzqjlWM80J9sg4qJUHjH"
    "D93PwIdPm6JEZdu8efY45Q2Z6tpDXc1GHgVqBSicMYnAYnfnRvhhDRB2q191DmsTKyqyd01X+XiplU5Vx/ZZFOeTuVkB3ju02wmy"
    "aj+2Cmt0TLJSfBHqD1ctv1MXpq0zTqxX1q5MkRpyF0Z1kxbvxM+BTl9C0DJoMASMRQpAMipyBoS35PDrITpNF+OgL+wRB7XInHQt"
    "K4kEFhw8E/WHm620/5CTz9f0otLgKTPEH5sfU50dIcsotamAqqHpHDixG3nw6PupNiF8lTjVDbcgXdhTTkPFe56q1ZFbqyXNTaW9"
    "0STr1TiS1Vj8lLP6xfnIs9gQzwmqFwTiFEgvEcYBlavSoPBEu1N7FmPtSEmE44E9AlL4ehGB1KjX3/Db0mG0h4a9pjlVWqE6lt6+"
    "H7uUUsR+9zFdi3WaMHvW7ZyaPqgV6geVlD2crCfQE4I8PZUUKjpxbOXG+baOKobNmW34cp7EKWJCg2cQhdTTQUg9HYMURDL1dCBT"
    "T8cxvY8jjshq61pHW+dMGWttsq1zZpRNdRLcKCJppJtiE8BqWibjlHHz0cQcNJbPkenhxThMmWqZjRHJWM/2kqJpAF9jQvCEyw3y"
    "/y24ypTlLxzQdSmpzTdlTEAS/wBqiE7l0ilZhBJUH6WxLS7w8jjJfwI/j+k5t+lrMYe66bManD1et238d/c5gNKYQ8sClpxdbs0W"
    "KuaMdq5vSidzQ21OqUhKqTCjlMnaIklbsFcce8l6NhhAvtH35BAiVZ97CWfFsxseYuKs8vw616EDgp8CDE3NMPrBw9jja0/lGvVt"
    "zz/iiVlHVyQf4UPRPDFOCqMgjZL29kTSxCR7/k97gA0UYVKyxzscmyXxe0LEZceJNw/Y7YZHVGufI0pE/d15nvLzJT/fBkdiO3ne"
    "FgAIJT9n72wk244GuRrcYq2ly1lwQ9rB8E1N7OcJ2Kqw02GH7Yp7gbMOEEYgK0N40LjC+OGiVnA8oGQP/hJp1W1MaATw5Tp7hrTA"
    "gjQZCfmkuA8I3JNo1wLt+tacYe0Z3xJeoAbcoO0cD7rJ//v/JP1uMmYgiJd+wKaSolAJRzJBqHG2mEpkGQcI2NhopPtVP6bqHNep"
    "fylaxCkMfAce+RILPJcUv0eiiYuZEEyLAbz4FExlx5eMCVpDkw66NnuqdDI4LfkiBcIdD9cv8q6RdSUSVMh6WDZnRjAjUQ2A+JmU"
    "UxuRiC3HfLOYu7nBlTyudJXcsbWXxYT6igW1zh2P1osGI5uWRaKGYnjFIGpyzXHQSJnNchkpNHi5ZjTHTbaz5ej41Sq0RRMYgokM"
    "NxCeKB3cSd7wyMK45aJSqF+kTdUST5IbSiFCGvR6kbxbk9gtc2Myr9TK4E3mFFViyaCQickCnDqH7QExf/gw5g83ac0P9G7z89EE"
    "TXxMx953PfXVAthPDxIRNLYKnnhDTj/yzTuOHxlrhpRDUSDXbG5AOG5ykBPEF11OliMbEnrHIxsrZY1Nlsv8Yj2lpWFw9pMlh5O2"
    "LBJqmivdMN9mQxNUK2yek9W3BG51zn517cdSKws/rWfn+bIzKb+DHyTnhE4eXlWa/QMlx5HynnoJfpNnzOg0kCNeLreT5c9k08K7"
    "9yFEtslt7+QBxn2LwiX7Hkp9XU3rA5uCZbdmI9OVZ2S6qvptLVOy9dfGTjO2nt24o8njIhHCmey9ZnMWCVVUtNaCEFvnuaqlGoEJ"
    "8nKntqjXGCt3z3b2QjVRGDa2ZEcgGQmmxfCqLcM9WZVupRBxK0elUs8SeiQrbYSx2foAScPmRKBG3inH+Y2zCy4R8KK9jiUODKmC"
    "gWGqjYbWuuQqckwr3r5TXk2AtDSMbLLlETtFJ8hhhFvUHZHlHR6+1yTWdzodI/YpCQZEwaHQilhjx46s3rjG6r3+08Q1T/PlGmJc"
    "FHFk6HHx5n36FapqlQjQdnI5iSVd8rVEfOKof4I/VPH0h8vaWsEsgb11hFwSZJch4aISjLkknYg/bxp5OcENZmWtsKmAsOWJeiF1"
    "BoK2vet2cooiLydnab0HRgw1Q1KvjzLWjGWhZ6xJ068zkajXqj+STT5cqW5QbxWlnaZ3QoMAo2oqeceNYlauRNdbdH11xKWaIpGD"
    "EZZakKe5fZKM10tCZcIWZ2PwMd+VvI51IUtvFlUhl9dIlySs6r12cgzO9L5SIkO29GDAl9d6xPkv3zCwMJlkFiaTzKIukwylPuRz"
    "iqwCC8oIvnCsAjJlIgr83bI5RmK8IM3mKDGltpMxNWB07T+PE50Vf5urc2G2e40Xo8vXuExHpRKjhCN6YRmHx9eGcVjgjnK359wF"
    "G30TOxCqI3shWLJSCSi841dYnvBcbb5twnmKTBNRHChpUWScyNUUyPs0T/Meq5h5P26gIBwDXrR2B983SAxenrqeM3ol5/KxlEWB"
    "J2Kvpkf7XjZGbZH2Fh6LhvoQGxfTKfZiw9PqEqvh6VaQAc0/YejMgyVayaI5JEoSPzQ3RsQWzc6wqCdrJFTuvBa+FlOjHZUHscXh"
    "rNEF0XCcLuB/HC1om7hPf4wWhlRZXWNW5WiOgwU/iPvNyyVYigs3rXGEHpPciLxqSrbmqL2QF0HJ5hz87h1mRbN9EjNflZcT4pF2"
    "Jgm5HB+S4xIUZO7Hd/FPezYdKpEN5A/0euZs9cBl8fd0mchbH14F3XiDH+8U/GzlrgpkBnfrZJkP2Rwyl8x8rIaViP6d+mDItuNh"
    "0a6lcuCrj8AcaR2yn8xcimN4ipQEhLHnqHj9pWwphEiUVjoQZugZVU1ylkaPrV1ZN98jEMzecdroP92VFR+pNzd2pV0uvW63Ec7O"
    "3fCbP1d22lRIbHd9Gw1fgfionvxOCbpouBJZgqabp4y9fViU9FxbrOHsHFViDC6G7MiXEwksYYq4blSg2nH3Ec4F/6juOw4iXTnQ"
    "FQjDrdyOnatTS9EeT6DlQqXguiWlt3mDWAVkHmzAZwo/pL3z7+40J5m6W/3wypCIrQyx2Momg1vtGljoXbj3SrduFQTzql4Ow1Pt"
    "JIzpVzL9rixjv0ymFEPnl/WhGu2REV09Bvkr+nvgHctBgi4W+7qc2/Q5OTK7scMj5zv0x+Pk+JH8iUXVtVI29D49dVstPCA+819+"
    "APi793VXBO6x5EvT6dJAOHDi1EG96ovXcrwt6GTNvc+09Gv36QORT/o5rySlGtxtanzlZ6/ztXpRl9+4sjOqoflq+LlqZEqwQv3F"
    "aXfm1OppNo88JxqYqxr5v1v3zOZ4r203yrZEkKkBFXpsOm3r8w7UeNTXi0Fo6Gtruxf9dg+Kti2LmU1EvtHxheKEbWGbJ1ozD437"
    "RSkPBJu/639tTeavCDo22yqlYLZT/zm/+G0GypdKHNVd0xlmFAMuC5P9W28ThCLhT3BQ5ldmTNsGBovnycKi92xVh2Lr2VoeROlN"
    "xM5dvsTpeIh5RWrCUR7xDYFbX/H7VhIYN9CmOF5Y1aEAlaGhaR2Nim0lnr7vPB2VGWPEKu4Xt94Xo0Qrzhe33hdrk4GORpwA9Ijn"
    "yWjEyUGPeMYE/lr1MD0S9ccKJpaygRqEjJoBTYmzUCLxW8v0YyFwxCePudijnG6mW0btpJcfPUo1WTa2idaDbnUTa/oyz62WOV5T"
    "L6GfvXyI/HuX39QicNMKKn0ENaeMazNdAbMmq4JYLwt0MgnY/mYZpbV16SMaZHHDG3Fb2gjfpyrTBd5TrGfXrbqWuSP3gt4gdW09"
    "h49jIPsZD/Odf1SofVWl2miJhfA7TF6gscSbxjlj4vNxBAfjwdxBddRZzoxj2opSA5M3mqwizlXxodaj/tyQbFse4co5eterpdoW"
    "nwd0Zz3iOzsmY4ndyyUihV8APqQf04XYncTePGNH1kjnHyR2nfxppMMMyF/TZhPvKnRQZOfTXLUdgUFkFUC0/B0H7GRYzqhUYOL4"
    "0OgkP8NFrmbRcqFD0Di9R6+fDGep78PQHjbmKXPOcKhUOGfZYHxOx/GYPG0D/RIlVbdF9R6q4oVzVE0L8oEUSvW+zJf+oXxJ3FD2"
    "fPGPXgu+BNZLPSumLExl2KFO9b/qMDjqyR+ecuwnZa1D9uzFBgkfMXbvnVsR2vJ3MN16BKzDYklpj1ZFUYXEjyaQiUAyS80rJR2Q"
    "RKIDIs/NNuxpbB51sZc67EavL63LGqk2n0fj7xod6XiLfd/WK/4sgQGmZ+IvEeCD53R8jydkau/VfCTOTopPJ3NBO3lVo3IOw2xg"
    "2wMoXspdbQ6wIdIsvKY4iKX+ayg5wI7Mjadc7OsauVxOLhapDCnMcEhYbAlJ8S5b7CsR/9cU6jvFe5ykgH84XpjhZDmcVjNpnV+I"
    "OV2JahVGKQxpNlffW5eNCvgSQP/XIpEtgdh/HaOcGg75MVoEwyE/Vi8l+XIQzr/hsJ0Ii57umyhKjf2MJBQ9Jc9j3QkjjQv1Xqst"
    "1xBfkW6o9jAKb1aq4YWLZr+C8Ke60zPSXKVpcy718wtrtGEbm1TOH/c63NCsKGFwZXuXDH9ksCGO+7YedS2wFev60LOPIxG/h9SH"
    "QFQV3SlSo4fdsD6V6vAhIodPOfCAIdRw7S7VQUDDTAhfigjZt+rSS0FQi9KYJfNsSTZxC8c24OoyX2m8dpWRWfWNqzwY1SBoD0Dl"
    "95NXHYLStLnRFAOuNqNXHbQN8YlfOrDzatoTPjiZFETM6h52GCZ4cvOe41Sd5uoMhWIc5lSjPnMxNPifTnCige3Vhk7KVxiBJ6q6"
    "YFJ+E45mgsyDrDHKuiA+SL0gJOiTGKKtlvgU4VWEHZDJpl5x3zD91O2nPqPqIPKx4Fs+sBzOfg7z7FbsjBMKVARL3GR4FUm5+Y/f"
    "6q66Oi06l+inRufXI/ofN+v0qntm1IHGvRKbIe+Ld3k8PVWsznBovvEkuX9/Mur7962AZ7LFPVLnj0YIuWfPiSCzLgo27oTlnOe7"
    "gs6sbMW4sHNMTlUSL1bVvQRbMqEwLA3ETLkT4yTWSl6tTZfc+Hl2VSUa3KvefQYVj2ow0b7UddpAgXa6USLPhjN6Q1Ikh5+RFClX"
    "+prty/TJ+3S5ns0Q+NGN7pRNDfHrBgofT2VS3qAU8mykn7BD83qQn0/N/H1PnYo4/3pmYzP7ydy0iU3/Te38D9cAB7Tpeb1pYJx0"
    "FGteLRu9XDbx9YId6NHhTTL1AfazH+GB9DTPRkbED5HJDR2UpoxIC6EWap8ME8T+5XJn1FGK5UKyWLXvF/MgY6x6sIX+WC7JrKge"
    "IKAwh0IemiWWu/m5m13tVUdSWrYJ2sX6rmCUhTHAZI6FThymWYXiyoueWRUibb7QvYPlQSdCGuuaC/W5ABF0Edlg6bEjPoceq6MP"
    "lVF70crUUl+IJridgRjAk1XsuVt1OjtBUjoK7VWHN0xXMNBfpjuRDtobm2Z4Krdy6sFOGs+/49AU6whkMnFqvkZ69b6/uQVzFs9/"
    "5U1Yfiu4VqkdmTWlgvDJ9nWuoLVcjo0qm1McUx/V+qCG7aGm3L+Lmwr7sZf9duKY7jTrgTXY4Uq6n/iSLc1rjnRutLYZy5c1zjdv"
    "htS7MV7awPrGXV998MMeetYg/rVfH/2qVz7k78jMboyENRV2dsaGkNi+Doht4SjVyKHkAcFXe4CvvmKnrE1lTT8j1Wo54g/DxAU0"
    "PWAkLoTOfJRW/bk8lU1YLY2D+Rrdre4qboTrvjhawxmZLb7xYIpKAD98wXNVySIEstLHVFyqC7V3TqhYS9GzjmaDp9fciN4HpsUw"
    "SHGW7WirKXEBp2O0KYd8lIffclWbpk2GJot6Rk2BV6TXQgN79gzhQF9W+Wng8tcPC43PM0yVP6ZGeTENIXSJoUxj1756mQB6XwXX"
    "9auRWxW1O3IYUk14QVhisKyqa0tzIeY+RRPoL5lySLth1gC8OHZI8Fhkxgf+UVdIj/EuV8KOmV0DMlUEXuGHHsvUKHC1no5fh4+J"
    "DcQJvYXDQ5/Ai2ylzmNapqxQAHQgESRlbfXVxAotFFUDhRM1HQlXZlcoFZTavUZ8dZHmUlX2tbg+Epuir2PH42cLrA5Dgl915G/T"
    "hKxkIQRzWu7VpoxjSlyJzbEhOZXvuZYHnaKQf9W73Z0pxIsiMp0nOr56EJhUAm1QlfLzf96L9ixnmXqSOPJiZGqTeUGnjUJYnvrd"
    "oR+pNj28T3hx0FUd3HYqjuVISDR7xL0oaBc6E8XdvKePtckDMEjucrX8jN1cMxP9CmO7vcRBwrtUm1k/xPxUrVdFUSJzBDEw3xDO"
    "egkmUrVMX2TL85wz2qlfQIkko3yVwe1jooo8j9cuyUYjE6005+gwE69kIqdswNSkk3fYWNDxY2BeUR+TGQ4RKt0HTHSs9v4BZ5YS"
    "BYXDV9qJlu+JjVA9TLMaP/74sJ3IDtPtHFMpV/TQw7ae8PzT65UyH8LCMbyEowZ70zibzCkuaEk2u6Vn5SNDSIwnwG9SP2jTsdem"
    "Y79NfpO6f3Sa9ODAFrUTuw51aOVJJLjDumlqCZQcp47j0QmDecm50tGrJ4KbWVYwM/26wvtpxV+rHlazf9nnLzzD74EtMmgaR9a5"
    "fhLxNyHwjwYCXvYuQEjfSWe2rUBo/9Y3q6w1dPuXCcIIPaI47e19IdPdrYOaWj9TKkIT0DBTavsa6Vl0oKgXCTjKy8nFPGmJyU4d"
    "IX9IHYws8VbfTEou6l41gPCegcPKFzmhI/7UkYkB8d1k9DO65y75DDuTkn2HXA+yAVikA0cQqC2E7zJSWk3J7oOvU+KTwsaD5Wk2"
    "LbzFsXj2rV78rQexEMBTJ+rljGUZqu8zN0xpEBAsGHMvRQBKzNCCw2o4ZGgR41/ywsNdwHgTC1MplANKrqbAmOoTWE0lZw1HjQlg"
    "zgEVFcfO3WXNpzCFO8W8ys+27HDSJf0ETd7YY1hBKa8RL1ZbR5fj/kCv5WpGAWuBItZ3F0tIF5RuqDoBOEL6f7Wa7t6Vj8YCOppG"
    "KDI61a7mM/cf1uHBihbfP3VVWjcE7v5AAVvOFEJIP96+bT/T9idjV+lx+SB3Oj8lsfbyo2qLxC2qbX0AWXS0nRU5xiqkeRSpUkG1"
    "4TEaC5t6OxkLX3pKf9pqjuur6Ug8ziuWGiVevv4VCET1zwNKx7KSG1XqJzbwY4JFx5UgcSPh0B6uNvXJ0Auut6G/GcWpwpOpo94k"
    "a4AuF1nBVjpiXdMnelkDTATomsBETnhqyoomiVUDiSCfTigidqlkuWLm7/lqG18TiOScA6S8mYvNT93oLHhr1lNYXblOGe0cffh+"
    "5eEgMnk915GiXgk69vxMKz1UOXc0/qKak+SbySgHhIbSF5pevymcLiah7FydkJxkUeeGnOdbB161Kij1JNM5yKsiaekcwqXP9PFF"
    "6XS1M7QyjJnmNsAAQhjEdAsgT1n5qwRGm+DJ2sMmEF44ObT7ppQmF9QGYS6wDdIpgg6FcyOVhLuaVjNlY0Ph/D0uOw30S6+477S0"
    "tXdA9Sy7SyNLvyjdMX0Ic6fN86XyOcFYr/KfUXnvhHPxr6rJ+h4AROp5K4dFqhx7Ux4wHeflcnmfqCbSc22RPto0mwf0X6l0WxMt"
    "DLSEgjZ6/Q+Xetde1i1Rl49pm3cqrqWoL6X5bWhZuS+Uks3O1LMjn6+yoyDZiIux1ROvAi8fFrPZhCN8i7LPJ1UFwsUYPb1pl8Us"
    "b7XW9JTJmpRq4f/k86ViNJ90KFzWHoXLOqBwiTPTcMtYd3cOIuamCQ+jOo4a/B/1apAQo+/H9TqDQ6Pn8eZGabDco5VHgw8tfab5"
    "QaN0EHibk6QuMhjCJfMx1BM3Od8+7xOrAGY0B9AqtYy1w23nGoyq6r9q99/SubDrLKLUXAtK+mfWNG1I2Afmo1ZrseBdgHuOdr2F"
    "f2BUhCFVHHJ0Ab+KVEq2V04Xfd40zvg7dWJmyLfTuGcrlVhNAwBvbToqryQc/Gm1jzVxCM6iavIjE/xyx8+nKzYEiBfgCqLEvz6f"
    "VGVwottsVY2RDomIVRz70ajNvLIytrM1qw557d8QYl/3nLfw/1dsDHjd9KXRKx9DqGvtiHmvSFjzbvTkBsmSo9d7i3hdV8TrUBtw"
    "JrCqmtqAVenPeBIPzFyuNNWZzP1gMt9urrqMUxTl45GPTOYiobBop+c0O5EnAMM1MDIJMud8vZKcZxlFvolJqW1irM4Bvmu55qw8"
    "8SiZJMbK5moD90luYrrg9Oskr4riSvhT1PTOLXlWIDm5q+SkwqGlhWKxjtCJOfCStYljgS0rqrpw6KMFhpOnlmKJ8uzOCpccRZi3"
    "LrN5TLCfJS3p9/lI/BMkXM93ZGIxQWfQZ7HXSZSWi1XTh/XPV+56rUmmNuAoaMfeWDa0xsuu5mSX6jef+TU0S8S0wIm2UEZDXiQj"
    "oL2EyMCaoKr2ayJWImqizgPLMnQSYV+iOlBTpZEtGmdRjdxBIM+QoeuSdMC2KbbP41bN/4nIc7Hu/VbWIcf/u6HGXx4IGv80wLjq"
    "sAo2vAEZjser0PC9gxK4BX8rozBv9dw+iHcEDPzSBog6CFw//hOJr1TpATIXDop/Q3Oj0NyXgmB8+Rlguf9DgLCnpwSuopTXiNMi"
    "BKzziz56RPnf9C9oC7Woqd8V4LV9GEi3goB9+Rnhry//G6JfNe6UrBsCLz3GKXYwD6/g0VUlI0DTGHjSgKraCTNQtJkoxsFdfS58"
    "ZRVmxfwWvMmuhbjCg2wxZ42pkQva+ii0ZgxchVrsw1txBQLR4jaDQmptrpTYDIIbQcAsbaFQlE40SWsZxXs91VQlBOoilhDgAA6s"
    "B2CIwk7L6g1rTEQZMVsHKL9wiyGsScnCKGnKLSXdS3peUnh2pZDyoilMP0toRUozrRpaLY+Nz9Zfq3UvTjBHRgMnobBNNBfdvBHZ"
    "/DJEz+LkeKkXXSVI3q4I2C1+HhsmjCBUPjhIXurlCxiP+2Z9vAKfLC8/5lz5p5wezvnRNWdFVx8iQtKzaSbpuVV8hpCKYcwE5Uvb"
    "P4v4m7Pmb1Qi64Ph48h6JtGLbPNmOWEL2ohcx/Je83e5uhKD39gkJyYewNxO92NqSRMmftQklRfC32Qc9OZmvGUf/g1e/wTweiNY"
    "3YDTa8HonwQ/7x1y/ljk+SeDzcPsS4nJv9SIDjdIXaCQGcPrY8ajTdCAaWNDuxU29+EebK7OCFifbUa2Axfw2q8gXr1MVIzrp+OR"
    "sbog9sNxWIfNNfljboOPbABmPtegzOdVQCa5cJ7/c8GVL93PfQhtYuTDeSnq3fDy09BnzXgoC4OqoVA6HANlUFD9AxFQh2CgKqAc"
    "ba2rg+U0A3Pgha4ioXwgznt5RmOhZDgOgj1FtqnbQHJGRQMc53kEfePP1FvCoqSr4kNG7Kz6RisAaKgRrex2LqiCxPY9Ix2HYP1D"
    "xluq1jTozmMRDNxHjORedNW+4QwZipYCY6gHMWgIw4tcHmwELlRhCwnt0CFw4crBJjhvuXiECBpB1cFBIcQhCGKeNd+MgRBqHNwv"
    "YzPZxYPFoQWUJU5PavFLjNkv0bxFHYw8qEpyTq1uhT6I4Q/GbmYcDwvHEIQqIs4DIbRpgKOAhKTirxmH/hp/glRBCbHJ6/olv1tP"
    "p0fLvCyma6L8nRbFlc0Zw8B4pLGBUy4jvnZmBRHnlZO2Zp5NdyVF9kyYCsS4CqsZdhzXuF9KsZxcTFRJmuYqOwdx/ENiuUIqlzwb"
    "eVw71M3EqcE1tiWZqmfJcLouJRuIw2tS4/K0iY1XboIfL+yKkXms2svfxWSadpJvxNeVXWQT5ivJY7jBiY2ioESgDnWDUJZQkzCW"
    "wLZNAujZNzrMfHg5WbjeyG+wyr/pUC+pvyxoyTIm0wM3kxEbA77pXIJ1bHWQA3McmSoYZAqMjKdSqvFkltsfVBN0Pb6CglLu+BLX"
    "R127PImQ3NCkkOFbULYgpAbB7zAXYbaabLDjsu7xlUPoiY9/ie9VqnU1rk8yTbywX0m5KTLcUDIT/syX6tWwMEKC6gQs/U41Wzvm"
    "3Cd6c1FGozd3fxEHp+AxPg6M+pMkK3fz4R7X7AVcs9YfC+uduGOt/7Xq7RpOfIfuxRDHZ3hxWXXcTrQFaGn+Ute0LWg5YaetNdqo"
    "K+KAnXh+WffybfyyGHFMYhp5PVVCD1slrbfXUkxMNT2PuCxMs13T80ueyPb5yte8NN+y4FwKVfPJ+84ng5d4SXpv6Q/fj31YxIIb"
    "f8Rakj0cIa9XY6DGL4MHJJm4PBAO7xiJT7/GOI3hl/26djA45TqIjMY3vDIluzpdugwWqwkEoljnJ7L78R7a2lJidaROR6/EGgl1"
    "fqieXeXfq61It7GtE6OrVt6gpQgVUNLN8+niMoOa+k1H/8LxMcpW6uo3Hf6rTdSMA9VWXxgYX2CpQylsuR+gikeq9h2swog6nU+U"
    "qBJ5YI7tibpofBnxZ/9AJIpBtqY5Bm6mb3w3LbLVowfurV3NrUjXqUOlH6E3RDG59wXv49N1za2om3osdPVjWIdVM9Ufnn96LHz1"
    "Y9iRxzf4o9Yxjd6CgXiMvWGs9r3JVk+01nhr7SFXY3Vrpydca7xzb0XJUbZJDcsxL4wJdlC1RrE2L3ZJDQezPIuNFWcbnkWErDZp"
    "XwQmbYzvKbkNL5S4K3/aTxnghhpSuYePmeLjwA5uDxB8350CNnGldMPv7S+y5reTF96VfmAhynVdECn/Pfl+j5IX2BRayE32vfrf"
    "C86AqeYCP6oUmv/4D8ldpnr66z/Sm0T41sNnXgS6AGYev2mrcUwc23wwXHjs2xfV5GYXoNTs+Qz6vtKvKfTIXzUHL0U5K+A3UkIk"
    "/EzHyVb9TyQZdfLOL6Y6zfj5NBshuaP6bxrJk/vmnz7/KVuOOFlriCw+iZU1bk/f4umxZtja7Xj5gWbrJOI42BpH0M44grbkCBrf"
    "yFX83eAKKtmpe7oza3y7PTtJhqHNIdQG35y6u8IZWUiU9lE3MUT4Y9eDQHocYyWvRLZS8soj8+TJR/GI1qLBGHSi/nmsTgH1bxO4"
    "C1VtXaUH8H5KqsHuLXBcGqaF5egTe77BFY/Wky/cmtJzj9D2D6Do/DjSzY8guIRO4rJbIskJ01zEiS1FgGdiSQdO1pcMA9zrUT5H"
    "ncIxKhJUUWTDCoqMf7yIYMqsa+R1k/r1ABrDOI3vc4Qaw4zu6indjdtV0QaNEruLnmhdcc5NnubdlCdyEwzMAYENDwWBqVf+qeiv"
    "seeEHP++8V9R//3YceCPL2+H9zK+/PE+HNfpxpkJ+1FcNEk26cfyFOJrsC8O/wkwrcWY/lOH1Oo9rBABHggMUpINWdqO2MBWRwzI"
    "wJon4NYXGz2ifX5kagxGkh+nJw0faVEJ+XLAJrKMQh7UjJoTy9eEAjCJliyfpfuICcXkjP1tffb5CAqZz/6WKLePZSmsNgZt0dSF"
    "DLJyaAs9T68VRSub0HArkt3ucI6y4VZj5iAyDncGMzeOkxKq50P0mnrptpSEDqijAdPRDOig3FZkgsEOeU7GFWjn52Q0gDZNpoLu"
    "Z4CBHLQF7wOCDLcBDmS4q4GBYLZQvpBzmFi4jevtib7+FE1MpZ3mOvbcc1hcuCfWO3P9KXoile5Y7373x0P9vn2bI0HNnwMZHPcQ"
    "OJJ2vTnTyJnPxOI4rlA41u09/yj6RqVpNyWP4cXpwWXiIJp6DA3Xls8WPKnrX097F6czG+hoUOx9R0KEza4dQ5z9IJlVdx2G6HTb"
    "FqVjf74B3WS9BrwLc2lhWR2xaIuMWH4CrbFYb7DG7jsPxVRiG1ARJs/CSref2PoZs8ZiTMKyv+88FPuEu1JcHXjfSiH5ibWIZhQk"
    "qg/Per8Ortpw4ByytXKyLdqAtuG2uZNtk1RW0jS+lO5QpetK+fDGiAxHmAZ6uqmdKLdue4AEstEaVmqnWP3zeJyzEqZmCkLWPARP"
    "D3oSYkhtCYem6l418Sk2miGWvLqqksH+DYrAaRqVpokJ1fYgHVvXQcScRZjuuVs/lu4kazjvVSn42sgxy4u3SrbKobBM7uFFhJuQ"
    "Q+QsunGdsZ4PtsqHTy5ZUH8tMnA0THeW9hTEek7Iop+Z0HckEDWh2S4MISV1GKK2brXn0uvHTbCXeBpI4rMErAxfW+aj9TBvtUq1"
    "bkh4LNXKmEGAbCfkb/GwCQ2v7KKvnOn0ks/b1Hx4OzitlOkF5rY0jHe36gPDmWenGhdH2K5mTnR174eVm72yJgklJaiMZLaMTDhO"
    "dKmpcMk3/oWfIDkaWTyeZqvohJHKRVIZe0+R9dRNIqjmKZlc3RyCJ9F3w5SWfu8HKS3fODkt+2RziRdqE1duHEPSxqSq1McDxSnq"
    "Xezhw0iSyiAmYlSNbm0+ZR33x3Cn00e+SetPXOvIhO7iPR8/GeuPX/fbW+/bNUex8+2t9+26UzlIYslagUliyTrBoUksXePtUz3c"
    "JpflcXMuS/uyzmg52tpElkioFs9fSazNhwVgNMsdlRSDTjLLjw04OCitZRi0E01uWZ/Z0lE9aSE2x+q4oTrn2WhfhM7Hmf5+FyE6"
    "VRMf908ghx2ST/O2yp6NfHGk2MO0vxo9r67yDfJZc76umjlfSasZz6l52ApgwqE8m4rcJRyzHGrH0Ds+8P6ea0Yc1sxacDOYTJFO"
    "cX1cn8yIvQ7nHx+pYGtjIFvSMkypxdxlPCnT6HJ7XgYpQKN2TXHPYLXsX8HUAhPTpD5AIhYOpueUrqXEvt0PL/TAWlvpYMc+B840"
    "VPSMjXR8KNLJl5KvR/hQH7rZtyrl2UIc+Wtj5C9VLK3wVJuGZA9u4YZZ7Km2E2FXFmnNdqGzSavNvi1MrQ+qlinqR7ezsCORUTZw"
    "iKatGPZbxBrexpb5nmADiSz5p0irTYziz1WvuVbeqLF4mBFL3nuXNrydDPPptBxUjM60RZClNohmkT3IdFMjYbkJkMG3q6WQ0mHK"
    "eBEW8sIr5UWkmKqLGnruz+QoXLCn8O7dRSW0phJYE+csP9kXuMMfo1CdVDyFfOuFd+9Fuj9Cpy++Nzxf9n1OZ3rg2H3g2H2gQp4H"
    "NbL/iXE+TlHHn1iU2l9/DXRYgyNuMTO0Uucpde0N0hExMVrK4O0yX4I/s7wTaDPQVTQXE5K8zRZEoaYEkkL9sYRSIyjsXr/bZbxo"
    "SWDsfF6sLy7bHp0akjuo1US5MdxMkYDTMSEq/QyhxATs7Xi5wKVhz6eBxc0VXBrCppzX71N41BFib+4n/XBk5ME3qyXUuogDmoR1"
    "p7ivHH+WcDv+qPYL5DJRHZSmQU5z1YM/FfVNODT0S7YpGp7XdHJxwX8IG/AksE8yoHGlJvtngHPfa/Nn799vOzWlgyXumL9toBoh"
    "mv+BgWrcG2jqx4cuYVPgaDVZ1ntC18wbtTFM/OSL1JbX8KhD+t2/Leu3W8YLKeR4byEvglIOjW6jyAM9Y2uHvMI9XDP0eo+RdGtT"
    "bCk7SRDAdsDzXSWS4vOEu322WWNj3vRQHxAFxyfZR7GPB9OLj7zDSqof9DAGjiiA+w71tFR4H+l05bF6ummXcLovBMXyepxr2nWQ"
    "+n2vOY51r0ImPuKCK65owBDIAuwejJhik/mRSYNCB6I9SmE4xum4ng/z5SqbzAd3PK8cBdMRRSg9PmMJsoCxez282ukPMR2JWlil"
    "8ENOnCzBGgu6WmZEpP0kOASeJr0qQNVSL/ct93K/iXy5b9mX+5Z+uRXrz/u2Nmm8qGpcIw7QCCFz32Vi7lepmP3yoL31LQNzP0rB"
    "3I9zMPfdCEgjeb2FzPOWh0Hd+FsPYtb/eu/18Ie/BXIZhj90VlCMXODqGAhlDpmgUeHYWjqmtXRs19KxLJLjylo6dteS+9j9ymOx"
    "tXTsrqXjmrV0HK6l4+haOnbX0nFlLdnpd2yn33HT9Du20+84nH7Ht5t+x43Tr4PheVuyc/c9Hylvi/lbI/YMgtqKJvHWyO2ROoUz"
    "9rhmxh5HZ+xxfMYe18Xsvo+hNWeTVX8P9XcgdXm81zHKb1s6tqeo7hRIuBeG6psU5JRfpTPooo2H8OsCv2gid1MG98e+ifdlwvJr"
    "+RxJrjxe+lNV6JBp730A/9Aaj8SpplPiSmrnC34rBvu6S5/eg8a8CIhIPd4JS0l6UUNJ6nFSOI8jQkMzhV4MY3avi6G2q14szV9D"
    "E/h2sTSBb6ZD4kObcBezPBj2w4fPFoBNM0Imw3tbJzf0+uLA0OtG6nd30Jpo35NKHGWV993bLiJB1sauQfZfV2yqxLHZcqKR9TWx"
    "9X3NPd2vpY+P8ovzIfox7O8BgfYeBniruDURwBtcYw0JfH8Ps3Y4ET/Ud67Z02/VzcepxgZHujqNnhnx6eAOxLEeiONPHQg6r3G+"
    "txN9yh80EMe1A3HsDwTtlGYojukzNBTHt++CDweTEMCgcZNNYYFSQtSF0AYgrw7kbU6Rox33U/X9NgXrF2yqINTXHY/yz0GRuJzr"
    "lK9narnM9YEMq9V5vitYkQyS86jzdqrEc5vqjYtiPvIMcTZEB2jYzR1I78RhNW9lyfm0UAqaTlcwmozHqsj5aro78Sq5zE1Gg5WV"
    "Fh3Gdv5Q2glz0DWknmuzDTBGkVBSWlmKRlAzDMfi7P/873YC37C9zAbAzE+aBM3IFsZjRg8UnH8B49dSXceqDEN8NLqCixInkWF8"
    "9znuiRcc00JmBbdRMsnmu5JYaPCDDI3a8tki0I9BWvgZVchG7uTwEIYEEJCQSa9YDmGr+Iv6aHoQJwKqpykk3HkbpT3IoOicZiwP"
    "EIJTtZ+Pe/p1Fr7wZ7a/i1bd59R82SX+vY/fPfkNd+x/RZ8dLoOHhz5MRKRypfEEpvKCeNW1m7valNHoF4pgg9VAnbiLkkVLMYOg"
    "PNqEYMHhXxD4YOxEEBdfgdB3nerzfD1QzW0twIC5GajW8J98ypf4CDM5nVTTza049mcF5lVs9epPWJpoeyvK0xWJf9l0ssnV3xA5"
    "qPJyj/pOjb36k76GR07Q+kAewHXPx7qfWkF/KJfMZJpSAf/igcpnNH1DxcIym8y/zxYU6frQoH+dxJo8Y0l5QdeKf+G1/nMCu7Va"
    "MPTDaCXkIo1rE9bNFWJxQAiLT0HVxU6ctMi6j5lcLGmF0tq0IKoBPfbmcjKmYVJPuWVJujSsGL2tnfg5EsasS5mdSLqC8rYE9b3h"
    "PhBOPfPZdnKV5+rAxG5BOos9ft2UpbiIbKicvzVhZ207WWUXJoJtSOH+7z/UZSIAUy3Smj/Bkx1m34VboKO6/SJb2FvSCHWP/zqJ"
    "e99uSN9dqwawM9l4Fgv6fWqScRYd0DyusWzP0oqMwe65nfonFXBKF0VyUVt5Jpo5ZfOc1jg7Mh1ft9QOVTtO3SoVnY14u+/bAYhk"
    "ZJF0qz7Ki7Z9nB/q7MJhbTZ9nmgeXGJVLJSmsFOS/sok2aMDP0Edl17ktNko1hITpHqCOuzYJrJYQ9Gmey44DkCXDqgzvSfvc25B"
    "dwdAjQk+o3r2qNv5GnGYX5/Fg2oJnULU0egkvPhl6CMNc/YqxXbt7Pwbs7OD2FNOAOd6jW2akNo2se+yIaMQLYHGZ0Dx7ZNrHhgY"
    "tsAa5XLVhoshwbZ/FZLNeIEQmOP/ZZ9S44IOXKyBj1XL6xH34J5QLM5Zr+dTNRDqYP5w0qsWmjzMY//uN9F/98/2U3TrPeSWPN0h"
    "ASkXi/RSE72TVmPLOKcpUbIVYRx64Tj2rZdf7S+Of986+xnm97DWUcefooN+cVXrStIV8navXcdfkFv3dyyAWjLj2VPnmdpmkkFl"
    "91R7JvbL9aqyDzljrSarWK/K+GLeP4E5mxR382pt+xlzeoVdSE1j1X18PtT2IJfCPRhG66o27O1b1ATHYFptXYHMK7hnLCtXbWFh"
    "1afQQSlt1UlZV3pIxIhD9T5XSA3PPVjc76khuveWhId7qQGS+H/Ecsqqy5P5uCD+puU63wMIFyMNeiy0T3/w3fYQJhr89hTkDa2e"
    "JNl43rZaz3ud0tDqocgH6b22fB5udpGeQw97GL31OKkJShHhsINyfA1dKBmx3BY91ZOiOvTobFz0O/480+WwXIlDEHXUBMZtlhbT"
    "ynkeCIRGWqyFqwxscjC/rJaPVnHkg0ykW+7JMh9Ck6eLRtxNVjdK8EmDDpRB/gP6TrdPC8toIaJZ3FYSKJAyn3PEQ11+QiWrqHYt"
    "Tcpf8gnK4cMCuuf/g+jMUc0upyIDarguszVruEqdH6puPKF3d0o2yKcj1oOVNDTfMfSSyySXeBrqCNoYxvgRd0CN9yHsB/JAHEvL"
    "vSng2njRamuKkGqXlwi/IdZIdmKuioKT1lECB65m5vTLHe+wRvwNqfiMIi3mTpZfA02B+5VHGXZfZBM2qZJ9ZBIndiODg2tuCRPL"
    "DfOyQ+mJdfe2KezHLSvsah42abRMOdXCed4JXbbF/Bf6AlluniR3w1Fx+v+AYWkaD3vvLTfqbcHfdKsQ3dr4ADBbv+xyXjVhL3Fb"
    "8kx0xQHU+1gK0YZTsuqNWvhssX2PLrZ/ljbElsHsVGUbtZk5JyVnT8WQU7JipYsrLdjL012RDBdlhLXEjChZSVgdWqwBpz3tRhGm"
    "O+jvNPGo41rmYCsiQsNuUWcCPl2rj2w2CISf/hlekt0iDnNeLLQ7ihlU1hB3rq/9i5tN1CpsBJQ1HQULwnG2giGHqXBA1UgNLBTv"
    "bDbqnevrmnf6ACV0jumVu7B/BKbqa1iMqMdPFwClXJ+d7ItEXBBGx/1SU4zygrMgeuadCqPuJ/EL+/rBe2fqeuzC/UN9XIZbeBGk"
    "Nj44sbHdDqKGehFpKIaFFrK4FIacPbwDle3JE/W9lD4YUCroEAQy4WEJiPlO1rpnwzNtaAAXhXBXawY2qSU9C1HLjSLAXixHjVrv"
    "d0LdyE8STO6DLUUBivGpHWSlZNmFc3vfCRxNRIBey4pdtQnutKCszYO1Y2DNo9p0GNki8Cix1JmdsvCVCzYK/RlmRRoIVtIQU+oP"
    "mX1CD13ujVzOPjAMXt48dp7h8LiiV2HojJ3yU8yTSVQ6v7V8/jESev9wCf0WMvptZXHbl83i+HHbMPW3CUYSqaArA5tSbyMEN37j"
    "Q2T8HRk0bIaWdqoVISmU+CMqTa/NMh+RZCp1eKZna1V2+TRp5BD7wL+lCyNd4IO1YgREjc8mL/yPEAAakwqYRbAnW4B7fP7mHrkT"
    "Tqkt+cRVy+nURLGEWaXoj5aTbNs7h5mKQrIH8nkOcgXV0IeIKUz+2FWbUVYm56z1ZWWMIAsanUkDMGvbc530aAZhBuRaX5QwQqxS"
    "Ur49dQ46XOBnxp4uwoBhDIhaHXyxgAxds8mIjjkAK+gUi6lEr2Ya9PqqLX0yIPcej9yPE0QDdb5+2KbtZZmVdLv7tX8O/lvgsALH"
    "jxWBQw/Ep8sbAhMiV8yP+1yIs/R3Iaoc/05EFRmFZknlR+2f/XGPiKJLu72EEpb9oTpTHMkkqLUWTCqft3JJ2M7biCXh95/pKf1v"
    "qeTfUsn/j80Set7fWhARbZ9cBZTQl2UIDvpSxZalIRBti2DSFjydbxQAZIAY6QYwEbPx0DHVIwy2zLVMQyZifPlI/a9Y7LzInmlW"
    "lpPxhPMMrS4npaSrWebD4mI+KSETCXwNJHQc1IM8MOrGHKefZ/xer6aExxQCKqcSxMpQWJSfkmvQgE6CngRqEAeBW5ZzJnhgyBXC"
    "EMbECka20GU7BPz1cN+TuQC7SSWoQn+rCswzSY2wK8ugRAQlUPP5khJFDGLYYiKTaoEEpK8icQwcM8wZXWnPPx8d4s1HAK4ST87M"
    "CVzdhMjIOLVO51pyEMF3bHyu72nodxaIjEPaY3YWhr1F9ydw9JyPiGiENOcT3drr5qSs4vI8Z44fczKqI4beH1R2+VsKmHG5Ensu"
    "yXHqO1qmVN+iIbTiHkuf1zT+qIZ62IUGRir3uxdFL5bFTRON+SMT25HGBcxXalEQfU9NaiUj8wbhJjbPEmKmaoJMbN6lyAE8RBzJ"
    "a4L9LPVfQ4kjOTI3nnLBr2s572XBSI4lHboyHHo5ltzLh+VYMuG7HKYVEoRZejDoM0vU8CQh+i/14z798JJRgC5JNY4eI6Yu9YMe"
    "a0hJEZBsERXXUB1wiHlbOqlwoXHovCvb+FpmBnFYuqiKP69pQsM3BV5+w7RCaREIYS9pES6eIxlDuk+aoFesKL+/V1eXy+/9bQtF"
    "aCifUjwfRMfCJ8OKyZE2A8A/f7woK0DjQBgGKMkCoHtdEgTwePCt/QPfnDrAholaWcKRGRwpodPpxImLmKKGEwtEswoklhzqqpvu"
    "oxi7NbXYAZnNE6plXVYB/+QljjqmHbssFk3cdxuqgc4Fs9kRJzXlgmlbsq9mri+iIeMJpBnIZAoZajKehZqTTOYhUelYnrD9zGAy"
    "hTbODNr3Wh2j1635vAQHfbkDDTooNMtiTqesA84PsFicv0AJfMK0ft6XjEAhFS8rDeoxoX6/OcGz9/3ZAG02TLoLKU9VCWSkrQyM"
    "klaUiicRPw8eChKKq3L4aDxru09pQBi3OiUG333soDoRhJqxIQLWSqjfYNk9e8YcvOgD9G/rHt6616bpnjalflDfVwva2DuXuSXF"
    "IfF9INZKyQX1riCxnwX8mVpwC/wNuWEGyT9OxTn/xQneoOY4BFSnSnnunlWFShHU+qRMqldqeAvNDnw94ZlxjeyK14YsQf1uopPG"
    "VnLdP72enDVvJGorwKOqKST8xfYOOjnXEEAgZDUtqX/tLhMlO3S4Di+ZbPCXkEBb/uZDfpNynqHv9+w4qhhE1myo/zgt2nX/U3cQ"
    "ncJGTVx84ErpdK20hly2mnoEKyh22IaZRx7YxQTLwT1GnTYuJszD2Va2qtmuXyVjrycRx3t278LLlc0rKAlvhIkr8F5T5op47oqf"
    "16tbVLVKKV6fJqJF7QEkXtXWsp63nIbRzV2/JnGE5nPX686uL6n4vuQFDQkLRCriWHtJWaCHHIT+0SFnVkraG13y/8g3dc8+1RQJ"
    "LjTcfIgsE/EveYxCFwWfEYNIjgEBl2muZrEPEauHjTUdWPPJA/iwinFdahfmNGX3FnuxwIxJCQmIWc3QhWh+9mp96vbb5cXeJFqs"
    "fUpGg0YJ3k2K8JNNg/CCKc67BxP41265txMtK8kGlxc62yD/FUk3SDe25pFakuXPdAh82jGgR8S5REzLTLSML49IMr2AFeei+WRI"
    "bGkiWtZW9zAplQv8KZaqwKYrMEeXkpYepWa2xF/aT1jr5Br4SXcQzT5XQHuNdUsC2oNUePZ/ssufiOJhk2+Zl32CGH4+7ayK79TK"
    "GLWQRW/vQfSholvhWz//p9ln4uTRosI5Emfs9Lh4s57xatu9OeTYIBlUNZjeoyyWFxRfdoL31e/pepbJhSgHdgPvqFbg30tEiMN4"
    "OlDyPJ2pMRkex2RFbkegxoDSeSzz54OkKnezOP3dMhv6dwPKV9z6dnsx4AZ/5T7KN38boOXBDU2/tPyeatZ9QBrCfsupz1R6l3sr"
    "4EF1qV6ECdWlc3G5UP1vRrzM5Pl7FcnpKcby/8bouQe/E5e0DlWs9YQMkhEgH6R5PdAHueY98GOPnYEbX7yi0eGg3oHkIJVAfwrJ"
    "G5Am9yG0k/HINnvIX7WtebhNcnQ7Id36HgUmv9rjNzcfub3j/LBPfojMVcefHjZSO9Sr9bIe9UrH+O5NNYp/0Wjdl29+HJgkMOSi"
    "s0k/WLJSYwnxqm3DQ5KpGhe/PAoFAVuFehQymbBpUCIr0GSYEORO8heKJqFQEE1qi1iVO9WATKrCsZII1ce1U4xKXq5LdA47Kr0Z"
    "KU3yC1ONgjRY5hLvgmgataUjgIFDWyjCw9SEIx50DTpBMBV6jjk91HecOC2Lcsol2KjsVNNQX+YQXjk6POqNY9asy5kxPP+U/RTl"
    "9OoGpFkBW9ayW8OWFdBkLZf9Jrn3YdzrohVKCIoNnkJtpnYTfywp7dayn4rVOszJvkROXrlfMWS7BQ1tQX7GEEkYMrQFNZi6N8So"
    "Nzs11u6zmAb+03p2ni87k/I7NDWX9CwbZAHdptwPmwNOxNn2EH/hkEQT2rrUvt3hKYPRlLnTQmBBFX8ijBc6S4BEJLwyBG8clBC2"
    "RJcf86qZqOgnptigNFM7IoZ7QCRI+hLI8dOIsGY2J1382/WC8/HSr2CjaiF4TdUnW5aIPsqmu3JSUrhRmzccdQANZ0ACDi8ldypp"
    "wKWser+08zx5t1Z70kgobydLQUEMhAm3aSdIY43Qe9ET7Ysj2kGmlDedJgcxJEXdpYZJL3gojXYVciCBWJGqzHFpDVKIh5Nqy7xh"
    "vFTlgHmmxaY6wFQ4YWS6oIV67GGQaogb+mchrto6lCmeKubfEKzPA8FKnG6+KzFkNXFvRA2lpi49/mdWNY+bgt68F/6LX+g3Om05"
    "aJgCeUngmOabjGIXZ8VILUcE0paUQoyP/pJXeDHX6OSwMD8+lpn9CaRKgkcB78JkTotNRI22EHTVJMVzomNRApvlSM5Kb7PU7lY2"
    "HLv+HrMCH0Xf6KEyRF2qJ37Ww2dh1nXmi6YNqIm17n8yNM/02R5sXpXND0F7nD3CirRsyKRJixkLxXzAHHNOLN8Xpca92cIuKAMF"
    "HZGO89x6yWA4FdeZQec5fnWH7C4Deyzj9tqs6an9U9WnkoubECZsl02tA+5h4pDdgUBCNAA6W2+K9XSk+hyc9ErhUy8wHq5F2b79"
    "QHc3kSWHLOfTcdq2Z7atveoQaTDMVjQQLq8dLQXqv5+523wgnTv/3HUlJ8jNPM7fayRV8ffB3TdX/4TCp5gKoNvxdJ2cVQgq4GSn"
    "1aCrczoFdoIugVyp7nocWsZbwQ2bR5UojzaQ92vKvHI+K4q6B4/GVBjmJgey2ZP74vsDlQkl5/f8o63X6bpqSd+/23fuhnRrar+E"
    "K0GdH0z3xQCqK06oKF0sv1bLyWyWj57fZDt1KZ5YZAob1Jb8nqor/K5sTvwemhdVMX7Wdz/pe8x7Ntz67R4KOM1Ih/xZ94ld8MSd"
    "g4BftfoZZ4KsVc848SPfhiGkSUHb6pLi+tlWl7SVkmJovRh0bMsIouEubYSMCWDsCaaaAYyRaM4zRgPGxIygEbSAju3FjoUUQT5u"
    "rNeNH6kGMtaIGHt4EgVHviA3D04XjtSvgTeO2AWt9yfMjAimoU1AU9wU9IKYPCMAQQK5rIA+bMjg7WMc9kAcHIDDwfgGNKsG4GDh"
    "DbwF1YszNfCG09MeekXthUf6D/XZnvx7VJOl8TO4vW7n8qIucKAPMoub3U9y2KhZAx3bn+ibs3iVSNgkFVbPtiq8ovGjVNMKusIm"
    "XOQDuRZrIQOqXnMHlefgPqd6jSeCvtjW87jek0BepOSJLLgWi8fh6XzBop1e70+dXY9gyuyR6ZFR2NmZiVO+I1XQzn33sPTLVT3s"
    "1IQ5uj5PReJD5yyODVaFFO6I1RuI0VMRqjcRmToqkVByC7XB+5U9aZSEf2vgGSKzBeEGrCSZ75JRgWQwxCg0KW1JREWkxEkwHXvs"
    "F5dKPHQyqTtBsdgLk3sxyud7HNhqQjb0W601MaQSeMEWiWdVfXqMTbBFZclqPSY3kRS0clg4YTEfkMwvFpoauZXyqSxicivbWXLa"
    "7nWoQVSK/WWy/e8qyKqqu7IsfjaIs7j9URLtD/NG4/ixJ88qVcJHGuHt+4n/kivlVgRZTB0K1Kkbk6iE+gtJmXc+kxwQboZLtv92"
    "OUF9VOK95flfOf3D8/02wGnn7Ef/1x1KAfylp9EvvRrwS09jX3p10JdPPv0/+uyvP3j3HLt36k9ZnupwaZDutPF0pw1xf2MiIP1a"
    "FK5yzlCVhrM4FJhRXCozXq/dc8aY0K2T2lU5XgrCUl42uZfsK7R38AZJbuV8NMnmb03Whbe8bQ9UUfrofObK4+MlS+MDMStni8V0"
    "4oADlvms2OSRJKMt7NuYSq5LkhPtZSUzNpyrwcgt2xLMO0sxJyJUMQizjJszjRPBumeTlTqOBIAHFy3bPEMWPfbs/nlB3sfJtqJD"
    "VJyPFTN6s9uvTgH2PG3rs5PDfWrevDFeNMfdNNsGWZiDEZGO3vHxWiat1/mFWiaI2fxTtlzkyZtivbocSNwmxCZOukzJvV0ZwCa2"
    "YNGBveGO2ADrsOdGykTeLpB3gyQEt6g+p4uAVZmYd9F3gWQQDh835IkzbVUHROYtVuXXJz7tlnlFdV2vW/Midesjf7Oza6kj60An"
    "a48PPE6nMZ1NvD5jR/hYDyCpFZHDn5aKdpepCdvyTvG0yd3EnQReO+/gD0i4n3DIXMNp4Uxj/+OOmfmMDz02MsuPiI250rplsYh0"
    "otfXssfcxnxsMB2ErGXngMV2CNxWQzskPFqjbMUj4hhqkaxeM7iANN7JdPK12m8uVelt623ObrKdLVNgH3dcEtGEs72QHC15G4EJ"
    "maOaau3BZCv+DB3YzV2WdpLntJm5pm2K+8hWw0se77LNCwbxXevZAvZktZqRgUaenWE+FdZKnTpmZHyLzd/tRG2vlHOF3yIcCz6v"
    "5shObWb5MNeifg+rN9XcmE634e1j6R/VuC2FnGfcbEHIwCKOz6r9Abk1JOxdFaT6I1A4NI7bDmEnaX0jMeTnuyTfET2u3tMIhvMi"
    "W57n7NB21CB4wIq5SeXDvLLch7nBZdMe2dZ5p6c6ow7z0XoKjJoQPbTsoTTVQF0oLuhyRgvQaCs/rsvVG1LjDtNXSPrIaZ1EVJfl"
    "t4cjtV+GRuaHtWbkFS1KJ5PLfLH1L5Th790/QX96LH6xJosi5PLYThOWdpccgXd1L2P35U5uKBttnrAoTpL4JCqJq77SUlwLf/Ne"
    "WZOXsLTPlpVHtwjl29kHduEDu4qOkrNtsiKshKD3bw3o/VueYeo9rQDEdJTdjozLEOcjLn8jse9YTN+ve2xNLRhX/22zcrHF86xb"
    "xGT3rVEetqwy7ONXmNmJtjMm8zjeidbvjFYrGCV0D9OJlZyrveHqNrI+vY2JVwEfKXFwUocAoQmrFqUo+hRUT88rCRGX9XGMv2W2"
    "SHkx3YFm/HfYBWlJ8knL26+9YDzj7uRWG95z2YA1FKAFkB9k9psi2eXZskyj6AC1tOb5F2WDQD+g2BgS6oEa0v5Scw5BqtfH0Buc"
    "I85BGKBx1eY9UQ8LyoGYmxmHKXADneR7nC1n5CAVVK5HHY7a4ND/+aeAERrd0nbpXTi1jJi4YAphLKfHEaNhvy45HB1RaGuh8xdl"
    "6qRTsi5nNHNDhcI0wUHUUNIyIglx6nlRQ47xTWT0oJkSLOTECRlBw5MvAhgHdccdHy8yRK47TYtr+kbNAfV9VshoFHDgRi17vknu"
    "u9+7TY63zjq5tsFi911gsvtuj83uu48y2hXzH1alXsYtNcDTuJrLJCvYlex5Vcv2IMDMLdOL6BPpq8Q56sJoDvLTktfUHmHeC36U"
    "R/VrIQDtFH7PIYK3gwwK0iBg0GqqL5dPdwuOs2BiGTi61JWevQKXl3wlqlBbM+XzpWSwbk1rknqpVgHU7w9lpdJ4ylS7W+0EMT/i"
    "n++xKkvYLV7Bp+HTNEgJeM5RdL8GLw4uadTqhgEC2m5lw2TcF73k707rWVxVC/HbbHjZwtS6qptagXzFf2mzTSyHsF22GgR1xbbj"
    "SyXjUi4kcw4+c04/v67moKfk1RUxrBpgjNrSB8hiEBeCsLE9cVYVLyljDraToTWtBou03IBPifW0Z8bDMEBE8l8yvjUMXVXFeedG"
    "4W+4J9huM95wd+aESK7X2XJFOtadCKWIHBY2lpQqqs+VlO04JomGgfINwrJMm/qVmBc67nqm2p3kezoSYOgpQ2K1Crkah1tQVAfJ"
    "Bv2Hbvv9DuikMfgsqot1iqdd3KX6jbx2DTjNh2nlhd7ZLXCaegEzeL3h+4KXjn1Jtbw6p/bnfDW9L75D6aliOorAPYHMRGYVIrRn"
    "bKjbrdakBzVeoG+YJtFRc5jgHmlvYNtOj+7XlfmLb8RGrpi/ghgR7znTPd2vY51O+aGeVBGfnvatdomnEjEEV39Lpor6mxbBU3ec"
    "KfqTRhlMHmo7afG4Og8Tgzndkpp79x6lEdR0hVGlQoGCb99j4epZcoqW98/o5+nx2Zmxzzu3u3K759ye9dtKhcE+15bx4LyWLlEZ"
    "kz7fhdEBpqIP6T4GFJsXLFTeXE2iilYQm3SwUZGhTaCIKLW0oEbLehQJrAdPohLlXWrFODdS2+dHqRalGRFnk9FoCg90rpGjLMKC"
    "q9q1eE9WaURvPOcQYygxGmViTbHfWQtqDUwlKjMgUvOVE2qPh8yBzt5MhrOsI1wtmqThFcMQrPkX874pwJ5kvbioJ7JdXKyLhWtD"
    "bC+75FdsZFeMW59V5a0TZcTO0D8Qs9xwW89bMdzxvZMaDkSqz5rIfmr7ADNR9bjT96el2rM1i1bZPYvV/xC2rP2MWfFY+RCjcroG"
    "HVVXrf41hboNqIvXEGgIZUg37tsb6hpcyurSDT1m372pf/+ILCXOTf3W/aa37jtvndX1gbiBaUKy90tpdYRQVDNWoF5Qt2QkjAf4"
    "vR6bGPtVdEST6NUPNXQ8uvSDF03U9/eK+S692q9v6UAxwjfX5UniVu3juBHC31VpPHwm91w21pYEl3f17dD8pQ7axwlBUEnWfsrx"
    "u67WGaWpDJDA8b1Ib0bug9F9KRI4Nec0q91GqMTypTGavqxjCnlpLJov6yyatAnFGDleInD65T7TJZlChxpnQXbZYcwwG1pGrZF2"
    "a2EVe+y1lcjQPbbSej/2nNLZSjdv9kXL0HNP4R4ii2tkyrG9MsRZOKaQ1Hf6WpsnWm1LSJutSVEb0idajsQ0ZAt0Fr7+YY+iD5xc"
    "TsMR/jHOJPGYUiz3vIK00Ak2VzmiX7QfcVSsEscB6JZFzk9t5WMDo2PrA/7Dc+MFNpXA1/T7xOLdwsnz4TNYTWJ2Ejxpvu2ZSnwr"
    "B3bcumX062S+8xdRdOHgsd//SrnjoADULPyTEt9hu2aW95bYOG7gD76nHQHwQk+zBdOpX4KoQP3F3nl6YKALG64ZmSov0PPQh2bI"
    "ykoBV6xxiCZ76Xy7Le6GO4Ev4IgSuHI9LuDnp2XDKN6C/r1Hdnj2l5NXnPDfOYey3XFsN9/++Muvv4X5TLXHHQuQYzydpLmOlqUL"
    "mmdLipNrZerVoZqZRDGv+kT1XnaRQVPTCJ9spd0glwWSx2aSMPeOgw0SW0HLA11cUFsouI1sYTqzuGror1RqtqTtYigslYARKI1W"
    "aYYZM52Rg8Q6UHhQ5kQ3oWp2rmox07y4DDMYu11Ple4kPzMkiT5mAGSuUYvhHqz/WYsFkbhkZhhX+SLiz3HNbL5Xh27PKNnRmIdd"
    "F6WzHaEcrcei8jW6bCqerYHVR02tCMpg9VuNtsAOLF40B2BlNl8sap6ybxZIrOSSLdMSzlaryTD/AUmyAZdS0mv+fGXOIvfVSMIi"
    "v+T3gjp/K/z/xDnEj7wlQ9ZbNfhv1dykG8UYcbaztxJlykQ2qjvezvoe5tCw+79ZuIT4GYz8XybnbNnP8A9+wdr2FZPq+AXQ6P/1"
    "t0tCBbaT62B7phh73Dx1ekSV1qEeaSfu1Z5cPWsn212FvtrupeKFnSB4GSrqyt1O19AJEY++uCR7DuUFuObfPbW/Usmn6im11aOp"
    "9/EEt7CdyOWec7l3pl6iFsgYtrY7elb9g4RNzkEgboStESuDvi6Gwz/FWP9My6RhaBfNV/UnmkbR0EV5uqJ9P4MUpv6m6Og/eeHR"
    "9EzqlxvPIiAijZOmKiyML6d+C4bzlW7BD/PVcf/5cpntzEnar7bo9uceabIecEV9Ux1z6pA+c89d84kpR5LYVyjoO5niW/zuGQJI"
    "pBgX2ML1yKJNwtOmNFgtxpPpFA/iTgh3/5zNVdU5pW+pet+/T5HottFSY5At/8kLtvvYKcRFsfLPjaaBxNI3v2CAYLkomA2IhVWf"
    "kzJiWGi+pfHQva7//nnpQrHE8+m6AjR9HyGH2smbdpJdKtngMthj+LG/Mr7oD6Rtuc5R1ZY3tGJ/0z7VloNDCl2p9LQLftLuz7+i"
    "Ey55y/iN/4bHE5fPncvnl7RlhDvAvgF6f8f3bPJYwcFsB+v/Y+9dl9s6snTB/3oKSBEnClsCaYKSXWXQkkK2fIuibU1RVW0Pg8HG"
    "jSRE3IgN8NI6ipinmd8n5hH6UeZJJr9vrbzu3AAoy9XdZ9oRVSL2zp33XLmu36pKnJrUDhyqGPyomOPKHQKvvu1+cR1jPrVZAt2p"
    "DLneZ/WNHIO4YztK19LXvETsXSAXQTb8ZDDiNc9YyXY2a/nlkLZvkHBTuPDIIiknT4rFLALDO/Lv191+F54R9tk6x7SjadRfaSzu"
    "dU0Q8dFUzOBHc24q87OtP5P8fVxIJp2AY7gi0mkscaPtQerW9rPLuzNuFDfxwEhRcdN4eILTgQ92dHdyw54kqEhEQxsNzGFV3ls4"
    "nphTbAm71rsL2bbRstLBac9OT384GjebbY51gO70yiIF4FBXdAJ2gOR+N551l188E6I77VWc83rDuxk9BfKBQ4jfLs1pujQzWhqi"
    "f1nnjAfCDMp6eZJBO3SyEjixw/WIQsel4adwDMo+SdLc0aRqxaVVHxF3TyfGJbUAs9UvuDsc/l9d22bCjsN8MjK5vNd4cvEz176t"
    "3CyHzGSdR7gaYGS2HTkgMkyuRwF/uhvzpnEDSsAnHl6h6Yaicf6XuJIxFA7y0v7h4v3N/mLAv4jp3OZPM/sZAk1H/qJQNrSsqfPB"
    "osuAGNS/tBv/pnuXbLjLqVpaiNNRG6ZiN1+w8Vm/3/nclBHIXhMNRwXszVxOMDtfNQgYIS3z0YF0J3GXpIp9iuXJLw76dvP18ExA"
    "b80U37w6Ww4Xaw+RnqHLqfbKf+/WSh+1pGtFbVWma2TAUN+0Z+uzXfDV8UmuNpdOwxqhadNV3cTLRtN8RE4WMoPk9koKNd83bjsN"
    "ksxW464jJLrVWEKSNz8XWNxWw43H9mR3d7fpKsYxff+haHwA49IUhmNDYgsBk/Ib0ZpkrZagXjmgMnSyrUXi7I7Ez9PWYkTUIF5Y"
    "97HTChgxWCh77P8C3PPVlJ76VCX2ZoM76y+jiKtekt9xeeYMXTTXU458YxDP7aq+CJa1GYi3P0PJ8PIlQsjBY3DSp5Y5M/eg3WQk"
    "jp+zRAbvokv8EfPhV88V2tV+hypcDxBYktbAG1h7SwAXU5dCVDcfTWdcq0e1gNNKvL5hEoHm5dSzlTGx5QnuN0Oi5qmXEK9mFksT"
    "fFSIp1moqaBaKADnhNEmuHXwyowevXQjs0E3Ss4teawfqdJQaneSj2yQSuwBIDsli6H8Qx2uPe3YSzSxwZT9X+d2l3nP3eh/3nil"
    "c64ocI+yrk8DGutLs2cGzk7fN5X2MyHMqYEeFnqd6dHBWud6KaZsik8mgcowjGd6o7kjI2YNVSJyE2w6P3Pph/cBQIviBkARVn5H"
    "ONnWBeCHGh+A0Pb/wybj/yc0+p8UdQZ3WczA5I5RB/Z2/vTG9h/y1vYP6Wk5Uqwo/bf8qavoUYrIsh4/CjlDnfoh3NmreGejHcNI"
    "lgdoCJqSA8c9osXCtlvq8xgGZnUiKNepYdGnqeHgA18AM5BvUB2g4t070zs87EcPq7cBsOypEX2FWjqoibJQ3/zdx98Ko40edWSa"
    "okbMhurIeHZ4dlt6mbXknvmQ0nVJnvPM5s4RQS4VnN350Hw66OQ6Wtu017pexM7pD/EGlLPm3dLr6SW2QUL5cP5SrOuFeX2gYhtY"
    "g0FjSLdFjZF06uzyYgYte1F/QTaDmTED91Fyu3std8EWMhlhNofhzhetcFYliPgLKe5nB+1z5JvmKEIlNUtMGvhCb/9Egvqm8Ilo"
    "RJkNgesnuko4WdTTr8hosU0/3HbnZrLJXN2WiuoWy5TYJjbVfU/kyvzpDj1hRoNMFADc31+5XkNhd/Agi2FpSr5sKJDlsVeHnFhI"
    "y6OpQ7P0pykAsmw5s5D9LTyghblsdO5de1xBdEk6ZTXUPHWCac5CEountNaeF9FXkfkkLh5JvdamAor5Kr6+zG4wzbkNkAm79qRg"
    "v2h8fRf5fMdmVzoOwyQmoV7Au+whvtbQvN7YTLOvyj07UIOlBOIOzFx3z2fT7hhUpaSpz9CJ8wuWtUZYsTzGOENqkUUVYtl1Jl22"
    "bEZXDhdL1wyBCpyBNwoH10ZAxhCuZl7STjvNW2El97c618OyCdutg8gFOO5dxn4sHt29YWmomRpwrZHRWlx1QCjZeZBoDzSOvPyT"
    "rdaMDjU5WqEGxvICTqpB9MAOjdC+OkSTIZw9Eql6IrDASJ173RUBlBZ1BKN1g1U1TZiyxGxlh3bU2JtYeZcKAWLrh+RZBlIgMYXz"
    "pl5rmNYZ08TugXRoN5BZMl+bmzJdLwodZmYheGgQ3kht8DJn4plMGNqF4gNEcfQOe4B7EdH35pwtx0MO1AV2FLsx4u3K7EFzivb2"
    "v9hp7++024U5M5wsONtMhvBjsJ4LFoR20r0cwswb5pKHC46hsPbLRwyY/PYf3/5t4+4UYTyt7Hy4LN38yXh3Gt0xgQt0zXFPTEcW"
    "UqxxYwRzgjZgvAGB+FfVav+rxjiykhnX39mqaSKXOIOFPR1KTsLl5x5sduFNcDZc8Mwu7KEQn4KOpREr2G+cGxORdEPi0AfnZPqB"
    "ENbhZL68s6EQ3KLQGeNfmRq4bHg+pDcDBNpwGZ2/0SJya3Le/ToGcCMZI3lCkA2B792Bdp9aShoxyGlZ0sjT7qmuwim7d8oVOJWo"
    "pTUf48ibb+UbQvSsbdtGvpXDn2MMgPGsXB7lXbdUepqVv5wxreyhqE8PvZnzJU0xh+IQ1FF/oMPYHwg23AxUwbo6l5vqTJD0nbiO"
    "rSOqRP71VeOZ/BVL7Wo1OKzhe9LO9qduggLz7PQwMjd/IgssXOXRXsbaXGNvZj8CY/ORNzYfJcZmb24+ypqbj46lMmtrPhLT3VEV"
    "Wu2TjdV0habmo5ypOWjnUEZ8KN+ZP6ze+iG3NOXcw6KQDU4fv8OWTIGMSIzJ5tdJZS/C2eCH6ADkgPQbOy8kmgUjsjdTCOj98QZw"
    "doB9jp0oWmJRLbYI4KxxqKjULM9bcYwmVACVWYE64Wgjkt8hZkJayecKqxpuzblvHhY1csU60+y9jLM2bjuyz0IrIp0NzLMYJ6fI"
    "/G5FkkGiE3MevV7Xf6SUNlexPQZHe3VW3kaloub7xptOw5dp0Yiw54wIezQi0ILwSHzCEPc3nSm4Z0uo3odCMpzWmwlywedEBl8t"
    "fzbMXubiwKVEXVAIrkw9AngBSfQmHphyF4P1ca505MCI6RZyKh3vmBciBrn40+5EuFvn63e2WrAFQjXtgIshoBHPYsv708WVSRAY"
    "eDrTJagyhXlKZA7HzTrki9kyGudsETI7RiIC5FICLnFzMTKsm7CRU89LVnElTOUpMtpZd/F6BiS96G4G1/sDCM2a6xllDofT17GH"
    "AJ7+5P3L8PPIuZj5l+34ZeQ94Lf6bHnEyLksA+TI6Lw7rSEYW5CMWkKhicBYO32mcXDkFw7tFd+/bHhj7UKOy7xoBUimcnDmBRgK"
    "tDE/KXKqkEX/dYTMZHGHxSmove/cJUyr89eR7RWfVoGZvAsFSh93xYqieQG7Ynjhr5M6MDozwOPxDJqIE2LSceiBVzd8XsYzYQHm"
    "5sK5MPfnvM5IIaRzvo5kVjxaKgRzje3iqOKA06rkeTvaLs3bUWiVyuaPmy5f1203oWbL2XJzdNDchwfNa+OD5j5AaL42QqgaIuSd"
    "unxWbOyVx/j/TRE8jBNiPjngsUoM0V4tnlIUKxRDO20FsmTmqxruW+HlNkUTkccjJ/raxVrwx1pErTSeSBxvyuWhQveaP/9as5ge"
    "tfGSJwSNCbN1abrCL2mW0iouD1zF44NMFNNDeWu6KV9YxaWZneqa4wbU68ID8uBOTvUWYvu2ai+nNsqlGqfHP4cm6eEaE+vMrvqe"
    "P5VMi27OS6Cmq9b06ONVcMFN6pVKiSrukbSv+hWrsQpz8ehFHt12AbCGuW2NlD4YnnVX4yUzqHcl3h6TCQx00SmcQVUimjVVOWTD"
    "vwVsQpuMdGn0DcrFesvlptPibzgC1dceEnTdLt/U4R8wulwWSbRnjclwuVDehLwKS026d9Xqeqa/ktKPM2k4gSJ7BqdHk3l4O/2l"
    "FVw/jgv4rNHc89dWUdTkox7AJf34Y7mEk3ylU1a6M7gW2m37ZKq6FqJvn9R8f2E2/2HMAZlHb24zOT2EQjiIiXyi7Niz6DlnMGvC"
    "DxQTdA2g1flJQ72lLhmIim9rPqI//7i7/PU35e9l4pbLFr3+7cwtl5ngegniWOYz/iU0bkbZCBk9YGyin/Ln/MG/Pz9ZBwdwextf"
    "wxJCYHo3Mz2bXqtLp72VefFkbuUmIw78V+3gq4OaUOzfG8waWKqgbQjun1akYxid1PXg4RgN+Yi2J0mCrM0tz8eeJ60f6cM5G5qP"
    "MUcgJVeegToPxHu42Sgy4bqmeRzcHSq/Nlyi7sM3two6NqorkcXvzcefE2VpRDQhnLdNGUx8zpbpL/AdtHgqgBcHDUO3wRapL6LS"
    "hCwvwRoCK/C+WIH3nWdL/QxK7C2l+zXSfkbObzhhLCi4u7srC2B+Aqq9qELXi6jmv+Eq5MhvprtVNkS4kPvtWN2rh36vspaM45Ap"
    "g4iwQ2zU59yocKaobFRo1PBaqrFqpi0nNTeNrOik1iDtOqfcl58AH4Ugz6kcJhTseHQ+6o3D5+unZ8kogWUZfNBi4MZSseV8oMZS"
    "seXiYIyKd4BEZbwOwzJeW4Aj53DvSu/86koExR2S1FPvtJUSc9HB2HyPhx2ZohZVRlQWcY4NX/X9YjSoye3YyGuwilpdlNNCOSVU"
    "oIOq6EP65B7Bw4Jje9RyvdwCkOjDBgVVyOzLbnqDjXZik00fFZWQ7EiY3T4U441IrkeT6KG4UfLFVfziibzIhG1MauI2JnHcxuSY"
    "OvfBVVL8SouLG7H52dafSZiHc1c+ivyVrXpSHJZvE0flYJ3dIqf+ytZZGX7Jtx/hj6zxJ5NMAMokjkDhs6tMuatKpAq9XY6aj9TO"
    "9QjgWIMJp+/DBl8XG8pyFawDOBh00TBqWNymm+aJsjfu5XahLc3IPh+judqMCv3Roj8eWu9ra4+Nwdi1OlGZVp0Nzg0xnGakG6vJ"
    "2qTIcgozmTqCjc8TldYajRY9Il7RLfnIHPMSDvH9cW1Sv0+vBQo0PLBnXG+h6vGanlpFj9fzfAo1D7U8/2WUPCl7nWv+sBQUT8dz"
    "awZKLL4gQvTHLGEYT1Lc6/VZljWyEQv5kqv4Gf9OUEE/ZEgrOIvDdY7euC5/GFZTPgXff9OdDvKJRaXQmzeUuJT0v9FA1PdBzKPn"
    "md688WrVQsydh+TycYDP4Lhe+EblEj9MlNCpltwxUOfCQJHvP1YX4Ie+stG0P14NhmIBrbaxpgVXOK8vNmMKVPGVPPOEAgwybGju"
    "OuesREJosWRie0hE5TzKQ+Jys2Mmbzws1WVHPbhgcCL1KdekQO8L7KWFEH/7L7+oDinAsoBXiCapUOTuAMMiUtB4BG14m6ifyXh0"
    "Kdo12r3Koo7XFF8HmjIiNnNa5TOnFUZTbStvTama4N++fVeJAM7EC7w1ZGlH4/GISmSeWAXn4CriU/tvlSP1Xq3wMhey3/TcjzJL"
    "zrn+EHD4X0mYSk5dSuZwNtcp98sqCKXcPwPkLVdHWV1i3UXV+tJtRe3hDkqTXW6oI5c2NhsPWAC+UXndq8XtWC19Npgavz5Ctcyj"
    "NEcbLWeYw8DXJZhR+J/Gk8iIIjOLASE7/BhxUkglfVUP1+YAtg2BxFWEDfuypewibElgt4QXsyx/MOvky4IP1zBnnp4dhh7NRxoh"
    "pcrcjcFDNhNQ4FKoSdYDLqrqZ5njbd7QN8ivjHSuElvNkg4u9KFTAoRuAHYgS+tFyokxf3ekoQ+bhpX1DI28QlOP0Bb3b3dZrSv2"
    "zdwJoHCQUufa8KZmWUOCJwzmgxxYdLdxNjqTCO6uRGgD4APui2ErLYT7MRlP7C0TaO0XK/heT2YgpIMkBryjUQeL1Xi42HHOpg4C"
    "KXJSOGeUym6OvTWse/lvG7AeQj+56WBbW7ZujVjlrM5GEjgW+CFtjCA7+v0RZGV/34ePTdeFj/X3cWV89Ty4E3Y4i1BbyssXz/31"
    "8MS+84ERphBYoq0iyDGp1AWZfpkPa0mRHsLVUpX7TYS51MgV3X5/vRF4PAtC/KCUq0v9FysYTBclXEkTwVU5pDRERMNxXmCONrH8"
    "/V6MeNlnOPa/ISIteePqlQI5Iwh0DGYaBFCul9X3PJwULFKySAvpcYJJq7MRYe4nog/MV0s6PSTXgf02Wwzp6Tc8VsdFcZmaiANa"
    "DzOqZejclavRFjCHZjwrZPFcxevKvzArW8jq5st/yLFnIwoHu3vtKI81Q4lMVTvog5FNuzf1WyzcM5jZCfeLmevqdqFJm+sLg/b1"
    "GhDlsFKZt9UE1m3WPYkTUppXZm/Ajw+jeRwczZ5KIYgQ7F3TBH4tKSmlF2UvB55sRuu2SQkxFIUfZzZfbkJLJm7YPFVm/5uRoClR"
    "p9clkLoZTbO2Py+2o72dpwf4w5Ax/mFdLVE97mHTmBGm900jpjphaPBKjou+ShtAyXK2WDabQGsl9UFg2V2loBmxmy7z0TE+tOk7"
    "XlR3eVb4RcAunTiDVTXVooMZGlFYxF4UDMVLI0CbBesw5+gG4bk/FOfe3xckzbjfDMdTkREDu77kku3dkde2tvdOHZsT5XT0vnih"
    "X4XCzzuoRLNKIfsyGQ2E1cnAxn/2masm4O4ljLE3WwwgYZ7NxmN6MA6VOSph6B0uctLej0zWN5pe7ze7ZtoM6Zhf/ByAtlk1bkV9"
    "+0fwFJu4invxFc6IPKkDuDKnZLINtFW+3jMEUpvpM/Mj0H+30LjqA6L/3YEzMdPJGTy71uLttHg7Ld7ODtsRSVPTDvAChX8JOZsz"
    "RF1bS7614LvyO403Xj6rnTOcsmx4fWTqkFsyx9yYnSfIDxQmZf/xgZMmX6oe3vNvHcs4Nd2zrPsccl5uWbnj/3zd9lHx+zkoYhjI"
    "SEEILVSR9s88+pgJjhAMStPVMg9dcG/wgvo8gQmhEzfjde5fQvXow1zGrmA+XFHpmsh3Yh4I6GaDktIwo/4voXU4Ylb6hD6bVXXP"
    "rFrRJaMYcb1lWqnELWjqkbkg4sBLi5YAR9oM1pg07EETvPSLKK57AjVIZcRpwFi07kowSgDXcLQFXMPRfw64BjfJW8E1HG2Ga6hH"
    "O8ghCiD/mLekwShFtcSrNeoIilMZ1Aeb1X42OdxCZo6AITaAObBO8YCxUeYtpALH0/PwaeQR85Hx82YeXNg8wR3yAA7r9TVEX7JR"
    "qRJu6qAVLFqSixwqtv82Aij2Aaw7XomdADclcQ+wFpYC3rAYuGjeHSpGpanQwngdZHp3mlGyXbEvJyYXrjFckRPFrj8+hKwiYX0M"
    "LuRSHfolgltuoh8NLx0YgDvEryHOEQO6pIZQneYmCklLg/3b4qbpNIJuTcxuDHvFPzXwMexbK2rspNigsFyj4XWNW3chnZrDWj1G"
    "6LSTc9h5OPdZBjOOgurFcBj53x9KIMShOBcchgx/HAcXyCJO53mILyyPE+mp+aalR5iHKZI2gkW6IVbAsqt2kjBTum6mjTQn5CgO"
    "rYc3pzYl8bKcGvlXs/EyE+tcjIqaSFNJ2hJm664vt5M0kW6ZKjroPUOCq9gRGQEsrBP8yKmZ6FPyI6eWczgFP3Kq/MipHnuw7x/5"
    "qaO+B3XUIXsS/OQX949vzsE8/mFYJsrdjTSqzZOf8fBs6aPHrMVoMWTiSSZkVKSIVaKNZ/IAaNL1bNxYlBy4NayQMKDjIvuo74fl"
    "kcxisc5kHMx1ngli16pKlaCikWXYXT2xqPhcREVUlMtsqwSLr7fxV0TBkDbhN3g+iPCBigJc4H6m4xYC9hlF00iT4jK/O5XJseXk"
    "RgEnFzJyo4CRGwkjNyIjlyhVqhPGbksenN4z0xHd6O/Yo3eOAXxnGUCdz3c6n+QBOek4yO/krsMcWPkGw3fTncgkjv/dDzjvkOfd"
    "F573oMLboq+ropZL5dqEXCp75LlU18HrsIPkUpMuhtO15+crKxHaNkZ7xUZN+oxBEccjXHXl8qn+XVHTuYncy+rQ9cTVeeG7+X26"
    "JiVcON9Pdb4fbMr/Zuf//YO6zGrq48PFma53GA+O6bVsq9GgCMaW9/eW7+610ph1v9Qcbn3qtk3Zy9C69rGo0GW0lOZbM5TZi0er"
    "4n4CeooZA1eEm+F06UkxiLnDTiGGZbd/qcE+D5KQqPOLYemDnyTh4EfT54Qd8QyR7bvcBU6FGiI2eWQbhXaRH5Pu4jLrmAJfAvFq"
    "Wo6s3u7TgINWrwLTgiUsy1FC/pb+PsnvbFpNaLRr13j3baMarSpDc3ca8ed6IweZ7Y1L8mdvBLcM9maUc1zvyUB9e5LoA89zGlNV"
    "lvbqtaVI+8EJNtXc3gGKeRb+XLfTFReNkpH4v+z4LZ7mCttxeYHHCCZM3Qa608ANxuxy4ARZB5mDGNQKG28JaVs2YFyT1/AzxlB9"
    "sfBZkagZNoDGCWgapZKLSZ7NuZivZ3Iy+JQ2X95Kd0c1L57hUud1pI7mKKjt3zJd1956BX9MBz5mL9veyn6ON7Q+87u6PsWf7XIR"
    "dv46t7vN0JWXhlu2LayALkHCjYt5q/Hl5yo6/hlqYtcEl7Vyw37YAg7wzR8EBPjmD4EAFByNeuS+zbCA62Gl4rIibAvcHzUgFgXk"
    "j4UZzEZmTGiipu9YDiRiSZcC3jy1qTQmu9bV1eYgkWi5hw8nuxrckr8sPL6OphIypG1oNntNaiL8p3A8hlJMds1WmOxenWQXWPqU"
    "Nhb0J5ONYDY9nc5OeR2f0lmfKwiB2vx7d0p9Sipz3+fTrMxNW1KmRtUgTJczV5Us/2hxuuSZb37EV9kuVDf/hzixjBQwF+li2L2s"
    "g6b88CATrGQWsgQFrIScdMDNKciiD45QR93p7OZBgoJRBpJlUj+JsjpaE0Iqp9Neh38VMRYEQgg12HB+AR5CqL8eneQiOlWwNffy"
    "G4ZZzEWlmnaXWVelu1YBC58FUXUGwUTqdmzeqbfxHbR3f7lXBrAAvgqzxOOanC45uBbcinmCOQLlFFEgHcFi2G++B8k+HyKmjGj6"
    "shk/8yE+hx2bX4iEW5prCYpWx4Fpmbe3nYad3qVPq9kCJ9+x3JSnjesRtQiXlRutZib7+LFEAFw6Jlaq6kXcUHqjPbSJRf1dhEfy"
    "d6sByC95QvCvD/EUZDKM6lQMCaInYFE6HXLmLEKfYePWAuRtyouKmeFFPlS4PmFfk2fkrPWhkc0xE7YEgQMbNsBTnhKcwS6eqMNc"
    "jrTLE4LEPQgToqqXILbHq/FYj/LfR9PlXwT1jsPUsptOgK1Fbgy75TLf2o/M96w/+71okZdWiyx5U2H+QJaysPMOKbOm88r63GNs"
    "Nf3TPZ/2S3Pn8h/pevtAwdC0Z+6pT+P6DS8QrxB1WFnn5rpsNIH2TfdeoJ5D9ncgpGXRETixIPtnhH0KGaareUkhpf/y87e0DLca"
    "ah0XAFczl03J6UoZ/UFsV3cezNaqZt2XnVe1Qp1W4u7KYZgutRRQ8y6BTMOQAdqqA+/qiyHdlq0PkbooBdlgJ43mDRyLyovhwOx6"
    "p/m1yWMt+BmlMcTzocely4lF36cHHqyM6R+SXKbSO2vK06yqR4Kg6hZBRmUG5BLMMgOpMzMimt8C9Fo42GBpmIw6WB0zDkyFy8gb"
    "hFgYInkXaMBtwwJquxR1uyagdYlQIXUidsdN3M1M+1IWu43fXMpayXQjG4qaeQkPGImxU/FeNTlO6bOpLoYikjrxjfg+ZvuY5bX4"
    "vnvPOiIlx2Eh6OsMjmawPGkD0j5Qav3wMZZfvvvOBjbx/uD06YlBpBRoXMz+dOGfMTX742/Iv2NRakSPsjbJa1j1cwdu8z6XPvW/"
    "s6duzJ6KRV5LZvOXSEhkTRXB/aG3AfStjr5iFYXNeklTRJKxUihLFY5WTCaD+nsiSbp7lFg1Q6dzzWUgAdde/bftGJNEkjLkNWkd"
    "ya9607XykmK9nqkSsgpQmkQU324RTnyX0VJapLFExZgGDx+54OGjuuDhIxc8fJQLHqa1No0bRpgwPAsXR+vgCbYLEf694cFeR1qL"
    "sXNScfgi4g2XeOxAObhFRfipEdM54bVqVvPypLCLMsrJkaDLuCI1dnDpNd+dAFveK8UJUiHkvniQ60iuqzIM9sZmN41fes4nyapg"
    "DZvnULFWjuP09yfthbeUdGCskCfSGFXZwomFPbG3muMwJHBCKIa5oOTjFqydFwmd+HEe+TTHL89WoM3eRz6F2I6pbivyn7cW2R/n"
    "3usXXrxz7/NLH16SgR/n3tdXCrXjQrl8txacjx0wrNcCCLSlubuhLzD0AOnlVobrm/aBWLdo/MXU/ReN3u+NZ31nOVHiP4Z29i9m"
    "Fm4imIQbOOaPL+nu/fVaZcGdrDKO6IX5J6Iht/KOtmjzTw6wnCfTHswYp/WhW/71KXq5EaJjzK8JuHNIBiHUXNRUdPl1THnvdAJw"
    "2ybmoVt9dVBlJ8xkiQPq1wnm7MM5zdfR3mne5q0nd4nBBAKkqZeAQ19jQaLrXTflLfdspUL1gMnUmk6AuKv7fTtPNu482Lniq+63"
    "7zzZv3O3gddmOz5MgNxjL3a4nM4LZhtKvNgD//Y/f16xKcJ37qy7yAgGfr28iSyMPlZO2Wv57CxfzwyTbeiC1ShYzveV0mTh+n1g"
    "t6RpUMmL0lEnFBJ8KkBb0WQ0GIzjL1pBthkGZTPjCrNM2tBwD1Mgco5nyFtMMTk91xARZDHBN87cWg4FfbqLZJkTQQ4IG7I1gaCI"
    "WexmYaoz4si/5Dtl7q0wx4i/riw6JDJqzY3cN6Ajpo+fFXljMNutFU3+3IGnUN+IIOapzmDzh+5ibnh+a9r2MqmbyUAMlQkV5M3F"
    "sL/sTs9X424oytTIMIj8NCupxm+cctb0nTk/Qe5k0Y2ulVhsRbXiytobKSDSX9+PSvvA31/O6t8jf8nofJpPfP8p6Xst3yVcVz11"
    "Bs80jg0sNMKD8ROlHhg2n9zdyR0OYk2Ekg30v+nJPjXXjznjTxpNR/P5/H8vwn8VB+duRdaTQV5RevdiDWJOuOdsZPSVeGlhl1Xd"
    "vey/mExDtM360IaU7MXAK01rqm425xvX4qi0D1iXUT7VwzuGQny0/1xVFnpnBQA6x02J+Se9UA+4NULK+J0/HO8yQsm7dR9DejYV"
    "ZGyQpRVkrRBehrJ56fN24IiUJ76Uw1HEetqFkeVDINT4HfQMYu/KYNvFzPpgxqj3SmymOqG52queaNZidJs6eCZxWaY76oPAmjJi"
    "qumCCwDKTSQLWMfEkEUYvzsICH/ORXe7jffHbb3azecG/a4I9iI69k4M0Fd1PkqYcV3sd7rYm7AM/dnFxweJ6dNeyN8vYMmXTB9Q"
    "V0umO4BmhNko4mx9Zq8STEdAoQJWhzGsQzMeev60zBeonOZDr+VGUryvRaPZFUcey6vYalLfISjACd0h2bjYFan4FlYksAvgZUqz"
    "NubX543Jg8B7btfwhSJwjUr5ToB/iOSDlsnaWRSnr395+wNxSiRLh8IBqSq+0RSMl6ef+yibJZxOXv38ujGG9t1qz622WcMQJOjH"
    "8VTdnuG6WOZLxOv0FvzUunOX7LY4Du02fpmO7xql4Sgt9IxkqHbdmnnu7k+EL0d+FKzeyK7q7Oys5a0GpoREIU87BMIyLTszSHeJ"
    "5CJTXRpd+dKwYKOlDqGI9OReq815fbsYTSKNLOFrLiaO7/KlMmk+XMqFquJR6GWYCuuTJIcSnSWazKTCyibCsh0JcmH5VFhJJiyb"
    "ByubBuvY1WQTYRHnkIb8OPbwU460uzyWpnKZsLSq1aT7ik7w6ui+t7v/JTCUF+e97jEhMk+Eu/nLn6OnkgILb9rtZ+mbfTcrmgLo"
    "jWZ4Fp5fgoT3DjZOvU57eh2Vew1dAfhZte0PcWmLWCNNaQybwF4993lxrYv23XjWdctm0yFnFLj5FO4VLzpxoru4Pr5kTViAjNfc"
    "S/MFVPIV5lKcaAI3OPaLsS/Ni2uzj778MmV3m/jG3D7PivrRQk13mLvNa0dGVz0/CnrhfcH8FQTmMdXJVaWbqcmRF0nfpJy6+33V"
    "aK9ZjzHpSjBwfmvGu5fNKZZHnbjXkOAV+lRSchCTLh6JOVumS4JKTRZFHidzz7cS/FkdGDJxVklyuq+XcAuv5bNGFpY45wYX8EB3"
    "gqhgPYBTjvSWbKWo8f2f8lQYH/fmwv601Eb08QSajx4/yT82HFO+tH1cyJirMT+Vs4CIvyCMG18FxV00BSrLxVN4cVgblHhtH87z"
    "H8kmYnABmyg7aZ3E0pBPsBXfMVrCzeG7jXwi7Ry80Zn/lOyLDeL1HGAEdTmdKQMGRiM2djxkRxipaAfCHy+CdPKfNZ7mhpHubHwc"
    "xGWQ9zfHdtItL92PYFvwUjE3sWvzwN8uVR1iyLC814Id/4GyrqeLofgnTvY72oKEu1sLQJ3yceSVj9DJxewz1HguqgL0CkV6TjFH"
    "cD2f4oZkAvIaE9VJbmzwr72hYjMw1ro7ldR4ptCjwmnv3oYquED3plipgkDjwWxuZvSX6QTuKN0HUa678R3dZBAuDrWmYgQSys7l"
    "xRE9ZEsa6S4lnRA0rg/CsERlXD2uppTUkJnEI2ckQgRY5Kb41di6UjcVhfQDaCS8PqwiNGwBNbV0JzO0chZysqbE13qHRHzsZpXi"
    "18wGXcvZ/thbo1PkMA/XWnZqDOHoW2Lntw7KUimVPs7c7QCEnXooTQFqTVrjWR+ZnGjYmgXeLX1DIM4DKxe2JrPs0cD1tDGpN2w5"
    "X4BnkS/AU2/+/wilqsVhHliecmbZy3iKJf5rkMVz/o9Qr9p8MVYKuZ+uNdCu/pEaVavVnNSpNSeb9Zofp5U1bbL+bbSuYgDrBZpS"
    "gjX1AlXpxOpKW6mG9ey6oj59HqtP66ZUbHS9wEanze6lzdLNZC9pd5X3ENmrhUPzziCQA3b2D/CHEY34R+oK4g2ySgYw8805XTrm"
    "RYgjnmo2D9cpNgd2EM4o6Oqs1DRA59oC7ZDCHx3Y4R4eZLkSe1rJ04yTFepJXG/EGeDZgSUEcU5rAb9ay0eQZoRf2X/9dWC5hFO6"
    "SwI4YWSDFnDnnRJI1nVbAns0sAKluixRMiCH7ESwFSz5Et4CCdPNtYSAnbTgLGBBinoeZFQ61qB3hzvQoTmFeQNjpsTr5wJl3p3E"
    "+VhQqacezK4l9+lk2J2W5jm/HDHlH2CZDxqPDOfy7T++/dmZLoGzqoojQZRq/PL6daARfMXr2ybzzfEmD9IQP+9LSugrw+gAEDiA"
    "5hstyNN4BL7mvLsABzSO1WcTeJluh1KcAyZ2FlXn4IuZEVTAiJfKM1FB2G84uj95EK6WZdiCl7tutVMYH1tTiuajjkyJxzFWJIDe"
    "OWCsS7oTnOduArEiHSA/x4qaNWgSnr3CkL4ZjsflfRksOxfycS2XNflWEcl+ajVK+/dR4m80SDAUCSn8OqRsXaHoPQlj6Qo572km"
    "F/osZvi3138E//b6vvzb/Rmu17UM1+t6KzUI3Ot6VW0b33dHi/Kf5q30e9ktDoiK0X86C/b6n8iCvf5IFuz1BhaMvNAg5YUGeV5I"
    "GLZByrANcgxbxWfpTeCztExSxYuTThSxIAli7QVorzJJIjIzV7i5wxBFoIJjI/bf1KSYZ3DXILdj6MtjEJYYqLPGacp8J/BVTyOP"
    "KT6mI1X9XplCWkS7oml6oxqlN7ltKGQC+qFpL2Ds1uhTZ442jKZIRTYFFZTM3Uz0XUndzQ20IO6fOdMO1THtyYJ7aEFuCRnFr1qN"
    "w/GsYykZ4xGD+gEZdjGKXsv7dhEVQrTZMVT78k8f/xjuRzvjUv+Z5sONOV/szm+rmkTzWMO/mFZNcsBIszg8hXNKVwc2Ztkt5boO"
    "4H4NIbnpLuQuZQDQIvFqM+30tR27UxS8/nWRd+adnL92uQU0f3uv/LfXGzIK2CUtlxvI8WIoBoSK9PuHJKa3jgbLb8AZfEu/mMOW"
    "JvvL5PHy2d3NN3DQ/yNSu69P6PXH5G3/ZDnb/5l++pUUXpvTd4UxySHaybaJuyohMmsSdn0IlT+kAj9BhJJ1pTT1Wv6+HM6XX4sR"
    "ZS/jvzRfCEQHyAh1WAlkjnVpsE6jU8G0FEDwOIlIK0gIE8sIYW1RHpOQmnjvUp/mHCFgEGpt2pIHW+aluEdOikwOa6WbGoZbxf32"
    "Dk6gpAnod5yvQlJVrN3O1y6bApuFhbRVyV0BUmreCDr960wKi9K+qiRoq09ccd+kFRsSVlSSVVyvy1JxXUlPYZG4XE6K6+rbIAPF"
    "9RrT2O9LObFluontUk38R6WZCFNMuOwSr9fYE3t1yXi2TilRn07iD00lsVUaiZ5mxdkihURlYkQP8zyXQgLV5lNIvF6bQ6KaQsKq"
    "6H8YcfYQsX04W+eTcB9adejlwoDI9LBzZHSWwFQOpMSrmLeGi6VkLhTPHMRer2B3ZYVstUUFJyWuxRy/oJavtJbDWW0tHx6k6SYH"
    "VXij8JCNR+Wy1fi11fiNR+z4GJ1s6RBa2gkz+mM0a3/b9ycZF9qHqHEtyCbkLiqNgttrW41RFVY+hOlE01mYTrX+1ybVFPhHfp6x"
    "uG8D/piFfswiP9bjPm5EfXReCrWQjyHg4yZM+U+NKl/Fi7wnWmQVK/I3MoRHDvNxE24kavhoxMh6wMgPaxLmbAEVSQ8DVr5aC8XM"
    "ckpm1W2AyoB1/NDyMtjp9IAwh/NX1Xb8mkRo6RRD9Dv+FarBsEWJx4K2goqtX6moanqBrPkrahbT1K+SYc0BcdeXMmfv0ubexApY"
    "BhtszkZ47ZV36wjBNn+LuDY3mufhcMIiyuBvKJDZVJitX11mzEIkYu6fX4s6KCnWVQRCRtWXBATQ0r2bGaAx6EnjzQ5d2CWiADg6"
    "JQTI+iEePoUOh6q/U+MuEei04J0L2wvDaylHjJZBXXrGXNxZEQZ4dBdOcrLDSmVyRO/Vs0a/S417P0Xu1qrcNYrbe6tuf5/y9tOo"
    "bzcpcH+vCvefqcStUeO2GpepebxW21rUSpwkTfvrlvE3axBXdeMbYvavM4f/hl3ymwQur90goj5FVS9Q1W+VmsxBCiD08cupLo/N"
    "VvjN/HMSs5AoY3Wtx/sn69wiQybwV1YG9udEc3xntRv/zXL9N8v1vxnL9TDgCP6bzfqD2SzHPNQXuR/HFTJUXfEdqPpNdJnBS7mp"
    "Fu03zn8hzti48yBKLkQ962BGtM5l7NgyYj73MoZhU1wwgTYpH0R++8wVHzJmysWdOaujz7FhJrJchkyXOEVU+K4AiHQJQLbB29lb"
    "K0Zn/B1Cgvk6B9aElGvj5g5MP1fZApXYiSNJREMb26H+0RudR14A5tV3hhVe1ilnRnsap7SngUp7G5UyCX0P4UJe+HhyjhNlFQB9"
    "zU0MmwjGktmQ6OLVhWgtr5YpiPbV6+OrpUZG7R0ETT5vXGaSwV0hcOVqWZ8JDvVdmPoksCBzgUj8hQ3V0sMqQRXOgCK90KdfWez3"
    "4Bk6F3adj3Pw2v4WClt7km3tSaa1J/nWnuRbW9G+lAzsJjuwm8zAbvIDu8k3Ze7PBPZf7tTcwG4yA7vJD+xmTS487jDeSVdAGe1r"
    "0NMh/uYRUXYtJw+I8tEcLc0fVQGv6iVKUxwANHjc653opuPnmozqco0Gl+Tmr1soU6Mz48OiXDf7hwx+Ai26tH5KfCbbMAxc948L"
    "bV8m4zJxGdB39RE6N91pmK5RytMl4K9rEwFuiJgkiZDTrQGTly6BBJoUPr2wgKUPTXPuEf4m495iekr+JpNeBGAKdXfzJQ2OMoos"
    "2QATwtlrxSKSMCXC1eORa1SAmQ8qGZFD/Btch7yyGJ1SVFjm2fSXEJKyLiInx91vjjdrfbTs/Onk521k6E8hR/+zZek8TlON2Kz8"
    "pKx2bN7PseSyKZRbfdzYaAeIAi22ytG+2mZTbSd25aSuf5bQpR44+56juT7JC1YPTSEor/ZJ3X/Vv18koDnmkYU5DH4ea0Tl1bqu"
    "cO4FC36/pVKVuF3t5/Dft5HORKQWjmnZW0skjtFof59KBzYtF0ifQ+zhULGC/v6B1Djez13mD5ezuiHm904o5Cxn8RcBr53ueC/f"
    "BFu7yp5tFl8aa/BWRJShJJEkg6LDdF0SqE15nySdFjqj2WUrAC2ULcjAm2p+3GjbPpR8aYzgfv9PyOBkw9O3yttUcDyevYo19HxX"
    "z0Hgdajhwu978wsZhAXWS6ZgXPiCzNzEKZdjpyPF45Sfy+Z+0m95gluNtawEkpWaT5hJER998pxQh1a88Hmhokf1uz708n/v7b+n"
    "Ym7XpB+dwKjS0o1+GkTMDCVWZnZ2ag6Izw2ai5157UNnWPx0eTM7nS1OYYdxX5ansMOk3zslhqtBSMYp9QxIiKrJSFwHql1kxhQS"
    "vE5IcDSOx+ZblTSjTFh7Cvg888XsdMKPnJvaupAeGItEJ1KN3CmH5xNDVAQ0R2ACl8PFAkkNgnDgV5Kry+cYrdWrOKSbxuTf/x/G"
    "jMjvXHCJU38AUObMnDKBihEdstWwdBvn3XkLzm/zoRkn4259yHMXwdVFRqGSaFGQCWyMeZBapE9t9hHmrQeJyctHo6SRvurEhlpk"
    "jwqqTgeXHJIkzOO/uWn27Oo4RQ0ymk2PpJJ6RBtRaK9Vz6yGq+E6DY2vKVTRmJ+BliYPKbi1Xma9VsbrZNDqWi1MLGBl1TDrlDCc"
    "i4oWpqqEWaeCCRQwUtsaHcy2GpiMAibWv0T9zqhg7qOAyehfYvVL0tiTXGNb6V8y6pdY+1IZ1k2upe3ULxntS6x8qQzrJh8d6nZW"
    "oH7BaXAsQurEJtoWxVo7TMNJM7oWbeA41LYogGKkbknQk0YTpIdFfBUuE0jrE8ARtfVBEkIFYvzXtfHooXYmOU2pt1tupJyUKjRN"
    "z+tw3EDpj8b+p08ZkgAJMJiUQjsvqekqs0GTnxTI86fz2zy5up/2JqO80VYr6huFfBT9jS6kV+DodNVpcEKmy3z0RiQcfFan2bYT"
    "31ovDafyzJv9vFKoRg7+I6Xge8nA20jAtKHtk0Lsc/8dFh8nrq5LSSp+iDPH2ih7UnYndNLvuBdxKLIabareiOYhN2pz/FRSo42f"
    "ehw4VYGaR7wGXoa/IBF1GOFa8UmvF6bXi9JVq7oNTkcWbXQUKe8xs2jWP8Rc1j+1H9Yt7r0E+IoH3IxgpZldnsjsyortChsWh+8H"
    "nrQPdcOACTIjebPv8cNAaesai3M729h/++ODbVyZPbQeP9HElL45kRXqJaAkSVWjN7vVfEH4rmw0JWvbZLg41+clciLaQGmN7zBF"
    "90Mgui+eVYO6TM1IY+uB4MxY2ceOBytEwrYmt++xjwjxf+1k/jyJcpuVq8k3v27qCQr9tr5QkifsI93GKhK58xw7CU2pOQBrTqnE"
    "+MqgFL3xVn7+pj/vklhq8RS/NW/DBm7pwM2YcP7TYD2MvJI3bXlDpu3uwHGa5tG+vNmPvuGbp/LmqXwTpMzzCc+AJX/T2BfJbDGk"
    "Nbu8MK8sOuqdOOsY6YcinYI0aQ6rB1H2ZsVPmFm4BI+7NCtHFCaHt30jnA4HujW3CmfnLC+FX3WOr/u7e1ESojRZnU+HFaNWMeJK"
    "sUiB/7fwYPuabaUTu0My4ZYD01pNAyt/CJivdRmZbVw6CD4veSI3mCnhsB0uunM4iVi/AOjrjFS5KoeD8MyabkOelCyEE3Pdg8lY"
    "RqGOfvtG6V64Ze3+LGzsxGUiAd5KnIxs3M/cfjZXxZ2++S1+k3w/ip3s+reIBEof+tgREn+XrHzh/uqPRLaQhzaiUI+jeSLnsT9y"
    "qH7pcGxmFtODvH6qf1fRSbmki16dMe4y9HV2CfgLcX3ldqG+lQmaCfZ7I86vzPmny3sRJA+HT8eIbiNYZJulVo9Gv7u41sx73HZW"
    "P6Qag8KxFLYqUfPq/qVfrsfVA0ymDwF0HsESNagBxV1X07c/vXn7Wwx3onBoU+dm0gwr/9wiGVOf3PJOxRrHuDSn4VIzVytUC/Jz"
    "iHuVegizBZuY0P5G4AbJR5jHjm8Gh93l8H7JF+TDr+++kQNYD5i2WAOYRmjj9Vhe9wfckEop06wB3Eh6wkzUh/lsDTVZPpPkZWFv"
    "4sQJD0NSugbBVayjQhiU7loSsPTAvOEh63u7qVCN/GfrcxVEJtI+TKR9mEiz0BALZwnti21z4Syh/aoldOEsoa50Oy1dhYaYVxC2"
    "tkH7ipIlREANczRkN4Kwy+36VZhfvA0txkufYG5Zl2DubPU2nhtvKYlmyFtZMPK3x3uVoQtERZKux3U9RQUmsISg9sJbUXEmxCkx"
    "msC3hcSuFVn5wHuszZZHzBnoDnPo3tj0WZWrOffUwAwmXSnDXw2/8Qtsz68ZhJ71d5RDJ9K6EUocrsBi0WlUchZ9qOgn9PM0bnLX"
    "fA9HAvxbZMLFfeb5w6pKQ/y/J7tzRzEmu1dJghShL94HvDqlWkTTymOaJrtVOsRn0X4KSFcMzGGLSwL6eZqAPiTjaWSLl2J+niHl"
    "KvFIhdk66y6M8PKnMk26S0ZsWCJ9jQKcFkb4viv95Yg7hxWVcg95HCteN7RzkHWtIIBaDf4Dn51vKWQVphb5gTtKfgk3UvBGtF/A"
    "yVNjZRycxxmdGc0ak5dgq0NBZG3ezGYMzm81Lgh0exDXMyotax2DhcFb1JwL6Be6qZ2EGK4yMa6yBg+vMCcOgYYXsGAAuFQEpq/D"
    "MSbZ8J5i+rjojs9C8DCsN+f2T4YzXRmORnICk0npmbPSatxINj7Ng9A1kjAcTIfVoYmlSM1A0Ti6WjdXrXDsRJeGGY/Mik3p5qbp"
    "AkKtTYZ9up6NsXzAeWPvprLPdBHAgCUd88FMPkcF/h5NuuaHn7MWVhQzhswTsxnN6UHHMKO6n2XPZjJOTGej8i7Mh1GwUuyecLrt"
    "PhpiDvwql7upBW82VXQ7+iH3Vkvnuiw73AgcXiSTc8lZkMyTLu/yjTtZLZt7zJU0VS+XlJrOmKjBDlHnBVZGz8CZuX7DtyEQG/sr"
    "H+myqj9CuVx0mV6avQ/8nGNbJNVqDjKYSdM9kvHNxQj5JcT/epSpN5rAVrixpQI7UPOt4E/PFk5y81+2rHIPzRNacA2Djswd9L2Y"
    "LS+wtmT0tW/SRv4kB2DNDsrZrqc/xM7bnJNpU9LFpK0TJ24G6eNgLZCg2x1qrB12p2zsergIeklZohslK9GVQ298llKMVV9wJal7"
    "olOg3xnsrGnjx6kkh7kPd2/m4HtzE3xzAftsxA3wdc9wl0ez0fhvq/E6zr/Mcv73zAm8JVst75blWug2Ct73ZLA/OX+NSiss5OD6"
    "p5Dx+7EMOGcwkWXAOFu+2fOGldxhqO4rGnzWMLr35nMH129rOhkxvL6vEcP7dlOX367pMhiFAP4yxbsMT4ngdY6WkYBc/DHcbrWj"
    "uj3TjObJYazyaL/rYFZO3tUamdtU8XajnLtB1LanEM7ikWyLyoWfX0bqJz6vy0M2Kn85O6tJRp5YjgI2npoc1FtIBfYwPg8DhV3K"
    "lcNcLphQ8Q3e4HBdJ9QIeHiPjv7njKoO8jmleWuQ4AbuazAe80/WND+kMlP/0Dw4mcZlGcZrsnljpPuSiET/EPgyQxf08QsBgqO5"
    "h0siLba3CJiTrB4jcXUcyfEN83bIr335ta+/MLH6BH9mc3s8vDbbf3D8zryMupQx8U7qsg0qDAFmdmLVqbKfMrV9qEeFms1LdRYS"
    "G1RNPEiNyqpWa1Y9ye+lATnMGVuAukSarcCdoQW5R7SKKrzoBNFwc9oKzQc29NIMHtbuIDEQXrcan+8Vanw1tPfLL+/x5Zdf2i8P"
    "qj14BUPGcx2d1hTVwTe2+b20BsMmTv+PesS2q8MYsu3qh02YbfdXcFZpRJQBGmH4ULqyp7TDx/Hw8hzm+isUfNk4diCiC7noipZH"
    "HFswjnVewBCOZuZVfKUrONcczgod/FX1/QvMQ6GTcZULcgrkmPcUx+iXqaLCqeQz2WtBKDwdTU8Vyc88oIB7Sqk1ftFdnlKcPMWR"
    "5RMy5KeUek/NPjmddHRD2gRmp/aWRk1onkx5p8JJVxCvzn0izg3XgpL06SvK03qQ8fff/xGHZ/aYWvENpYba1FHBFVjdExXbVJ4P"
    "juxMG/nfuHR9pM42nG/o4ffjVaBYBhN5FeiVvVr5Woq2k6JV3jiT8uA65F2vrf+7qEivi4p/x5bQiyEuHLiuHXNTmT++4pU1uAr9"
    "neIzGbUORLgrpahE342xfYH5taAGWPrhDidAvxbHQmszSCA4R99Oact8KI6Ept4dqyJeoZcXI13zTOrcGbAFlWaHrieWEfhKY4qk"
    "SCY8fzb7ATkwn1vynavkhX35pPEsXYObi7sKJ+19mkBtdiTDmzg3kb484ZNCv32UJSWPsgBv7m43vWti8Eh9pUNAEI9OZuHqjkhM"
    "vs7BtcgK+5xxU6n7OKRk67+lL99Dzyy4q3p8EgJS7etSvGJWCW0lRx4fVRg3FF4v21M0Yn9EeGJFRxdwXHj5UqQ2uukJYXMSgKVt"
    "vG2Wrcbxypzhk6KOmbtHZwIHhPchsfy9Ted5V3s7HZsSJ3EEEmh/hoXLekWESda/stFILFkpFmV2e3sRa9utuIvp2SnN/EhsaClq"
    "PCsEl2awTrUUVhfmw9APNTMF58zr8qtGcNGrpci661RsFd1aqiIfRX0LUn2pfN+poBF2I82YoERomrKoZ5K5t7foTqltLudIL5zR"
    "unU1H2+ArgWJNR2leBJ49bW4kcymw03ZzuDRk1YmISDWYm/9euycCTS5c3jBro3nIDtlU7okYDZU9RFpQFV9PPVGoN0K96Wee3Hk"
    "zpSRO1JxtEfTryb7Ne8d/XFMlVCi7YvXVq3hPb67IMqmu3PlnPaqvBd9HmsR1mOtlCVoKicg23dAa9akpCxfbccQVvk5bRIH41VW"
    "p1H9JOjTus8U+3hwPiw3Rt3/DrXFfRUXWdUF9bkYSp06QTNFCEb3vnCgZUdikKJciJrxB7IFQ5okLea0UQ67k6LOEfv+GULvgrI3"
    "7tlXCmsvZfV54lKNVtr65X7Syr5+uR+04ss+rrTky9t3NU7h7yR8Y70r+BpthkXexjpNBFZN/gzWj1fjhKp5rOQkQeqbuPhoqhMn"
    "CjRR1yXsPJxo7l8blpnr07DQMhp+2RzWw4GT4WLBCQqy2sn9ndaVYe5a3vzibj5bMv1Qi2mHkAyst3VmonE3I0rhcL/aeGzFzGP+"
    "ccqEsqJMKJ0yQf7iMSuFYuAnl61UNZC067IXlRUnhlKyF5Xb07UcrXDCaquyxmDdjPR+Tddcy9Th1TKDGleTfc/8zABjwBCLSINu"
    "ynJ4k6iz9NrEpebyMPexejks0+qUM+hsyxk4gKxsRWpoDztHZqp6uXecwbHITO5VkrPwOsXnUNT7MHCB+O503M3TD8QyPbXYBpMY"
    "2mAjXZlPVFU1UTiUQXxwmqs9CPITnofH5jyYs3mtj9ryqJc9+5KfEJUOd76kU5Q7cXiK1IVfyTuz0S/hqz0tomyGUwlh0200OdiI"
    "eKdQX73Vue7u5IH4Nd3edRrHWylcttS1mDlbXXfcyWg1ENqaSIVqsOiYE/Wycby7uzs8EWdmWVwJJcCfrWgtquvgV7iyHuHi67qc"
    "QG1qIQsCr62NctGWklGSPjLdBYa9E3GMqSSTt9vyuSnIRJbXffI8nfH0I3mNjpyEpW3UgnthN4aNX4he/Bb4f+fgp2a3Ur7VmFUj"
    "HFzqAA1tcColPsAnolayAQ7h+7a8b+v7/ZNQ88QHfL+v75+m75/K+6cn6SWqqTyTLtYI0lsJEmvWKy9MbFq7NdFprxCZ6b2BolsC"
    "8q0mkAkIfilObuoZFNdGKOdWjLQfEnx7UahDt7gDWUjFSOL1LiOMQlI/FnOgDA9Ms9Fo6pGqi0DoHS13t5Ut/qirO0lz+yrVkK72"
    "PLhvfJFlbjKJcH/I1PXK0h1alu6rxtO6y+kTUSZHfw7jF9tJrOlGlk16mCUfh1nacbiGcCRk43AdzfjPQzE+/H6UF2qcdWmKKIWw"
    "PjzItzIW0/PYRYuavy0/7apzhCTZDJBPfRyLd96yQVHiRqaoblHskyTWmCZH2+U8FAohfpaMaInUWcWDtbdWxAlm3j9utPcghLT3"
    "cgrQWt1MrtJ82VwDMRQQboLdcjYZNpvn5FLOE8DrdbvAVnDsVvmk2JA2+t5Lr1dV3dLXRZHuJP/53AIs0b3p0mtpOG8+er3o3tjr"
    "AAmYzXwh0bJPRvD//l//96MourM7PR+D/sKahBBn5XyNrLDf3Lnm0bxW/q39Fy4AC7z50ZDUp1+YB/8Dz8Maz7vzt1CVNQfD8yhp"
    "0HkoyZqXhgE0d9fSVmHDwhxlOG/hOXIgFC5dkGq13ZaXq0glMQWPQUJuhe+d+gcimy1WznnT51c2Mlm3hxPxxdN//1+ohU7cz/Ya"
    "Z0sFxoG+SBW5+/5x0XKOuYsoRwOTH8sVrtlI0448mvXGo6vV8FFLmrYVPfv83/9Xx0etS5NdCVo08uVQklsgFZ1Vh8PFdbWcTbrL"
    "Ub8TOqdqC+pb61PMcXCIjETC6J0bipNWH7anrUtR71C6CiMsCTAEBsPIwKYXpl3zVFkaIyjAKQqMmsacUaANoyRR0S9zuFtD6wC1"
    "CQSKYyMQGI5K1ARyZciDtjxoI2sTxA75w5feSUvvhKV3zF8nGurBpJKkC9ihTe785hybGxBY4cMrPtRzYhNXHy3veFKihNTy0DAJ"
    "j7pmER55P+poSRrz7nI5XNCtt4uJX4xHpL2jKd153eIshor1JHOYhO8Fi9D0lgXnRK0pCcXPvDu+6d4hifjZ2XCh7r0Udf1Inj/X"
    "XhfR+Nir4eCbMbT/L6OfuyXLAHbK9OZReOpnbkWD9U1bs5veVAvNZDuiRMfXw/5ytmiRlL0eLU5krlGPC3lSXxpTAH6v4+G0KR9F"
    "Fc1HS4JubKc1Y2UH0f6ExV17I7B1LGMIoTxqu0cnB4FD/WLSBfE/3jEVkG7i372TE+89LWVQJZWowSfujdmx+nfbfokIHPrbYafQ"
    "0zsSFST05vUeUGZe7+3Tn9sGLpCG9GeLqdsCCCx1IdVBknlglgxLH5T65vDVz29//Pn7xptfjn58++MvPxNvouVCUMOdCSIEDbqr"
    "yxAXDR2w8F+aGVPyMyttBkdTlkEsjCGiN131mB8OJaCdyGHq0l9ejM4ImNhyeezjE+AAxTIH4QIq/Nmcke0uHN5cyYxdKP9k+jwe"
    "GlL69kYUZy7kYjjCsWzYKANIQtptJfUY0xnCcNlCMOs+YpbYJGL+BhXoLod/o2MSjzTEtNlCzXmz8YA9EUWhEPubi5l5gDl94POI"
    "6sUgAzVTVEr0v667HZ5rT/rau+O/u8WDUPlMx+GfZgNH26JeUjXnk0WoKNAthz9OB8Nb0ceJemguDMQcXnFy4PQgqwO3HDv7bM8h"
    "pMTsyJhpe3ynlCd6ieQTWH8iB85KTfTaydrKcAPdmj1xZNoqCd2mtXT8jLzCvYwBNlmbleIc9WnJXPRns8VghA8A6hcCvYW9Hulc"
    "mNp3tZefZE487ENFQyDHviZqSIRvn5O25aH26mOGOhkVRKi/hkxiJqoMj76EDzo2BXw8XeiZOmG38R0f9OR8kAGyhMyiVaTMmAYB"
    "qfa7r8yPfIaGZrOQlTDdfjPLGCUDj3jsoYqf+3nk596SxNx7W18ZzIQde8fLRPxuB3nrqqnVpS7x6oY3HI+/N1XuhxleNWW4jASO"
    "gKv+5XBZfl8LC2gz+QLLSlrLRLXG6bcRl1Eqkis7kWhXolJtXyoJQLZdc5hc7kGAy+U+cS9DjK6yEtT7+8KD7LzXBb30bqszsYxm"
    "ogXq+rwOHDedBwtOy+RqWU9sSTDetunF2za5eJKmvG2TlLejFOXB4kbz1+wxC/mtX7im6TayiRcKJR9LzOihzPhxoN/3+2CnkUQA"
    "lTZsx0UDmZN+Uptf7yEbqMcV5+uEe59Lw1dxaLseQ+vlflXWu78eo0uYGql9bKhEc6/V+CKbHkvuOLfcOw03eHPJ3Pl37eBd7Edq"
    "fdxDO+iP585vdXjrfpPIDGNf16v467Z+3U6+bue+9nMthNL5tIXZtb0DuzrPWy/uyvsrfX9S5KKQHEX+6/COk7+7u6vN2vRj1o5E"
    "r3NZy/RGvIquw+iSvfT1WtgPx4cATtVc7AHgzmXkNRqm+Ssq8uCcKPkH8TDMXEE8ldr8Bnjc8Fz8k2Dx3fO2Z9vBlD+Hqm24AH6t"
    "Z5CtC5q9pFUSmM8MI4MozQhUaNidSpwTJkBhhVSv4kz3rUZfyF4wI7MFOH1T2IMQiQn2ksLYZTov4LCgA5ax0xeyL/nLP/h0zsi1"
    "3j9w5jkS3MWQ6bPb/u5lT320xX56AU8u7XDMpb4yx69ZAlYTfYRDgOkwNU1BNeD36FXMyQg/m7nPZtXP7Ea1fay0CZRt+33zEtkT"
    "LqHqampD0PWZZ0iZbo3f4W4n1MFzrV38eMSvx20BalbEXQCaSVG+dM0euCuBVBDxRKZSI+aIICBMP0P+OyHD5fmk81koYjnFjsVJ"
    "KJKTYxY5OTycC1Og3102z8w5eSP81suG/3Hv86omXKUCWx21M80nxbmUOdT+Huu/difR7afj3sY6AZlFgWuUndSUmncaXFFW76Ia"
    "vCaK5zHv15ci1tVwFrYWsetQFMCfjvy8dH1r2pcaIWQXFqGZRvQ2YmOnsVKNoQTBX1sRz4MKOGjKH7pMw9UVLkT5v67wG/wVaCe0"
    "Fqga5EsqKPTPSEchJS33SyKnj9qOIab2IqjSfdNq7LjC0eqQLRVf3o9gsvWwjWdz0VQ7zcxjPwTTT6+ecc/brCr6wg8w/sJ1PNqd"
    "f0eDc893xC3Ok8bCL/9R+TJseZ40Gn65nP0KKMUmPM9FObpKRxrWBhTXoA/x62QdaM54xYvNAd8kgOUxE3vrkjZIcFgmCcSdz+sQ"
    "47v1HXScQ47zwHESsfnS0EpzFix2nIWOs3BvYdcZTPnP67qFFF64v/r0reQjOE2aPyS+0/ea92o76rs53R50MAYphEqnkxJ7aCJE"
    "Mo7Jeaj6gcM9b5BRaTFvofOB0Kz4M5CZLRwOdWUKlHMQitzSCb1GZhVQFXYngiTFB98RhOa5DF1+IIgGvw5yRf9zLZjr1sZF66aK"
    "kBrFq05WsIKw8DZczkiHOCIqkhtsBbum6WIWUXKC2fKXKS8GkBF7fb5/kGSzOg4C/w0t2GXUXKsRPm3rU2Dgp3FR3iKql9sIt9s+"
    "/g1N4yvE2iHUysbTISjuSn4b2qUpR1Yrb8G5vlZS3mro43bwGFQpjvK7vWNZ808UAayre3uXIQi0M5wdgnRsdsy/py6mCGv3bvHB"
    "Ve92yg+zm8ZgOJwjnR18yQvsHTDyEvkymnpoUZdfVFBNeUA7HreFrkAk29aEO6PuWWM8xBMgSpAhTjMPYif9t7Ox1eTqzyFCWVzE"
    "VTSHw/ny4kfwsMd7MK0Jw3eWOauT/WpgwjSTaGJr/4rJvhjSxzb9QjjjY+Gf9hwkHU3GUQGYjSWT1pmy3XuVfTMcLJuT/RZC9S+K"
    "BELUivfL4TQQ9OJBY9v/vQlYV+wJiSP9h/t98CAJ+7zWeM/ryrSAT+L2MPRrX/ys9+XSVrboQGQvV8ZP2zGIpwBl//obeQJ4emrQ"
    "p97nSmCpquemb/QWw+7lgXYLHxxUNWWftlNPtu6UzBE+qCzYMUJWL0a5+39oCEWwTjzITvu51/JuA0hYVXiJddl4/LjxDDLd08+R"
    "vRl/7fzlmf3zz3Aw2N8zfy5h8UWbQaP2NH43w4XUFEZepIvV96shUNSuM/uGyGzPJcY0nFBzr/Ho49WfzZtIkRz4oQt4AX6A/5SW"
    "Kntq5V6ZEbDeA4nN1YdPtLEn9FzGuydot/15qOZi/kdSmcgVJdojOxgO98fzhv3TbossqkDN5siGmkebpZJ1ew1tsGvB3of+b1EI"
    "5BhODklm55CqtojFxnmaDAFIC2pNgyFZpijGEFByTbo2RKi8wkcBLw9EeSCRYs4OeN6dF5WczVxk6YY6ZkP9IAYn7Lg3Q3PJLO+E"
    "YtN72xFBoFrKAlfU6tg7zF5S4nbDT9FYYvk13JUSIwqcHPjtdVDJ4KVHhyXcUZR7dDXtEynvpnt9p+ehZaYO/5Y0u7XcoWk1yuG8"
    "u+guKwaY88VsNS+rxpLAf1SrVPVskeoRlArPT+C6oT+u4LNRsWFYkgIf09tlxY3UykWcGunXsfwTqh3iqWZphLzY8dGSsST+zUO8"
    "3HW9pzeauLhEhSdFIZHdOFT8xFDF8LLz14zpAAtcSwrPpxFFic9f1HZiO3LvV43nccFAHzZxyjC99iYnhWrVok8yqbXZxa2q/sfH"
    "VJ0gG8gjAHsYmm3nL7gQ9BFWPlSIi2eSrq/ix2rDnQYRUFad+MbvBBc+muMVX8WUZboe7mjdQ06pEm1thDLb5mVntzNbdr4YYiYv"
    "y+PLml1o8eaFVYzcKJvnu7jwUQe2zGfRZtkJneQdkb8Sn0XCT2id5lceVuqMnP9njaZtPI3fshlpnmsXTIEzXLRRt1LEhpUtvvLF"
    "V7b4qjhIXenh2AHNKqQoH4ZFmFSH42bTu9ArAh/g7jKkPa4rDGoXSq7Gc/jAO7+sO8jJga51tBCBrmjFtZUzB+Ro7s6r1XD4b5DA"
    "z7sjOjf4i2P3QSYeSCLNv8NoMhhtMcaGqJ2Hf1caLOhV14VyoNGrJ/Kq6pluagmNJOZL+7PgiqDAE5wgMojR5w5tIqzDXD5RHfm0"
    "vlO4joefvcSvjvl0bW5jbIdpr3DoIeSdpJ+mxiea8cz8aXXwuDaDotsFalw6smAIgb3IRBMHPuZD1rpmPzqvSQwGFyawXs9ibjCx"
    "6o9X5RLqf0NDzLkHAclREKYQv1xHPaBVsZUd2z/qL7NLnsv+cT8ssgugFLAujb5L3S5r7ioUq/DlSWXMl2XeC6KPntvPU4O8a/0F"
    "BIUq2ZlQEdKvsRftXutN0s9cH5yPOj6iOSeduTJEBlRHdMxUILltVLhUHiOCLkX8vidhoHjoJT1JcWCwJ/Hn4wYPULMbWTKKSkxp"
    "V1GXNQOJd+xRzxyqB+ZdTVkVKRYcwG28sHqzMWgR9+OO+QccR2MfTOV1eKFe8rJ01+clL9frNExG+cL3jd3d3UuehyjgYu3hMJ/0"
    "a85Hb3g+moa9cX+Yj/S25BqoW7/pHKzUPCS448x07n4enyYx97nxuD9qKjQ0TiqML9xdQixVKl/RfBnZYi93kW7gOvfiuqol8Reu"
    "+cSl9OONe315fBXFt/BBi8/FAobQzz0PvCSpULA3JIFqYBBM0uhoaJgAG3TkGXLVNCbuUsQVNsa2EiOUDVLTcGd1FlM/L7fzkB9E"
    "snlA9dn1VW2+pf0eNuduypMjuKvOxdPXxrQ63hd+sOiaY9IN/Z9dn52ivVuqM1kPsc++LnPO4IU/MqSoC0e4cjKbwdHZyCzAybb+"
    "+viq2H2QXtPa4CHZhQheyK1mYvZ2fgUY3XddZt8QQvL71F8o5QpYifh/hJe13gkXswU1yRJX19KZr5Ayp8pCOXISq71awIBYd/Rc"
    "r9ltdUbQu0B9smfTgUuXYu1REWuy5KOayJtP0aUn9+mSzk+syKpVZgUKrdCRdjog+CEDn80PIh2GfkuGmnhPjtQM4JeslbBP0QWQ"
    "5yFxy/gMOq6wEC/RsonernpV5YlMmAp6yYzNzDEyMcdm0Wh/bvZlgJ4e1GaJyM1oAC8w54MuRCUqHQjz3NLNlaeO5h89U6Y6m5o9"
    "F8io2jl3yYjehY0xoSK1Ll+0qCsDU8CbE1dOghvBHUlyvaN6MdkRfPREHj3YEL+83YAeWrpRNySA1xAvLuxvprvuVrH9DhjkQIWq"
    "nSD7j9zcMYCgLSAgBOnntnLSjx39vIbblu0v/AEhBoX/eizDR7Qnj4QUYHVJgQc53sP55jSeJxT7aHQ+6WJ927t7RaKZnV7CAdhf"
    "x5GKdCGveDSu7Sm0c+j6VHXw7EUfRtFw45Fo404OPAl7J9YTgOyY7pg/QvsJkSjNuN+hzeuDWDoaQDuE3MP0dClYu7Lo73Rlhrfz"
    "5o4sGDACP5OCjx8bgihAkEq28OlBNKF5K2E8tT9SdsHU7pN8LvPqgykmZCHzcerIWejIdqNYNKHDphnCzTtx2ewtsPDWV+3mHVYR"
    "KEP4jg+CkcBZ7aY8SMAk0IOpduHWdsGHI3PHcf/6EGNuUz67jYCAPuR1KXvC2nEJydStlKlbyKmJNnHKEhuC+Ab6RVBA8WACTaLK"
    "0WbKUVnAhtkoszIYLYaim3UYdInTGOocjs9sAtKusj1IdTioyBNFS7QZvqohE+oRD46MGNg7cVlsZXiv3SRj22hM8NhWw3r7Bmeh"
    "3AuJi+G3W0pZtGzgfmg2eQnhrFliq1OwAtEriboMS4h5y/v/Q8AgG66/YfEPazwdBGthSMBeO6NytRXxQGbfmk8ZPRLyU2byk5uZ"
    "PtprrCpmgGpz29vbUxZFUmFtMqiA40CQ2mO3kci0+KcVO8pDdZ5RDkYZmKAQOlrm9rXO+0BovdursTxkVunrRGSRwEzIda1wynA1"
    "7Mn1Rm+xgLlwVX0bVoWduYPinrMWuJmk0lXyOvNFta3RNAZJRrgNMqy4PdzxZ6S/WlwPI8YHnxuuRRw7zO5pHO3gIAVChk06qWAd"
    "6wQVH57rQn5bQU3M06JfA6+xWsHc0gzMGOuID+D0MrzdYJrpK9u57Fo+UK36l2sz0U8vqUWWBPSmFrllsAaXNqsJ/lbHu+DpNZ9u"
    "qLuS2F5Ao55TGvqf/7Mhf0ofmJG6O0Wa+udyFPIorQGNMf09vtT9ULbtg0QjVsIabN4aUrMXtbGXr9+9x5eGurcTfandbZD6nrqY"
    "HavmwO1d7lmne/7CTm2k/wliJz2EL8yOfJBVkkpXCiNTmuYK3zMWgAusK/EYJfLqGNnqZjiqIrtOKJtq+IVdEm61rX9zrVuNH/AT"
    "rlsgjesM9QTUvqbq7oeiwj4t94kR8xhQWMun+BukfnmQUifeAEukXsf0LvfF2+Cx48SbfLdv3y3x7gf8MnMhBXa0hidag/3aZveR"
    "GuS5+5Iva0jitBeO+qmOuj8cjZuklp8p+HHWU0SR+KY9heFzHKDEPH8NDg6zC/5m2oMBzJAi5fZWSnvt1TBQYmseDULPqvQTLXaS"
    "V1Y5jkbOfmIb0m2Dgtw7UeIAPX3Dcxdeej0bDX4RnwOnO3kppoCOYclXy6EzLMfS0MrvsGCz9a8SS3gJ3In3wQjN9Y9n66hD/W6u"
    "jARBpbWL29RtX1RWOFnjtmooWJ1d56wZjTd7ULGyPfJhqAjwK9q/atJekQu8is86b8DaffqtG4WZ/EORbSs37aHMVnzdZve1HfN0"
    "mNnY0p4ODiXCHXoYcM0Dtvkk3s7YU2Qyg7vc36m86ScrgbYvA4RkgW1UqNempFocCrON+S3CwyL6x0C/62wIXtP+snEcb9mK3t2H"
    "+NqYpa9nMzAdqUfr2CVm9Egw30E1ghB0qm2ZjVEgnz3wicObuFDDJ4QE8YIJE0LXe8QY4fBu2p2M+o35Yna+6E4mEfS1bH/xLk9A"
    "AAwX6rxnmCdVXFGs3tiKDpJxToIf8SUza7hM68Jt3SCWXtZvKorZIOGmaaDY5SR26JNj7sPFUmBbDO3Yjf1UEnqi7PoKFlHzP5Kr"
    "76apfwpFbWx8w9iv9M+EvidG9+DYD66jFFZTs+7PosTCK5QFNNkL3kkD+MdOXZb00D1XzQ2Hke/Div0vqLz5c6B+mdhCQoi8NkbL"
    "P4nKowvIvWL6uyrCdB9q5u96eKZEt9wSr1Gl4NaF9BiDwldJ0nmzIRhgozNNcDXlKCjI+Nl4TBe/ZsASuFktQmsHJVSy6cKoqFCr"
    "yc/VTdbGy4c7O/SzG8/6l0OQHV4/WTfWtrqx0qtHP7AurQ+2IdM0+xn5JxbfOCFCniu35KdwiFd76lb+8H4hQ4d465L2wroTF8F8"
    "eSgIf5WI+5kUWbOP1e/NpVP74pkIHM2pZdgmJIrjpsXfRVR1t3/p3bvbX1Q/iRt5l4DWiqHBb/VW4107LdGOSvj6yuXxu70IpCuz"
    "QZ57R+d77Ip05Vffinur3R0ZriFQDk6sajCbFAf04knjHUnLwRbemRn3nU+zER05pYf5VuFAe+Z6XL8rd+yuPCA1oNcmnHbuZhYT"
    "hg7vsOqhYKUzvFSATvajDTdsY43oAoxnHYHwFke72O0Sa1RxXVKvSg8Z3V2cp5B+kawbykLvmLOOwm9A4SfizfMO3SoqEnHi6YFd"
    "2hyJPGyOA9whvGa+2XxnAyBB5qHsrboB9dVbNPAR7R/oMC4P1oCXm5ZH2uY7C50Lw4eZ4YNIy9+/jAuauusZU1KTSoZBNDa1dbQB"
    "2VV/X5Y5KjONPNWigzxt8XC944F+IRrunR1Mx0qh/6IjxcLJoPw0rUoBwFyZWszfU/7dDu6vMbU4zuLcaDJ59JnZ3INY1VjiRg/H"
    "sAvTWHNVFmvvqwo1qkSJP9i4L0fZfTnVjIduT4rW0ozy8sQGi/vUpROZOokYryq5u+acL5m7BM4F9vZeGPJnfuJ+10jomDc1LGB/"
    "PCuHgZpNWVnz8c1sNR6AYRRWU36y+kn3MpAEVkYKHNzFkw0G17I0zdVZRpk7q5m7tXP/MRzC6qw5UoezP5A0/wFcwizvhq8HdYbT"
    "c12jL5l9o0ontw5NmQSsg70UkYP9DSSbuJj4gTEDaZQ7lkVfKCXXBsxdo3/taF1fida9lprMVsu8P1uOBTCFVWRlf1q1a36Sinvm"
    "y1TaWw/95P3DyjhfvLinBinPXcZ4KZxPGA8gzRDD7etvv/vlb996t1gXGGluT7reWAQn01bW+2gC2SwBqLW9C/PZW0Q5RaIdDVrO"
    "l0BzG1nQtjD0rVSUz1kgg05ir6UwLm6+GL4qof8kD5vFDHMBfT7wE81ChmwqijaA7ho7LySVOqF0SWYU1c5+5+qxn49KC/hxTo6z"
    "44NJU+AsAf4tIR+z2grWlqmsRQ0ANwGEcaKXNpajyfAgqNI7MY+mVs8RZq1ndAt9NArF2QtR7f5U+pQTMjxQ167bO7sRBsZy+LaK"
    "MvU7wK9Yo0sdsqykDllK6pBlFKiPgFkJm68Ey4aW5IV5u7iiKfn4+GmLGqzjL1qN/ZOTnB9+LToTczYurmzSRvkrxmeas8j8AH+h"
    "CP9KbwcyO6YAZMzBVR5j3EbFPNeZIZATonEH8wDH6UqSQRbVlHHQspr9NTwDVvO6Jibiwlq68FYFMLIQUBPVI8899urgysX5TgTG"
    "Qd+2g7e0vkGe57sBczbijyv+X1EPDzW32FDQndWjc02I0RQAGal1X/zbhgCUIHKR6ePd+pJtLRl7f5S3wj2Vd/rvTYYVCKSrVuNm"
    "yS02XxTePiPYWbfAk0Eh/HtHpw0NE1SH9vdoDp4MMHzcHqBR++vuAE3z10H1fjWvXjaOSzAE5Q07iz+YfxcNTu4qrgaVO+/DBvg8"
    "sm2awiB7K/nEdB7rSLxOI+po6ayhMM0z0r5uz9zorSxUYJE5xgCxIirNiaayfTOLvNxiTBaHv7Id3JStYHP4t5wOd7VIa47X/xB4"
    "fTnnUdNXRPX/Mk28RzdgFP6BaIOCA+WAKz8B/qAEG/3/D4PQZs9djJZ3gkQ08M5F9NKKnHOj/JDWSdsjPIuOvRUzNaWZVkydvZVL"
    "7woUa7BNNW9Z8cfNvdxLthLOktv9JaRv/w4TFrxLps6XO4/L6Swea3hdCcr7d/f3yX9xgEdCQgu8I/LsTcOsYv9p0R69Me5jwR5T"
    "5gOJtaYDXGpTTZWlkxJ5TMeXPkvUZBlcg8mIz9bAMsrrqjl3fhbj9rp6NqE0mtsn/+lmiMa0D5eoaH5WuZzOotvpIIxFtwjPodu1"
    "k4nArWveAcn9liqblymuxTILbKHO5YCrkW28oOpK/h6MI63nYPFfaIcHuB4lA6xXhqEYBOge8vR6me7nyN+WWbafRW7EaBO1W3cl"
    "X34Fc187jFzM8eE8MysXErIy52DAxO6cXuge7RKU1TzULM4Pd+TLMb/EOu3gU13ImqNnpbkB74xjFNYFP3HomqWG3GHkGhYnj+yd"
    "F18S6T6n5wfFGNOI5exNd+U3feUsZPacc8gXxIN76f4O8BW9JtFemjR5d8cIo71rmEvLgc1PJeyIEUlUCwpa+02aYJlBTPZW7Vt9"
    "Yhj925stLzQi70zSJxu+lTbs8V2arXk4mS/vMgoFvAuAuzUzY5yG+l8uRoYdYD9uRmOC6sfZJDWCC8/MnrdT8Cfpe1jT2QzRTqVz"
    "dyDDQanfyfY+VnpUungM0RNMhhEIhovO0LTWU49V9m7FWD5y8FCMiJcxgj+C6S920wzldlDQaoj8wPRjeQVQStDgFWdjqkvw4mfD"
    "xQLImmZKVnN80YaJ0HNKjB2bDoeDMgpFoesBUo1xCFNBTYO/HVXC/BLbydR3PrqmC8Lug9QK9NfYrnh5VgiGyzfrKeNl5TM4soW6"
    "d//iCV/kVcwaUBAzXE70uaxqBh7iizwdkiEhRs6C0VBAS9DDEl6SDtVS5/tqnlCmvXiOq8aceKCVoHZDIvnihbQmuVhsw8ODfC0v"
    "XCXSKVvJV9JJqcT2d1gXe0LYgVfLzJAkSyT6AMmI9dg/rF+z9JW5TGM0DqlRCojnYFM+bPsPJeVl83oZVFVIiHC1jWjVJIDIckG2"
    "IQYeLuN+yU0TXEwvtWwnO6LrZf4bKSseSwc236uMcSjjs15ZMpyhJHlLbyZ+4WAB6hVQ/dDlBB/hZsaub8rVYW0U7roJtzdbkHIM"
    "8KElt2rxEFvnN9bY+Y1YO+35vcxfjjX6BH71qbUGFZTh3t1rU8UnUbGqRpUSUdSDAEdA5GO2Gct9LKUvIqFvGQt9WuQ8LlLEyoQP"
    "MQhbzegCygbWTyq2cOJFBTRIiA9gfhTpXODdmssgoYZV11eNFvZWCy41KNevgfsFXzObU1kilEPAVqBtKD5YHhBMaXMwM6ZoZK1S"
    "YpwxQ1VxwQY5bLE6ICUlyKlwV8EYutagV8mFHGU3lsaXhAKvIkS5k+2deJW3Zn7ZIgaQMivwNTyFSptYynIMTTWQ3AwXHTpxxXjX"
    "B0jnY0rbBw+SUFS8U0uwsgnmFjfXVqM3lhRknoEzD1rEr3L8j61sIhxMsdv41gVuyL0fcCOxPtNmWB3e9iVw3NbVy42yY7dfJgmY"
    "ZVuXs9klrY5kiJ0Rb9ifaWSHOH4yjVyvsdvg/4pWlA8JDCO5SqlYc944G16oUQImHfglzgpmEcFSr6QhgS7VgfcvutPzIRMN0bvT"
    "rUCQdS/V+uJMW9M91kB0vjDetrRyZwJ8EDHhhlkk80xOu6uxOj16SogrKoXcZrdxbs73eEiH0QQ0wCJqjlSEBWe7Wnomnwub5EnX"
    "vloMAjPU6SyqjImoJPDumiF0Vhte9VVg2B6VvJK+ijz2bgwMf/T2b69+/P6Ht1pwR/b88Ky7Gi9bjfBEPIqU6uUFRZOeG6mNDnqE"
    "S9jvXcUM3bh7CTrs925Xdm9l85p154aqplsUOYWdUl+L7jKaOJoqeQw53aaLu41fLHbxI7OypuuYsUcSiP1IZ2QgWa3ilFXmTZSM"
    "zz94+bLxyE2Fhz83c/i31ThmX5VEygjfrrcK2xjGy+GUwPhB3HwYqWPG+mjeunrU8VeJpPBKZypERh/2r1/F118l7ucR7pWrRzA9"
    "+xST7lSozETQ4cbVgygo/B9rKhbhaTVBtdfYGBTiEqd5OTRBpf9m1pB5weoqNpVeocrj9xLa3gK39uEkZ1giAp5HKiaDwgXVVdGL"
    "wiyqX2EYTPwSF/UGFIzmba32+2MNJSFDUzFVXEk6NNE7JgYHdof81BV81/gLTMpVoi+XN+AQrorU/BJ4T5kZGC77F0NmkQPNl0O/"
    "b06Q2tW6euTOGs9wTqY23HUSpd2zwJYFs6BKnMAzC1YNCuWePlXXf1PLfuymZrtSh+d4bMYILuTEbrLI0sBIdUFlcjDhmMRbq9s1"
    "f9+dxJIQz/SKsMX4PATb83BaM8GLzQJmLG9m5VonzbYEJJpGHDzPpd0c6JF5cXx5EnSRDxj6wofgifYLthPn5kYFvlZINM+wr9gh"
    "8+Np4efTIpFh+mYd18reiai5L0b+WVCj7YK6+3Q4BkW/akGfM+9Qf2tOZScGl+G+1hYEXiZCdKpRXehMcRmjqapqKMhGostctMr0"
    "ZQaRzpxym/sQYPTvZwVHKBgSUm9WZsZ+AKkK983lyUmNMlRLZ1Aep9+YKRQ/ACHu/BM+cH+j1kJ/vLLpMfZCLt+vrY2Cf5/zIuAp"
    "c2UzHiOWCpOglLsgKe4RqIp5lNCVhi9wLgUKu7+wucpdodb4S2k2/jT/1MB6OQ63ExCA0TSGxuWNwpsKF/64O49Zz0iJO4VOdpCm"
    "PuadS2646d6I9F88WJfWO53ojGNmtB7Ho5NdnA1RbWdVFNWyz2UzHGQ2ukQtHI+iHXxzMTI3WJNvMxsg+B5KcteclJ/PzB12EqvE"
    "crEB1ZG/q/qPO+fGqKF3JzkExpmfGLpPclPg2pXtEVo5ZrvAKMPeYoG2lB/PGi+4raARkUcXXKNdYr6089PNtGW18ywLwnnBJn5X"
    "bAfvyHryXqo2RmUyp+m+wjasPaCp0G1YGMKDInpcOUyr5tEmrIai5BCLakTq2Xg/8SAQq/OAEFZVtBukNB2v6fjH++IhBdPW3ngW"
    "KwSmCRIIADt1GWlo5VBDGcR+IlI5sKKGw6WIKcg95bNnOJ9T6x8pedhRbsjE5aAHOyraBHaAZi2ZEVRv6/hIY0DUExGYiF2lBIge"
    "rlEAWRLPFLjmv1fAko7eEh9ayn8gu0ImXSHVHB9Zw/b+EHpnBBtxrQ52zqgS7lEBy7a+Vo67rdH/94nwKYkkZFM1zSaOdIBwHe/7"
    "zA1V9mMpnEfBqTnuz0+O+/2TmIMKOcuB6djAXHU350v16QRrgx6AAToO/95rke1p69/882QN+dWNv72zpd4osbslyJ2b+PKkjtR9"
    "4lks7SwybEZnkY6D58u8PaRCB0kE8bmYefsWb7XZFwNDH+p/BHP2LbvLJ4Aaxcpdkk68eO5+tWnE3WPW95hUeGc/584gsr9oauBw"
    "3ux6aZpGOIqtWENEbEc2XLzBNaOZsAVBCfWlKPymYOkppk2IhyXHgK2Kv/gnnDh0ucZM4EkN0ZOwEaA4xgb45ew4OqUnCfCj2jvw"
    "YQIS6fZGXYfWHHemMofaZoYsB6pFTzR5kbV9VNJMDiQdWrzjupK81bLiQoOtxdYjTvn8OLQRJ90in++VcHAXaPmH1s5+J4hZagmP"
    "94Wzt6zo6NucTjNQv5TfqLMh7z2dOqJw5WPSwiDZygGfUyg/nssGntNMJAfd+6luzLNInftUnCeEUKE38/l2vdEXUexzIuOpnDwT"
    "c1dpW9CDV0hWQ8YadeyZq9hQzTw2l7MiT2Ql0zsakGQerOulO78d+6xKYsP+mFok7QIbw69COm3+zCCW5/Z8yB96Fd9udzBohtMZ"
    "QcjJBiALN/NlYi4otRouZ+m7iqkwLkLxMs+sqiGJYXK/k9PbxiT4ScyCW5sGK4ImpT7r8UZdvjXiiZpa2Mcq6/hHEezt2KGBnPM2"
    "+I6PZTSushzGw4jDwO4PWIwKZnDIEWziulSNETNcH2rGd3Xv8c2346D+2PGJZqZuiJVUOM504Ae4MA86jUfepBIFQqj+1WfqBaI0"
    "sEyzZk9nnEutcj60rhQ4lNh+9shnnqCgcjqankoLp9rCqbXaeI2AQ8+HnVqd+UhvVV516HB7QWILHKlTCF519Vv+ybcTeAZSObVb"
    "jv5t6GusqwcSTzosEsHT5cyUHp7CgHIq0OF87guDRJzKgpxyIk9Nt09JJk670vFTkgnzC4QCrzt2u9dUw32ydT2yrVpxeKsP5vyF"
    "cce9xQz6LIHyN1yK3SQt71cnHKvasD3sp9jonIFOtIs3F3CLMxxyVxAIR5Pu+bAIoTyJbRmG662uJfCkoigwtR5ZiEG/dwOrfPkn"
    "bvyikwQqjEoFBpKPI6tf6FoRH5CyJf4V9BHkhncQQ8uZmBlGS29jljhJWnc9AqNUxGxRQfBiqZMpsJ4E+jSzyV+2OjzcpfOhVgE3"
    "x7oUn2ejJXhT1z3m+rQ1adJWTdmqqcAW1FHCm9As7PB6yOzfc8RYiFthzhycGDK9iasV24TVGUGWpDFYmEWEK+hsWjEFywp4qlKZ"
    "fzciqjs8EJbbD2KW7fgakSutpxipzneUThNAX+K2UIv4gTPkdh4E+S0suNNdvD1ooJYUAoiDoSnL9QdVsV+PzFYLA2LJFpj5sC2Z"
    "gmaIw9L0eDYewG0Tv4o4nd/N9F9ATJ8HRmRYFK3V2XBB6RtpO4o1jRIAPG8kJs1mUoO3zVdrF8M3sFBs14SdfaiJUePkzdJc3Dxk"
    "cLd52AXzRCdC5AT94c3haPTt7BvxlpGIRq1yOLUGDfvk55U5K8mzr80W+EmUX3gq0Q+Gjh4pNN4ez3b5RqS6I3kfWAeDILYyUbbm"
    "zdMZ8tF4D+ga05ARoUJfsnNzlf51BD+R51C+jqZ3HfQHeFHuj2943ewxT735Nwx7jOY2Cnx0bs7VlL8uaTPE4Lrsvg9CARpnDpt9"
    "KrQU5LoTYBGTaE26OCXDENoGWGYLCQMLLFIL4oP5UIwFkwjspC7Hv0ML/F7bcEgg5mfLa39hVfshSr9mfsbvQ3AX3Jt/o9/atK7q"
    "oIh4lObqDwvFWYNNjTvUteOzJ89TcDMIkEfYj7u7u5Z5wd8qnUAP1Cxg45n2u3VqIfM+SSUEgf4qBCpripPWm8NXP7/99nXj6Icf"
    "v8O/pMjmXtg9322YkzQdLpd/KjUcAEvbkZD9OPmJv+rgLm/uEyGS7hJ+t5rMPVEUhftZ9V6u3szxPeo2uarcdxj9gP2qaMfeVUvT"
    "kcMr05D2m1mvNw4QtXll4vr0Xj4AjpjFt1MZOjTAWQFuQQkIjqMuZeR1E+ynOnJbddDALJUbjTsgOpho7JKcGRuWPeHSdhpeIULg"
    "faBizBPQgODkEfz+cHYAbJXn2JzmrzpwJ+bU9mnAm00AKS8SNVCoJTIHPyNNmWrCxOdpqu3CNBFkPPu7eWuzHvKvRQKen3p2m69d"
    "hP7na7EFrjkcL4LsGwIhEgIweecuhZersWU4iw3frNJvUv1VeWsvuNvbrL+HXkW02c0l+J7x9s0506JNrumqL0nCJitDY1BR8v4x"
    "4earakR03pQWkDHU+xl/d8RnHr6pzzHEHVPysampOmcLue7nIk9pYBS7YkjLE35muhHL0Ka0yxdjSNPlfkaHGUAUH6+zKIeIUJf7"
    "ptlnBW3MAbX2609t5iXWhaXsjfKO0jy6Me3JRlvQ0pzZqqaA20tPrfayWuwhT7HoO3cXZgfLb1oodxcVlVND35/L+8J34nKf3ice"
    "DWLaI/hDsTmpWQQp0mq8K2l9YkNVtdK70o/r2dozMojRKd6VCRhFEoQ4GSh+xP76qEKlpLgZnpu+unC+d962TGzwd4XXn/ABGgjV"
    "Le8K4im1fXuZc0eygLZe2DTX77y7S0DOqWFdZKc3zz0Cxtl/vuH+jWPywVAdDqdJxgZDFsafLGvD5lwNuUQN1vc/IM9higZNzLB9"
    "QgaLjxphdAg0B8zbiAGantOE1rWKKusCLSgAYXSD8xI5O3u13AAkIJAcWIwElCNhKwupTY5roF+PlOdmFBeGcxrAPC6MjgxIEMcM"
    "U1xaHUcE4dxoKhqk+Ns+qGSYwjYIsyl6R25me5sNHCKyhBK0yP4w5nA0iWFtDd+2+An7qZlFx+f7qlPxNKervxO/kDvirRFf/S6K"
    "jL6V97cEZuP727x/HVjkO0VoM9vIpVcvEz8kSa1O51t5K4kFcfbjx0/yj3caN/nS9nEh4xcAwPYaTLjhYNlk0VbjptW48Ke3aCag"
    "IwShe7X8+z94hin6HWZnfi2+6aeH2d2IaQqZX2YoAM/DnXjoDHRhPLM+kv2VwdurPfGzhQaGKICXnAiP/kWICru9fYKT0TJgwnHg"
    "4FbDrD50tjHfM28tayaPHvvWFGmNDypJ4qrCu82zCuoLhRii6F1Mi6g2qZ0LDrDpu0o/gXuhV1OKSk2dDKmOE1WcJnMEqYimCy49"
    "rNKcc/0YWt3dBK94MfxZ4CroqWX2UnmduTOk9CFzVTDXsmKGPwvAuQfXAin+LBuzVQnyylAJ8s/gOU1VB+bXV/z5xP60CQ5zdKHP"
    "1CcrRmsyVBNOejG2pGsGXe8DMhmIASu00ueFxV/5RtwRHVg4cJxTd0irHJwpqAgHiAM2XwI1YcAg4HK5O2AIMKfCyCSsZNDB+w+b"
    "XFeCoLTcMYG+l1jx3OKCkC9bFEqjsvG9wu+9v7aJ3j8gx+1o2oeCnZBGD+I4eO9hghpsmAeV9l1em+aWMwNt9sfdyXyIHFtSZGIu"
    "oW7kzM+zYRYeF3B3tdxt/I1jKTUqaTGFd8zxdUsrPUmza62WR1KJ2avfZ/cnfEy+d6JVd4k9oflvHTd/HmcBPqdT8F4VyEExMY+/"
    "ZwJe1tb8XmDWIld8LPaEV0K7qABdpsl6TW0Tzbpra5TfwG1LEldjp85xIkxtgtFiJMMb/xvS8Ci+e9wOP191F8Li6Z9fEY0OZrBn"
    "+ii9Xsn9/cQcxTtez1b+1L2NFG/vtAiwm+Ud/uzJ8LKB89aJfiRO9JM1YM+D61Aiaw93vmg1vj++PKEcOs+ld5dcSaqeyPv/gqUF"
    "/rDi5NxI/oKcF3AJH14zqMKO5xhDRBfw78nuxajiPOyAz8AvY/rCb5EY7Hv+e2J2WeXbSoayWPXgVOIzbnhMA32J7Qg0ea28YQaO"
    "/Ng0g70d2vs1g7Mc+YdKBeLMzPG9XzPCjRVID3RXXZgtoZso+432WhrVvTmeHdg9uAa3Wxw5hgLL5ABr8fsgPKPRNzxr3x/jK0SH"
    "7Jorh8etJ3snnFQPgTu/xqGUAxClFmIv7Nd0J674DhGHe5InGr5jce8rgMOr7DVgBJ/Z+I78/7FcL5Pu4tyskqaUFoHjX8Hs/Gtj"
    "0ooocEnw7vFdmOMangoDn/J235w4p9R3EalSDgRafRiFZYOQ0LuLUsaxEqaoRcPSNXOEnLMdjDfW+y5MGB84txVJIBx7eCjZ7ppv"
    "WpLaJndHKF1/kwuokgxORCOs6pSUBdqPocN6+xLg0yV9Nr/a8osk/XI/omdh5iFTjyiEi6I2+bTNJXS5r7mE/L7ryp6Kmqeq1NR6"
    "ud8ScFJ57zvk3p/kY57Qbn8FXvBNFJeUi4V6sykQ6h97rOeyIpUJyX4T6NR4vIfnTdN2y3xXZMlIAFf7xuW3m97qzziLVRBFG6/W"
    "P/Y0HGvB5TI/2/qT6zWWzRF8ML2VD/gh2pMP+GEGuLxL7kR0Sf1Z6RPU7LSTpHBxV6iBjdoiIkjcPy0TdADkPrwuv2xxyI85kKIo"
    "Mj2coINp5gFT2z59l/lHo5OB8nEnLbRj7e/CY58M/xhXgf45WxGd/hxoYOYON/VCmWZa/oxPOw3zXRWpp7mg4m3v86K6H2RX/qMm"
    "OaHbHFzuYzuz1SleND6TjtqJrc6wFslsprlSDqn1SWW99FsOXqp9kq5XUCZqwA3WjCCzZpdRor39kIzsa5XbUpJeJg1bhL4M+tAz"
    "q4cEMkzAx0yC+pchcG0FRV2GT/ttm8QwZj0CetWmcD+Vqevhl53HPl8JU8uGpWA7LNiOC7aTizbaCtwq85rbdP212cz6rxWRv353"
    "KbhqHnWtK7493WWsaKAaoOP8x0fLC2ygboCvIrq53nB5M5QYHdzEGqyzGAwXoQ0y6EMzdrexX8xNHQK+HlYp7kLxbck8HBLJ+Wkj"
    "x6OQTW8arxopF2EUOex0b2NDoAvDig1+pBOmcM4EwHd2ZOwA7CbuAXSxqeHEvYTdxFpNjiPfXhgL3yKKqgas1TEFZoVcdR6853A/"
    "DftWmnEXBntj51VXsRN7S2qgAN0yABPogtLt1qpkC4l2wc3Mej4FOym7KbuLQI9UzgHYYh28qEYeGb7ZIygoKudytupT5A5g/M1f"
    "d1Q5JbsvQhIya3JNo05O3bRPK3S0SMmCH+5n8YQU1XPm8IQoKmW0TgGqG6pKzVqKuQYDODU5pkYP5zaeCagZm6lAXGoh96npgQdx"
    "uxjJp+zWsA4aXpvTT/mN2Tps1tT8l5qR21nu9nWS7TeEX4tqqSg9BqPF3ymYgeK+gLSFP14yVgEsjCE50xBdSQruSLlqwGaUFlcM"
    "G58hud7ebruo1Qu2NHxd/oaiic4zhtOgGopOMuhHnfXKJh1FETFepWh9OSW6jPSJzIAYsbAtMzyltThYO1bV6kD7wAycFBO4uSGU"
    "+aJmEqUoNoob43MZQhGOuvr9C0nfrIgLsboReANcHcE7UN2jRekjpIRXQ5oyB8HEx+yV03I8NCUKCy8AfE0j8vOltlWTYf3TdC/a"
    "MN098AoxNWBZ00alHjHTPsVMdfc0iRckHGFztHg45AiEEFrFpuN5ZTXdZiwsKDu2ePpOkmRLmxMms2x/ro1OaNzEzwpzkmzFZpf5"
    "dbpgtrpMr4OzXdQlGTo7++XsZ0bbfYq7/eFGWBhuC9tqJmrGvVofN+OKbYqbyVy/dc5Mm12ZKsHKpSaMBy9S1mVG2cbFyTrdPG9s"
    "dGqq0pjUL2qe+j0pI5R3hRC3vDy6FWMWA0glFzeoHCaiD+Kq5C7fgbdeik0meiOaBUbKGqOuA0SsOuyxTDBkDEQWRlKyGbFYT30o"
    "QeDHF9e2lueNeemIhW7Z0knnYjZ/MIs4/dBnAP/lRKgF7lyNnFMERGf+z3mumfKVQCB3Ahf9kzqd9u3dfpVhNuWVYwZ5JTqheVRB"
    "lMDOXusOh4DND0X63WX60b7/Cn+WweMyeL7smFlpcVI6DNPM1J0PGM8pw0fT/3MmOr4I6mVhkdANuz0ZOsRu0H2LwEFJhYyBonQk"
    "vVDyeTONchDN1y6f9gbXWhBVSeEn+I5wIKg3DZp3ZM68FXs5Ipfr1vwMZksyz45z5ooVn2qFxW9Z+/H/tfd2y21cybrgvZ4CUsQ+"
    "jbJAGKAsdzdoWUHZslvbsqSQZHd3MBiIIgCSEPEnFACSrWDEXM71PMTcn6tzvx/lPMnkl5nrfxVAyu6OnpntCFOFqlWr1m+u/P1y"
    "wsDqwaSfrv1KKr1TuVs01bZ/LQ2JNjNeo7ixGZzqh6+4xfK4ieiCF2ZjqI1BBZdwH9odQ+fLy0JM4Yk1GaJFFEojcFpbzP5xbPGt"
    "FlMmhRXz/YFLEaoSt6LdVaXBhUlV9nF8cli0yJkT5XohCKQ5QgLfKyXjYW2sGGEv8NIHg7e0mqRSE6kjoOxVxRoNOhzLYcugNQYE"
    "elEuVzKnLgZMG/QH5wRS7BheGpOAZ8ltPBViNh3OmaCLvsNpFa6uo93DMkw+AUqMfaGOY47b2bbph5tOBs12wGi21LICjhhBiV+C"
    "EutOdpejVknKFYJhcz4GffRnl0bd3A4wc9fMQDKw9M1t92XTOOTN1ysbvscBfZj+Rcmzf3LdoomajKoQzT+sSdMJ6AkvVdh8gC2H"
    "jGEiTYoUF77GW5yR6m6fT65amwUBUmhWSuitHJLjSshotckS4ouaosYzZ1XjrcudunBOqGmL6WHsTcp29Y9t37Aurb1FQRPaxHw9"
    "H0j8aop7EsbqOV6OZtxL6BCFPgWy3iHJes/Yv0ecytVD9tdcsIRx2UcvHP5gpNrBUgyDNHo2BHLmh4soAilTQxMhAjEsoXI246i2"
    "TXV3zVzwS4HFHoVQhRWejlfOqmqhZQNYYF75JUOAFjHiP4NC8hAkPsueazLilfMkTyGbZBCNI7VYU+/7NVj39IxfBlXhjb9vvJCs"
    "3f4MFQZSx/mQh49j2ig9xBsxdUsDHrAmk747x3qzlthT28tEgSX/RaPb6RS3hF3LDSQHhFBjd0eEoFAQErL1rXXyVnoabQsLScdp"
    "zeCyv0tkSEP3an1YSNiUw46JEXnWSYJEPBc4UcpwaZ5V+GXZt+ydTSzSL0ecpU4Q6w+hSuEXNgGdag5MHuIMexOESlt2xviTY9cH"
    "iJGeHGqCzpbBXdCAluxeYrZAPFiEPp9PhlXvXkYeVcE7Tjwcoz3RHFqQZ8Z6UpCCC0G1urhorwq7nVd8L2IVM15wp6fPr4hS5lQh"
    "2/iZXGIqzpKBNvL2G3CZ+5Zb2RFW5TifmKbR42/ocOPJhzYxSFRFD7/FQ3syqvcdGGcvpUnu46br3nlMa4k+J7LUdCMykL1X6U2S"
    "ggaclWFZvkbsbSLzhoe2FxQdHVHvvfDF756/ev/2eSZynKPl07DzXnqoaPD5uAp8qV0kxdjpTv6QeFOHVbkEjuDQAo9qiTyIxCsN"
    "NOAIYiyd6Py0osV8iAO0XIx8WSwVvzK5VsN8qwGOPOe/mM88oa1AUKqTQBTBNR4uzqCuOF0ObAJ+rFamFP/qpiJwlc4kF8tB4nVl"
    "WQ52rNX5oONcrhy0v3UFDyu5jV94z1NipT7fbk9xHpiQPuQOMF4lT5h0RAKUzYNhPMibKNRCUbCq+GcDrq3IonJxvU8bvKlw3RZG"
    "ly83ROp78kgr28jVJvKOLm7Dpnpq24/iCPGRyMVP1nuJE1r/dPQRNMHjU+ROC08cxUAQVAa3jmePg4eam9qRnFqGytGhlG0Sl3d7"
    "llkLn3fg6fklDu6uZK6ub01d07Suab6uaVqXGbqIg1CgX4zm1OjXpI6P7I3VBlmmr34MUYis3OTO8Y/Qt3fdz8SZy6V/7nCjm1WX"
    "T378LGz7O+jjl7H7MBW1T2th4IyHOXR/P5lNQXRG0CB/8hJ040wZu9yHcvmTN6e0qp8BAZJWkMQWcUt/0vgjtPdL79nGf7bJOmyB"
    "e/mJ5dMJX/kfy7m8jWbPYFOWYMDmKXbWKVYyzLfPoDCgEs+9EhOUmKBEN9mvLhdFfbx3ZbYN+yPx579EuOZjsIvgAOmfvb0wO09F"
    "k4YiB1y3+l2cOm5uyG1GgEacaSssz8WO63d7B7sdhtVkx2fR+jo8wB+P1f3pJ12KmjazlJVUdjBWlcKA5J07qbyOQVbJLG6mcVgy"
    "o3vLQfOkDl0x9ufiZmRdumKnLi5JzMm+8dSi60e43k/dtixDCZLGzx8hXR8u9sWk/QWGgbciP9o3j9hZbAjJiTYTjSRK7GkND7UG"
    "frvrvS233FuZ/W9axPPQaUtMUK7hQeww1pOhzkSaJbD3qz+6QGI73AlKpHrl6VLDGXRcbLNOsPpFqktnwkeeiamhfEa3dEJkbzPt"
    "uYk+8BpvZqoUolkq0YSGwR/JeKfFPfQlRsH/HhHj7PbjYlVsBdSL+xDQjOcezfA7VUssJu70GjL5Qj+yxOJillpyGwYizCmvGCY1"
    "on2RSOCqjhh1iyl2GyCq5Yh4UvXQMux8ZL1QjWePwxHjsCnLx0IfJbZX489PjGw7rOoHMNvWucsz1Y40eped8A03K/HFYJWt2STi"
    "ibnZhVGSCUBbinKlkcjM5PkSQsSrcwBmKHWw6r5lONc5CwBlEp4J9jk1DHgJcrcEZc5DNtpHaHGdREQ0O661dQR97LVUVDDDmvug"
    "DTDddx3Q8OwonNRUlogr7cZfWRaaz2JlKmvMSfybTOz0Vq0tI2Os9EEt4sFjoc7UyA93P74XVqdYaCKqcCESP6drgKJV5mEqbaBh"
    "DIKVlzXEMmB7hNFLrPkyenmnhjKubVYujVolwq0j6ZLnPfaYRWQJ1iL7ChSpOvOiDXOm5aE/WZlE8tawoMIOPp1H1myyx7oBLlVI"
    "3hEp9nBbsWkvfHpz8K8Qy2jMJBvgYoRoYc8Wd3IdIEn7YIlIn7yejFqhk4ezmGLTjIYIAw0y7YmyAS6jcw3uWRlHi9m1xN7G1flA"
    "COuVtMMYFKtyMcGM8vo4HV1KDaJk104krfMIhGgqWIvCxFuWsTMvZSLL4+qcNiQfTe7AUwegcQ4Ps5rnqkvpE6MtGml+VbQzm8fG"
    "R0kAlqSFZuJuG2Gz4nEqR88mm5286uN6NPoHbzIee9p74zPXNh9gApFgI2ucSAc7sNna9N5mRFo2IKzT/tofNcRRVNnqbI65lilc"
    "XpYIVuXwMAaMLnK7BmP0I2g1gt0zdCjwO9Y49yn4Kk0hmmM2709XYqunYdg/eokwmqxXbqALEJvhFKETRrmJ66W15FYfodiwdYJj"
    "pmsr3r55kZh1a4PrE+5tw4nwjqCqnG6YZnGS1Q7/fGh/ZnyPXN4xIT6Vp0FATULDDpK3XCqzXNP81IPZZGZhjjl2QM3AJiVR+tTK"
    "b4xv6VNzsYfbPfz51jigPsWvPfOrl7LgXkCpjeP/RuP4AR+HwCuGqHSgzEP1PaUCBbJOo8T/+B81Lq8SvMtXk7kPDICTRUrK8SGv"
    "kzg6ZJ3YZhOfDga6uX6oMy+EsAgTXhFfm/PH4CNMeGUEtw1QAufqqZ2wECsBYAlUWBJQfUpdiqnMOnEpXh8Y4w+WSDOzwG6SO3Ul"
    "fTdhwFUgeHxT5EKxG1k/JV4Dt9niZwyFsY+91EwnOX7JZyu4jPIVWp4GnyoURkEeK0Phak6fT3seuFm785jukMAWLYCbgxyvY4wX"
    "ThAboD+WgDJTocBOA6rUApK26ZghCdeqec9yYd33mX2ByRf8S2iAuuUHP3mfBP5p/M26r96Cgdu/Ff+2v41926/j3nBW+5KSyGDm"
    "dLSyU8/LU/m48R8WjbW8jmuziNoGAloDuYmph+Q4AJQqB1N7yM2rROb0jDAsHpwBcRkM+Wo1GYWcQ5HhPbwIbWgXq0qEtvIE7g2P"
    "GlOFuwlcvIjVi6UL57kHsGd80Rse5ReVsS8blzT1HHTnOUnEdUmq3ovx7IKZIThNrDLtt9zHn6ipnqUHQ9oTbsKEPgXGLC8Ns1ef"
    "emuAETFSVgpoXV5WSVscwg5vC2Y+ZiNGhWOzyBBUs0uH81MXf0ttbikysjTrZ7G7PX3KPCjUPPJu0ej5b3UfGzcMfZwsU3GYn8+C"
    "6DNMymhyWtefXm48jEXMX99/CKaWl5xLeSPstp/SzHomGtZxnlGxEHEQcdRfyEPI0iTMx1UJjDdjntmueWtzZbdR8OKn7SxXa8vB"
    "eysOZzd/43E3QopyDI48McTKY3MMjdvG6dTyObdiS3LsRf2g3NTqOte2g3sBxpRyI44Mh492cSQJP6IHwEvmSLDZfj+mJGYe8qXi"
    "qKWAS3COU8AMkFB7b8/adzBNltlQzXbNMWdqTo829/XoOPPIxiP78VaOqZFhv9ntxD8YJPKDWn6NDAF97BTSEBXdi2DG6ElXnkQr"
    "oFYsFi++UQkFyWm5jGVhaPtUci8bH9dEk5Bbi8TK5HA6NVROaAar6qwubT6LAafD9PNVQmMT1eKB83fYktU+dwrPkKJjzOdktRrL"
    "cQxi1rI5DCqjdDbyuiOnibol1WNGJ4FmHfMoZS/PVezSJ6WqNitEiV8AJLaBWG7c+gYYgG6C/ybK/58myp1/O4qcBQf8bMGv4Qky"
    "oFCpebCxi5Z7smGeoCePbyUZpgMWthQJJuLW3iQGbY6NNx4+HO0uP2ps22tbAJgsZtlgGSEYnY4EXO6FKypdQXKY8BL6Ro91BRTi"
    "5qwPcqbN6PMPw89/w5/vZhb0XT7PA5B83p9f8y4m2J7TclPn1Z7R9i7LnO5sjrykDrLWmEr8vzT9g3F1LEKHMFOeyooFB09ECIfQ"
    "3764YJJgRW9I3tbD9Nl8jmVySyct3uLcsC0RDLdPhWASUr163nj3/u3hix//8r7x8gX98swXvcaDwDhWnbO8eOKMbA+KVlbgzmRd"
    "UmlxfpqGPFQu63IioVp7gYO1ZVgXNWjcNkjCxjTMs+5/kgWa7YdRPiQbGpfVBlQtn6MZL41bp7UV0tnebrxY6adcjEIvrq7cEiOR"
    "BkMg/mGrZG8ihO04O4uOzLAwLc6FVNgQmeG4Mprwk2uZNh35MWPSXbhoEOZUNMsH5ixhDCGBm8YgQ5DYkPyQjdL2mkaCplJDlKmX"
    "SWXmK1KtGjufKTLR3HOJXWkQNzOubBpNrSW+pbRd59DBi413H7Z1ZeHo799Pe4ZoQmx9qyR0d2Aidb8Q8ctOgSbCAl7fXoQFF6ps"
    "lEUAwi/P1krptKQ68OznGX7pybngngolMb7uggDrmkhclGsh/9A2wot7frqqqeB+8zZVREd8nDnqYV3jzPvZgA6dpo5pGbN5Z6/s"
    "T59yJo6B1nnqEOU7TH+N9x8Pb4ePkbNO4Ca4gRvh2Sv2rAlKv5LSr/Iug9bHzUOKcd6YVOketUPkO3Ddwfp6y2oZUV4V9WKdy0xl"
    "jMHwo8GroVe8UmKjfgJNSTRB4jgjNkRxZzERGp6cN/YA9EWiNBQwEXfUIWNmQParkUtNmdP3nYxnvyYgORD094uDrbsV63Sbzx+v"
    "zsQ97qzNpDN1PsSjAXNHAEQ+wC9mVoCWnGORbxUhmQUOPwGY3cn86uhl3p5Kz2FPbZ6cABWH2D66YCSY7V/QfmWyHmUyEVCVwHu5"
    "BltH14+Oc+kI+LuckoCv948zOQk8rkTw721qAot/X9fsAOvjqHml/uUGA7/VaGInX4uB1t4+rqtms3FRyg4vUCjtBu6oWGn0bG7C"
    "VY1MgAw7/Kyu5qXA7wjQwsVJjVHt/rKQUhWXajWO5vQxeOQplg4KzSEbM/4J/iKg/UDvk0TMwbdLkeXmKUpA/BuUwAKUu3gT9RGB"
    "cpn9QCwA34CGgpkOt5nTGmV381oyiv/U90Q0Rsq8SN6Mot7cfsSDIVjrkjUE1Re6FU1w0Wmv4aZCaCTnfCpnEv5gHhnU9gS+Iadn"
    "W7CXECiF8PVy1OjXzvgc8L8DmUPg0CFnCE462tjTtrbUK1FISwQycFOkRoSmWhEw3H6KE+EcmSmdZTlMeZQ6xpTLnHNljq5WkIX2"
    "Gfn7sNUYPctqd9gldYBSexCDIbFbDmR0aJGd+OczBnPKnEhWAcRO9TjfRodbvC+YeC+Wo3oNAqPJHcKf9Tm16Kx9WrPhzjifcWG3"
    "1rdCuxnaADQLE1hw/zh/z/42CI7G1jo+mVq6XTgS27whGJi59SBhKH16zu9kIjFsKZZgz9jXodjeKG/cWAEq69AZief7wVgtaayk"
    "I/voydL0ZJ9hmqKudBzK8E5aY8JPBvtbredbfXBykHiifPENc8IYfdnoJqED9mwagY3bo2IHuBTFBI7W0d6f+Y4C3rnyz1z5Z0n5"
    "ZzmAPK+9jDPEm8nspIN7W7STVF6dWipPOUkkBDHMUsF2C4E35afK2h3RMO2zxbLTrUVEGhhct9qDf8jj9tUBLmgU+CI49IfPTIFn"
    "psCz/IGvqJGH/lxihL255F+DTltW5yFQ2yBEFi2Zj52vPcNrz+xrdYfzLeZHI//vPjGNrfEAGjPjhb2BndiAavJnuOOiAWWqqDdt"
    "vJY7eXL7BKlLOH3pUblqssCwOTw+zpl48i7BRuy2wnIMfDaepbKywClQ2+bLxEF4vDLMfeqavJcT411C6XJw0TKqHnXJxGekqazn"
    "4AzhuWNs+J8uy04upY6hOgw0nw/Qo0ffsFhci6bAFSAW6GI/XgCmjkcaReXVA8qKn0fyUGLZ9IYE/0FQH/5nQXWnWm1lWkt/K2xo"
    "FUoF+1IbvUzzfuIjjm+etfyPPESZHEGimr+VRXTEf33ZmBlNuasRMrTESnyqPK6XGy5kgAB+TxePDO69pyOVdpGY4Nct+gveFplj"
    "MkhEg1QStS0WuMgijdLR/p7csb8nPLRpf3klyZTuinciYf5u33zGaoVcWsxgffqpu+OVw6c7dAbD0cn6DK5hRSP8LeE8UWwz8byV"
    "iyeunCFlxVcrg1Z2/75R8NyAVItaJeSdN2CAN45bBpKAzrFjnIObAynK4nXeWV8eBu9ITSyE174TfWdlWHNAGb2kbzKwbdJG+Xt1"
    "/ZexLRFVJH/L1S9wRDM9oxnC+NTowLjvqx3dbGptwmaGXWbkQ33MjGfYu0ImRFYUT4gG5TGKhc2CB4R6OGgeKEmna1alzybXW7wD"
    "4rAaDlyoBIxSIwE8l4EYdiBEyUzs7/UGh3HWN8lEwBi5CJomRQsZV+qGv1jOTyaj6YNeBBGS96abKVjnybXGBWTtDdJSTu0joN/J"
    "gcYQE74rXO4U4ysceUZ3HuXmDh3lFKeLERgk0ICjIiKMi9BxsN7tjuV2O5VciSjqoIJoN95fRsFf+tnZKhdkYJOMf5gjDASDyAFY"
    "ArShSr127tCerYdnI0lrFKg3X+G+qjedO8tbqFdqjnbVEXJEVqqz06fr6UJiq0CUxtWqXtTdrw0w1ao4Rk3qMAfblQ8uh0P5ZF/i"
    "7N+KqIWMnd2CgYme4NmQozUfS3YIFaBtJpQ3L+j+VZE5w4yEtV3AwrbV9KfcUGPQ8tF7Ro3X7//y/K1xmzHc2qaTY9I2XeHMZJeO"
    "N6OZjDa0RrwVdPP4CVjVTpjZuuxKYndk5DFqWjcHyr62Lrd6+PnrDWdWbWIuJJXvpls7r9OtccPQC246mk1x09U8ihxsWyvZhNDo"
    "OLqZreeVZpcZ6G1rOxx6hFRuUKRfn77EG0eT48DoEz4qGv9BHOT9J97yY2Ch/4DVfWr6cHA7yX260+vdblpGVL+dtp0N4e1MFB4U"
    "2Krf22bN9iZd4ENOeY53iU+nB9l2iPaV4W+XXA9V2ly2T4tAF2LuGY1Ifcuw2S4R9eb5RBv3XWNW8aO5DOyQja1L63P245k90YgN"
    "qIw/2Yd1tfIVrrA7HeSi7sR6Difr8Sxj3Bbf+fp910orU13kSLzZR0p2i/xsEVXfzxpRahVWW3R9Zkpa4jvkaYMem4xKzaW6ZrLS"
    "rE4XQKMr2bvlDWGvWOtFEm2LB/N7fA9KeDx92lh6/kNzYtCWnsPQvO4z6pTuMrSPJUV72HCzn5BVCg3ryffz1MHtcPaW+eaJ9zoP"
    "tlGTb9BGSZbKzbjZ6eUlr6sPClH7xb5LB4ovLrrwIvQUmov99rDIhtctxoMLPdM56xrt8pwHnRFR9i3+YS43pdMW/q0WNTaLtCb9"
    "mYwHoyYdC939Ih975U5ve6A0+WgzPj+AUiM5gwXtt3LxsPGW10r4Qq4QC6O0zJyzZhJE4AbjSh0W/6axcpJCUjp+dWCGdZBTAN/c"
    "IiTLiX/POOFj+FvEQSMX4Vsiy4gQcS5i3bnIODI+/EDz/zGzs1OaUB0od4QWhVtKdAOr61vHEiKPC74udPr8LFyM52KU4fcgBxFz"
    "+DBV/2yh2eK9iF7IB06i1Y7+BB8QavF2S5VSnUB80GtbzU4iVnFnhb5LCE7EF5EoRZRZyLFh7xlxoRyOchwRCZZ/HTM6SvPMY3Ez"
    "J94nj6zuOkWJ5DqehokK1+zygwbHpjkvDxKSEyiIZLA8hC+6+y3jEF0wBlL+OMFQVPZt4xjSbzU+cK8+MBd0UeRZh8mcdbls5ZOx"
    "8NxdMlDgAV8SOd0wf49GcM7dQnV4b1nVJ5OAGZD2ssR+37vNLxZZbRzaWGj3qgXTLtqG3a1rKZCahixdeINb6xwhMoy0xdYBQvDz"
    "PLS9xM9awS4Z5pGbsFycwtsxxPK93BtZ8CzVuS5qcFkt235o2PZn1mCzhXs3ytqFKmtjpRxnQGB1nRRhtSJjtF0s6jS0R+uS9aLI"
    "16avInPL+oS1h/auPful5lby7aIG0AmCK+suN6Uf2Nb1FKN0yonBgOPfoenk66LIOcvrjpq9KZlgrEtqzin4oTVeW5dFjssFafow"
    "P6uHGAGFOp1PJvNLcSDgQIuDPFdq9Q/W76dxNhIOmQljlecpzWt/GbHR3tlXpSt7jVIgrDiY/OuEPXHISEFFTxu+8Iarng7OTkSr"
    "LeBJt4FPyif1uNmBy+j7sSlSmzi4xfiM7m7LlNiF07iQJeHyyEsl6vOMvPPDS6psLDrFI2vNwl37FXrcnqYYtP/vUkk7XeoO1sbX"
    "xIPu+HsSr7sNvl+DXIhSFryQf4TvhZ6K/vaZz6AKlY2jDj2KyT634bnOX3gU+PXmoRC5HaccFVMLhiht5TI74BC9lNPNo6NTCfPh"
    "YDZ8Vz6EzHj0gyprt9sL3nVHE8l6ako+l8/RHfw4Pm4pDtrvA2N2EyTNunGJ3CblbOTJpTTwLyU6vGrwo55DFTNe29D2speli31L"
    "EzM5IT9Ku3JgM6U693FJEGWdmU0McFCb6JidxVV8222qB5c4M5Pkid3SvVyWBtKmPCvHckwgbJidyPCZlYBxmwxUcBRzCl+GA267"
    "yt6lrvYa5S4/TtYzTog5G+owGhTjuWAK8aRGOcwvq19r07aZtSde+yfX34/LMy/RqFdm5ZS4mGlJ4LYjBWuUVZObYnOoyq9cAlV5"
    "4mdPVZhuZH6LE7apyTfMO3tEG4NrOVYyjHyglSHBRGVGSyA4EmPT3NDYPu4UXs123H4aXfPeoMpQf/uCfjeL4yT0BIEn6duiPY/1"
    "5v7YqUhQM1wk0LyZS06BVWEL610MzqoI3nFQlm60tmTDrEkrE6uadBhC7ESnuXcZVME+aRTPMMrpcmDTLYZeUdol370mSjuI3Hs6"
    "AwZ+Hte6Ts18qOrhlPr1Rog5saSTcrUiieDn+RD8CooeTia8Gmacpvz1KbgWWne3m9CfdmwhL1lguimmeRfieHdpt7aB3Xu+s1hh"
    "zVXCMyxZaSyZturB7xUqSpdJK1o2rcblKkKhFdAodrbOZajH0TW6Wum6bCl4B92jsR/JkaU5avfbj2ncE2RU33QaJICy4GMI5FGq"
    "DFWqS0TM9jYObL6XxBsbc83aKZMtfENjOFrhIZtiejgyqsX4Isnp4y+kMHXlxqWEDiReFivczpD4kjAnUn2KxQk14XJcGVxG7Txr"
    "zO3xVCVh4Ay8xjrvCKdxns3FaPJv2THRuPC5Hffbj0JEp3IQyEcL7K2Px5JrzNEvJPdRgO6//b0phTJuHNUiGN5f6AbIzVoH1sMn"
    "2CUcuNSd0yTxs306Yx+2NbPnlz3aCi2DnwP4ZF3bnDIpXcDViCoZ+lnNTLDHzJl/mR2oGpsxcrgNLSjmLMHEVC8BnXdhSZfQKaS5"
    "z3hWHYRJGMxv8NXmnODmvj+XvmLxYsYBss0LEMw2x5XTnaLQpF5ZSARJEFU0puYkv5gFY2pZQ6Io31Ktl5z/b9aeCtaktOkpfVPu"
    "aLpFo0z+BA73osWYrT3fLfwYxDt86SBsQz7TMH+vsG8+aYTfZWYj6IGr5SfHDk8TLgR2o/MxsqaX1yqU45CpOLRcfPpLD32G7ebr"
    "6TtfU1N/8gaH+GI52mxLOh4eRN6K/8keLGbp28lzztLMntAXCmmeEc6Q1LZ5IeHT9JTdsL40aW/5DrJ+m7YdiWDaXnvJj0N2rYJJ"
    "ir/wDefy2UMm8C7zZRwN+CRcaDS6IqiMldpHGea9jRbmhB8zvrE7fDEqwhHyAQtukNtqnrsx8hnCDP3Tyck4P1JbX4QiiaUBkWAS"
    "yzqpFxDDGRORGM9nHuCGoJ5SXU2a9UuNLo7Af00s670MPmkIDtLaHnzc3r3GEkIj2U7dWLZumSzZsjec1hzs3Fs+MGe+Dk9HXqRu"
    "V4TDf3oN/+mSs5vnqiGWxhQMJ5JVB2G93aDeTPFsmoDb5HJWNv9yZkWivLHkM3M+J1mfccSaNL5Nf1igwKUmINnI0yQ/NHWemcn0"
    "WL5PNcMloTbnYV2HmFjaNDy++1T1h8bJspyxerOZuLUkDE6YlXU0XayuDUNkN50n/od7kvWvicMXm/iFnkxbejz5x6pF4y2hzF0O"
    "PfjtzNifltNGxtOkJQ7bGR/sVsOlAoWHTi7zY2DgOZTwUlob63WtK89gZwqAPTRIIfTN5cOdqCShQ896zS1+2Kh+uwPPfU6Fchs3"
    "HhpiWhipoaHGZWdgQh5vFXLzC5T9HfH+/M4YvWXIm0kSVIPx8p3n7MMBIGsJBXv0yAHYDNfKVD3ywIfEFDNcqy2mNiYlaQjUyeuM"
    "+Zxu5uxmA7WcfxdZzr8Te7nrONe7I38DH7GOtVAOjPMscUWCKdthVrprOWmW/yS3ZzZ9902NrjF3DIWS/tExU6ycGJ6eS0ujXQAV"
    "vpV6x6iytrlg3YKTM7I6DodKvT6WbBqmMyY4XjTN99YzwkLiiGqHQ6xjHxK3HMUuwuhuX3GS8fv0Lgj5+Zh4uGH+mLovFuufTFpj"
    "xFEUcsdkpMcd20xuztGwFT8X1vM4c5pQq4MPPEw+8ND/AHcy/MDDmg/cREO1WNqhml3VDZXOH9t9l5WJh1wi7IVOIq4C08Kf2zfx"
    "yFrkW5pLCMmzq0K+EJRMBVKOspYBpm49hWX7SI1O52O+YhS8BoP3PG2Ypz0prUXop6d0yKh8XvPyXywlb0tzdqX8vMl2tZFfm0J4"
    "+6u2uYHFEVrVGdUoQdDRDhSsXZJGyqekhfia3sUH6bIjYgRfSV87x3npETiAa+eG5ionSeILKzbYSk1UDPqcrc+0UutzDYzqkyZt"
    "r4/zqkYPLIsTGiBAChiGt2yclYs05is0LiR8uy/s+JwRumQ4GkaJgBQKM1ekn9hi8UjVBXfmXTJL7lDW9dNGNGGiDjPD3GusLTy4"
    "3iM+CEY2b33byUnffRi+m2lH6XtArg9RO1H/9Ymv5NTb8TK3p6HjAnJudQ7si5dDeYALorD0DXOwr+sO9hoW7TcwaLXs2ea27NlO"
    "5oxOIqseqOPPngh/1njKk9bbHvuFEbDcmfAyj31mZr1mnV96clh2po6PiVgY/3qtLl2/BHNZy9MoQH6OmcnmYvXUQ346JW8DclJs"
    "ASlgW2PLgXSzys2PpalcbSVjHDclUBQpfrUOT/ph4z7THrzKYQigC8W9ELRt8bJhtXvRBroFH+OF69Yk8q3VR8Wj7CulLgqqUz1P"
    "RJkURiiiDBVwCRRzfJH6VgnCVW37TP0syK1y6ozLMesJRaf7FLBS0Iy2wbvSz0edeGHLF41vcbWe9lAFnTJMvkSLxuP+RUO4UCiZ"
    "x0T6qZ6IDVbfK63ROf4yjCTfPAqf7TX2iYFdI9a//vklYrbzT7s73qbnl3kdP5J7PbF9ny+a7Pk6YbNsbWXhZubi/P2HoFkLXB7o"
    "3Utz79LcmZk7s+2Cg6ZAHEbpyn3nPk7BI61za5QRfSZ2OPDhNAvkN3gyY5+iFr4B5rlcHdHVsRxaT+TQal4jNlcm3Tzv+GvaoxQ/"
    "QB9n0qvNnc1mPpPcbZ7nQMvh6VcrZEPz/BJ8zaLQCXgNnEJaQjydg6U6W5ZVlaQSD70IJswMsP8RHDng3SghZ49boDmrUbn2n7/R"
    "WygS2lHf5YziuoIWjdAXyPfba0J1qF9iprGrCSLNPd+zUmV9LjOBfuALholCJ77AZ/RP0yaZXBQ1BmioQA9ZfQ8NS0eCpobjZdQB"
    "I1fF68uc3jROfHY39judjh7djL/0KX9Us+Q9Zk0fMtvjX9Wt6F2jvA90bzjHLSgo5zg8SK3tQ2Fmk/6y3lpzMvlHVARHretGAKtd"
    "vivjj3MvhLS0PPBotoI1ZMw2KnuXzrkNo/MzxuTYIj5CD864SPnVLCzrLGPbDJhiYxIbw9A4t9E5chargl7tCH4XWin+o2TBWwDA"
    "wUb/3AvszBzHJ5+N+f4DjVcFFpxN5KgmQPimO8wIDRH18SHiXQkb4yWSmkXuRUW4XUujFbQ7UvWEojHzbO9KAYk0SKyYmD1zXisZ"
    "p29Y/K3d16xkxaQKHAKs+7t5ehCRZ1YXbFR1sYnPcEH12yJwBJvNQ9jFlmOImirB183uOzhC7Lnd1QxYZFbrhZi/XNrvy+/ZkIe3"
    "a4gMGUpndrsd73i777bmBAbt2MwW27MzJul7ARiqtWA7zwW1bHleCGwRVyoxL6JFcMG5vWu4uAs0LuYonR/bJ7yt1t3iIHiRFTyB"
    "FdiVFfMzkGwASvorWue0ld5g44Vb4BGLuZXK7lAdRt7L7g31XaYbieeyudeSp3Vey8CmhLMlzKk0K4P5lPkC0GcSTTjcnn5cAZaG"
    "86jOvWleJxOyYz6oJanO877SJhprBXvlcZU5MsMOD+a2SFuuh9I5wz4+peujiDWV/kLS3DMyOpF+sDyekFYDDYZB92iXUMQmt0K+"
    "bAUAxL94zgihxmDuaxouxH1aWlXoVg07xJGR/PReBmdv86sAam/ts9fbjErumydakQJBZlroP49r4PYBoh46ltpJwrjJMNvdkS0H"
    "7L94OhI/jeyb3NDo1QyrH0XHtNhb/KKyvuLJ+CVHjXh3O9c3cLiWCwwS3xfO0buu+ATFJwxp6/OnSncD9dOjVk2++6KOp5RTZXaS"
    "SW7N738hDDCyd89OioMoyT2eKG855C5BPx9K2eELXOg4pCUvcv54sOgyr2Lp+lSwsVZVxAb5VS1hFkOqXy2b6k93hV8HJxdQNsdw"
    "3V7CPgS9igpIuHNG5G7CupapeOYgwavKVe+QzHdBbNu9CLmDDi469N7RxudkZCbWcK5ZnhTXE1qXpZdL1epSX+aUqfGS4Cq/B+o/"
    "/Gbx74vZESYRFSRrdVy95iYo25aYf+s4iwytGZjWnU7m82XzitaMqBZb7MoggV57fpFrW8SvzVpZv1X77dJeQU13Kbe+aXCIoOvt"
    "0VIBbgfHVgP4Le+j93PPNHMTj0DFaM9XGqV5tUV+ZHgQbd0V4EJ8+e8Ky/4g5HzqV0avcZvFdZf1Y1a4WURcwF/hfl0xxoeOBDeN"
    "oe1YKO8eR+7kkQMTCwa8b98iDMYJBkUSG35kMrsJWuIjwQ+QXG/8h/9+zX//yH//9Pg4qOZyqPU8si/9kdtYqAKXNcrtx2AKqCx+"
    "AfyFu6QEaNCiJ8dFDafEuhgJT7yIAr3SDVF25CD4SGdC2dVrdmxuKbp+HVlull2mk2VHLHIxfXbBs6ww8EpDacc2iry5hGk6uguh"
    "nbsNkOiEc+q0cQKyaZE/AXAr4aYYEJ+HK1QSWopDbVlLW9RttvM4Z4bYZuII1aYyIYxiwh/OAwAOJDx2u/NJV3Uj6spURQcaxyFD"
    "5WMLqFik9K+JTsHOGPSRik6brDUaYKouVe8BBLIOM4rhZH7RWLFxnb73UPU1N4lRxTx8FGD6DgyYtgfse8kZfPNhy1zPFg8Menxg"
    "V4OO8zYnjGz0oxvXJ+Gg3ssDu2OApVwt4qRR/TjcFhb8SkcfA4/8JksTtbUxY5Cc8YF353hanmVD93lz6WZ42uiwXZy2w9MGGHNt"
    "5lM7/zyUamuWa8U9fAzntndRDEXA9tSsrLP6RXRc7NJGG7iTbczf813Mn5na2SjD/UkN0BKC9RsFnN9EjLCO85sI3mWG8zOxgZA/"
    "DXqABJkaWYhlONhBTIYfcan1hSZ2lvcHZXtsYRBRGFlpTnDQTkfsV82ExwsFgvw6HmXddySE8qOg/X8K1F7GOiY5gfnyB2Jt5Fu2"
    "TTzmo0W5lBzvJhApeL7eBLKwnSso26cLIYH2xzfQCOmPcE9yNZfl5roZ9ZdVEC3bypZtUCJVICFtppEh8WaQQwzherNNBSXCMg60"
    "xFzsDMRwxVm1y+GwOQnWUGbItDN2NYmaEWgPokbEIRwo8vnYMxW1q/E/RlFSbfO5aFXx0K0NoyuFwoBqLu5HVPON5oNlefmgxStL"
    "qzQRhLMT1KghhPJjG2LkcR7f5V4QFusFePZsBmXVvER5QzImY1OXH6M6XprIg9CQHNqRxXzcbvxVfGEv56Yq8SbXiNMTEHVjNvYA"
    "sBZYgyewS17CbxchLONqvprPxgNTz3J0tiQedjyfHZhECcv1bOYDUIbod/hMxd8B76vyk1qM3j9/o8nvEKe++EV+hMEoygSX08Vk"
    "lEnYwbgYP49nHmdDxEnAFCPlSY7orM1m0VUTUpGLjiHlTL7XCIbAEfMlNx3e791QuqIStHgiIF4t7cccXDA/20n1hC6GD/38YTIv"
    "V19/dbhcltd4Zw8twk7SML6tZXwi9iEJR7EIxR2DUNw1CMWZuNMLmhN0wu1ftV9/oH74Pd4Ha0qj8CHEC/nge/EmQCEoH4KE0B0r"
    "4n0QgJBgXItEYv79cEHWRxc8iMc74ECypNW8G8ridaTWjebK+2idc45Ef2Ldsq+C75xgiKVuk4BYfqJqsVJbcHKhZePUa7pvnMrw"
    "Z4Dj0bI8MDvIaTTpNyoJ6K5qNphIibOt+f4tHG6xAIl0zYbv1h4eZbg2qT1mddL3cUlM+lduidZETYUWkBMhodzMdHWDpJhWn9lR"
    "iw4qakKDOtVhtohmh6679X4p7BrQlqWAtyJxXYKwbNeDQKxMGBaa70Vi2aq8iCyhZMcRp+VTzzPMs/2kH5l1YM8aouSAEt51XLU8"
    "9IQxsfV0Bs6XdFDYNHeqFJETxR4kRWM634ymxM0hSn4+aZTDDyUi9Rub8Zy4/fnSBjVRBRzYcjb7r/+1bvzv//P/wtnwX//LdFSi"
    "8aZAfpRQ3wGxDZVKEzoDs1U5O5twmt51Nfort6EKtGg7FlqOEO7whYrW2Y71pevq2yeysGi38+dlZfkeUtzn6p/qJKWfqPeTYjcp"
    "Xc0t8Zpywwp5rH15ND6+g7fUDDIMbZHxsXhM/SIeUxiZ/3aa+jdzmkpWQ+o+VQfSVOtIZQUTb/U9Me5TByH1FFLgeVp5i+WgNpzk"
    "xhI2ojvgTksiaeWZYr7+1//sNqae04aNLzXKZ1Z7EPUol6FDkB556yz3RYWNAViU618lLNdYRmVMo+JK0++Q3mgQMcq2Yv9hW9WH"
    "SCfOeK80Ih8CbFX3FawwlHoopWQadHVRKWLBDjjayhtS6ucR20xlrgcxu2GQS9aK8nGTMNqs7Db0z7faE8lAvTzQTfoBTxKadjDc"
    "/pi24Q1Dz9d2qg1tb8IeqdQhD1DEdwBvAZcGObDKCYDqr0V0Ycw1bgDL3VLiYrRYxZMmDjs8cXL5jcqb+MI7WStPn4aKeFFeddk2"
    "gXfCCd49QpV4GJrx8b2jcyMQuBkeNnAge+gPgN04oZoN7jnr7+SORdhcMl4BbCCsuvMckj2sfN48ZQiCEIYrGPT50mTBuefB5hmX"
    "R5qTpXgxC4K/ZBkoT7Cv2BcokGkLl2nAw2bilANRjgErFz+i3T2fiUME6zSbpVpv2MeKJqW857mwoKEVT72FbFh66XIDJNIEGtqD"
    "iTesT6wC4IjXa0/inmv6Ua5nQi22dkWry2DXrs18zN6YPrBDJvoN1cAK6RQk/yZGQ+PE35EoOL1gG+KlDYw7txBICXaM8Wz07KVN"
    "39SKM4AB3o8/1864xEQc2syydtT91LKPM7llb7ODL3OHBO1lc0hAWzZpdnOa4AzJ+SpLSeSwKGfXP9MOwBvJGNYze9rmPAPD6YV3"
    "dCANrVWs77p4F+/4c9Ukx1+sfWgyi/ywMS5UDdGyMtY4nxNWdkS4HeoRi9HoNMw4CKv0HP44vFKWDX5ETn818dQgdtihScvgmyGJ"
    "EVDkbbbIQylSk9ZRqoblkGvYnUC2OgMWvbwWioEBnC7mX0//M+jkmrCzNXOt857D34lpjwkM6uTg5wNF721yx3FHBet9G5LCar4q"
    "J/t3WrSftTRFea0DtCtVg5xUP4UZdn370CM/FsrWWsR6w1sxgPqxhA10XXJsoFd2W9bC1b7v3/IBOYtYN2H6JfrIU7Zv65JR/6QV"
    "e+DvB/74+0WxA9If+Sfc92RKiTmlAbHXWL53Tz04n1mnGsvWM9Gay9Tfiknn8zncAmCex8etlExRk+dgqA2bfBCDEegAL8dMNDFH"
    "bHcgcjXm5mFzaafHuSxo2qMm18BpO8yditGd8gvTOyzAQX7OfjDC+xNpPMiw4HnZPaEqgSeN/c6WGL0sJ+u8IrShRUwwMqE1YnZR"
    "p1briQy8s57P05UhdEg5Uw+3eQD8uY3DbcK8YaFM+BzAl2zQAtdX+CEJCUvcatRwwo2mybf1KIq5sLxw28Ry+IENytGvYrCUSqHG"
    "rqvGYh1w4iZz12k5HHE8hjDQkIoVwRowKeCTM+zx+DTg62/BJHP7xP8PYHzn5ZL6SXuiXY/DdN/4E8jMBo5Nwhd7jk1Zjvjwvzni"
    "z+GIaVHVjFz9eOXCjk1TfxsQzJMon5Pp30HGZZCXVULdRX/ihad+HZH6iwM+Di+yOhnjfAHFhBB6+ITgAvYaovrDrnmCOuxTJYhD"
    "oDYPuzzPQVc74qv1OLzb1buFamKs1+XBFslFvJZy8kmNJPHoXytJzPb1cMtlYtBpYTa/aWz9nqIce+LTTaEuKwrm57mkXBx1j/N5"
    "FOaDC4sQ9wuR5z8JJzjbvwUHONu/u1CSTetDe8luJDkzRRSR1skJmTDfsYuMhFxsipBPumBcXgEb+iMHHIaV2mzl23Jm5GXUu42R"
    "Perd93PB03xWDMdAvgTYVqx+LYJD0U0gG6FymY4nNS0XqdpGiWzrSIt1L4GnQDT9Gmuh/SpM+TFJfhPpdJPDKKDCMesgl6DcfJL2"
    "AvPfWo//WUn7Mua0L7s/azl7vtHC8ckYfI75PMgywbVifTLndxPna3dM1JPtstJvkPYP/22l/cPd0v7hP0Pa9yT4ZijtF05c3/+3"
    "EM9/G1H+HcVxjvLZ/xcI5IYQ/P9LEA+GqsNjwtP6wee1lj55oyEiCvcBXlTdNjxT3Le/eMKImUu/W8sasvd5MvY/Q29w+DvoDXbL"
    "/uCUmB+2z/Xn76oY8FiAWB3wT5X41Yv4k+9vwmtezH1iFELeDuYwXA6SptqANE0hiaLEVUKOV3ndpPUs5cCFO0zjbF0ukc9ERVy1"
    "IyIhyG1tnYHpeDiarMrAspesxz02hDLJ2WY/TrQydhL0dZwk+JqdjsiAKrKztZMfxhbD7amIYVKzZkaHbWZgW0vP4NgKjI1iF9NC"
    "anUses7mNvYdgar14NyqYxBDOIc3KRQgnMy1GeAuJCyk4x15ZiV/LE15y2VvNdoNs2YOapLDkDxsfWmNr3YROEDxkmE9zITbdjme"
    "KdSKxNtrvOS1JK1dzdEzPy+R39VeZIdk713rgrueMWw6ejQzAr3LgitZEIBCreZGzpDuOgJ9kB1eMV4juQ2sqdSK4Xx4Bn2WIlqV"
    "Z8ilJ8OPL/leVkLOVlu1LDs1LL+fduW3aFZ+V63Kje+4DO8nf4SI7EzLJQ1xMEyclVtJb+dOmz7nrXtLDtrjnVe7meetDLKg9BkE"
    "3C1csuOPu475XdUxyPv5MhkOGX2RWmmm+dVASy2Pnkr9SFjMU6AQg2CE5caBTALO3kR4vsn7vvALqffLVreREupL5SmMDlMdRvZz"
    "/iJ30ruoD5cocWudacJFwC563gqVjVXvVHirQ0yaEBxjdz3IbBXJURZ6udYdaXrcWycfDJkQNmEHiAG4GM8uqiLx/tk2ifvbp+iu"
    "Dj3Zxt/YcBKcKpfUut4tzuQ2HeIW3cM/TzxfOP/4pOOSDyPOm2fyp4t1QE0TKKr+N3jX4KrXOeCQ+BR53khGMznI5Pxhz11zNt1z"
    "2Ww8jxhMjD1k3ddVGZTCIrbv3XYO7uaS8Zu28le5rbxNxfoZ2/xuThp3tnV/hlLmboeK8EY022wC44SbCsK/35j2BKR/qAveQ/5n"
    "k1Zx75baGytL7rc7rTCt0C6VTlads7qFPme1S6FzF2WO78S/zW1Dge2AvFN7cqorbd5XI6wu8ACxb0n1UW8SjVGd3/E0b1v4LPeN"
    "Oy/nW+iJpjXy7210R0wQIE8grObp08ajVsPd+6EckJjAt4sd6iU9u5blcF1O1HbcTPwbs8v/n+oS4gKtYv3SDqVUZun/FiWTr0/w"
    "3QwyS45nfCoahXS6kXxIIy7ldAuFLsbsoPNqbvOG5EFp/ilaotVvVBN9rtorp1pSiPTQt+TT7fZfjVdINw/WVauBuhvfGGuhbu5t"
    "0z7Va55uIjkZfhKS/5ABFVqcfVD1Gcb/I1kiv4GVvDUbMK3zFf89j/ydx3w1VfsmZ7aIH3rWT6epmgbsw80t5svOiXUkYRa+0ZR9"
    "qx7uCGBhLF2eh8qk+zn3gLLvaiG/vabvjtPSjacF9Ljm+HLnBoZQ0oiI5lvH9KFcSDZP3rrdx8X2A+KrWx0NX5lDAfV/0Mn7cJvJ"
    "y8o1dDxUJJ2VJxOGPr6E7up0jPxmTlprSkTAf/1PYgYRF2YIs0nzaevyc4DOVTlWLyUdxMKeAQMfjpR6c3asz4j6+S3hPvv/imif"
    "/VsF++zfNdbn83bRnagbZqfJfypgkPypwP9xEmTVedDwlKcrPos7/xpSuI3YSbNCi3P2nal9hVvvvxGFfnLnaN67kkhBOw6OvtMV"
    "UmCBSO9oOZhuOzXTjRyqKRA/Opn0fBULRw35YMsu2bvI+zbpu6dcJwJuESwUYLlCdNDGqAHG+NZpS60FizXngjwpBxesu3BkAQd1"
    "pKZgdGULwC5ZEkubhZgVIayUV2RczzIEPQYx9uAYx57fikJu0G+cMFsVFDa2hyr4Drg29HJtcM/dHbju6J7l5cS9peNVKhAlIdFh"
    "uufTcumjhVsajVWRS3UrYMJprucEWbilhhxoxojWDWGn8CdFJmsVpY12yQhZW6VGFiyTSkPQaGJ+Lq+KNPkvM33SUjXQGE/dP0qe"
    "QD9iraXZiFZhGkLo38ZVxXbJ1ZyGmgYlTc4jTbABSfpTApFsHBJUtLN3mokbbcjk7/WXwwVgmzaa4JiXxMUsL96NQ+H2YmPEUg3H"
    "TUW5scWBjLgY37PxQs2aLAV8A4rKjX/q+tEzg++Fv4+p1e7FOgCuxmeFWhm+f7UFs7mBpmxBncq4Cc+Xyx1NYYIzCof5Uc635DNC"
    "U2Q+vuFQ6g7noeAWCXGXe91jo35QToKNXaa8kd/RxEhstxm2eMLpBYdAwEg3ycei5/kPg4/J15VpxE24mwD7MEwpeqPJ8HGAscAR"
    "g1ucA54aN5OEostMDm1U9s5hjuaQRHNzcyFzc6EYlbYfCYaEZw0dI9NER0cJPsRHY7i5dM0dZt63eF+MZTHQhRET3LiPu8T0j4Hv"
    "MQTH0hxilOFt/IX0sMkjPu6wkmbclWsg4Aw7B7uQB++8DnctQ2nR7RbjltX4uYux5vM7l2SxPQm9L/ahDXff1EaWSwTkkKqPLWTH"
    "VjHh0a3ku0dOvrsU+e5RVqW2M/pcmBRrrOJNB4jn01VgBjors8HQTQcezTmymZ3SyBaV7WPmqvg9OKadIr1RHwPwI3dS7BL5G3fQ"
    "l4mWjFrd2a0r2T4jNxZriUf959DHYHf/b93mUDFx7DkxWUxa1wIj2tAMvwYLphx3JayUMHAQ4dcrG9SkTjKc/gxZcXwcOVlQCTTc"
    "3fHedoBBKYO2YlkduDehVb3VcOpV4+iSU9r2dgAM+sBt447Is2O4S+DLvoroXoCKQ0X5SBAQYS97EF6jM+eYofLtD87iPe44KdNU"
    "08XxPu7UVNP1q+maarp7e162oTfGnCyJ4cGLs3OUBQVshaASM+O35ZLTe7FqLnnQiuSsCkDcvFY0T4kTKG0NRVuWlYWkErc0sNOr"
    "5Xj6vhxPNDJuvqiM9LwV1UL8o8JMPBdjJjLNRTbllR8PtZAhCyNVNPuL4GySeJUBe+tYZ6VOkgHrs4KmgBuHpBLdJGkM1tppR3iL"
    "cD2cessKXZZ1cIrjUNG8T71FxPV0mQ+J6/HWlVdP16vHW0VWVHYTRu9JW067CQ03Rx8VYN3pB/kWXSCcgqG27Cc/YMPRF/e6HGjR"
    "8b2NT2mrfdDDMPEACr/UBZemByv4sA+GEtZ+qeufzaddfGkv9yXvLP2rH7RKIi8JurREFaqC7j2njVD0XPnGA2yeB8T2jU7L9UQc"
    "HZFx6nK0/ANcEqvzoqccMzs/ktQ8U8eY4ODlXJnYjJxlq2J9yJ570SfH5aycXDMjzi8043oY43QA7chMmkOkvdQbBTY/kOcEeHru"
    "VT5LGsRb0svhxUWcZkkjXqlVkLLHqlOo2o3DoBbslzn0zKAOEAsWo0GJRqg2iTHlMMxtf1iJMjxQfQEPgqNuOkAhgWs0xRNm4UO7"
    "cEU8SFxV2F0Zy0vibUaCjt1SNZppb0h8mAKaJGC6EEBFZP79XcQlscP003XJ0w0d20G/dkV1OpDKjDlyPOPDBFtOOoBmcYs9Nulp"
    "3JTIOZQF8J3+oQtBXlUX0btlryD2Zzz0HT3Rzm4YWNAzrQyOyByhFw0Sw6k1YNdAhjU5c3oOA9goyGgBokLaqyzJirpzNY8zTnAC"
    "PCYKe17iLm/xeqiN0zihBLFVWDv0z695yMtgsqRk5abFTCJ+gkfA03Y1n46azU2HS9ij51eU2Wvg9jdqRHZZEsAImbpCRf6ZHESt"
    "xll4ktiz5MxndWj5Crk9Yxzws46vODcv+EyNe4GZlzPv2JEtQ9V/S7cz3L9ikmsie4wax10mANVHxzXZqG6c4Op2AIhLGok7FM4P"
    "h81ZJ4OC+EEEfWxBGt2u5JwcWjzR8+vFfGXOIRGm5YcRZ5WJ+8DCcPiQNzodneGS56Pyg9+SoYnioSZ2s038RmdpZxMFL9hrpt9E"
    "Cya857VZ5NWoid2wiUGgiOeBZxZYGS8w2/SSl1gpS0yXqTS15GVWdkKLjnmNF1rZybzGi60MFpuac/RTlh0pIWhxWHn3IOtJxSSF"
    "TmRsd3YM0pySQXoFMMr0w6Z0CM/pnl9ZiUN1tBJ7jAst2Icvp9YAdnkxwUlnA3bvxYrrEZ2/X0UGAY7AXy81ZxdSbdqrl6NZjYXu"
    "QpVcF4a5usjb5hYqFB1dJD6IduyLnG6Kvm7VvrloQm3dt4JnTe33wEYxTdpXUVPTY+x27eSBv8fdm0HWHOa36BsFV82VnCXReGas"
    "DrJjlQG5MVUtQv1UugXSMdAvRBtTtiM9O3JlPeohGzL3OAnJR4Fc22oMnPGAp8Md57I8ny91BdpNUM6uPfOisHlVi5UKjId4bbBN"
    "bMZXe7w6OZQNTay7oipZi+xlN7HM47jKbgaZtOZi4HmDvYy8wS7EAQTgE4tBqDt+Gc/HgNa5ksgB46OameAH3fCBz6y9DHix9LiK"
    "mDGseTPkHsjuU3vTZHnQnlHD+fynYWZR1nSenxM53E/Ofa0o5DkClZpZEGljnYb7iBUi1WQ8GDXHoiSBuyGAiI+OrZ3aappOT/eA"
    "B2TUiICt4dl2EgGbcLN266mvbzofr26pbpqMqxUrnCaibvLKyGLlR9UqeKLRUvSIy8RKqloYecnb8Q3rDfJ5BaCcROOZ7ZvwXEWd"
    "aDSmwWA3p7FNuFME2QW4OrwxaTWmgW+AXeKaIwXZUdjjkC59ci5muMl4MzqcTI5ouLCC5hVdpd1Q/PTDCmjpoyGX+VSXDM17fYsp"
    "GQDidMBVPg34MOc8yCzXYTWoigiBeKUK4QcWConjCoUqlBXHe42GfmUgNsiDTeKe9Tb1HAcKzc0qCqdg3QEparwKiJNCLZWcMz6i"
    "OcHsroJZkrGZYmNPOdkK8ydTZmTN8sdgMn/mfiuq/9RPwrMcDde035xBtPkRpOdbOQ+eNj5iexcFspw1wqmCl+5BmC4pu+V39ibq"
    "y+/c6JRtN+nThCHH1feZRGq/w/6PEoByEXsmVFHyg4aXF8o/JfDSUeV4aRoSOSXMg673IFFJDjV/2fcmcRm6Ojww/beifTRn4fij"
    "8K3Jr+pY5wvekVYLpMVMqnfQYOuJEyRbb5poX9Xf+rC/GkwCZUwIKeyTc9qFNI04qYeh+Dr0MnmyXWkkbfVNKEy9sg48OjsgFi/V"
    "QIF1KQeatzbNYXqky0W1CtWq1qtwB0HdRlJxdd+fLDyJCGptXgt895cmOwShYKuxwZ1f3Z2Q7We2CdrPVmPJCju5ZuAel6tnuMwm"
    "JcztB+1slXOMFf5lxf2zPa+i/lbH22x3w7XXPxTdoy5TAzdeJ+X2ZnVQ55c73DDL02l/FTA9rOFfi1Yf1648J23stl1MUraFvDXX"
    "Vue2ptEYcpYJHr7h+sAOcRVJxPKi4o/tyZsTfhPzsIdXdaKqgy1Z7bCdeAmjsE6oW7uSW6Pinis8l9ySvdX0ZyBJAoaaDZ8J2Ar+"
    "LQqlhaaNgf6S77MZHms2qnelZgRXKB3F25HxHYTc7ed0DWqjDLP0ZEd7Gr/9OKgJWPv9joTPPBa2CXd4JT2y+cjwKKyv2bmJjpLv"
    "zkfq6unYueV6AhQJ6+I3Np56lUEBEUADOjAQgGqqOocXgj16NFqg7Sj+/PJNOV5WsmSwncvpyBF/jbW+fju/rJEHtpBrVv14NBpC"
    "l7K9AWvM1TOnJo/F5Cp3wXjbuy0n9TT0+Zn/vBD5eZVy6caMLj688mrqA8FnUuwNR5UvzMKaI/Ou7xeXk3K9ky3R60CYD2a0p/Cm"
    "dKi/ev7ix788e/3L2xevfky5eKJdqvEu70X+lsYSxAwDMphLlTzz7F6MKVUm5OSaxAEchcW2DMvoKLpBUrfXdbnDwjffVatmuu/N"
    "ovIViB75sPvCfEIoSf6pfI4mSdemqzNy0M7tGbBjtGfcmICT8p1xOFT7ZNQguWZazmywNrNx6pXNvs9lFWYopDG9jrBZRMrhKSoA"
    "SOJF8Vj5myR52OOvjTstfZIVLW4/ooS3IeUFcfjnqs32NL9tWX+/DjAUb2AtTNEheYPq+g0ZuRcwQ41nm/1mSYfH78SU3a8TdIN1"
    "R0fUnAU2dkBWWnF/PDsdLZeJEGyVWKFjhDDHZkLZ2ql6MR6IpnLK5+XkNEjt60934RybkXMI6SaRtiMkulyf75trpizUl+upd/4z"
    "VLhE3EaHqya12B5N5rqb87I9Baf2YqBegl803IskJ8r9rn9fjrfzn91m5cKZijdScbem4m5dxV2v4u5xLXd4ujbhlD4PeLqxsK+8"
    "osOR8h3qRUOlMzuWDTu55llTV7py1nj+85v3fxfBiSejF1ZmjfhiJcAuVdq4XM8uGKEIGJ1DlqTGTAe4GoYRGq8i73xQhiVwOrER"
    "ysZkPr8wnjmsRQVg22W5RL4ZWWlsdvdjPtyiVSK9VFNmYzhfn6xiZ3w2QczpAGLDh213C5HRMxMDwDSdRqRn3XpUZzK5DqvT8BCL"
    "3g2luyBg6XfkM8FmKXbN7leM6gtKMKANu6pBxT0By01cx3s+pZt2VZpk45wQ8BShtg8bD1oP6K87yXNx/4vz995e8rm81bbXTtfv"
    "w81k3wz3kq2FV/z7LVtJRqWJDtK5tZ4NR6esTgtEs9nJcWEjBLSr7wvnuWR6H0QRcJFvGbjAo+LCQHZ3GRZ8tn5I62f4UVJNH5FM"
    "imE62td/4QeMf7v67x5fHOcMUFX9HA4XbuIcD4YHH4skDKHaNlR1Uivz5QuVKSEVfhRHBTDX3vEHTjrHXqxqGIuK7ZT2OE1MrNG5"
    "RE21x5K9FsHbO6GCn3Ud2npUjK7E2JfKMXBwX9AKLfX6I0LieOWPrt07oYjj3ul672yh3N4GoZYEO2N0nSPq3iliXujGL2To/c1W"
    "9m30EZAQNsyoVH32CGwcUV0n4whdNKCFIIf3YgRmYd2apXOoYiX26Xi1stCJBlivFWSrtlHxoLJhfQbuByk6xbEF5FwbKbgRtnIc"
    "RB7sIthHF6DV9By8K9q7k4n0iu7ZrAeFYwwNTyvj5KeDjdZrrJ8rgc52VIpPkcZWleI7xL+OwUqiyF55zjIW/dM5Pg7tKujpz6kE"
    "+Dtxh/EWCxi/OmUd1OfKpUT6Fm5sIk/K3Xp5sqElchLlkaV7xLfJkudRAq6arHgdO/NwED7EzjjOhRKEKxObeQBn6kG3cQVp/ESA"
    "FOmMP6WBN+e/SP3B/NCahsoGKt6/tRp/zzrsckLtv4nuigt0I3XmQF2xB926uGKd5DFm+Wv8mwPYry5VdrnSf6/Nb3Pj6jo29f+t"
    "TR95TnJZExa/i8A77hL1IX808mZyWtDLywPUzlcIXDrAN8yvv0vBK++5lrm6Dm5JwZsM9z1ks3aFgqhnDx/DZRJbN4SDZwINxOPX"
    "1Nev7evXCK+hNw5koJsVHg04nPkKj6rLzJngpsyOiyXA6ACq6Jh6ropMZy4ugoiZ9lctVcYuRkukJx5PRk1ifR9HeaxGbkY2bkZ4"
    "GpCInDMJX6i7NV182diEY3kT+3MfDXhptZL+ZLpxnLhvG3giIVW00y7nJ3olJ/lhGKjr80IfW42XzAnxBo9p0kuXZfjrHLXBN4UK"
    "OC5Ndhu9yj0RKIUl9EL0pfAeSA//SZNbgLWqqambqWkfNe17tI5GwGtX9XG5alKl1hJYGaTSigjKhoaVppGD4pZWGe23yoyiEjwa"
    "M299pE3hBZOSNFuLaNHYes/BhsK5XPu6M/UUKhdVOnORSs1WG6jV8Go0M6agdRdxN6zTCOIC/XKdXLmON2VKYhkHduq2oAS2NpE3"
    "lvj1zld/QgRMt8NjTP9EK3dVsktFU+akuTGr7intqumIeNNZjz7R9AZ9I5sSmgJ5Zp342+32hh+UV94D2t3yoHFDexL8QdQDVhR5"
    "nEIbKjXG1wuC3/V4HQ3fKfae16ZlFayENvM7shjYdSKqYzz7zyD6gNpHJ6kxqjybz3GkqTlFLSHBZomZnk/BWd1nCWk07MkelQFt"
    "uc0961Op/umqJ6PfRKmi5VfRpyXkFcCCigrQJjuZjPrI7E3bzc6ZNyR0X/ovY94Km6gMYZ8Zwh5NgbUoLUNirmMJ6FYdeTWz7T/2"
    "xXF/+Juf8A2qtP0Rr/FgP0S0I/OOuM8XLeFKuZ+0WLJfsqa5myL4WryNsWSwj9vMM9uSwsT2ibnqn1z3iTvpc8P8tSZFODjuGdTv"
    "7MzfaYV03gXzSf6y4Wv23KeDYz77EUq6MLDvM31vanWS8hEnrLCUH7loBC5FRca/xLXcVOTsOu+hADrnrPKN5vfv6CyyeK3M1Dl2"
    "/1xTz8eM/uB86jpXXpYc5DVaNB/4VYeVNv73//F/P4hIgdg+qHYvwA/ue1jePRlIjve+aTWEVzw63or9M4uySVkXrsomippAgn/F"
    "6vP2uPoBJskRuiPQgNKgo8mxukDKfSeYu/GQkrIPMsTUrklDVBOKSifbnzvx/T/j/mq+SO7/2Vvm0xEq3PhH7JU9Yq/0eN1EhMgS"
    "48Rf77nJY6eWHk1oN7MOzUaqZDmzeTJaXY5GRvOocYf3bCpwBsMbOeCZJQQ9VVSKDUPdo6HkRgHWU/r+Kaf3QkSSwahn8g3SaAPL"
    "XiTUGdLFDKvG6++/bzWe//r8VQuXDSLuJPdWcz1LrS9LaKNqhkYq1b9yl9mXlSHPOFgxSj6tSn/RsXpjMYVv7GXlxTQCbt93f+F8"
    "gW9kdB2nwREI81X1y2w4Wn4nWFqB00tkE9siYnObGJg1PdySE/FFciLy2+EhCPajlT8/M6W7CbMyPz19R/vLOHG+I/JV5FjjFYnA"
    "C9g6Px4zh0zvvZlXiem2sBW2y+GwuVhYxd/Hj0XCos8+R1FwC2OxhZdAg49luKmAREjhu0ymPxYB7z5jkf8jCj1tHNmRXIrimAbZ"
    "Mk9LluAX4l1Ln1ik7G0kVRxN5q3G+ViGDt/y3BoWnC5MQigXiLsa0785PPsL0eG5EQ21GaJ8xTFzAa0acAfNVJibNcifzfGskQ/L"
    "avnhhNgdwNA8uRYTAhfFdqVt6Fc3m4dhhxosGBgOKuebrgZOH4gk1S7/AzP3D9qvYAiS2fPc1xpJuO/r0ybUmzj8vh8vhdn/6N3g"
    "GBbr3ObGkz5JS+sfS/W/USceZI9pT9gGuWAAgPMxX9OX2emmTVfZcY69iFi1US3mq9fMS4gfQaSfojLgQjgIDy7O17wW6R/WU+Xn"
    "MgBurZxF2YTM9gyOAJ/7fsSlGsHuBTnq9G01hdHh4FDS7dKIPf6HNPDWE+YWw6+OcBOLu4UK4rGgIuzANtkCUiT2QaLVVPt4MmEr"
    "wlLhD2H/khCFlQYY0jicUVEBWJdwdx8nC/7KdHcPp8Z6IhFG5+ViwXoZGLOgva1w/kC4KAIFGdEr1ZDNN6EGK13ay4GvdlGNC2I1"
    "AdDdRcAAdbhZgsxzTk8uOhiNJ016M5dXVU37nSiRyHUULNrJR4vy6srW65DFsXT3losDXCEnHF+BZLkiV7bIlS1ylUfHaQ6h9RrC"
    "MkD10dV1YfOJuLwi1Nkv6M92YPBrtGzZ4Zpoo1wZNenwKrXKUVlNjELl9IruITOK3kS6lLrv0QzHmfOEFWBW9vpaI2avrlh62IRl"
    "630L1wGPgWWkfo5YSCzlYXnQ/XB3eK8VMa/if9pjcIR9/tS46jWUrlz3hLS02M1BBLNIXuQHgiK1kCcv9ImhFL27bHtudt/sT7/v"
    "Nwl4i2Ht9qL/6GyfXNOnZeP6gs7r9YpIirGDqwecJ+LoPpH7jt1z/NddFRKOF/t8VcZvElebwBPYP2L5k80JgBdA1FGbV3fTd5oJ"
    "igJ5o6gLlcEAVwwlTevmjY62rvRWg2SHlSyBk/mV1md6R2XRQSf90w3VS3D0U5SD2jh5VuPpYjI+vX5LhbhkmxoyKFfNI/yAzakA"
    "bfy6iH1DWNE2EsSlyfhixFm16PRySZtaTMb55GK6QmfaeDkoq8STgeEEBL1I1tGo8rNsJ82UonLZauxzAzt/KjL5qlUiPRqQHDi4"
    "Fh/3I09POLjyqJ/TErYCXSII9yCgk66kb6m6KUJsb57L2hNU9ZeT8izUtOqrwmTzY6EeD17/8EP/x7cvvn8QfCWwyvnFX7z64fnb"
    "t8+/7//w9vXP/XdvDr978erH8F2zRMMX//76l1c/9t+/ff48LL3C6ubDGEua8zEcQV/Ft45z94hfG7Ixxq/+u1/eS5OsZ2X4GYnR"
    "w8bhGEz/1Z+fv/2ROvTuzcsX7/vfvX3911fhq+Vk1WbogqRPP7/+lV48pHfevev/ePgmfC/w6Yha+5fn3/3Uf/Py8Lt4NIR3f5+8"
    "8f4vL169oo89e/7D67fPYxXP+RlojdGb0JjppW5mW1jQaOXYcKfPsNd48B3EkXcr7E5VfhEbPHwHfrH5uNV40HngqwCxBN1P0KFe"
    "I0O4XBF3tngKNPeYlTEm8MLddoeY2o6fOq8hPdVYcxVrY/0zLnqxoy++yL7II97TgUfcXPPBgd9xGda+qJugKMbAP8XfttxLatQ3"
    "Fn/uhMXpRl1ZGoywLBy3aspCSxW3I2nFTRFrXNmZ7Q3IjjqcygHu7kQnWVb751fy8InijEADGFRGT6ZldcEPbnw/81HJHpbOTKKW"
    "nVU5229umJ3ZsAmHCOOfmDDy8zeYuUdfdyDw0X0Lvfbe9wU26Dkzly7Ty8koWtsqg+BskxKy5tupoBzir8gfKk+cjESStqFY9JLR"
    "tFncZnkBPojKxyw5VxdahISHRi84MHoseodjZh0P5zFtLZM8cghABEzycQQdZ3VftwjoFaL4yI/piyDkGJOAa3x9moNXkZiXhWja"
    "pTYv+CWLMJI/seZrTgicNeoKmt8iBpk/H68ClXkcgzKwQcfVo1Bo2Rqvzu7IVPcWzNNNyUFUNjwdwWMn9lYu4gRvEOtBpcDE0S8g"
    "Cm44czXd0x/f5mKd42w1TSqKoK2SbZv8Ml2HpWVkjvy4eto0p/haTdh90QqC7cPSaSx+bUZc9JW+XpvxVlcMF8nHNK0CJ0Q6rKyy"
    "rGovI43CapujoTDUflzOfYvmlPN+9CPRqX1MgPBv5GmK9u2GiyJiPGHBvOealxsNLHu1wj+UjxK1/4Eo57AJBvShNCC4R8PgnX34"
    "vfCONLDy4aA85S3SuN0Zn6pBHU0JQunR8OBYUdb4U8BqtDzkw7P1eMjZMRLMMtYeqvWCzR/GetFS+CeHjXYvCArgwgbPIswLO7AO"
    "1YJCJlCKUXwvHfXZIFbh7mMqKadUStLYrB8WNpgQj1pKPXv+OEYYBEfHbDfaUocOHRBRIQ54ozqqMStlTEo4U/BkOgJUv28YCgfV"
    "Tk9TB1SMM4WBH/FDIvjzfdNFTzVhmkhLBg2jh59iW70emeBexFMxZN82I6QYq/D4k75Ci8d4APUaJ42b0Hrv1eciVcMiynP0h6Oz"
    "nmFAmmWRsqn5ktKkXHHWu/YZt1ZeEQjb+he8xi7Gq8F5pggLOz0DGTL+xyhXzeoaYWX4/Q6XHk8OVcWsXI3EGwHDBy0+Z3k0j9gy"
    "byVi967s3T7LPH0ZbzhP9BpWEgocj4jkWMNoc8OKCY8Gi9cYLK6d3ECwcNfn8Ks+LNP81Uo+xc/ecW4qRzBPT/u8PrSRLsaS+Oa+"
    "7VrPC750L7NkynxU1S9JhiTBR0Ui46ghEDBfOmH1y/ZqVK2agzbLBEWReJ6AxdPtt2dROCpaMYPzHhsH4O+7lgCUL21si7Fp2oi/"
    "qI3cRVMLfrzjawyuf3JxsWnJWd/7EuvnF2/j8vVFy31G60TPvWJIQcGN7M9nfVs2KvIDCrS8j2sf8lXqQ1Ov/swVkXoxsXApwTZV"
    "k5NXlFNsBCc2K++DMnqvlZtlrxjfcXXdxKuDHYHKyQVTkb/SRVxgWC4v7NTgh1ScLSYV4TJXExZDvzovhyMtSMJIrtxkVJ5qCVyG"
    "RXDOnRO56ZP03GdQs56999NosYoroxmu6KBbiENVT+6CKVjEJZF3oL/QxYXa7ajz8x/ocfxKVVIDiNzjK+ze3jd7o68+Blzu9YxP"
    "ifhtnEXsUAQJWLKn9E/GZ7rVzbuXs/dzr62iDOoLIFZ/sF715/j/NHhTCr3D6Lg30SV+rW+ICiCxVm9wy1NNiEamb0Auqca3a5/S"
    "ni1Loo80VPyxPlSUvHjp7vvleOrRPKwIwbYz+8FQMfAwfcbkQqEfl+FW00LI8NUfm4G1jlf051k5S6hcBRpM52cwEplpfMflEho5"
    "nl331b7bV11D+u57KpWsGmI2iSpX88kaVKSHPGijPPXKUSVXupYqBUVuQZW88nVUKS1SS5W8orVUySuzjSp5xYQqNU7K5ahfzceT"
    "sEnmbpZsgUHoS2oBPbJxECKTc99kne55aPUhR+RiVHo2kruuRB8RMn05VXsmRNtbpfygL4Huvj/N08YDRwV0Gh9AHnE8Cg/Lg1bk"
    "oNyPW+jFgWXLBg10QV8RZ7nA+54/qYnTiotpU/sc1STlvDJy2rKjpVxGM6KsmQn6ENCcp40mb8S/IlyfxmXAebN4MEzBB3AufUDj"
    "FQwIV8nJczG7S7Du1uhGt1fv52J1c2+Y+vo89Xh35V4t+5r3yZR6tSayNdz2NvEZ82oFhtUzYphiz5AnGJllA3NHXW3g9vo4o/rC"
    "11d9lVSMB23PxFYRhxrxf2IjuqzyUVg9TbHmBdpUQCGL0LWnAVzo6jMUfUXo+Ru1X/vJBNs0hndM9UYKvpNygX+1J9QXEe2nc50W"
    "a9UXJLf+fOkdGPIoWilntKlonJGKSkpzMJE9DvH4pzEtpmTNMm4qT5G0ejQTeoIo4j7HxLk1g2dxQ9mUBa68VAwm+AjHPMBydMZ5"
    "E/LvntF5BBYA51wfcd8q+k0mo2vWgoSGh75RFogF4pcqInGVVwA/Q55I6VT/FGyT5/UXuDtL45VfCtzUg3WJ6PUxKx3EqUoW42k5"
    "HU+uG034TtK+eP399wV00CuEls+ByCThhQ4eXpO7XTrnLKMoc0ICiSTlyWQMcL6++5x3Nz5q+QjxzlCvaDt81pJjLCoj9/zDTumb"
    "skffTWjCiaL5P9tcxNgixNdzxwvsDhqbOmQaozehpA3eFTVPVCFTirQ+mZO0xkzroUuz4jXo93Q+3G8GBQeTCtkE4KVbaPwykXaa"
    "aKbrmPcHacDAjR+7ILZW2jUfRgOQjxMeKfwNV2sgmNMO4f0EDk9YQrFlYH+pk+pDe/mSdnyeoZz7DOWQWTyizFjwq8s5blS2QjTm"
    "9YwY8O/nXqNEB4SCfXbZ6ocuIZErS9IIcOyGZ5OGeNo5XH43mkyq9DXxvAd5Cd/qmfCBp35cwZfmbmQZc3qqsykS+ArL6oWenJ1o"
    "T/rT/R5+Sjd+3vcGYDLa8IteI0s6KiHZgXJ9aqyZ+rDyZTnC7L3jR57upSGF+/J4yB+TW2/ljmuqvWCVZp9pIIr75rjQ/KodsCUD"
    "+1xYVKSgT0hQi+CAy5YaGkmEaqmfgv0+G/zMD9j4bBehCX5LQwDwnKf8yNeDm1fE/aTmJXmYe01N29n34GV1PsXU09/kXQ48YTek"
    "Szr85pdtFvUO+XgYVzbkiM+Lf4xaikPO4/RuLDfGQ7liesiY3LDIjWh3YXW1NN/Su/XylDFGvn/+/vDFy/6bF397/vKdNOLX52/f"
    "vXj9iijDfmf/673u/l63e8KcHjXvpoC57v8BxgwnkQ=="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
