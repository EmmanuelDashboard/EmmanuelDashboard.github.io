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
    "4adwFwtU5uj+iA5o8kZ4DalDcGxaO0MvRvOyLQO2tQlVQ45YCer3ARc0NZqNnLSt2z7S/fDq5TqeYni9tsjs5R+YhyJmkjFnxj12"
    "aizCO7RcT+wdjEC/aLlO2PJ69jKeugLZ4XbnOGWtMpoDAJ0tfdQylnQp4Tt1dJKV5XiYK5ZuztnPON0eR6G/lCBMzRHpexqGxFQb"
    "1YIU3ybH34FTtWJ8tqnmduI+7cpTqN2uA9BWdzmEkIxBSXr4112R1cqksAd/dU8n9Lu4sM+78ryrloxTM6mv1GD4A1XybjKgj+Rx"
    "13ncPQQEjJuK8Oqayqp/ur5NX2bE9QuXNb/Pi+j6f0st5B4uGyBeSrzE1f1TQemm/DEED0kJJRgjhdFLjI9r9V5X55BkWs3k3PJC"
    "y5iNstEpJk/KO/KXv/FmW7vDzE7yl1/OP4Uu1Mxi8+wdBpuy7UZvkxc/bY40OVg4WT5dd38SKau6mzcnbPzvtTIlWwH8yt0dQ1rW"
    "4UHXj4BY+NaqNycmL+WQdyE/6fKT7qHOTKk22Hnl027l027lU6/9z//s8xmcy/M/5TzKxszIeWLWQmqxjIaecSa8iVq/jDPnTTJg"
    "PYKPpDk1x5OQFWRSqYGd8LR/4hPTx9eqr6c8htE1/4DzFJ+2frKlS3TdEqr458rBXsdDbXr4XD4LB85Q8rpLKsjrx2yhsXyDG/lV"
    "PXSAlnsU1OLWa/5++sQVBsb/mTufPaTPwMLFGteu/bNsiVDdAejSFnGpips5zSbHMRYr5Kzc2h506pmsySXQyjOWJ7eTdxkRTTBd"
    "zPPhMw8rCJwVgMkH1yETKKQ3iE0WsHSpz61KUdUgipnCDjAe3jQpM3PMlcGmKTxZT4/Hrc2TOrmi7e+BV2/CjV1+DWOnTtsQjO0Q"
    "QEjm/4kRENgt8eEjd8kN/y6hiQ9kYYOtyHVVQaw0G6OulSYPzDnnwKJLSBWteHHOGz8+Pv6NxmGy9M639QTDN7IDDKDyktGJvMH0"
    "ZDBBvJf6HIde8dpePd8/qvcFeKnm2vUEwO/Wp6RkCTpgsdo043077/dNCcVMq6PkfHGfOtjWZMh0TZMd3cU27re+XHJtmRM78GbX"
    "Az3LPJFQ0ch3sWm3FDiqvTGKXzJYUVpXKlcpRCJaJbLNqhYkBst1JnJesj42mNiYEapSobtJ10GjSh+1SLDWHeeGsAp6ClI7EGeK"
    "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"
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
