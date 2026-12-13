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
    "P47ovwmLsdS95z5skf8DQ21X6A=="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
