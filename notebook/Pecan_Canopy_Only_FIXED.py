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
    "wYaMoAz2nswyYOenxY06aK7XSnxXGm3aCWKBs1pq1iD7E5hm/5Ta7JITIvnitqKh5NpT59ZlMR2VHcgQv6ZSPo8cjZB6MqRFUsIE"
    "t+eJflysY89cgjK+1U76DymdWicIah7i0KvoLPP0kJxWeJdTWJnE09ACdKpq6LlOi+/anFf4pYSe2SwfPb/Jdrj0jFSMbpjMdbbQ"
    "QT7IsolUde3kMmTJJSvhbNHhDdMvYb6qZneZaXLi9ey/YvTEzv1f99x/XX//kB4Mt46pbkokT3ldYqAEjRQWY7RIyI0npP1RG+RK"
    "a2INKVR3uW6mYnyDIJEJMROY7nRWECdRldZOY8CC0cm2wp1nDoLjrnMEPNDYYGfO2k8S/13qypm/qCl/hM+OSF6ThQzmLFJeROYf"
    "AlpaXmYjJUOS6gEAK0l0xq1Brih+AML1xTIrS82mZSXAYN0D1PINz8pgyczqk9D1JGHQTJIF6UI4WxCPnhdg8IhgBd51vC49CQ+8"
    "jN5X+qnIJhJfUqvi2xFJJvlo1aKlGl1TxKXWNPeBofthMq9/hPObaU9ueMYWyxEpNDUrk5T6uttBQglsgd5p3YYZqUH2UnrH23wP"
    "ufdnWasknzmDXR94vE1kwbLz2V2pd2p5sWSt6zkQcN/Iuvfv+jVkxiyMND2g/4KxPXiSZw326cd65OkV+zdlspKHgn7gEWKqPzJ1"
    "ygVILlOWXDBi3m+rR8jDEGWmac2BmND77iOTNJqOTGdOY4vXxLF41WdTs8/eHJ5hzcmxRomznXnyjq1iNDv0XKTOeVdj0TcPQdT1"
    "ORJ4HfHmH+ejAd8DrabgoQ/VFMpGOCJq5YX6mzGvhLDjNEI6em35QzLL1fZY6sRDsv12Kivte708KWdhG2+qDbHTjdIRNaR/V+9F"
    "cK/kd4Ev5UboMC+FNbMrHJjd6DSY2DyG7/evQEF0PAadDn9tq689VV9L+YtyDXMDNDxUm52+9lTVJuUa7dzJXSH/3CKlzZJYXk6q"
    "BJ87926UHVRdvJ8sRbyOsoDunCdC6pWDqUCrZKDOSWi4Ofd0vXr5tNVyejoNKIxoPFKqTmA2tqSsc0qHPM1WeYsoPsHtcq5mwbLS"
    "OiYFcb17YOiA8BNc3k8TUslcSDWBcRvoOfprH91gy6cSUc3llt84VCJEDVIhIHTFayej7HtqTrA/mibyDSPp1dBChdwiFduHzlAe"
    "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"
    "UZfqiZ/08FmYdZ35omkDamKt+58MzTN9tgebV2XzQ9AeZ4+wIi0bMmnSYsZCMR8wx5wTy/dFqXFvtrALykBBR6TjPLdeMhhOxXVm"
    "0HmOX90hu8vAHsu4vTZremr/VPWp5OImhAnbZVPrgHuYOGR3IJAQDYDO1ptiPR2pPgcnvVL41AuMh2tRtm8/0N1NZMkhy/l0nLbt"
    "mW1rrzpEGgyzFQ2Ey2tHS4H67yfuNh9I584/d13JCXIzj/P3GklV/H1w983VP6HwKaYC6HY8XSdnFYIKONlpNejqnE6BnaBLIFeq"
    "ux6HlvFWcMPmUSXKow3k/Zoyr5zPiqLuwaMxFYa5yYFs9uS++P5AZULJ+T3/aOt1uq5a0vfv9p27Id2a2i/hSlDnB9N9MYDqihMq"
    "ShfLr9VyMpvlo+c32U5diicWmcIGtSW/p+oKvyubE7+H5kVVjJ/13U/6HvOeDbd+u4cCTjPSIX/WfWIXPHHnIOBXrX7GmSBr1TNO"
    "/Mi3YQhpUtC2uqS4frbVJW2lpBhaLwYd2zKCaLhLGyFjAhh7gqlmAGMkmvOM0YAxMSNoBC2gY3uxYyFFkI8b63XjR6qBjDUixh6e"
    "RMGRL8jNg9OFI/Vr4I0jdkHr/QkzI4JpaBPQFDcFvSAmzwhAkEAuK6APGzJ4+xiHPRAHB+BwML4BzaoBOFh4A29B9eJMDbzh9LSH"
    "XlF74ZH+Q322J/8e1WRp/Axur9u5vKgLHOiDzOJm95McNmrWQMf2J/rmLF4lEjZJhdWzrQqvaPwo1bSCrrAJF/lArsVayICq19xB"
    "5Tm4z6le44mgL7b1PK73JJAXKXkiC67F4nF4Ol+waKfX+1Nn1yOYMntkemQUdnZm4pTvSBW0c989LP1yVQ87NWGOrs9TkfjQOYtj"
    "g1UhhTti9QZi9FSE6k1Epo5KJJTcQm3wfmVPGiXhXxt4hshsQbgBK0nmu2RUIBkMMQpNSlsSUREpcRJMxx77xaUSD51M6k5QLPbC"
    "5F6M8vkeB7aakA39VmtNDKkEXrBF4llVnx5jE2xRWbJaj8lNJAWtHBZOWMwHJPOLhaZGbqV8KouY3Mp2lpy2ex1qEJVif55s/7sK"
    "sqrqriyLnw3iLG5/lET7at5oHD/25FmlSvhII7x9P/FfcqXciiCLqUOBOnVjEpVQfyYp885nkgPCzXDJ9t8uJ6iPSry3PP8rp394"
    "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"
    "Ill1ENbbDerNFM+mCbhNLmdl8y/nViTKG0s+M+dzkvUZR6xJ49v0hwUKXGoCko08TvJDU+eZmUyP5btUM1wSanMe1nWIiaVNw+O7"
    "T1V/aJysyjmrN5uJW0vC4IRZWcez5fraMER203nif7gnWf+aOHyxiV/oyaylx5N/rFo03hLK3NXIg9/OjP1pOWtkPE1a4rCd8cFu"
    "NVwqUHjo5DI/BgaeJxJeSmtjs6l15RnuTQFwgAYphL65vL8XlSR06NlsuMX3G9Xvd+C5y6lQbuPGQ0NMCyM1NNS47AxNyOOtQm5+"
    "hbK/I96f3xujtwx5M0mCajBevvecfTgAZCOhYA8eOACb0UaZqgce+JCYYkYbtcXUxqQkDYE6eZMxn9PNnN1sqJbz7yPL+fdiL3cd"
    "53r35G/gI9axFsqBcZ4lrkgwZTvMSnctJ83yn+T2zKbvvqnRNeaOoVDSPzpmipUTw9NzaWW0C6DCt1LvGFXWLhesW3ByRlbH4VCp"
    "18eKTcN0xgTHi6b53nlGWEgcUe1wiHXsQ+KWo9hFGN3tG04yfpfeBSE/nxAPN8ofU3fFYv2zSWuMOIpC7piM9Lhjm8nNORq14ufC"
    "eh5nThNqdfCB+8kH7vsf4E6GH7hf84GbaKiWKztU86u6odL5Y7vvqjLxkCuEvdBJxFVgWvhzPROPrEW+o7mEkDy/KuQLQclUIOUo"
    "axlg6tZjWLaP1Oh0PuErRsFrMHjP44Z52pfSWoR+ekqHjMrnFS//5UrytjTnV8rPm2xXW/m1LYS3v2qbG1gcoVWdUY0SBB3tQMHa"
    "JWmkfEpaiK/pXXyQLjsiRvCV9LVznJcegQO4cW5ornKSJL6yYoOt1ETFoM/Z+kwrtT7XwKg+adLu+jivavTAsjihAQKkgGF4y8ZZ"
    "uUxjvkLjQsK3+8KOzxmhS4ajYZQISKEwc0X6iR0Wj1Rd8Mm8S2bJPZF1/bgRTZiow8ww9xsbCw+u94gPgpHNW992ctJ374fvZtpR"
    "+h6Qmyeonaj/5sRXcurteJnb09BxATm3Ogf2xcuhPMQFUVj6hjnYN3UHew2L9jsYtFr2bHtb9mwvc0YnkVUP1PFnj4Q/azzmSevv"
    "jv3CCFjuTHiZhz4zs9mwzi89OSw7U8fHRCyMf71Rl65fg7ms5WkUID/HzGRzsXrqIT+dkrcBOSm2gBSwrbHlQLpZ5ebH0lSutpIx"
    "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"
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
