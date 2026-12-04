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
# Diagonal lines, as in the dashboard: "centre" (through the centre of every
# tree's crown, a wavy line; never crossing) or "straight" (along the planting
# places, over the middle of each crown, bending only where a crown stands off
# the line).
LINE_STYLE = "centre"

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
    { designFt: meta.designFt, directionHintDeg: meta.hint, youngTrees: meta.youngTrees !== false, returnRasters: true, chip, diagonalStyle: meta.diagonalStyle || "auto", lineStyle: meta.lineStyle || "centre", rows: meta.rows || undefined, area: meta.area || undefined },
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
            "lineStyle": globals().get("LINE_STYLE", "centre"),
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
    "rrehv32KU4UnU0e9SdYAXS/Sai11xLqmT/SyBpgI0BWBiZzw1JQPmqRW9SSCfJJTROxC6XLF1Jf5SoyvCERywQFS3syF8FM3"
    "WnMWzXoKqyvXKaOdo4WPKoWDyOTVTEeKejXo2PNzfeihxrmj8Xf1OUm2zocZIDSU4M/0+k3hdDEpZRdqh+Q0hDp74izbOPCq"
    "ZUHJGZnOQR4VTUtn2S19po+vSqernaGVYexrbgMMIJRBTLcA8tQvf5XAaBM8WbvZBMoLp092n5Ta5IISEOYC2yCdKmhTuDBa"
    "SSjV9DFTBBsq5/dx3WlwvvSqe6m1rb0DqmfZXRpZ+osSAtOLMHeaPF8qrxOM9TJ7g8Z7O5yLf1WfrO8BQKTKWz0s0uTYk1LA"
    "dJyXiuVDoj6RyjVF+2jSbO7Rf6XRTU200NMaCr7R63+41Nv2sv4SdfmExLzTcK1FfS2f38QpK/OVUrLZmXa25PVVdhQkG3Ex"
    "tnriVeDlg2I6zTnCtyi7vFNVIFyM0dNCuyymWaOxolIm7VCqlf/TL5fL0LzSoXBZeRQuq4DCJc5Mw1/GZ3dnI2JumnAzquOo"
    "wf9RrwYJMbp+XK8zODR6Hm9ulAbL3Vp5NHjT0nuaHzRKG4EnnCTzkMEQLpiPoZ64yXn3RZdYBTCjOYBWHcv4dLhpXYNRVf1X"
    "Sf8N7Qvb1jxKzTWnrHlmTZNAghyYDRuN+ZylAPccSb25v2FUlCFVHZJcAb+KTEi2V87mXRYa5/yeOjUz5NvZKbPVkVhNAwBv"
    "bTYpryZs/Gm1jzVxCPaiavIjE/xyx884KzYEqBfgCqLUuD6fVGVwomK2eoyRDomoVRz7sfM089rq2I5oVh3y1r8hxL7uPm/h"
    "/6/ZGPB215uGr30MoW61o+a9JmXNu9GRG6RLDt/ureJtXRVvw9OAM4FV05QAVrU/4UncM3O58qnOZO4Gk/l2c9VlnKIoH498"
    "JJ+JhsKqnZ7T7ETOAYbbwcgkyJyL1VJSlvUp8k1MSk0TY3UB8F3DNWdliUfJJDFWNtUauE8yE9MFp18reV0UY+FPUdM7s+RZ"
    "gebkrpLTCoeWVorFOkI7Zs/LtSaOBbasqObCoY8vMJw8tRRLlKh2WrjkKMK8ddWfxRT7adKQfp8NxT9ByvVsSyYWE3SG8yxk"
    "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"
    "/H5UJWMzYnY5QcyxMLlgNKaLX2bfC2pp3AjiS5nMm+qHU1kgCJA5ZrO9ayOeRef5MQvPODBLdVyHGtNNJ1SXODXPOc4ykMeO"
    "DRsrgtmvdbT2aq8ALkOyowvo+AyUydOWBppVaYSSpEAjHpy0tIvGFbPD1XTK24FjN8tJNb5pFc9+e/YznbGvf/ihzTm4Z7MR"
    "+OmOejK4AHEFdbmy9VhVgTuH6dQvT8YVIpOO3ee8uzEN5L3tETevaDd81hH6EpWRez4V0oXHXx8Ovh8jq8ST4LLLRYyIxrB2"
    "m15AkUQClGmM3oR7XfCuCCBRhSy6pPXJnKQ1ZloP9yXLwWJjTWaD3SIoeErC345EBbfVVYr2HE00bzjM+/3UNnHrm0lEZUOr"
    "/x3x5Fj7PFL4N1ytAe9Lu4v3xfHs7Ji9Vo7FnRD7hB8MkhdVM469JW84bYWq95/4ev8vzN1Iynby0/kEaHdyAHumofMTpRrH"
    "k909XArV+GnXtWg4Hq74Ra+RZb1gjgPC1IfWkrcsCwXzIbp8wI88maAlhY/l8YA/Jrfeyh3XVPuDJdRjJhwo7ov2oSpHO2BL"
    "BrJ+WFTysX4AmhuU91cdVVrstS4Udd59n5UH5gL6AttFCPZvaQjgbvuEHyGm3vjrmVdEVdrwkjzMvaZqsux7tPBPLyaYevo3"
    "eZcNQ6wyv6qmNLTdN0MaiqdMU6vamgSZyJIYSIMBlobH6aCSG8Te8i8mIhx4T79p/BZDrK6OghMcLOdntGo7rR+e/fL0xavj"
    "Ny/+8uzVgTTit2dvD168/pm2025v98ud/u5O79GAzy1q3m0b3lD/F6lVIek="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
