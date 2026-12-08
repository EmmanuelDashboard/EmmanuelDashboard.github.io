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
# Diagonal lines, as in the dashboard: "straight" (as the grower drew it: along
# the planting places, over the middle of each crown, bending only where a
# crown stands off the line) or "centre" (through the centre of every tree's
# crown, a wavy line). Neither ever crosses another line.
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
    "eNrcvetyG8eyLvjfT9FS7LV3twRAAKmbSVEOyZZsx5ZtbclrefkgcOwG0CCbxI3oBglYSxPzNPN74jzCeZR5kskvM+vW3QAp"
    "2SfmxKxYFhvdVVlVWVVZmVl5eXDvi+he9Go2S+frbBp9kxZnw0W6GkeTxSp6m43SefTzWT6f5/PToyifpadZlM7T6bbIiyif"
    "R+VZFg1Xi+siW3UIEGC9T2dZNMvKs8U4SgsusWQ49N9iuY3mizIbLhYXRygcRb1ONFpMF+tVdD+aradl3i5G6TSLymxTrldZ"
    "NMlS/C2OpfhBJypXaY7+RMt8k02L6CxdXWVFmVGfV4sZNygdzcsim06iWBpuRaerxXo+Fjj0v6vsNCvTMl/MW1GxyKfRg2i1"
    "SMf04ywdL64TGiiNIBpN06LIJ3m2EpwouEQ7dNiJrvPyjApH2TS7YnjRJKcRxN+8/yE5MsM+y/LTszI6ieht1KbhrTCM42gx"
    "n25tl7RsWkbTLC3KqBfReNLpNCJspzTwjKCerqg/3LfrLBsX0ekiaUUjmgPqwPg0KyywEBva3YeEboK9oqYIvoyUAOezmY8/"
    "Dxw1mM3LaWbG+6gjX4uoWE7zMhpSd6NZurrIVu3RYl6uFtMpgbpOaYTFGT3F6Ha5WBYOPKGgZbtJOJXmRtQOTbSg080iEGQa"
    "f9yJltN0XmL2T1f5mNZZWtDq8LpuWjuWAstFkfOULCZRdpWtPFyjUeDfDHdJM2yh23pxqp9pCuaAEI3WJS/964Xp1pNOtKWl"
    "dRrFq4whZOOEO1IcEXKKGc1gK+LFR4trPQfaBCbtj1MqNteNYvsmG4bmiRY2VSlpttEp6g69fvXD259/begp/X+Y0o6RZe4Q"
    "PMxGi1mGBSSNxpNpehr9+tPff/z2t5/fvXpFC31Ku3V9ekY7BsOk2jTMg2j2P/8H7Qlag8cWFnVyLniMstmy3Ab4BfofdqNN"
    "dNCNJqXgn8AVtNxGWAnYPqkFVaS0foCzFLidYkETDBkzxmImk4a/ypdY4zQs7HIsiOiaOuL3yq0EWRdpSU0K9RlnRX465x2D"
    "nwXok/SJ9umcdtAkXblNk13T2KdYFcVyUYK6TCfX6ZawWF5jpsyAaWPoVJuR0EwRbbOQeHcmx4T21ZrRI0uEl8UeqLzTaZ7c"
    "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"
    "Uuxc94I0dPK2WLsM/fdA6G5pxE79QzPwztnlDsMvvm5TB62FCuKxMEXIR226A4dIkWhmAN4XRrSRYbvu88i1yVDLrGXE8dID"
    "xsFZ8pMX8sQORP/uvVJ6jNgxZy/6z9Cn6bWpn087zY+92qzNsFhznTjqKE5MLPV8359K/gz5ULnJnycfL3H9Lq66hbDn/UNi"
    "k0nriShoBEd0yCGwpW37QVEABJRNHv0Y4JoQb83ieC2j3WLesl0YFmfN83yyuJL6bO9MWXTQCynmhohPFKSRTZXL9q7Zcjo+"
    "vf7FFKOyHfNsUK1bh/gB5XgJlPUvy0zaWmFMDweGHRxcs6ur+WEzqRh2GhFEg+vS3tEK6JsyhOylvjfuGlFLTKuzUIEir/LB"
    "So95Sz149f33xz/88uK7B8FXAmW7Lv7i5++f//LL8++Ov//l1U/Hb14/+/bFzz+E79opDV/891e//vzD8dtfnj8PS3NMDFYA"
    "xTzpV356/ssP5ktvXr988fb4219e/f3n8NVquu5QqHDysZ9e/WZefGbeefPm+Idnr8P3Ahtq+OK3f3v+7Y/Hr18++zZqphyk"
    "b5M33v7txc8/m4998/z7V788j0Wq8zNsGiunmDUul7IqXWFGf2Qi5wnlsF88+Ba8wZs1FpkIm+ZMGr4B8W590S4edB9okRtr"
    "w//EhuoXmR3oi3hKqARW/5iEH+vo7G97kiu2mqfeSi80mCTFWPuhKXL0YldefJF9kUa8LwOPOJXWgwPdcR7WYxbvoJjBwD/F"
    "vx2+l9QobxipLyxubjSVNYMRloWjRENZSIVxO5JW3JSxhoOcR16DBIiDF+P5+jsRSc5K27qSh08krh8Sd1CZeTKr6gk9uNF+"
    "naOKPJq8WlI0qetqvt/a0uG7JZXpZ0XvLyTd0vPXmLlHX3bBfZn73FAhgO+Dda6yxLfONkbIg79KAlBBfKSIqiTrWlG1LbH+"
    "HgjjXuABRoVt8GKYBGzgvGcYcoJxc6JgDrPOshELTMOtazTTrUdMzFtphDzpcMPCNgDwEYn/jU8N48KDAmArkH81XqMG7UBG"
    "MwD9HJ7MRkBc1fJ9OFxu4FsyVCxjlzaKVHu20eeP+at9zZ/ZJhqZCw0zD9/HKlcx32NTsME5pArbETJF1Hj8Xl4xy8IacvrF"
    "SXETKmFVfT7gICwiS/l4ODrr23XdqsqU+uVLcpNyxYm3Pib4MX6FkciaX1CNXY7Xg/NMEXKa6tvIz/E/Rrlq1tfwDsbvN7hU"
    "pB6s3Lxaj1ipjOGDpEbJeuwjUrDet/l6/Lu8K4/pKD3m8YYOvF+4AzawHxnuyum3Wlti3BTTx8Y/KM66uYGgPCrH5EV7DAUj"
    "fbXmT9GzN5RiwMNzn54e0/qQRnpXeUOOj13X+sqH3r9MnAidN/VxNRzCKCAnrdW3cyTv5545+bxjJOx1a9Cho6YsEwMC4Plk"
    "++25YMrarJjBeZ8EQLhtbNiP8HPnomhVU85xO2ojddHWgh9v6BqDq9lRKjarKHnnMbts6+IdXL6atP1npE70XBUDkjA18ngx"
    "P3ZloyLfo0BbfVz6kK9SHtp65WeuCNeLif3/Gru637RhIP6vIJ5WjXYdD5vEC6r6IVXt1qqwdW+nUAJkDQQRGOqq/u+73905"
    "sZ2w7QUF++xcbN+H785neAZApmZW8EAlU3Kghu/A2QIYK+u1zbIHJiV1X2/x6hB/TpI/Cxd55IcYYJpsnqupwR/tuBVMO8Jj"
    "W09YDFQukmlqgMts2gbHu7GZQeAxBIEEWzC7IVbKSHJTDKqym3S9jTvjGS5ZhK3VLzbQUuiT6xgS6WNpbYsLvVejLvVXXB03"
    "KRNGgNk93iJRSuRog8xULHB3K5EScWvIIvELQbHSJNg0yeZG6q7tfjUuPFyBmKQfIMcakJ9ge48iT29VdZ1cxiHu8WHn88v5"
    "JmEuxx8sLyMYTmQJcul4ky0bHwoOx9KpmHkYtgzSSOAaHChbvZBZyMgUxGbbMUM15oS1ReZ5ZZHvQKMDXBaRtvOGNpqvoQ/S"
    "fADyHzTvwR+i+SbIQZr3QA/SvAfzN5r3wJTmOxPe6lBZZHmIkittZQoQv6T5V00gQszgujtyV/MNvJSeob5RB/INquMuhyAI"
    "YYSkMmvgzrF4MlkqSE8D+R6JYadb05hNY5clbrfWAGRYur0oioNiDL1g2VbYAME6MjbS29Zo7zndXTBrDGaokoR+KpwHo7JM"
    "vNH6GM2IKT4uMk5PFg95Kw9CfMSZJh6XJ7lcQAbDAXbhge/yeAUDIl3KDWOY3Q0UY9K9EZS/1XZcnOvde2GLOQ8uzxvytlOx"
    "IYu8q9gVqm8yXLEd4y5JhtDUsEpXuq4Qck8SQFp/Guoi1YzEJgTdJ7EDy3Cox5x2k84lyWh7W9w8CUYLNk04JGEKdp6nL1cM"
    "Mg2tBuQ2W2o++FZGS730APA3lDy2XmkG4eT5z4LYAEXepFIQ0xEoWzjqkcmmTd0Tmj1uliyz/KXzDo5GVrPuLi6O4Cbc4hxG"
    "gePLGotb51K0mxD2tZvDWc5qVYwVv2SSZ8hkQfXrvNKY5Qor8XipB3oS1vWUnUUwWuYzPVvnJr7Oc1zFPgz+ngiIMySoY/Qf"
    "DcR3GtspdBqjljhgFbTVbXLUoewvm/3pnDR7bMEeAfjVJgZ0vCym/XcB4FNeIvUmXNpHFuzPJM4TLfSNee82o2ve/EAftWAy"
    "1fzkbRloRkYKv+FqDbY/TCFCT5D0qtHosSPQl7l731ePt0zxjX4s1AMkqh3UJjaLVxn6gSwfXGlkGqp31PMlboxS8e/FOs0n"
    "xrNo2R/gr/KsL/0aozRPf0lDD8mk3IoOCup/7eyEgmWbuEkxAiOp8naJHQUmrZ7Ky7ToQUtqVKsHMauQ8BGA+/ao0P5oH1BB"
    "BgaqEFQ1vVfciIRolH3PLG2DzsJubq7fLxYv9wdGruoTYY164CHAac2hVCEvtTuA4pqoI+FAI61sa2a23dZ2yKe2WGLq+bfR"
    "ViKdxKG0ZwFS7E9EnT0TFpuVVYyb8Nzfac8S38k4jTIt4A2PPAlPkSRw/Mzjt02xunqW4Hu028zkUNvF5fjs+pbur39c3o4U"
    "ie+XD6Pru69MXf3T/qfjj/3j08+ZSE1G7+0ILv0/SXyzHw=="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
