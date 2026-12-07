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
    "baMKhhVY1za7NaYLuB4NAL5hPajsAOvKZcQWZgfq1nYMJ9ihy26TqPbVWVTn3UZx6nRXPkCkwXW1SD9l6hiD5UF9+8yfSx+B"
    "dDJnma6YgGB2WG9Fd8oEgT5xOp6UNJ56kk/mKR4dChFF+ZZqZfh6qnYmdgVp02NOkIk7QvIMRT9+Dw530mbTU9+zPdyegHiH"
    "Lx2FbQjm3baCv1faN79phd9lZiPogavlZ8cOz8pMtqIrRuO8qm48bPqa9VZihqw8RSobXzez10niuOzJG4aTrkbbfPR17iDy"
    "VvzP9mAxS99OngvIkJQKIxLjuHkP/LzQE5H46Sm7G39hHOf5DqOuaNuOeZCouJfzKmTX6guO9KYvfM351Q56NJ095stew6L4"
    "TbjQaHRFUBkrtYeKCOdBFVA2z/CgouKYzbTu8MWoCEfIByy4QW6ree7GyGcIM/RPJ8f6Lr/3nYyfhSKJpQGRYBLLOqkPpZ8i"
    "xsG58/tItQLcVDGsnI0iG6ZChsxD32f5VKjnasb/EuCv/WssITSgff56a98x3MKyN4zw48H1+HYWHXmRukPYH84N7Z4KBlCu"
    "GiACacFwIjUkLUIK8urNFM9qaO4SDaJs/tXcikS54+ujo0aSuBEcsYgZYUwsf1iA3CR4WgBRjiJMTDLijBWXakZARmNEQlOH"
    "gsTL8Ph1+Lx/ap2tKhJxRwqm56d2KxMGJwxrsVDKYIjspvPE/3BPsu91YjKUNMhMT4guyPHkH6vWg6BCxMBq6HkRZMb+vJpF"
    "KXI1Py77eVjwDccXIv+wi8vglONJXIbdZujEE3H6ANjMJmvL4oDQvZ5MB2iQegKZyyYUjUYMm42iRiEDhQX1MVBRefvW1AKZ"
    "e7ioUwGe6QZcX1iAh1FTo9CYDlI3rtjoYzydY4CarP3LSMu/cZZGh9HsDXmxyXk2SEGObXCw9RC2DoiBeugMZMONMlUPPYsA"
    "oj/5EYN1HTa5EA6ShjDwiaQk7fkpSb1UtVmEW9Av+mYG6FY6roAqO93Q+Ih1rIVyYOwuzhWxuziAzK74hFdOmuU/iagTtjqK"
    "KbptzP2ZHkOhpH8s6dNzYnh6Lq2MdgFU+E7qHaPK2hW2dAdOzsjqOBwYst4AMdGvVXC8cD7CPWeEteKIaodNGI04HkMxHrCh"
    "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"
    "IUJlcOxxHBN8am94ZOgPK0ayOJhFAH1ZOxOmCTrsm0hsPmj8mDW1utwLsnzp22p7IWrkcKbtro5dzIfzzcy6Xrw4L6DOxGH3"
    "w3glzP077wYLX+zxM7XIRaggHgsqwh5T0x0wLx7BkOPofYsYbR22m76MXJvNhsLoRPwXPxCYkaU8eaZPzED0794rT6qO3UQO"
    "ov9ot0xvqH6hvT538GKzpmExxiN1G/H4ArUby31HIx1F+1Au3lG3j+f//xCPVyCq9PCYmTbWwSHIFK76HXZPK3xLc1AU8ddl"
    "k385BrhmQFFaHC91tAvhdNotOnDXMs9ni2utz/SOyqKDjmWmG8rMc8hANhOpWF9my+n4/OYVFeOyHXo2qNbFMX5AVVsCxPqr"
    "MpMVVNmk4wExJ4MbcbykHyZRBTF3iGcZ3JTmjq8OvS1DRFTue+OuUSF5Wl2E4ry+KmSeH8uWuv/ixx9Pf3r17If7wVcC1a9f"
    "/NmvPz599erpD6c/vnrxy+nrl0++f/brT+G7ZkrDF//x4rdffzp98+rp07C0RGhgBXAEjv/KL09f/URfev3y+bM3p9+/evG3"
    "X8NXq+m6w8Bzycd+efE7vfiE3nn9+vSnJy/D9wKLXvji9399+v3Ppy+fP/n+acyrX15g/RsGmJarXuoCs4UFJ0/olaN5JB3f"
    "/x6Hzus11otKMZ1lNXwNOlx82W7d7973ZTlMs/uJvdFvZTaTK+KImicJucfMVRsPWnfbUU81Ajx25l8lpyyCxGK1T1yjF7v6"
    "4rPsizzcfR11BEAU94/8jsuwnorcAIkfA/8Y/3bkXlKjvkHiRFicbjSVpcEIy8IC31AW4kbcjqQVt2UsOrNXwkvsZvUcEuRT"
    "dyeirlkxzq/kwTcaAg1RLqiMnsyqesIPbn2HwVHFrjJO36UqunU1Pyy2fI5uWRf3eav3Fxab+PlLzNzDr7pwS6f70lClZe+D"
    "de7l0y4uNiQ9wBEiCeVniUNlIBaijAzUVuQEBxlwL3At4sImKi5MlzSwbhkSnC8II1GUAK2zrCu8kGPjcysk6KHQ5SINvWbl"
    "YFjYRJY9ZLmy8SnxIDIogAACJffGa9QgdmZETih+8GQ2AjalLziGw2UHvtChEuGtNOGJvssUf/5Uvtr3WS3TRGLm0TB6+D7W"
    "5aldGJtCLJkhVdiOgKlf4/F7fYWWhbEQ9FtnrdtQu+fV5zzZwyK6lE+Ho4u+WddFVabUL19SmpQrzmzyKQM1ySuC2dT8gtfY"
    "5Xg9uMwUYW+cvgkpHP/7KFfN+gZup/j9GpceqQdXNq/WI9FWYvho0DTLuj5izZ1NtO7elV15yqfiqYw3lKv9lj0rA8MEMUpW"
    "cVJsmQfz+DexKkEj080NBGecOGX3zFNorvirtXyKn71mMHYHZHx+fsrrQxvpfLCJHJ/arvU952z3MjMVfN7UpyQYQ9usJ61R"
    "5EqI6BeOz/iiQ6Lbuhh0+Kgpy0QzDSAz3X4HNkqvphUzuOyzLAd/gI04qH1hfd+MzsN6BEdt5C6aWvDjNV9jcH3OkovNKk5z"
    "eCq+wH7xDi5fTNruM1oneu4VA+YqN/J0MT+1ZaMiP6JA2/u49iFfpT409erPXBGpFxMLlTO2qaq8vaKMKRtw1BtQtqCM3mvn"
    "ZtkrxndcXbfx6mBDQTWdMBX5G13EBYbVamKnBj+k4mwxqQiXuZqwGE7ry2o40oKz8TBXjgSrcy2By7AITrBLIjenxJSdMuhB"
    "3977ebRcx5XRDNd0hC3F4NKXu+Anl3FJAG2eLnVxoXY76vz8R3rsXsFzDi8/NTsU8efrl7gVV1yDPBBpX5yfno0vzE5Ov/Ca"
    "yyXbdzy/OdWw+VPlrtJ331CppEPEahHBqBfTDRZ4H5j0o/zGym0YV7pxwwRF7rBhvPJNGyYt0rhhvKKNG8Yrs2vDeMVkw7TO"
    "SE44rRfjadgkcze7o3B2nQrMo54moNHIqnVqMoD1PeTA8LB27lV9G4TQVOIUzl2nQvD7JrrAO9D4wanEaPh64set+4Z422m8"
    "T8fVfXd88rDcb0e29dO4hZ4LY7Zs0EDnrxgxPUu875lCjYthXEybesoOeVLOKyMHAdsI5TKaEeUajL+SxHs+JpEWG/FviDSh"
    "cRkwhjkPhil4H3bR+zRewYBwlZzICLPL2dRPRbAA5zRfv1l8Lym+4kYwhgssjVr9aC4LBB7Np+yf59qIZxGDcspKDnAAlcaD"
    "wl7pplNsHqvRBYMS5t9Fpro5vkl87il80JXNnE5HNz9SkWEoO58akUOE6N/qaM3WXgH8DOmvLrzTc5BozzwRmF6l8UqbA5N5"
    "wHLAk37MootgvPXFklTNxtObVgE7DjEbL374oYQVZg039wWiQ8XV0WGvKXL6la3HqoIcQ0LsT3U2HQMo4NR9zrsb006mCR5R"
    "9Ip2wmdtoUtRGbnnUy9dsPz10fD7KVI3Pw5+driIEafF7rTnBTZNxdK6TGP0JuJXgndFWIwqZCkrrU/mJK0x03r4N1tWHhty"
    "thgeFkHBAQnqB2IxLNWXmvYqTTRvVMz7/dR54db3oxCVHO2atyScYM/wSOHfcLUGQgDtEN5POLLZrfVUojqwv9Sa9sBePiey"
    "mdSjlnRsUanAKZrUHeCx7yfwhbkbKUicXHkxQ4YZOcc9V5KLMyU+p7PDPn4K8fnl0LVoNB1t+UWvkVW9Zk4Mu/99a8M7mIWl"
    "1Qgj8JofebJSSwqfyuMhf0xuvZI7rqn2gpULp0xHUNzXyoRaOO2ALRmoacKiwmi9RwYVGPuv2qpv6rcuNdOr+z7rfcwPqHps"
    "F6GTeUVDgGC4x/wIOLbGv9+8IprxhpfkYe411XBm3wNc1eUMU0//Ju+yIwlbSK7GcxraDnOTT5jEjmvrQsQ0l8RjxRXjcXo9"
    "lhvE9vMV0xTG2KJrGr/1CKurrYDArzerc44Z+uHpmyfPnp++fPb3p89fSyN+f/rq9bMXv9LuOuwefnXQOzzo/nnExx8177aE"
    "xfT/B3pj0ww="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
