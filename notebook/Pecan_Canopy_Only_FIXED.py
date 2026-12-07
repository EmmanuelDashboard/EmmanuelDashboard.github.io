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
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
