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
    "CvNmox4ENtEwtEFf/r7rKCV79v+W3fbFXooeBwnb1r3+v9bGH0T5HrStB41k3m+r1oDanOYc1T2H/n2iZ5lBRwd2Wu5MtWmr"
    "8SF/aTAX9XRS+56UVJ1sDowArZI6YFzyOMr5PUXmwO/YVYppTsrVIEGADs1p+o3r9811PHPTpks3Z1Vd6L1WAN5jas7xl9QC"
    "Htj3aZOSMn1vF8f7iFLyvullaM+qgCM/kJmixrQiq5Xw0tXN+YdZIuWZfQqDjv3qGuOpB4aH71SN6fQ97AwVP/3HqNowhoEt"
    "wk4nTMam9Lp4WDps/LAxFw7I1aG5ISVF1FSk8cUo5DWjQA8gjByT0xURpu9PnI3fR8vdZuL99aZe7eQzjX6fOnMRFVMX7vLg"
    "xl296HEZ7Pcy2HviGZy1i5dPAjeMPpB/Jvgw41Fhrl4FxDxikRXY4A1QZoiTIUxZPh9N12NH1MFTm0y1h/yTgtBjt7K1ct9T"
    "cssztmgOCcNsZJU7NRBoGMBnRcFkY05WDI21yykSeVwafJouiGBqSi5khYuIQQgyCHcnZRLhcHvKY8wyx7Pf3v6ZsHKMzxac"
    "n5jiNRLw+CGzUJIrAD6wp7++SKawvruh8XjjKxYJOTDdyFScTAXPfE/hQ8RYKfzFKJOAhJQRpJNQKB6xlwhqk8P5TbUKK90x"
    "JYCqAo2eQRkXk0nbeg0AkkTXIw/akCtt3CCErsznMjQy8pJXjpuQenZya9Wmfn27zGeeRTYEBtqnIincxOQ2X1UNj7xf3ndI"
    "Vj/D10lA6CmzYsBmiU+eovTemetqNV+YsrXDvkFGmmSKT9GrZ4h040JcBUrcgpHm4FlT0lkKMrDplDif1J0wKOdLtnS4OuVP"
    "qUrfv098GaEZhykNCXWUk72l2+l//z3RYp4PT4l27Yylm+++9a5SW+hOr/cgvNM3vULR9OvV7zqgnmT+5z6Lb33XS7eHx1HZ"
    "TWQEQOHf0z+oSr5oVMJaqx7n3A110uflRgbtp2kxNMMm78YQD1AISjU4V6rgUtX4yh0djc5RvX8FP8Hl5vSKSsIARCA5T9Qb"
    "Ax9W7qJVHQw/1auDpd26RPKb778Pxd0W3nkMpqX61sJM9yp2mte2jMBmthUcQqCGesWwUlUcH1UymVrU8jSoGz+3J35e0ybO"
    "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"
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
