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
    "NlOit/bic2aNwTmD7VSziXkhOrN4fE74tvn1C8e7od5NNdZMzSP4VF4tDJIZjTySCwQbQzOOURsJw9Gai/fC4r1a8TrYLIAi"
    "jyJY5FEIRp6TgmIHWM2AG/dSvMNhuyEuFj+WwUolwi1pxya78jTV0Mw4JH2EbKHEi5iDYAXMTx2rULfzNYthoo01aZvoeEY+"
    "UO+bbkh8mA/woNVzSWpKXytJOb0Co5VfAtDHr2N9QFN9Dwp71AjD5qfvisOekt0JjzYBsacOEHsaBWLvx2F3hrlasDlnhO3U"
    "Fz5d80B6Iu+NsDjsKStg6pjvqWC+p8B8T72gLb3p1DmezWYZZ66qtH8B2dvYHXHqMp9QVCQdcFyfuTnyX+aDcppz+A9v3S0w"
    "cOnTkBgYMuh7RCT//V++/1kJlDcvX6buwWo8K00ALSmOYi8I4DzWUPBH7AS+REdtdErwTQWIxPXCh5FIzxHiRA2hOg4pCf/N"
    "UjkqJUX/8lijOAZO5/3Ki0mLz5Jfxcjvitkz5i0GydaXLob0UyKXHX1b3za7CAxyjspPQNQzG07GIyrACkN9pkRZq0K67oF6"
    "4IqKsP5kZw1bCE49zIamiCHUMQIMh1BRHbgHP5taUeZrbNAA7zl4T1HLdBpuRkU4Qlfm3n8My1m5qP5DWqoZkApTFzvU5tWZ"
    "fR8TMo+KRbVsuy20IW1f6C9l64Fho+s88owIlRNvMMiBDIFfX6Ll6C1ka4exs+OFhpe3zwUH+1h3djvhL4nYN9/eelOrRyhG"
    "nnOBLrLpun5yhrIeq+fVSG56Lp74llMCAXzKt7e1Jxf6ya335LU8ueAn/fdfoqUbOJI3XTZZXwIQscWVLfu9faDDrau+cQew"
    "hGA7b0n6Z/AStbTyK6bosvuIqomkfE2/DB5W9+2pXux4l6ATv7xGMK8a5C55YgmkhkPPcU9Ds9pq28SDNPPaSb/TcWaMr5QT"
    "p5mrEjpePJhi8CfSPB6rEwG4mDwOFI9Wipr0VyB/zGlK06RrdWDJtFN8dDezEaA7sOm0Q93DX3ZiHuvBQT3lWBtHu/kCtrV5"
    "2qEWCCbqXgDMlpViZAS/vahqS+pykc1Un1anGu7VuRcCXc2z7CcwfGZuNVjM2jMFFyyOeqfhR8qqp4ycFLKsdsDVnBLxaL3K"
    "swZmt9mWdTZ2g7h1kQLHdMn2mGpbq0+jeUH8wWHfhcCZm51Ilq9BJE7mDCd1X7KYNz/Uc3kda7q4cKnUV9Y57A7lBYfwMN0s"
    "Kf9tMhHKzV5w8yIWzbF127aVZU/SY3GT0iHRkR4kCbT44Pu106OpTMsQEmJUeONVtuk5UozvxymPGSS3Ie4qS4IEQGW14N8h"
    "Y9IQeaHUWH2J/+AwpoUOS5w4O3LUlovTjWZZCd+CBCGaLYzzhXDa5Hfx+gnQyVVxluEnydoh2+EjXHDtOLmNlONrzW8h5pdK"
    "qX6t1vlSfcRSaLdby4BIaukTSZmho01Kz0q628YofAVPaj9t6D/NeRYwcsXAP3MD/pmTaZGIquIgoLkBAc0NCCiCCd5uadyA"
    "71GbJR5lVq46Hni71SxHm43+S10jyBNfJDAU0gTFYEZzTKp5U+Y4O8ZbM4k2MlofdO808XPVk2rjATyoN5z1md6GaPpvicT0"
    "8paT82DXTqN8X/FYsj2yjCBPoTDbL0B2CY+DBccuobFTYBBd2i5J8clyobKSwLF+hct7LeCBd+6oVZ84bAFDFzt2BHzqgolI"
    "XxEcDgoiEtSMlOwdxl9RNvKYBFR8tR2GcizHwYa1DSfIAXV5qTUnWFhDrUnmOi28DfsaaNA3xMY3p7W57crf35E+qv4WVXGu"
    "R2O+4byPrHTyK1vzsL/nusPvebT13mzedmXqbnuxebrpyqTc9BpmYE2LJauNNKx5ig31Njff+JN3vm3Y5tSUuCTeP+rX4Zl8"
    "9R0mmUyvS+FW86bSZZto8/r1vPbCS75xdeB2Mp1FBveP9SzzFvtrVNujowtSNuYnqnEpN3B9Zjbr6SzlRq5DEpBJvmY+uP6j"
    "rxmvjYU7RcdNZxGeD1XeAveNcJJabLpWOYx5qVunG0PCyfoWcP9fqZFiIjiTbYVuISJA3bmACKZW4bbzHrUXh2e41WCcLxsJ"
    "weRRwwh2HgXtnY81gQbz+gvuVs1rosSxGFi+goE4028+V69QHXMhnq40ks/lko1Al2pIuD3q71j2jEvslrrayz35SC/HPpax"
    "rkdSbWPCXI03xAmJzlU/iH/TGQTjwj8f1yPgpIdmajbOtuICH2940MdbOMLHG1Z89S96wzGF5+tf0PUuYiFfM6OTzIyeMiPJ"
    "eHkrV/H3dZMCopEEj1FS1v8sogXh495f7FJjnL2xS5W02QYw4zXIFQh5qp0QfrSUKTTx69djahaJEjWYNu9TPW/ep/tSeNp5"
    "EWBr/ZWNY+8uF5OTrlkMCYIctROethUluVVVZPs9eNmat8mmXepUaB9r6CCC4MBtTxZPjQ6qoaYEJBtGfZivuSIsnRoR/IEM"
    "VfRXxGtFr4HFpYUDBUrT5qTN3+/TJpA/GxpDFd804IZff4OXq1rVX7ov/Tfe+O/StQa5mqmpdK/ZibYQsm2qnwh5G77o4NbW"
    "JceI4oq+Slq62oh+OKeIh3NLKnSkHlPCGheojSGQIG07LEP1wgG8IBJ8WgVRIWiCr69VDcEhVDKqrekjjGGCXVhOWHMwqjhC"
    "ZJcuQ7ncRA+qdOhINYh8BcUqPxYfHsBNSwMwDY7b4rJpmkNBZIYxuDHNPBjWKD0OmX2MESuB464e7H07Y85httK3ZZJBaht7"
    "PaNnJtTsbFnrwvtcRx3FwlkBKZ3RtKiqQjj3/JDbXyWKkG38RdVkyXcsioHt3q9vlyEfFdeN+Y4V368qatKvagZ8sl3ByplM"
    "c6EfnAYVGY/r2ieXMJyGbU5slMGcO3GyIoBJTPVEUB0SeWc0ToPVMtUxoq6NE/7calLO80odi3RrM78a80mMS9FWz7RtIju5"
    "HRznzOlkYHgsOIlUUJtvJ3UMzDPiKjSOBONFOF/KZLuozyh6DMsvB6c2OOu+0+6o+FK0rIMSkkuYycrzJIrNdlnlk1EyXVXE"
    "V3ML7neeM351et4Ri8eaE9b5BmffKyWsBhmkq2/KZk+l+3I4LG3EcJt7lJqfdoKuIAROMRvli0U+fEGrIoK/8XaJwW5jx05b"
    "h4lAKdcN0W0xI9fAGLkGTcatgTFuDeLGraQ53m0AK8agSYPz7GLVwjWMVYOIZewutrHmd3LEXaRifSL2jWKEU12HT9QD7tHv"
    "QDX8qw7C+2B8ucAVxbXPgMTAOGFevvtJ0vJYuLGIwU7yyqwOtQorwibrm8HCRh51CunOkmExN7ILpKkmCtxzJZy5aYD8ygD3"
    "q/BCbAZEt+k9X/PGfGHlkl9RNVeygNKtmZ3CcwzTemLqZCUbUxLPQtigPqXO2mOb4Ig4Hbif+QmLHJyN2movt2oXGmWrCTxd"
    "MwYqDG0P5E6qHk4nJ2RZSyV5wp7WqXIpwKocEQ5QcqxkFPVEctx+u+6btskeZulusZFwRbflajKEsFNN84hSGCrEG4dO8tfM"
    "M6BeIr1roRo7OtJxpKE/V9VKbSBmKhJ08TarEkmFc1qraUGpPyUamgFKPAnhLrMzuf49k63OxOYQN9BAhF9GTrd8VudgKme/"
    "cvQQ0mfe94Xwz7AT/KraYOQwbHRetBESukvsp3u9I6FVpNGp0w2nmvRKDCaVJxMQr+UVYCArcvG+h4Ty7t28LjmY7Lvwxp+K"
    "NMb0M1Ofgi+RJHG1L6TmqdMP3me6JNyskZxK52zBH1JpGuGtup7zKbqJnmoldpgZn6Ou536WhpXN0nA9RyZmVBeljrqG9Fe3"
    "KenINWcmnTvJWK75q01d9Q1QzSwuQ0Wf+DmVIk0v6VRrVZra7ka76iyyme7qAdlMVp69V9US33pQ/XcC1jGa075ts9T8sFEf"
    "a6nN4A2O1nidnPUwooUQLMSBnZewJl1v6D3qj20a6iLC3l9GbemBMlKxfaPC9KcWqL9jeoabrcfRja43ZOqQJsHKUZEtEjWl"
    "bev8kdJbLi3t9kuf1d6I4dmYAIOt+YtDYOjSdzhm0pdaK2vZrtl9a5V/jMwEmrTHqO2JC5bBiHY74BNDgeAg6Z4v1D7vwDbK"
    "efAKZ98YZdMCUn3nviE6CEFIUXe9uuqa6FFpb2BtnXiYnFMXBbAHZ0OlaqeRrzeiivIE6YUsvsgmAx4fiUrbyKS1cz8uR0ul"
    "BFGrZupyehr5KOI/c9EvGqJRiwJAaIGcXItlu14VYB8RlMmZl3WRoxX8mouqXtmt3lzNedU/C4pCWFfP0mh1ByhsMYIUgYh1"
    "o6YZvfIlyicwlu3yy3ZJ4IPRo+aWFUQYLV3wZ4DZCi/Y6aJFfRtdn++hFWwaCQ6+vUvcjPtN+axrhweiDtQCn5pJ4pzAwX0O"
    "4jZSynGeXRt8w2NLEvJB9yGZMWOu+CYhwoziwfrZc365z8Vp4Tmo1MPOLgJLGSYSmaa+i+CuOk70KOk1+CicbdPZMlVVNRuB"
    "nehkAcCRwJBhIKTo1JhQRqR+Ako2Gklosl/ZSHUrrVjBVlqLCeKQquAaG3ISooa+nKxCW9NC+MFM+KeH0k/rlpW3URxk3wIu"
    "28nbRjxkv47LtDW/iGIzvZpfNGI0G2p2xorc9Lu1JZtlhQsHA++FJ1Ncd4TE1+B01LGpqmtdToYoquH8osHEAeHyVjtz30ad"
    "uS+0M/dFr0EGyNu6uySAs/6rLvvRX0P3la+k1V9102Z9jr60rhmSasRpH7pN6lo2IOmEF9dqldcTNB2EUXhLTVbfXhcTwLGp"
    "pijVbsjjL0XnJaVgXKEfV6yvr0hfX0WTBOpg+P/M6x/qzbI1zTBV7RPM56fJilwDHF+8gtb1okdXbdTxCramt7rsrb36HRYS"
    "l41EIodAOa3ZyVCuWZK/JinuDuWafItu765N55rOgX9wndbFdbJXgMvMPqcayW2tLuyT3rxWouH4cQujxcTQQg0wNItFM4ZG"
    "yjd4ZnQ2eEpOqvuI2Gy0gwX2wP9Rmxwc3J0VLpXZmD1fxJVDH+h4PamsSTqiumtMR0z5gZuUrJuaMY51BamIhiLBoVzgrgwd"
    "aL5jfQXCYUomyl8YN4mOaQLxR+0+ytlFtOOE6SyM6LrQAfne0sCCaPMKuEiDiQ6D5aw+45GdSnqHcRO9XbNvd7dwN9yXbiBz"
    "i6l5147vvoM1CQkJm5fVaXKu7TBIJqBOo20a+FPH6fDRz2RSKtUEPrz9LKO/2QRTSYtiomZqXVNccTmdZwOEVsCGKroGfSib"
    "xIgABe+2aZDkwLFYTeDNWZTzOXQI8nNwKi+cvjgGuc6FQi4JxPnp2igXk02ABUOwiZ7SYc+t0SS7Sn578+eff/z917fff5/q"
    "qGPEAbJNVFdHJmCKUTaZl7T1zcZYmcAr1SIboAzWi3eEeXdS8s3y4JJq0F+zydj8RjbvoAgueWWmxdD7rY50I+8CfT+yVMxr"
    "hKBCRBvLYu6OquravCmSLZLI/FU0Mpo0UjsWX1QB1XXCw2LOfX6OQYc+lvVRTqgCmvrLLWmNlBELaqdSZwnzz2/h6AnjFdXZ"
    "tOjsfc851mVL3SyeFjqIgRm+MhP5JF4A+yFscXaqUhPEtTLroPxFqb/UTytONRGpNoUd0dosAyhnJFpdAn5jsAaP7lTQA7zq"
    "/bBHyxD/yoQFa7DBUfLKRAZrWMGx5mN9ZcKC3eK9WHGgo7qdh48uzhowivdLQuyWSMIWhcF6uZ30+44T9cDS5nWy76TrPS9K"
    "k7+R3uB8mpORyUnn1E64XM98k1uu55RDGvGLZqrY1byI8Q44HIFv1Xkxj+nzmu1k9LkD2GN7qm4qQaD8cEw3f4VqjM/E1Ahe"
    "YupS/X2kyLz3M2HwDWiB7+N0tEWdjrZgOlr1qqJOR+tsqHRApe0vjX5aTvMsZKHNJ5OfgBJVQ2veS37jtk5c1oTGjJP/OuAv"
    "9FwkRrquVC5FoaTGWAhMvVTPlgogVdIsw6+lf9cZtgzOLsqyFYLt8s0VJ2wohBJHTuUY56vL7Pwh3OxqkH70LhCupp08Dy/2"
    "L870omyhx39ESKP633PYlFtvVYkf1f+eC5FKsLImq2nmtqXb6f8r/MdOO5hg4dtvvKschoM7vd7D8E7/wtmkfiRlBSaW1WxS"
    "IPZFKS7YCtZkJmS0EeWnUqsRKZ6Sm5XSf9WRMO0EYOKskYMioJwDpcY3qaW0LShKmL8VH0rOL7VvXZeTYdWBCvBbKvXzyNEI"
    "qZJhXKXSBfh7HuviYl566kY486120n9EHI6dePbDQOmfpYcQ6eFZ5s0zbPdQozU/Pg6Kzhfft0R7+KV0luk0Hz67zba49JR0"
    "9G7IIO0ke8fbvGTvLj+Wk5Pcr2EWSe8+1Swsq+m/x3hYnPu/7bn/uvn+IT0Yio5JY8L4ZjayBB8pdC34ImFxoTTmdOU3ueLk"
    "Lqfrr+W6mYpxAUEqEwBLmO60VzRk2JSM3uHoZBsJvjcbwUnX2QIetiVJjDNn7SspgD519cxf1ZQ/xmuHpK/JQkboLZ09RGUf"
    "gHm1us6GSoc0yaVJoyucFNW6AOyZV4usqnQ4rtUAg3UP2McLnpXBkpk2M1/2hKVsKgxluhKmKOPRc9KhIyYVjnfvOh6XnoSP"
    "WkbvK10qIkTiS2pZfj8kzSQfLlu0VKNrioKxd819wMR+KmbNRZhUUfs6wz22XAzzRfPKpFNx022/Kjp/ert1G3aYHbqXOne8"
    "y/ewGH2WtUr6mTPYzYDoTSILlt2z7kq91xhYK2tdz4EgeE7WvX/XbyGH3GKkqYD+C9bqoCTPGsjp7/TI0yP2b6LPk0JBP/AI"
    "MVcAJ7vhC9BcJpJFTo2Y99ueI6QwVJlJ2rAhJvS8W6RIoxyImq6RTUaFYzJqpnC0ZW8Pp3V0iB2Jrd+ZJ+/ZrESzQ89F6pz3"
    "DSZxUwiqrh9kweuIhX88oA0BI7SagkIf67ztRjmCAC3n6m9JBAMMmqSuFvKCxU/JNKf89ZnkimHx26mttB/18iSi1DaeVAKx"
    "043GM+7IOaGei6A8yXEBZ8St8GlcC+1GV0g0utFpUFjy1A/7V6BgHr5DPB6/baOvPVFvS/mNcg1zA3F81JqtvvZEtSblFm3d"
    "yV1jD9mAfntBYWJndYaQrXs3Si+yQaK1hajXURqRrVMijN06mEukzibi7ISG3GNP16uHz1stp6fTIAaSxiOl5gR2V8vqMiMO"
    "9km2zFvEEYLgsEs1Cxa1r+OoItc9huAgKD+xpNQ744xqdKnUEliHgS+jv/bxFbT8WCT1ufzlt04sEsUm1UMqHPXaobH+QJ8T"
    "yEfziXzDaHoNcaVhzFPN9qHTIjRmxYmpO4Ht4qAN8VmoGEWyWxM1vd2+hEKPcn88dALhQ2gQZQAh27XW9irYT+8FADTePPlN"
    "v7xyjQf6lW3EchJO7cRNoE1OcBKKEglhyTrtdsoCmdpKqXSMII9CmQKcyohUYDGb80f4yH0ou/W3Opu17qvvRPdu6CofUbTU"
    "vOZsn0V1fjS4VeC9TbudgMr/O3tgjY5JVokrQf3hHsvveagHxzQr8RFY1sauTMEIchc2cdmdiuWZn3iB3qQUUIoAE7gSHQCS"
    "IVJ/4Vtbsvn1kqmtxoEv2C0OxyKz07WsJhJYcFAm6lA2orT/yE//HvSiOsG3Ueyb3cVUZ0diuyptKqBm6ICoNW3D5AKj96fa"
    "hPBV4jQ3FEG6Mpq9fZF5qlXHbqsWNDfV6Y0mWa/fGO7yc87HL06CkMWGeEZgtiDWRImcYhmGulTLyuDU5HSnZBaj0eiQCMeD"
    "pHPmylfzCCZFPf6On5YOIxka9hqxNiIEMDyOpXfvxy5lw7Dv/Y6uxTpNqEGaJKcOamyF54N4jsPwnBCmPAyr12zV9STUm6bI"
    "RjZntuHLeRyPaAwNnkHMTU+H3PR0xE0Qt9PTYTs9HbXz4V5z2mDXOtq6ZM4Za5NtXTIlTaqZt6OQnqH+FMs6rYNFjVPGmnSP"
    "ow4aSwjB/HJiHCZ6bKZzAAP0xd6oag1x25mFIOF6wxRF3OQbhLaGA7qqJJ/CuoopSOIf0Ck6uHadn/frNCbiAi+PQ88d+HlM"
    "z7mfvvLy0u519vgeb//ZfQ6gNObQcrIXWim3qiTX+Nq/vq4c6sdG8twId25InWtYXoXkFbLixOOSXVOaKUl5Fgatwqde9+yG"
    "m5g4qzy/zk3ogOBSwHEhuxR+8DD2+NoTuUZ926uF9hamITklII/yyjrZ987C9Hzs7YnQyiZ7/k97gA2SoKiCTG8yNgsiCKE8"
    "QuQ48eYBu91QRH3tM8RRqL87zzjdEDth4Dj8kCjB+qwtuAzKuMDe2Qg7r0aJGuBfo6XLWXADkmB4Zz0dSUKVnQ86bFfcizyt"
    "I0kG8KBxg/HDBZNge0DNgjk45Xiaj3F/3YEmNELIcps9Q1pgQSqGYSbgYuhm3u2dOeYMa8/4nvACDeAGbed42E3+1/+b9LvJ"
    "iHEcHn/hqFzcc4IJHM0E0bTZfCKxVwyhX5alBBeXC/qBbLPoDoLCIJ7CqeyyXOdewDMrPNcU4UaqiYuZEEiKwav4Yc9Vx9eM"
    "CRlDkw5nbfZUadZrrfmCQ/Geh3zXWX+1riuxkpIwmnVzjqk3GhXS9am3TWzMHkSOeWc5cxMSKH0caUMcW3tVFtRXrKh1/AyC"
    "NBjZpCoTNRSDMaOQyTV36iRXYvyM+mCkFwSa4zZzsv7pCM86tKVt0iAvKTACAXzSwZ3kHY8s5X53UCnUL/JN9RrPklviIKUT"
    "9GqevF+R2i1zo5jVWmXwJjOKu9ATEuNWOfikzmEyIOYPH8T84SaXwoHebS4fJXSW/OVnuz319QrYT692fRIwdfDEu7mkBPIA"
    "RjLWjMnGQYFcs7kB4bjsomeIwLkuFkMbNHnPC/CvZI0Vi0V+tZrQ0jBA9WIhmSktEmqSq7NhvskGJuxUWEaK5feEDnX2fnXt"
    "p0ofFn5eTS/zRaeofoAfJGdGaA/wKZ/9ith1pT45WcnBnJLinTwi922fdHPBLyzekE0Lzx5BiWyT294GpdB9C2Ml+x5qfVvn"
    "BYZNwdJjsZFp7BmZxnW/raVasv7a2G7G1rNbdzR5XHTKE5G9RjiLhqqzks8JsXWZq1aqESiQ2ju1Vb3FWLky25GFaqIwbGzB"
    "jkAyEkzKwbgtw10sK7dRiEmVrVIdzxIqklU2BteIPkDSIJwIk8iScpTfOlJwgRgs7XVEllPdBIOiVIKG1rqQHTumFU/uVOMC"
    "QEkcn0g+iMgjAoZOQIKMW285v2hteYeb743OYmrUPsljGiqtiMZ17MjqiRus3ps/Fa55mi83EPagimND24MnKSFzjbqnFiPZ"
    "Tq6LGGuzf0rEK477Z/hDVU9/uFlQapgl5BsfgoyS7DKkXNTCFRd0JuLXm4+8LnCDc4vXmD9VHert10XqDIRO3HuOKq+Li7TZ"
    "AyOGmgEdr48zPhnLQs/4JE2/LkSjXqn+SNb5YImsooNFWdlpWsv+zqiaSPZ3EdfVUs56865/HJmnXj4OjbDUijzN7bNktKKc"
    "umSLs1HqmO9KX8e6kKU3jR4hF0hcPhdatl47OQHpWl8dIkO6tWDAFzd6xPkv3zAwN1S0c0NFO2+ioqVUCbxPkVWAMoYP545V"
    "QKZM5AB/v9odZDCiFORq+pta28mIPmB445fHjs4Hf5vbY27EvcaL0eUbXKatUqlRwlwFmttM/gZf6iVDQ4Wqiu/2nLugszvb"
    "wWSb28SGTx7DpsAhd/f8BksJz9Xm2ybyIEFiFAdKpygyTuRqCuR9mqd5j4+YeT9uoMg5Haprd/B9g5SryTuu54xeybl+LGU5"
    "wFPSpl1F+146B22R9hYeq4Z6ExuVkwlkseFGcsgeqHQroFD3dxja82CJVrpoDo2S1A/NHhGxRbMzLOrJGgrFHK+Fb8XUaEfl"
    "YWxxOGt0TkQV53P4H4dzEhNH9MdwbjjA5l0hAYuSJM65IO7vXi7BUpw7NoHI4qvIjcirpmJrjpKFvAgqNufgd+8wK5rtk5j5"
    "qrouiPbMmSTkcnxEjstWtfFevo2/2rPpUI1sIH+o1zOn5QIui9+n60SCrvCqn+u65sc7rzaY13Ugs5prL4tFPmBzyEyo/fkY"
    "VnHuaw8M2XY8LNq1VJ36x0dgjvQZsp9MXVoxeIqUBoSx57hx/aaMT2B8OA2QVlxGNZOcpdFta1s1zfcIBLN3ku70n26rmo/U"
    "mxvbyi6XXre7E87O3fCbP1e22lRYAcLTt/HiNYiP6skflKKLD1cqS/DpppSxtw/Kisq1xRrOzlGlxuBiyPZ+XUhmHQxyEEjZ"
    "lG0O3XfSnHBObsf21Xj+ufoWSmAYuG4lefouAbEM6C7YgI/YhD6QYwG9xVYzcKm79RcvDWXW0tBoLS2b/HK7gzTRhXsv9dct"
    "g2hY1cthfKedhLHzlUy/cWq8SzKZUgydX9fHerQHRvUpDfJX9LeXtf1jwPDNal+Xk6M8I0dmN7Z55HyH/vguOfla/sSi6lot"
    "G+c+PXVbLRQQn/kvrwD+7n3bFYV7JITrmm8dIflnThvUo756LdvbnHbW3HtNSz92RC+IvNInzRZOdrjb1PjKz17nW/Wgrn/n"
    "ys6oheat4evqkSnBCvUXp5XMacvLpkosRsP8cnX1g9r808T/3XpghOODthWUbYkJUwNKFAf8O9XcmqrJHGU32d7b6VFfzU9D"
    "Q1/bpDTHb3ejaNu6mPtD9BsdHihO2BbEPBF/eWjcLyopEAh/1//aKmavCTo23ahDwXSr/nN59dsUpCi1OKr7pjPMKAZsDyZ9"
    "mBYThCLhV3Cs5FdmTNsGBovyZGHRMlu1odx4tpaHUQIQsXNXL7E7HmJekZZwlEdcIPDX1/y+tQxIO4hFHC+s6lCAyvChaRPR"
    "iP1KlD5ySkd1xhj1iPvGjffGKBWJ88aN98bGbCLDIWcQOeZ5MhxydpFjnjGBv1YVpiJRf6xgYimdiEHIqBmwi3kbNWKT0dOP"
    "lcAh7zzmYo9I4U23DNtJLz/+2mQwhphoPezWhdiuN/PcapntNfUyAtjLh+i/9/lJrQLvWkGVj6Bmzvk2x/vDl0sVSbJBf9uR"
    "iOcXAt4Lanf5F3bo4oZ44a68C75PVaYLvKdYz65bdSVzR+4FvUHHtdUMPo5TkWc8zPf+VrHq9SPVWmsshN+xNLOalKF5zpgA"
    "d2zBwXgwu04TuZQz45j3odLA5LVme4iTPXxs9Kg/4+kikeoh2k96/b7XSiUWnwWEYD1iBDshY4mV5RKRwg8AH9KPnYXYncTe"
    "PGNH1kjnVxJ6Tv40OsOckr+G8wyWy9BBkV1OcvXtCAwiqwCC3e85YCfDA0a1AhPHm0YneQMXuZpFi7kOQVN6X75QjU4G09T3"
    "YWgPGzN5OXs4jlTYZ9lgfEnb8Yg8baf6IcrKZqvqPVLVCyunmhbkAynV0fs6X/ib8jWxJ9n9xd96LfgSWC9VVkxZmMqwQ53r"
    "f7vI8Cd/eIdjP6tLE7JnLzZI2HchvbduQ0jkby8k56DNqFouiDh8WZZ1SPywgE4EGlZOLikU3BKJDog8f7bhF2PzqIu91GE3"
    "en3ps6zRavNZNP5upyMdT7Hv23rFnyYwwPRM/CUCfFBOx/d4Sqb2Xs2G4uyk+HQyF7ST1w1HzkFIXr85gCOl2jZS1g9AWf+W"
    "4iAW+q+BUNYfmxtPuNq3DXq57FysUhlWlcGAsNgSkuJdttjXfqfbWKnvFIfmZ2CgjhdmUCwGkzoX/eWVmNOVqlajZMKQZjP1"
    "vlW18wBOSZrfika2oOSfMc6mwYCL0SIYDLhYs5bk60HY/waDdiI8c/U05A5Kjf2MpBQ9Ic9j0w4jHxeee+1puYE5is6GSoZR"
    "eLM6Gl65aPYxlD/VnZ6RZpymu5OxXV5Zow3b2KRx/rg34YamZQWDq066TMMfGWyo476tR10LbMW6PVT2u0jE7yHtIRBV7ewU"
    "adGjbtieWnN4E5HNpzr1gCH04dpdqoOABpnwtZQROmzVpdeCoJZDY5bMsgXZxC0c24Crq3yp8dp1zmLVN+7hwRwNgu8BqPwo"
    "ed0hKE2bP5piwJUwet3BtyE+8UsHdh58fksjepgURMzqHnYYJnhy815iV53kag/FwTjMY8AJSR0MDf5HEdqMAaG+rX9oUb3G"
    "CDxWzQXX8LtwNBMl0+XEKOuCGBP1gpCgT+JQtqfEJwivIuyATDakpHaeMP3U7ac+5+hp5GXBu3xgOZz9HObZrdkZCwpUBM1a"
    "MRgH2X7+PqJu3NV51bhGP7caPx45//FnnY+7F+Y4sFNWQhiyXLzP4+kdxZoMh+Ydj5Ojo2LY9+9bBU+0UBz8pwYh5O49Z4LM"
    "uirZuBPWc5lvS9qzsiXjwi4xOVVNvFhV9xJsyYTCsDYQM+UWxkmsD3mNNl1y43PizIDXbO/x7jMc8agFhfalrtIdHGLna+SL"
    "5ZRg0BTJ4Wc0RUq2tmL7Mr3yiC430wECP7rWnbJuoEZd48DHU5kObzgU8mykn7BD83qQn0/M/P1AndpMQerNfjI3rWPTf904"
    "/8M1wAFtel6vd1A2OgdrXi1rvVzW8fUCCfT14Z9k2gPsZz9CpOidPHdSCn6MTG6cQWnKiLYQnkJtyVsiYbf22L+q3/o4SrFc"
    "T8GTllXljJOkuwVb6I/FgsyKqgABhTkU8lRS+3342Gyttd38zM37+7oj+WTaBO3i865glIUxAN2s2t16gDPxg9Trazq48qJn"
    "VoXIN1/p3sHyoB0hjXXNlXpdgAi6ighYKnbM+9B3autDY5QsWppW6gthS1klAzGAp6vYfbfudHaCpHQU2usOC0xXMdBvpjuR"
    "Dtobm2bTa8quBztpPNuMw/OrI5DJxKkJD+nRI1+4BXMW5b/yJiw/FVyrtY7MmtJA+GT7OjPOSi7HRpXNKY6pj1p90Ift4Xbc"
    "L8VNg/3Yy347cUx3mvXAGuxwJd3PHMmW5hVHOu+0thnLlzXO7xaG1LsxYtfA+sZdXy/4cQ+/aRD/2m+OftUrH/p3ZGbvjIQ1"
    "DXYk446Q2L4OiG1hK9XIoeQhwVd7gK++ZqdsappFPyPNajnqD8PEBTR9ykhcKJ35MK37c3kqm7BaGgfzNrpblypuhOu+OFpD"
    "+ZjNX3gwRaWAH77gualkEQLb53dUXaortXfOqFpL0bNKY/ZYesyN6H1ovhgGKfqA+FcTtT/5/JykPD7Kw/9y1ZpdQoYmiyqj"
    "psBrOtfiBPb0KcKBvqzz08DlrwsLjc9TTJVvUnN4MR9C6BJDmcauffUwAfS+Cq7rRyO3asfuyGZILeEFYYnBsvpZWz4Xau4T"
    "fAL9JVMOiSnMGoAXxw4JikVmfOAfdZX0GHFxLeyY2TWgU0XgFX7osUyNEleDloSnh3KmbSBO6C0cHnoHnmdLtR/TMuUDBUAH"
    "EkFSNTZfTazQQlE3UDhR05FwZXaFUkWplTXiq4t8LjVl3xc3R2JT9HVse/xsgdVhSPDrjvxtPiGrWAnBnJZ7nWX5g1r2w1Y/"
    "MpNNbI4Nyam9z7U8kP/ZeN6b3e7OFOJFEZnOhY6vPg1MKsFpUNXy5t8eRHuW8zA9Thx9MTK1ybygEyshLE/97tCPVJsePiS8"
    "OOiqDm47F8dyJCSaPeJeFLQLnYnibj7Qy9rkAThN7nOzVH+6McLUMhP9CmO7vcRBwttUm1k/xvxUrddlWSH1AhEo3xLOegEm"
    "UrVMn2eLy5xzvqlfQIkkw3yZwe1jooo8j9c2yYZDE6004+gwE69kIqdswFTRyTtsLOj4MTCvqY/JDIcIle5D5ilWsv+Ucy/J"
    "AYXDV9qJ1u+JjVAVplmNH988aiciYbqdE6plTIUetfWE559er1T5ABaOwTUcNZBNo6yYUVzQgmx2C8/KR4aQGE+A/0n94JtO"
    "vG868b/J/6TuN84nPTzwi9qJXYc6tPIsEtxh3TSNBEqOU8fx6ITBvORc6ejVE8HNLGqYmX5T5f205q9VhdXsX/T5DU/x+9RW"
    "GXwaR9a5fhLxNyHwjwYCXvYuQEg/SGe2rUJo/9Y366w1dPuXAmGEHlGc9vZKSlevDWpqvaFkfSagYaqO7SvkN9GBol4k4DCv"
    "iqtZ0hKTndpC/iV1MLLEW31bVFzVg3oA4QMDh5U3cspD/KkjEwPiu2L4Bt1zn3yGnaJi3yG3g2wAFunAEQRKhPBdRkqrKdl9"
    "+G1KfFIQPFieRmjhKY7Fs0/14k89jIUAnjtRLxesy1B7n7phSqcBwYIx91IEoMQMzTmshkOG5jH+JS883AWM72JhqoRyQOnV"
    "FBhTL4HVRDkQucUEMOeAinqi30XDqzCFO+Wszs+26HBaIl2CJm+sGFZQymvEZ/2X6HLcP9Vr+WOtZdYCRazvLpaQLqizoeoE"
    "4Ajp/9Vqun9fXhoL6Ng1QpHRqXc177l/sw4PVrT4/qmr0qYhcOUDBWw5Uwgh/Xj6rv1M4k/Grtbj8kLudC4lsfbyo26LxC1q"
    "bXMAWXS0nRU5wiqkeRRpUkmt4TEaCZt6OxkJX3pKf9pmjpqb6Wg8ziOWGiVev/4VKETN5QGlY13JjSr1Exv4McFyxpUgcS9z"
    "+VwJ9WLgBdfb0N+M4lThydRRb5I1QNfLaepzN5dBUnpZA0wE6IrARE54asoHTVKrTiWCfFJQROxC6XLl1Jf5SoyvCERyyQFS"
    "3syF8FM3OnMWzXoKqys3KaOdo4WPaoWDyOTVTEeKejXo2PMLfeihxrmj8Vf1OUm+LoY5IDSU4M/0+m3pdDEpZZdqh+Q0hDp7"
    "4izfOPCqZUnJGZnOQR4VTUtn2a18po8vKqernaGVYcw0twEGEMogplsAecqqXyUw2gRPNm42gfLC6ZPdJ6U2uaAEhLnANkin"
    "CtoULo1WEko1fcwUwYbK+X1cdxqcL73qftDa1t4B1bPsPo0s/aKEwPQizJ02z5fa6wRjvczfoPHeDufiX9Un63sAEKnyVg+L"
    "NDn2pBQwHeelYvmQqE+kcm3RPto0m0/pv9LotiZaONUaCr7R63+41Lv2sv4SdfmExLzTcK1FfSmf38YpK/eVUrLZmXZ25PV1"
    "dhQkG3Extnri1eDlg3I6LTjCt6z6vFPVIFyM0dNCuyqneau1olIm7VCqlf+zz5fL0LzSoXBZeRQuq4DCJc5Mw1/GZ3dnI2Ju"
    "mnAzauKowf9RrwYJMfp+XK8zODR6Hm9ulAbL3Vp5NHjT0nuaHzRKG4EnnCTzkMEQLpiPoZm4yXn3ZZ9YBTCjOYBWHcv4dLjp"
    "3IBRVf1XSf8N7QvbzjxKzTWnrHlmTZNAghyYDVut+ZylAPccSb25v2HUlCFVHZJcAb+KTEi2V87nfRYaF/yeJjUz5NvZKbPV"
    "kVhNAwBvbTYpryZs/Gm9jzVxCPaievIjE/xyz884KzYEqBfgCqLUuD6fVG1womK2foyRDomoVRz7sfM089rq2I5oVh3y1r8h"
    "xL7uPm/h/6/ZGPB215uGr30MoW61o+a9JmXNu9GTG6RLDt/ureJtUxVvw9OAM4FV05QAVrU/5Ul8auZy7VOdydwPJvPd5qrL"
    "OEVRPh75SDETDYVVOz2n2YlcAAy3g5FJkDmXq6WkLMso8k1MSm0TY3UJ8F3LNWfliUfJJDFWNtUauE9yE9MFp18neV2WY+FP"
    "UdM7t+RZgebkrpKzGoeWVorFOkI75qmXa00cC2xZUc2FQx9fYDh5GimWKFHttHTJUYR56zqbxRT7adKSfp8NxT9ByvVsSyYW"
    "E3SG8yxknURpuVg1vVm/GbvrtSGZ2ilHQTv2xmrH13jZ1ZzsUv3de34DzRIxLXCiLdSxIy+SUdBeQmXgk6Bq9lsiViJqos5D"
    "yzJ0FmFfojbQp8pHtmic5WjkDgJ5hgxdl+TTtZ9i+zxu1fy/EXku1r3fqibk+H831PjLA0Hjfwwwrjqshg3fgQxH8To0fO+g"
    "BG7B36oozFuV2wfxjoCBX9oAUQeB68d/IvGVqj1A5sJB8U9obhSa+1IQjC8/Ayz3/xIg7Pk5gasoZzTitAgB6/yilx5T/jf9"
    "C6eFRtTUPxTgtX0YSLeGgH35GeGvL/8bol817pSsGwIvPcEudjAPr+DRVSMjQNMYeNKAqtoJM1C0mSjGwV19LnxlHWbF/BYs"
    "ZFdCXOFBtpizxrTIBW19ElozBq5CK/bhrbgBgWpxl0GhY22uDrEZFDeCgFnaQqEoLTRJaxXFez3RVCUE6iKWEOAADmwHYIjC"
    "TsvHGz4xEWXEdBWg/EIRQ1iTipVROim3lHYv6XnpwLOthJQXn8L0s4RWpCzR6kPr9bHx2fpr9dmLE8yR0cBJKGwTzUWFNyKb"
    "X4boWewcL/WiqwXJ2xUBu8WbkWHCCELlg43kpV6+gPG4TzbHK/DO8vJT9pW/y+7h7B9ds1d09SYiJD3r3SQ9d4rPEFIxjJmg"
    "fEn8s4q/vtj9jlpkfTB8HFnPJHoRMW+WE0TQWvQ61vd2v5ebKzH4Oz/JiYkHMLfT/ZRW0oSJbzVJ7YHwNxkHvbkZ/7KP/wSv"
    "/wHw+k6wugGnN4LR/xD8vHfI/mOR538YbB5mX0pM/qWd6HCD1AUKmTG8PmY8+gkaMG1saHfC5j7ag83VGQGbs82IOHABr/0a"
    "4tXLRMW4ftoeGasLYj9sh03YXJM/5i74yB3AzGcalPmsDsgkF86zvy+48qX7uo+hTYx8OC/leDe4/mPos914KAuDaqBQOhwD"
    "ZVBQ/QMRUIdgoGqgHG2ta4Ll7AbmwAtdR0L5QJwPUkZjoWQ4DoI9RcTUXSA5w3IHHOdZBH3jz9Q7wqKkq+JDRuys+kYrAGio"
    "Ea1JOxdUQWr7npGOQ7D+JuMtTds16E6xCAbuE0ZyL7pq33CGDEULgTE0gxg0hOF5LgV3AhfqsIWEJHQIXBg72ATnKRePEEEj"
    "qDY4KIQ4BEHMs+adMRBCg4P7ZWwmu3iwOLSAssTpSS1+iRH7JXaLqIORB3VNzmnVndAHMfzByM2M42HhGIJQR8R5IIQ2DXAU"
    "kJDU/DWj0F/jT5A6KCE2eV2/5A+ryeR4kVflZEWUv5OyHNucMQyMRxobOOUy4mtnVhBxXjlpa2bZZFtRZE/BVCDGVVjPsOO4"
    "xv1aykVxVaiaNM1Vdgni+EfEcoVULnk29Lh2qJuJU4NbbGsyTc+SwWRVSTYQh9ekweVpExsv3QQ/XtgVI/P4aC9/l8Uk7SQv"
    "xNeVXWUF85XkMdxgYaMoKBGoQ90glCX0SRhLYNuKAHr2QoeZD66LueuNfIFV/qJDvaT+sqAly5hMBW6LIRsDXnSuwTq2PMiB"
    "OYpMFQwyBUbGUyk1eDKrzSv1CbodX+GAUm35ErdHXbs+i5Dc0KSQ4ZtTtiCkBsHvMBdhtizWkLh89vjKIfTEy7/E+2rNGo+a"
    "k0wTL+xXUm+KDDeUzIRf86V6NKyMkKA6AUu/U8/Wjjn3B725qGOnN3d/FQen4DE+Doz64ySrtrPBHtfsFVyz1h8L6524Y63/"
    "te7tGhS+Q/dqgO0zvLioO24LbQFamL/UNW0LWhTstLVGG3VFHLCF55d1L9/FL4sRxySmkddTJfSw1dJ6e1+Kiamm5zHXhWm2"
    "3VV+wRPZlq+9zUvzLQvOpVA1rzxyXhk8xEvSe0q/+Cj2YlELbv0Ra0n2cIS8jkdAjV8HBSSZuBQIh3eExKffYpxG8Mt+2zgY"
    "nHIdREajW16Zkl2dLl0Hi9UEAlGs82ORfixDWxtKrI7U6eiV2EfiOD9QZZf5j0oU6W9s68To6itv8aUIFVDazbPJ/DrDMfVF"
    "R//C9jHMlurqiw7/1SZqxlP1rb4yMLrCUsehsOW+gBoeadoPsAoj6nRWKFUlUmAG8URdNLqO+LNfEYlikK1phoGb6hs/TMps"
    "+fVD99a24Vak69Sm0o/QG6Ka3HuD9/LJquFW1E09Err6EazD6jPVH55/eiR89SPYkUe3+KPRMY3egoF4BNkwUnKv2OiJ1hpt"
    "rD1kPFK3tnrCtUZb91aUHGWTNLAc88IoIEHVGsXavNomDRzMUhaCFXsbyiJCVpu0rwKTNsb3nNyGV0rdlT/tqwxwQw2p3MPL"
    "TPVxYAd/DxB8P5wDNjFWZ8Mf7S+y5reT596VfmAhynVbECn/I/l+j5PnEAot5Cb7Uf3vOWfAVHOBi6oDzb/+q+QuUz397Tf0"
    "JBG+9fCa58FZADOPn7TNOCGObd4Yrjz27at6crMrUGr2fAZ9/9CvKfTIXzUDL0U1LeE3Ukok/EwnyUb9TzQZtfPOriY6zfjl"
    "JBsiuaP6bxrJk/vu7z7/KVuOOFkbiCz+ECtr3J6+QemRZtjabnn5gWbrLOI42BhH0NY4gjbkCBrdylX8vcMVVLFT93xr1vhm"
    "c3GWDEKbQ3gafHfuSoULspCo00fTxBDlj10PAulxjJW8EtlKySuPzJNnn8Qj2ogGY9CJ+uc7tQuof3eBu9DU1jg9gPdTUg12"
    "74Dj0jAtLEef2PMdrni0nnzhzpSee5S2vwFF56eRbn4CwSXOJC67JZKcMM1FnNhSFHgmlnTgZH3JMMC9HuVz1CkcoypBHUU2"
    "qKHI+MfzCKbMukbe7jp+PcSJYZTG5RyhxjCju3pKd+N2VXyDRondR0+0xpxzk6d5N+WJvAsG5oDABoeCwNQjf1f018hzQo7+"
    "sfFfUf/9yHHgj67vhvcyvvzRPhzX+dqZCftRXDRJ1umn8hTibbAvDv4OMK35iP7ThNTqPaoRAR4IDFKaDVnajtnA1kQMyMCa"
    "x+DWFxs9on1+YmoMRpKfpGc7XtKiGvLFKZvIMgp5UDNqRixfBQVgEi1ZPk33EROKyRnybXXx+QgKmc/+jii3T2UprH8MvkVT"
    "FzLIyqEt9Dy9VhWtCaHBRjS77eEcZYONxsxBZRxsDWZuFCclVOVD9Jp66K6UhA6oYwemYzegg3JbkQkGEvKSjCs4nV+S0QCn"
    "aTIVdD8DDOQgEbwPCDLYBDiQwbYBBoLZQvlCLmFi4W9cbc709Sf4xFS+01yHzL2ExYV7YrU115+gJ1LpjtX2H357aJbbd9kS"
    "1Pw5kMFxD4Ejna7XFxo585lYHEc1Cscm2fO3om9UJ+1dyWN4cXpwmTiIphlDw63lvQUldfubae/idGanOhoUsu9YiLDZtWOI"
    "sx8m07rUYYhOt21ROvbnO9BNNp+At2EuLSyrY1ZtkRHLT6A1EusN1tiRUyh2JLYBFWHyLKx0+4qNnzFrJMYkLPsjp1DsFe5K"
    "cc/A+1YK6U98itiNgkTz4VnvN8FVd2w4h4hWTrZFAmgTis2tiE06stJJ40vpDlW7bpQPb4zocIRpoNK7vhP1NokHaCBrfcJK"
    "7RRrLo/inJUwNVMQuuYheHrQkxBDaks4NFX3qolPsdEMseTVVdcM9gsoAqdpVJomJlTiQTq2qYOIOYsw3TO3fazdSdZwllUp"
    "+NrIMcuLt062yqGwTO7hRYSbkEPkLLp1nbGeD7bOh08uWVB/zTNwNEy2lvYUxHpOyKKfmdB3JBA1oREXhpCSOgxRW3eSufT4"
    "yS7YSzwNJPFZAlaGty3y4WqQt1qVWjekPFZqZUyhQLYT8rd42IQdj2yjj1zo9JLP2vT58HZwWinTC8xtaRjv7tQHhjPPTjWu"
    "jrBduznR1b1XSzd7ZUMSSkpQGclsGZlwnOhSU+GSb/wLP0FyNLJ4NMmW0QkjjYukMvZKkfXUTSKo5imZXN0cgmfRZ8OUln7v"
    "Bykt3zk5Lftkc4lXahNXrh1D0tqkqtTbA8Upain26FEkSWUQEzGsR7fu3mUd98dgq9NHvkubd1zryMTZxSsf3xmbt1/33Rvv"
    "3Q1bsfPujffupl05SGLJpwKTxJLPBIcmsXSNt0/0cJtclie7c1nah3VGy+HGJrJEQrV4/kpibT4sAGO33lFLMegks/zUgIOD"
    "0lqGQTvR5JbNmS2doyctxN2xOm6ozmU23Beh82mmv3+IEJ26iY/7J9DDDsmnedfDno18cbTYw05/Dee8psbv0M925+tqmPO1"
    "tJrxnJqHrQAmHMqziehdwjHLoXYMveMN7z9zzYjDJ7MW3AwmU6RTXR/Xiymx12H/4y0VbG0MZEtahim1nLmMJ1UaXW7PqiAF"
    "aNSuKe4ZrJb9K5i+wMQ0qReQioWN6Rmla6kgt/vhhR5Ya2sd7NjnwJmGhl6wkY43Rdr5UvL1CB/qIzf7Vq0+W4mjf62N/qWq"
    "pRWeatOQyOAWbpjFnmo7EaSyaGu2Cx0hrYR9W5haH9YtU9SPbmdBIpFRNnCIpq0Y9lvUGhZji3xPsIFElvxdtNVdjOLPVK+5"
    "Vt6osXiQEUveB5c2vJ0M8smkOq0ZnUlEkKU2iGYRGWS6aSdhuQmQwbvrtdChw9TxPKzkuVfL80g1dRc1zrlvyFE4Z0/h/fvz"
    "WmhNLbAmzll+ti9wh19GoTqpeAr51nPv3vN0f4ROX3xvKF/1fU5nKnDiFjhxC9TI83CM7P/BOB+nqpM/WJWSr78GZ1iDI24x"
    "M7Q6zlPq2lukI2JitJTB21W+AH9mdS84zeCsormYkORtOicKNaWQlOqPBQ41gsLu9btdxotWBMbOZ+Xq6rrt0akhuYNaTZQb"
    "w80UCTgdE6LSzxBKTMDejpcLXD7s2SSwuLmKy46wKefxIwqPOkbszVHSD0dGCr5bLnCsizigSVl3qvvK8WcJt+NPSl4gl4nq"
    "oDQNcpqrHvy5bP6EQ0O/REzR8LylnYsr/pfwAx4H9kkGNC7VZP8McO4HbX7t0VHbaSltLHHH/F0D1QjR/DcMVOPewKd+eugS"
    "hAJHq8my3hO6Zp5ojGHiks9TW9+Oog7pd/+urN9uHc+lkpO9lTwPajk0uo0iD/SMbRzyGvdww9BrGSPp1iYQKVtJEMB2wMtt"
    "LZLi84S7fbZZY2Pe9FAfEAXHO9knsY8H04u3vMNqah70MAaOKID7DvW0NHgf6XStWDPdtEs43ReCYnk8zjXtOkj9vtccx7pX"
    "oRMfc8U1VzRgCGQBdjdGTLFidmzSoNCGaLdSGI6xO65mg3yxzIrZ6T3PK0fBdEQRSsWnrEGWMHavBuOtfhHTkaiFVQk/ZOFk"
    "CdZY0OUiIyLtx8Em8CTp1QGqlnq5b7mX+7vIl/uWfblv6Zdbsf48sq1J41XV4xqxgUYImfsuE3O/TsXs14fTW98yMPejFMz9"
    "OAdz342ANJrX79B5fudhUDf+owc16//54PXwx/8I9DIMf+isoBi5wNVxKpQ5ZIJGg2Nr6YTW0oldSyeySE5qa+nEXUtusaNa"
    "sdhaOnHX0knDWjoJ19JJdC2duGvppLaW7PQ7sdPvZNf0O7HT7yScfid3m34nO6dfB8Pze8XO3Q+8pfxezn43as9p0Fo5Sfxu"
    "9PZIm8IZe9IwY0+iM/YkPmNPmmJ2P8TQmtNi2d9D/R1oXR7vdYzy29YO8RQ9OwUa7pWh+qYDcsqP0h501UYh/LrCL5rI3ZTB"
    "/bF34nmZsPxYPkOSK4+X/lxVOmDaex/AP7DGI3Gq6ZS4ktr5ip+Kwb7u06v3oDGvAiJSj3fCUpJeNVCSepwUTnFEaGim0KtB"
    "zO51NdB21auF+WtgAt+uFibwzXRIfGgT7mLWB8N++PjZArBpRshk+GDb5IZeXx0Yer2T+t0dtF2070ktjrLO++6Ji0iQtbFr"
    "kP3XVZtqcWy2nmhkfUNsfV9zT/cb6eOj/OK8iX4K+3tAoL2HAd4e3HYRwBtcYwMJfH8Ps3Y4ET82d66R6Xfq5pNUY4MjXZ1G"
    "94z4dHAH4kQPxMkfHQjar7G/txO9yx80ECeNA3HiDwRJSjMUJ/QaGoqTu3fBx4NJCGDQuM0msEApJepKaAOQVwf6NqfI0Y77"
    "iXp/m4L1SzZVEOrrnkf556BIXM51ytczsVzmekOG1eoy35Z8kAyS86j9dqLUc5vqjatiPvIMcTZEB2jYzR1Ib+Gwmrey5HJS"
    "qgOaTlcwLEYjVeVsOdmeeY1c5CajwdJqiw5jO78o7YQ56HaknmuzDTBGkVBRWlmKRlAzDNvi9L/+v3YC37C9zAbAzE+ahJOR"
    "rYzHjAqUnH8B49dSXcdHGYb4aHQFVyVOIsP47nPcEy84poXMCv5GySSbbytiocEPMjRqy2eLQD8GaeFnVCEbuZPDQxgSQEBC"
    "Jr1yMYCt4q/qpelBnAhonqaQcOdtlPYgw0HnPGN9gBCc6vt5u6dfF+EDf2b7u5yq+5yaL7vGv0f43ZPfcMf+JVp2sAgKD3yY"
    "iGjl6sQTmMpL4lXXbu76pwyHv1AEG6wGasedV6xaihkE9ZEQggWHf0Hhg7ETQVx8BUrfTar389Wp+tzWHAyY61P1Nfwn7/IV"
    "XsJMTmf1dHNLjv1ZgnkVol79CUsTibeyOl+S+pdNinWu/obKQY2Xe9R3auzVn/Q2FDnD1wf6AK57Ptb91Ar6RblkJtOUCvgX"
    "BWqv0fQNNQvLtJj9mM0p0vWRQf86iTV5xtLhBV0r/oW3+s8Cdmu1YOiHOZWQizR+mrBurhCLA0JYvApHXUjipEXWfczkckEr"
    "lNamBVGdUrF318WIhkmVcuuSdGlYMVqsnfk5EkZ8ljKSSLqC8rYE7b3lPhBOPfPadjLOc7VhQlrQmcVuv27KUlxENlTO35qw"
    "s7adLLMrE8E2oHD/Dx+bMhGAqRZpzR+jZIfZd+EW6Khuv8rm9pZ8hLrHf53FvW+3dN5dqQ9gZ7LxLJb0+9wk4yw7oHlcYdle"
    "pDUdg91zW/VPKuCULqrkqjZSJpo5Zf2M1jg7Mh1ft7QOTTtJ3SaVnbV4u4/sAEQyski6VR/lRWIf+4fau7BZG6HPE82DSyzL"
    "uTopbJWmvzRJ9mjDT9DGhRc5bQTFSmKCVE9Qh53YRBYrHLTpnguOA9ClA+pMr+QR5xZ0JQBaTPAZ1bPH3c63iMP89iIeVEvo"
    "FKKORifhwS9DH2mYs1cdbFeO5F8byQ5iT9kBnOsNtmlCatvEvosdGYVoCewsA4pvn1zzwMCwOdYo16sELoYEYn8cks14gRCY"
    "43+xpdS4oAPnK+Bj1fL6mntwTygW56zX86keCHUwfzidq+aaPMxj/+7vov/uX+yn6NYy5I483SEBKVeL9FKFlqT12DLOaUqU"
    "bGUYh146jn3r5VfyxfHvW2c/w/weNTrq+FW00c/Hja4k3SBPem07/oLcuL9jAdSSGc/uOk+VmElOa9JTyUzIy9WyJoecsVaT"
    "VaxXVXwx75/AnE2Ku3m5sv2MOb2EFFLTWHUf7w+NPci1cA+G0brqG/b2LVqCbTCtf12JzCu4Zywr47awsOpd6KCUtmqnbKo9"
    "JGLEpnrEDVLD8wAW9wdqiB78TsrDg9QASfw/Yjll1eViNiqJv2mxyvcAwsVIgx4L7dMffbc9lIkdfnsK8sapnjTZeN62Rs97"
    "06Gh1UOVD9MHbXk93OyiPYce9jB667ukIShFlMMO6vFP6ELJiOU276melKNDj/bGeb/jzzNdD+uV2ATRRk1g3GZtMa3t54FC"
    "aLTFRrjKqU0O5tfV8tEqjn6QiXbLPVnlA5zk6aJRd5PlrVJ80qADZZD/BX2nv08ry/hCRLO4X0mgQMp8zhEPTfkJla6ivmth"
    "Uv6ST1A2H1bQPf8fVGeOanY5FRlQw22ZrviEq47zA9WNZ/TsVukG+WTI52ClDc22DL3kOsklnoZnBG0MY/yIO6DG+xD2A3kg"
    "TuTLvSng2nidtcESxMgOWSbe25/K4SJM8n6IWK27L+Y+vWjf4xftX6Q7gpFgp6jTU9pUjkXF6TZhpqDsturwpo5NXmLnmiox"
    "ryI0FyaLGx2rWX+er4C/PO9GIYlbHPhIo/oFLuaWkYRlZJfZzptshucr9ZL1GpHTkz/DrL6dx3Gx87n2XzDlxgr7482Nf3G9"
    "jpoRzY62ItkxJ+AfXmgAg7i5XqubNzcChaXZdh9H4MBaeQOjAfXh+Ry4hJuLsz3BaHPObOcd2WssqX+IM9bX+T44s8tjjO0f"
    "6rcwfLHzIF3twclq7ZKOGl9lm6K4BFprYiYecEboDtTwx4/V+1J6YRAmr2HlZJbBLBWTjCxHzy5jvmEHYCSEMFrTnkkX6J36"
    "Wy4yHGKRMRBYkvdCfddP/Eom4Q1FdolBoR1kGuT9iPM13wucB0Rq3ch0XLfzbLXyo00+jWNgTV7aHBRZxShKzGNGmJW+wsgH"
    "/T/DVEQDwYo34gT9IbMl9NDl3sjl7NfA4OW7x84zBp3UdGUMnbE9/RGTUxLVuO6sc32K1tU/XOu6g951V/3K9uVuFeukbdjX"
    "2wQNiDTQ1WtMrXdRbHa+42Nk/B29IvwMrVjUG0LbAHEC1D69MXN4RLmoteGpnq119eKPKQyHnPn+qQD8UwH42ygAO4nizSLY"
    "wwDvbp+/uVtuwWmSJUe0+nLaNVEt4RAJ0d9yEih7+zDTC0hGON7PETCvPvQR4sSSb7pKGKkz3iXHg2VVjPQIxx1D7T5t232d"
    "zkYMrAsIk76gXOzLlA5UbkV0BAp8h5DpogyYKPDoSdJXC8h4MS2GtM3BWU67WOzU8nqqgYyv29Inp+Sy4ZH7qUCER+fbR20S"
    "L4usotvdb/198J8Kh1U4fqopHHog/ri+IdAPMq//tM8tNE3/IVSVk38QVUVGYbem8pP2uf20R0XRtd1dQwnr/lifKY5mErRa"
    "Kya111u9JPzOu6gl4fuf6in9T63kn1rJ/8FmCT3v76yIyGmfzL+UpJV1CA7kUdVWlSGFbIti0haMlG8UgBuYWMZOExhFyb7n"
    "mF8R2ljlWqchtBTefKz+V863XrTGJKuqYlRw7pjldVFJCpJFPiivZkUFnUggSSAW40AN5PZQN2bY/dzaytVyQhg7IRVyGkGR"
    "9qVFbim9Bh/QSdCTQIJhI3DrcvYED+C2BLR8RExPZK5ctEMQVw/3PZ0LUIpUgPL6XXWwlUlUA6ksgxJRlEC35mtKFAWGYYup"
    "TOoLJMh4GcGmcxwoZ+kkmX85PMRDi6BKpZ5cmB24LoTIIz6xjsRGwgfx2a99/uZJ6EsU2INDxGIkC0OZovIJvCuXQyKPoJPz"
    "mf7am92JNsWNdcm8LWZnVFsMPX9ak/J3VDDjeiVkLulx6j1ap1TvoiG06h5rnzc0/miGKuzCvSKN+4dXRa8W5e0uauqvDV4/"
    "jSuYr9WiIEqWhnQ5RucNQghs7hzEwTQEDthcOpENeIDYgLcE5VjovwYSG3Bsbjzhit828pjLgpG8OTocYTDw8ua4lw/Lm2NC"
    "Mjn0JiR9spRPOM8s0MKzhCid1I8j+uElGAAFjvo4KkbsS+oHFduRZiAgTiJ6pYHa4BDHtHDSm+LEoXNpbOJrmVmhYemiJr5Z"
    "0YSG+whc64Y9g6juCTUtVPfIIz9O033aBD1iVfn9vbq8Xvzoiy1UoeFZyMIeHQuf4CimR1pW97//eBHT+86BMKw+wuyue11I"
    "33k8+Nb+gd9NB29D/6wu4egMjpbQ6XTiZDRMO8Jk8VGm+MQS/oy76T7aqDvTRR2Uzx2tbGKK93de4h1jKqnrcr6Lz2xNLdD5"
    "PdZb4hmm/B7tQ5OxE7UUTyDNKiVTyNBN8SzUPFMyD4kexXI/7Wd7kim0dmbQvseaWJruzNEk2NbrLaitQYtYlTPaZR3AdYCv"
    "YU56pfAJe/ZlX7K8hPSqfGhQxYTO+/YMZY/82YDTbJhIFVqeahIIJlsZWAKtKhVPDH0ZFAqSRKt6eGu8aLulNMiHvzolVtZ9"
    "jI+a3F/N2BDVaDXUF1h2T58yryr6AP3beoCnHrRpuqe76PzV+9WCNvbORW6JTkh9PxVrpeT3eV+S2s8K/lQtuDn+ht4wheYf"
    "p1ec/eIA8ulzHFKhc3V47l7UlUpR1Pp0mFSPNHDRGQl8U/DMuEHGvBsTAK9+76IIhii56Z/fFBe7BYkSBSiqPoWUv5jsoJ1z"
    "BQUEStauJfX/r5SJEtg5/HXXTCD3S0iKLH/zJr9OOXfMj3skjqoG0RJr6j9OdXXT/6MSRKclURMXLxirM10rbSAMraeTwAqK"
    "bbZhNomHdjHBcvCAkYQ7FxPmIRLKk6hCAvnH9S2oiRiaEtEb2YWHa8IrqAlPhMkI8NyubATxfARvVss7NLVOE91M/d+i7wHM"
    "WbXWMlm3nA+jm9t+QzIAzdGt151dX9LwfYT0O0joRSvi+GmhoddDDpL26JAz0yDJRpfQPfJO3bNPdNi7C/c1LyLLRPxNHkvM"
    "Vcl7xGmEN17wX5p/V+xDxNRg4wdPrfnkIXxY5agpXQfzVLJ7i71YYDskknliyzIUEJpzu96eJnm7uNqbGIlPn8JSv1ODd4nu"
    "f7bU9s+Ztrp7MCl7o8i9m2pZSyC3uNIZ5PivSAo5urExRRqJcz/TJvDHtgE9Is4lYs9l8ly8eUia6RWsOFe7d4bE1iaqZWNz"
    "D9NSucKfY/TzloLebF1KW/o6NbMl/tB+ElKHP/5n3UE0+1wF7S3WLSloD1PhTv/ZLn8i/4ZNvmUe9kk/uHzaWZY/qJUxbCEz"
    "2t6N6GPtbIV3vfk3I2fihMByhHM0ztjucfVuNeXVtn13yLZBOqj6YHqOMhNeUczQGZ5XvyeraSYXorzGO7gk9QH+g6D8HRbL"
    "U6XP054a0+GxTdb0doDvTylFwyJ/dprU9W5Wp39YZAP/bkDjiVvfb65O+YO/covyzd9O8eXBDU2ps/iRWtZ9SCeE/ZZTn33y"
    "PvdWwG3p0ncIu6VL0eHyW/rvjHiZyfP3OpKnUYzl/43Rcw//QVzSOvys0RNymgwB+aCT10O9ketYdj+e1Bm40dVrGh0O1DyV"
    "vJISvE1hVqd0kvsY2sl4ZHd7yF+3rXm4TXp0O6Gz9QMKNn29x29uXnJ3x/lhr/wYmauOPz38SO1Qr7fLetRrHeO7N9Uo/lWj"
    "dV++++nUJPYgF51N5MCalRpLqFdt8bwhzcJEjYtfHzEMgIFAFYVOJgwJlJwI1AcmrLST/JWCUiiSQhOVgmLgXj3IjppwojRC"
    "9XLtFKOaF6sKncOOSm9Gyif5lamPgjZY5bl4f5dlqUQ6Ygw4Qoa4EUxLOChBt6ATBMig55inQb3Hib2xKKdcAkiqTj21MKd5"
    "54jfqDeOmZCup8bw/HP2c5SnqRsQIQUMSItuAwNSQH20WPR36b2P4l4XfaCEorjDU6jN1G4yhwWlUlr0U7Fah3m2F8izKvdr"
    "hmy3ooGtyM8CIUkgBraiHabuNbGkTc+NtfsidgL/eTW9zBedovoBn5pLyo01MjtuUu6H9QE74nRziL9wQKoJiS4ltzs8ZTCa"
    "MndaCCyo40+ExUAzv0tEwmtD2sVBCeGX6PpjXjUT6frYVBvUZlpHZF8PidhGXwLheRpR1oxw0tX/vppzjlX6FQiqljoyZqo9"
    "2aJCgFA22VZFRRFBbRY4agMaTIEEHFxLPkw6AVey6v3aLvPk/UrJpKHQmBYLQUGcCrvpLkmQxj5Cy6LH2hdHVHJME246TTZi"
    "aIq6Sw07WlAoPQT71Ja5wBio2qbxVKtCTSCocBLIFKBW6wFVkly1t3W/9qWqkB5hOjmku5LV/RNu9U+41f8BcCuzCPbgreqs"
    "WwjEYpZ3q6awcYpEDTDSOGydMheUE5/1RaWxTLayK2KKJ7HnOESt5wPGMHGHGMSV4yt1SKkysDwyFqvN2rtaJ6o9tZy5hBpg"
    "W1tqnSqPEoeUCoHeotWRvLwtV5Oh6nNwRyslXj3AGKcWZeWVuFmp3k04x5Gi+WSUtq0ctq1XHSIfDFMEDYTLP0VWDeq/N9xt"
    "PjjKnX/u+hVJcTuL82wa7UN8OHDhzNQ/oUIhxz/o6zxdi4taIDkcp7QadHPOJ/CH0yWQoDRdj8OFSFFU7aYlrdQzfAN5NCbM"
    "/+SzF6h7sFJPhAmqOJB1mkzSPx6oICrdreeLsF6n66qaff9u37kb0iKprQnmYaUlMy0Pg2LGnPhMulh+LRfFdJoPn91mW3Up"
    "ngBgArvChnxZqiv8rtydoDk0Galq/OzMfnLmmEdksPG/eyCAI7Pj82vdEtugxL2DwDyNOjdnbGtUuTlBG9/G4XaX0r3RNcV1"
    "7o2uaSM1xRBYMTjQhlEhg226EwYkIKDHmGoGBETqFs8YDQKSo6FGRQIOtBcPFFJ5+FigXjeuqxgY0E4U0KOzKODtOZnusbuA"
    "ZrARsjZkt6KWT5gZET91m8CDuCkeaTFjRUBfBFxYfi8JvxtObr7feo/b2nFaH+yzxmc1OK2ty5pFULOFvcFlfX7eQ68oWXis"
    "/1Cv7cm/xw3Z1D6DK+NubgzqAsedLbN4t0tBNhvkm3+cBBN9fRFvEunxpODr2VZ3me98KbW05jG3idF4Q270n8uAqsfcQeU5"
    "eLfM3ca6TG9s63ncbB0mz0DyWBZciyPLwt35ilU7vd6fOFKPoKdsZe+Roc+RzMT93JEmaIetu1n69aoedlrCXDqfpyHxoXMW"
    "x5oSe3Pljlq9hho9EaV6HdGpoxoJkdArAe839mynJuxYuuVILd5gzcRKvmCrSebbZFgiaQMRthSVrYkYWZQ6CUZSj9HgWqmH"
    "TsZjJ9ARsjB5EKNmfcDBigaGr59qrYjJkBzStkpJa95jf7OtKkuWq9HS5E7XKX5smMQp6fxyQm/QWynvwTymt/LxOSdxr+Hj"
    "US32l2Lz31WRVU13dVn83KHO4vYnabSvZjsNnieePquOEj56BE8fJf5DrpZbU2QxdSj4omlMohrqL6Rl3vtMekAoDBds0+u2"
    "dR7tblSLvMP+X9v9w/39LmBYZ+9H/zdtSgGkoacRDb0GQENP4xl6TXCGP7z7f/Le37zx7tl27zXvsjzVYaams9PaOzutiaMX"
    "EwFpkqIQhEuGH+zYi0OFmXPS84zXa/eScQN066xxVY4WgpqTh02OFPsIyQ4WkOQqzIdFNvvdsKP/nknW89FCb51PXX18tGBt"
    "/FT8c9l8Pikch+8in5brPJIMsAW5jankupk4IVZWcRT+pRqM3DLowLyzoEc4/CwIncsn+TojBqxpOcwnSXUNo44xDFuXW7JU"
    "29GpzW5ecXrzexEjffXnOXmUik3tDFFzKNWytu525TQdgD3vyeri7HA/iTdvjGfEcSFMN0G21GBEpKO3vL1WSettfqWWCeLw"
    "/pQt5nnyrlwtr08lFg9qEydHpSS8rg5gCehZdZCU8lZtgKfQcw1kom+X4McnDcGtqs+07nBREkMm+i7QDMLh4w957Exb1QGR"
    "eYtV+e2ZT6VkHlFd1+s2PEjd+rUv7Oxa6sg60EmV4wOP3WlEexOvz9gWPtIDSMeKyOZPS0W7QNSEbXm7+E4vAneS+j5/4w/I"
    "ch9zGNSO3cKZxv7LHTPzBW96bGSWHxEbc+3rFuU80oleX4uM2W8+tv8V60KpREGDMZ3r4ivqI79XByulKWo6az1OUDLZ8iGe"
    "lGSs5Fp4jUBKcrGrfs9LU4K51PNJcVVcTiROxTu/zIt8kFfnuoljPkrwp0ghYbUHSTxnHIUi8+ditvz22WKRqfMQPlPK7iOe"
    "17WAef6xIZ6PPKsfwhEX9Uef5yFd6iGV4XyqNoNT/RE6YmCUL9i9Gm28uBHu8G0N7fsgm3LQLtGg6R9ueo+BDKZl5qqcvZRY"
    "eiEs7xwR7eStoGQWrWE+qzRxy7JcDYgslE9UqfB96posiyP8ZHxykoQVV8ii9+bn7wGzYC55kyQEPOJELHpdXKmNcnnP4jLK"
    "+VafqbLkZpUtlsjyscznTqjHQKewIH8AP8N3q/yeJ8QLSvFOec9XS/u9FYt1E3It7su1BF0L3849G2o2BQRItURt60M162el"
    "ZGQnswX24dWC0pGQGwNHcbRYv0Gycujq1Fh3O988YhQMwFyZqquS0dAUOfSVHbVvJcvb0g6CSaiiK+MsH4CYSIp4+pM82NJH"
    "mTM0TjoRGh31HeiK03sOL6f0pxLKqicMh59+sYFYWwAPOpmbMVgtyb1jOk41ndtSpR3vuE/EnjoPiuX0JEJknX2FnTZCC8Sh"
    "AFcL9svI+YDoaXPyQfe7/a+Pe/3j7sNTgJEwFPQiIcBFW0vQ20/KSqd34fcDzWg/H9/y5ocf1EZO7Ed0FKfukxXDWCMheDWH"
    "9QwIiJmaH4StwmmdfIbAZGXLpTpxvQJXMnZjpdznz+iYXKv6sTxmt1JxDaPMv/9G2hxSpvrqHLm8KcGJ8yow7dOr2m4Dznty"
    "VZ3GNtual9zaA0TAFpBAffzL4kf2Spzj4C+eXxM1OcXo3/DvnlL6qObzFRHkC28+CPIvmTafL/ecy70L9RB9gXROa7Olsuof"
    "kCc526FohhujjRotUE7WxR4xG99EXCGrqnD2D9kNcEoy8hWjyOlNglSfJo6XsnegFa9my5M+twIZFXGreZ/wq1m8azZJtCRE"
    "Q6JAaoaGfd/4wdMZ7/Mnx7QkUfXgiEGXyETUGVy6JnOLT3IVR6NtDkCixSLqHS6K415kskr0wjsTvfCuKXrhnYleeBc77tNB"
    "ORYh8A5Azne7XD1bCrzuikVgQ/HV9GsTGsq2xgCwMUaBrT3/b9gqsOtdsMBsjStMDc1Ow9z9CfkQMMQTNsRxDO4QheOv4dzQ"
    "1VI3jzRAVVp1Bf+JmxepHpSiiYsbWyTvJLLx0/Q5tT5+kvWV2fBE3Kf3Yg2JNZU/g1oDNduHkPBa05rPPb+B2pN9hSN3bTnO"
    "6gspZiGN2kXFGgrfCzeAez2Vl6EbPXO69fuhIUbDaOnYADYe8MNt2MmuAznxak6Rnut+K2snl8HN0WrtEayF1mFf6qLUWShr"
    "z1/N1ULnrFZYF/yTclrBOSt7gLra8wv1/EIQ8qHM1tzy1ACleiGlaFKpvXuyPdXp4lZK65sNgFtZJN+qur8VTB3ldEt94U94"
    "/m9VLxjSkEFeTFq3Sqioe6AhuX4es7p6PvIuOcST6xjUtEsubrj3A+HhrMy6j5qjbvTwN4vZ1+IFmnnLmJ5+jXX4mhQEM9Wa"
    "Kxo/9yXvVjoAuy3aFghl3DqrqxOqs+goPH6eBq2ZU0CgN3dam3joyjYIXMEBUtVbUb0YkEjSrfmG5mytwjlZiGO1hh0wgobi"
    "zNt5MHHnzswdrblsLyjbC8rWk7edQxmjbVHtga9pmfsdZZB3I4Llcc6cR4b/gu4QJi8lN+E3flofUp/LMhlli8jBwI6Xng+q"
    "Ia/d1UtTydoVdC+vS6VkK7kgx3D/QJhclhvRzWE/qZSSP8Lpa5ovruR6NZ+ohkiaPzm9q6I6i90PkzJbfv3Q0WvIPt1GzaoI"
    "Xe/gc1qgSoCx4jQxxZKPatqw30KbHduJ/es48ueFZ0eoVtMX/76vJSj02+5CwZn8E+VCbX+oA8p5i64vZerS88kFjO30Uepv"
    "OFc3/PM3+bkN1N9LZKQvN+qu+wK07RLqd8r/JFQPaSN8p8d3eoRPPZNnnuBSn+/0vWfozgnfOeFnHPOUNS5QQkg2gBI+jwIu"
    "rktglauSvbmwieIMiiggycKhz4vmfOca2dk9rI5u9dwR+WaQz5FutnPvEB0Yn8K9TIrDhWWrAAbNVfhDw5A9egLIOS2GwwnT"
    "eQGtKWdwToamE3JqzYZ1n2GRXZUzNdPocKvrWqzwaUq/vwJLruPylsRqsNFPqCqTz0Xepc7hqoSup7rO5rkEx6DPYGhRZ9ZV"
    "pV3MOrMhHVLY4kcOw7F6xlMS7PT1VCuasnp+Gg/C2J+JhG8zE/crM58FTmfmsL0TPF+E+DiKsQ4hcanbqEGhNdaF+Utd0162"
    "RRGm41ZXhDhLSU+c2Sf1z9FaUGvQsMMNws3owho49ZgcB/9npgCPvpvk9OUiuy3EJvX9X77/WfXQm5cv7QNuglORvrOrCaEi"
    "1zR6Ldl2ltms3zpeU/rLNa39L5Pet91UB+z+8grp9b5WF/4F190ar7L5r8DJt4b5lZDd6ATiDseeuqm+/FqpzboK3VkGAXjV"
    "xnVV6spmEJVlYxYBkMqVNkkJFeMs3yzFsDSzFyjqEfYRXY+ugyyL7Nj5+uS//idqIVD0Q4pDpAhDMWORDOnby8ITySY5eTk3"
    "5LbkfdZY8MKGPCgvJ8XNCkwb9Gpd0cNH//U/T23SC5v/eIncNmLuR3UmlDPtJM9Wy3KaLYvBqfEMok38BpYTTr5h+jjIC9Aj"
    "HN/ihNQSg2m/K29f5G5NZIyyckep1hVFQUy2iWqFem820cgbJQtSybXDvbGCmyt3ZQcqejOH0IUIaU15xz4/n1qLDxt7ptbW"
    "Q2aednI+BeAOf9jSx2HpY7c0YHkXOh5VW79ohrZo5reg1qWg5XAv3tBFWSdkAlBtfrfc0kphViXpDb6ohMKDTA3CAzNJ/SFR"
    "G9QSFj4y2aLjF5OCjL3FbEZ5tHSPL8gYSq5A9KFjQA4GoeWmtF5kzF/BZmCxCU9uYX/ldNWyqZGJwn6JElnc6tT7PmpVPnwB"
    "mHzy1PvZqajMafIArXngrvrSjKgzvuHb9KRX1fbhB/Ek0fk6HyzLRZtE2cticcF9jXpMkI12UOfznyiQddbih7yK5sVycO3K"
    "mox180ueHRlr5qzRfMWVnXnzk6ADXDGHQFIZJQj5Us9curAzZFYupuRROz9WFZDcxL9dfXBF33MZVEkmCecRc0fNWPnbHHnV"
    "+LMTXCfvjnlcXnZ7qlEvu32yuxuwGGTIoFzMzBRQlX1vFI0vKjuhBiVSkJmTwi+vn/3866uff0x+efPu1a+v3vyctCj/G7sC"
    "Cte1QUIIEb+mLiVcRNdihcR4EGiCZ8boD27gQlznLESRUE4Ca1nNy7AuxTtQIS8kDD7Wd+OvAF1RbCGQN76ck75nlESwAMPW"
    "X31BnMVKlP4KZwkq1XXlBaeJh9YEJ+8s180WUY9vGiEChd7g9DreYDo9YueXwCCwkMFHSo+WkyG1hMNeWNhzrA/61HTUSG8M"
    "/KGqiyrWiWXc9eeZ93FbLznRuwQR6xS4ZN//qRwa2Rb3RrhL5FId21/NhvmGj6+sAc5ZgYCTc84LThaypB3lZaevdS8EOJMG"
    "rtwlHXhMo0SReqq0CBp/AGqICFbANQ0+U3JzvoMPjfA3Usup7ZFn2JfxgS2qTevoRvq0uS8GZbkYFnjgpxKBQjaRhO/D5b5Q"
    "tXeklZ+lT+xhSDu5gmWfORgiNZM07tXJ2kgrz+gpsvZ0OTcFlxwvAn8stvmc8AJ0QFEdVblLnwoNa849xMXjFPIDXbjk9UEK"
    "kBZk+gwXKmMV+2EBctIK1EI/RhFppatKqGb/UlZ1oxxZUe0cCs/Ur648o2ebeRa6B28ZXh53x8k2/NULjDjoDOm7iSRjva5O"
    "QBGBWXaQTyaIoOq7wHChtuAvgcFkNRjny+rHRoulbKUEwOK31U2S45ARoDqvLnhLpEakJuyzXqpnSwUGQN00ZntVype5QIa9"
    "AJ1rbpI1UbC5NmPpx09zWrn9rrQ33e9NNtHLTb0nll5PtCFdY2Wi/WCzxQehNHsRpodhVJ3B9fqvdckoVDtwrUtGoqYUeBAG"
    "d6OF3OPnLseOmQfHiemJdmIH3lzuXcBidhHFadI40AuaydzpdqC9z/nFpKOHPcqBx6otN1WsY0XRRJPQNVw7IZq77eTrNAaQ"
    "5j3ODPdxYj5ebTJbe6/n3Ot5frS5TqFd6l47UhLIWJfzjflNQibfehjcG//pnjzdC57uxZ62fc2CktaX0p7OHSuIg+9DXPOj"
    "LtDe8fs3cv8iWHwffYn8b0DAMPZWXmuwt7wpsuWbxzLcEW+87dDbZMe2Xs2RZ/QQQyJhzFBjy2Sv5Kqz3FX7azOKrOhn/meo"
    "vsLxlGuzE+DLxGrxR87gm+s9q7ZDKX8Mm1u+oMgSoyDLYdls0nISmJcFaCaW3h43zbPZmxHw/ugAMbaJXQVyoJI4UxZ7To9o"
    "5N7YmuY4nzinEB2H/QINC1Zh/vYWka4RWhvGKG2cqSDMzgz+jgTuIp8NrZuUU5ZvKwdJ2g834OlYf47a1Fdq+bUqDS8EtRCy"
    "F2KfdaqBvsekIegM97HSPFbWH9MTVbex9s52UpjnW2OwpZGjqyUvgmNEXStTVH1Wm+1VcTUjiCZqf6IUTYZ0aKAB9H6yHBHQ"
    "FxE3bHxh0hFg2jydSFWqjjl8EGCln8KSTl2Fy+pJV6V7xDKGnUkOaPBqmQYrh+GR7uKhvlAFBtmyNVLr5BfWt54m9sed1yvx"
    "g7S1FDhoqY2KBQEBqC+5D6W95/KvJZ+mxBX6rm8T4F7kpCQ8k1pc83FCI0rVH/nQS7Mea3CbfbhRV7PQtbB5n44C+NNJpKHb"
    "1tI3U8b96IH9Ebr8aKGOjafJSiyGDJ5c6yMefrpSQf3+U0bEwBlrIaL/Zaxv0C/HOiG1wNTAT5KBQv70bBRcUmu/JOTkUs8o"
    "xGS9cKo0z7STY1PYGx1SS5my7ROUbFlsk3LOlmpjmfnSfgIAYcY8Y673qCrvCfuB/hOm4d7s/DPB5qze4b9xHrzMffIvtSfd"
    "N8+Dl5552GxG64H6RcKwwi91a2snK7cN/u1gHMh1wVxhNVSHpopqhl0dirqSvWJgHCrGn2LdKexNeapkpVoL2qOiHSraCeI2"
    "nWKO/n5NR+gBdsiF+Qufc8uXvkuubRiUbTXtqz2v7SDGM5Z333UHk85pKOxhieCTsS/OXdPPtUNb1bK0Jjg0z2SDWWgbEA75"
    "gMpylOiZe+TmRsg2UnrkekxXpZrjOerxwA8UKPuYP51/IAQNv85iRf+xBsw0a++gZaEhpMHwKp3ljCAFE2EUdFWctoxNJLeY"
    "CnpMw8F0t2yET7yZ0cYQw+1+LtTuPzpmN0Dsfgx37zej1xAdDRt4DIxxmC0mdWvXLv7H7lZvZsqfyttkCNS58CSlmDtQ5DnA"
    "rphZh7sJNGBfv9DEZe6CTEhsaxduSbZnyarHcEdZqey8x3r11AJc+LWcaEuu/MwXGUBwxMvcf+T1YT5fXr+CDstcFqzwjSJr"
    "ddr/zEjHaZ9RR8RKT8wrTo9PWH/qegxkfgG4jfu0eEcGSR3Om3y4bE37HvDRONb18X6pTrf2oOd/NJHFtQB2wJzgYN2/mN9n"
    "zmKc4HSyVq8pXOJG0y2VYfP7CqurwiLT/K6kFp3x2cuUsd1m4NNQC0gnAIdxKlBR3s9FwJKpniZ9crnIs/GZNAsPnNUtZZ+3"
    "UUcHN4r7CA/UBux8UqIPY/t/DpSnHSdayC6PkIEN9HDctSfWJXItgPy3dfJIvXOJv46/faj//AYAg35X/bmExxfvdF6qV+MP"
    "JTakFivyfLpY/bjKq0qraP68oYzcRJP3yOvQNsf70K1vNALfnUZ+1kT1A/onv6k2p1bmFgiUUO+ZuvaduXgkL1Ndnx//K+4d"
    "MZ1vGoR/sJTxYva9OXKMz6H58TjRf+ppETOZNU2OZk6IOnzY8kI0yQY9FtR6NwDSg5FzDggvxMuTqjCUL1keT3PgpCCtyWFI"
    "KlPlhfWWZdIiaMMM4V6X6nEIatajEMILoSz8dMYPeJXNwwDdQUmDzM3QqTmOxEVIM+6XXG0yyy1LbMIGWY5GNdg8wDWzOuYO"
    "lOySMO/4yRZLDD8lq+TJdY4CF2d2ep0FcaI2USVKmKXI++hqNiC83G223sp6aKuuw78Vud3aZtEAfz7PFtmy5oBBHo55VXeW"
    "yPmH0jBzlZpwIrQjiBSeXwC6IT9ugNmo+TC0SOGYTLKCL2t240lGXcPtOud/XLOD39VUmhIDyveRJ4PZTu/jZse0nlhWGOLi"
    "FZ6mVFrJ5+8e09s7Siq6m53dZlQDqIAQKZx4EiUgnnPfHfiOzP1V8tgv6NjDpsYYJtve9CIVq5r3SISDl5p4UNV/+ZSqaScz"
    "Ml4uKUUXtNu6/5wNQS5h5F2DOCOTZHyF01NefJqozm5TJlJ3xz91Nny8jrb4jzX3E2TlmGa0zKHuRWxqX3HUPr2eZ3YvMmXn"
    "ixw9Oa7Oxw2zUKMwWVX0YI2tqw42fNSBKfOVN1mOk1gM1A0HldxgLkqd6lecx2dEmv9XSUu/3OrYIQk2N0EVGGGj9ZoVkkWs"
    "dPGVLb7SxX0uN4CrOB20H4+qMz1DHJ/iHENiKBfGZTyAvUuJ9pC/mUJ1mf2UJLk4zxGjemuJo65K19ZaSHhoGpDWV6XEgBKI"
    "5WaV5/+JE/hVVhC4wW4cnWCnI9nPBKdEU2lxBlFeHFoNaMGfRQYzWSLSGdM68G4d8a1ISofSc5KoJ/XPlEYEBY6wgkhB9BkL"
    "KEA8qENtPl4dcTacGWDm7mNP8etUPbqbnFh94uwyNamTJXoR7VQ1HoH85wn9qW3w2DadomcHkc6MKyclsd7I2BIHPeZj1Lum"
    "H7pK45FigDARk4WvDQZe/QnIsBckQ9S6hwCJSZAxJvp4l/SAVUVXdq7/aN7MxrQuB+cDt4i69h2pLsmAP20s2Q1MzeIVHl/U"
    "vnlcxVEQTEIvj4cO+YFlp+vFxM6UqZ8b/EWdtewkg8j2Qf3RpEe05iRnbpSQgdRhGzMZkMw0Sg3AvYB1btKQ8BwSD60kJCkW"
    "DOYk/vwyoQXUyjxPRj0NiiaCEVy+BfYIMofMA/OMZBqEzMxH8tdW91hvqVjbY+yPx+ofaBxJH0rl2t1Qx7RZmu1zTJvrOmTh"
    "NkSJnU5nTOvB4x3ZuTjUI4OG9XGZXxUztzXmD/WQ7JY0Bownv1KNg5eaFgn2uGMERvmrid195nvMHw0VKhnHFfobLio/qle+"
    "Ivel54sdd8BIto7dWNetJHbDVY9YGjTsuOvxOUWFmRbThTZdZw8Ys7+mThjkM54bVyXtdtYhGASXSDgJ0xYIPTgiOJKp2RSx"
    "hU0wrSy1BXZOISoSsJhlMzIwUgkygekzs1Xt36XtHFbrbkYrhwCVlp7D1kbBJhYLP1xkaplkLv7ZtNkY2rNKwGRIW+iSK04Q"
    "W9QqlCjKiChyWpYAOqszyzifm1giPJXWqBX1C1+TuuBxK5rRDNzeBleAr/shm9LmypkL/pD5C6VMAX0i/hd3s5Y94bpckCV5"
    "1VVTiVJVoedrosyYslCONIlVnMmvbjt6LNvsoTYj2F1gPumK1eg+N8m3HqW+JYsf8tmTPmuTju7SJOkf35DVaMwKWMc0kHY2"
    "fF0KZgk//lQEuCUlTSySo07foYesHahP3gYQ1yEtQz2hAcwBjIQXW9nYblffquJCxggEyr5JiBdOltxSQ9R7ZNJwhrVpIXJb"
    "DIECMxh0FipeaecwT1O6tbLSUf0ja8rhsI9lkRDrnNlk2O5CL3sOqUNWl6/bOvVVi3ZObDkB4zXNSBLXx2IX4xlBl474krs9"
    "sgL14RM+6L6WG02fNOCktp2+295Ic82uotvtKMiOCVUaQeq/qhp2Ued4rQtwRFv4uK6c5MexPN6gbfP0Z/1AvexYfPxf8uen"
    "Z7IkuABVFxS4F9M9DDYHAs+T2O+Kq2mG8e2B1s23zM7GAADb7dgzkS74Fi2NtV6Fug9Nm+oAz0vvQS8aTid2vjizIuw9e0/e"
    "w3syxh+u/2RIVKHj8/d45/rMPx0N15SY5YSRLimn4WMV/b2MTL6Zt455wFRxhLCgICUiJpebFlt49Mzr0LiX0O/aV3R2Qdf2"
    "SXwu4+aDGTpkwf3xuxFnLpDttqplvccn3L5nyOblAgOvsWq37zGKqkvOEsnW9975EoDVbquzIPcKWjCTJmx0E8zM5hlH89fM"
    "Z56mdG2TplEt11Ptuqza0RCSUrcSpW7Bq8abxKFKrATiL7AvQgIyggkyiUyOfDIwZwEdZiPKyrBY5GybLUf3HFHtqEOcDEWH"
    "5Wei9iAAeFg7T6RttmbYqlSpivWyghQxqHcMWWxHdK+OpzIvM8ougXObRvs6a6HqusJF6ds6AaLJZ2FGVE3yCoezVoWpTgcr"
    "CL2KiFjhCam6vP+7PCFK6080PXgD0oFZWXNmTJUe5a3NpwlZliBmp+gRV59SnR8h1hru8KqoDxSfW7fbFRWFjP17HSpEDVTA"
    "daAnEikt9mrNj3JfwDOiwYgC4xRCQ6vYvJZ+H7Ksb+DNUqP0PDiycGAmznVtt8uwNXR5eyO0mKNcmKq+d6vCzDxGcatZH1PO"
    "haDSVXA78kT9XVhErraFcJtJns3MHD61a2SwWlB4l1V88PgXlQA7QFf07hgLyTlkLCVKlw7x7Z0HFRuea0J+2/e8XJjmaaSv"
    "q1cw1zIDPUZ1+AtwNnZ3N7hmBqJ2LjOtB4pXf1w/sI5Zqo1JqpEVORlDsKlaeJfBGIwZJnEMcTcW4J1zdU1X99Qt9frGIQYs"
    "E4KM/+Q2YBdQjT8nYlBaCvE00Y6MUe09H8t8qHr6QmARq+ANVneR6Mx7Rzdev7mPJ5V07wX2Uj3bcOqzyRy0mQO7d9XVoHv6"
    "hZlay9ANrsaSMnVV16WThdBTA7gpIIRRr0tty6gAILCmxJcoETfH8FRXnyMmsnWU/GnN6hJrqz35m8a6nfwJPwHdgmjc5ahv"
    "rakQOuxPdaZ7YsqHl36pajnB3xD1yxrJFO0AqsAxde+yz2iDL40m3qJ7fX1viXt/wi/VF1zgWGo4khr00zx3dQ183TxJNxtE"
    "Ihm5zVeftB1CKZKWXxEUJ7IaRPvBxjC7VP96GiDHPD+HBofehX4zu4QDTIki0fZWInv11jAUYasuDV1kVfiIFLuIG6uMRsNr"
    "/ybGXzVAQZo7rZu6Np5fmfBScAi9YcyBsZ08ZVfAqVLJV8vcOJb909DKzjBnsg1uAk94Bd6JD84Xqu0f13ZJh+bZXPsSImZt"
    "GtyWTPu0NsLBGPfEQkHV6XGOutFoZ3cqFrWHH3QNAXZEBzct8lfEAq/8tU47YOM8/d58her813y2re20r7m3/O02Oq/1N8/y"
    "yMTm98nHoYQ7Q187WvOQ3nnkT2fipYKS6ezldk+lnX66gmsVpAaWKIcpsYRItsUE+zkr2+jf1F0sbH907LvGh2At7U+Tc3/K"
    "1uzuNsRXxyw9L0soHSGiFe8MWbZ+gGkEIehktiX+X/o0h/jE8E1ci+MThwRGwWDvCIiSI4gYdTjczrJpMUjmi/JqkU2n0IhN"
    "hkjhJSbXWEACACpcjZ6ZUrQ0QVG03VgfHYQZmIIf8eSqWmUTwz/E2tYtcefT+M3YMAunqqjl6gVphzrxlDA5aj9cLJm2RcmO"
    "jo9TCeSJqOsreESRXQ7i6odZiE+hozYmvqQdsbBJs24Cp7uz7Idrj1dopsb9ocfatkLZFYj0aU8aAh87M9xBLjxX3A2vPezD"
    "itqfkvHmG8f8MvVoC63LQ5c/8sqjCa9Lau8qdQmaxM2fTftJ3LbcZtSoSHANIT3HR+GpgIpJTQgmmueepgzAolHQQcb2xpcE"
    "8Ws5KoHp1dT1dnAOT6jprKjIofYWToFiKTBZHS/vzmwXZwf+R+LS9XJXeDDWnsBYCdUjD9TSG+0S0+T2U+cf//hGHcLiuU56"
    "+xkA8eJPPQgPbwfSBcRrSNoTDSdOnf5y0xF8dDm9pMiOeSy4txpxXmumFbYpCcVJS9PzIao6G4wtvLv3df0R/yXvu8HKJJ+B"
    "nert5H0vLNHzStj6quX5++6Fe4aPTJDHkaRX+2dFOPKr7xneqmdHRGtwjINTbRq8F0uYBHlxlLwn0XJ2ADozAt/5PBPRiFNC"
    "mB8UDoT0CLtn5bGelWckDQi1CdDOttScMAR4h1cPBWuNoU0F7GSvdLhhD2NEEGBcO00kw+ZJDXaJMapBlwRVackls8VVYwKs"
    "cXAWeo9zSUqHX0fCTxnN8x7NSmsn4gDpgVnaKvg8rJYDJ8rQlvlW670OgISYh7G3DgMaCFrUwYgOzuQzxmeNUBl6cyHvfI8Z"
    "RQ8fUQ+feVb+wdgvqOpuVkxJmoRpf+hlM11HD5RdzftlFZMyMw+p5i3kWZsW13ta0E/Ywn18jO5YCTWqt6SocPBRtptWFXNk"
    "rlQt6u8Z/d1z9q8JWXGMxzmBjQum3o0Snj4VPHZ09xuY+XRVpTv3q5o0qkWJ39s7L4vovJzhhjsn2Wq5QuJkHSxuGbSn3HUc"
    "MV43cmdqnS+hbxK4QO/eSKikflLy8CqimxbIPl5W+dDNPE6qbKHThM9KIYjin1T9FESh5iSwUqfA4dbvbCi4WqVprUYRY27Z"
    "0Hc7+/5TNITVqFUI4OxvKJr/BlpCGYfhy0ItsXrWDfaS8oUYncw4tLgTMA56U0QW919wsvGLMQ4M081TvLmozqAqL1B7jfx1"
    "LHV9x1b3RmlSrpZxPFtMBUDiej6yUnvajWN+ER731JNRTuVG6ieX19YyP2U6OYlGhOFMpV2cXDhK/kREmi6H2/Pvf3jz9nsL"
    "izWBkWr3JOiNZnBS74qij/53e9/S3MaVpbnXr4C1aaQFwgAlu6pI2QrZltUayZZClF3VwWCwkwRIpvAUEgDJVjBilrOeHzH7"
    "XvW+fkr/kjnfOee+bwKkrKqpjh5HWExk3rx5n+ee53dcpjPPHUdbZ6NZDR61Ee3QtY71JZA9b0Hb/NC3WlE+Z0GOncBryY+L"
    "my+GT2voP7flzwgyEhls4LaAaDHQXWvnO5uGSMmMotqZ92w95vXKAA+z57dkFNRg0iQrDjtl1Zw5B9UmWFtUWYc1ALwIOK1R"
    "yc5V1WS471XpnJirqdFz3PPcsiSpFnw0CsXZ81Ht/qm2X9PugbqWdu10AwyM5fBdijL1O8CvuEbGqrGZQixckU0YgiCv/Shg"
    "tiHJjW9JXtDTxQfN5/1Q03d/02nthtm7zappRGf6wClBPuzjCilB+CrEZ5pzkfk+rlCEr3JZQ76gApAxBx825oNnjAyMDAM5"
    "IRp3MPdwnKCtpBoSGr9kLSsSCxKDCvms+RMTcWGtbXirAhgZCKiJ6pHnDnt18MHG+U4ExkGf9r2nbH2DPM/PBmg6AvL4KTW5"
    "GR5qbvMRPm7tNqNzcRZIH8hIrfua3RiAEoxcRG283lyyryVD74/6Srin+lr/XmZYAU+66rQul7zE5ovC2WcEO+sKeDIohL/X"
    "7LShYYLq0P4Rn4MnAwwfAGy/tr+u9/Fp/pVJa0SPnrQOazAE9SU3FhfQNx7ig5PrxNUgOfNutsDnMdsmXgj5UwmA7HVI89Xr"
    "NKCOhs4ShWlr4tMTOtE7WajAIrONAWLFqDSS3phhpvyNFWKyWPyV28FNmQq2h3/L7rBHS5wuxvP6ss6j1FZE9b+eRt6jWzAK"
    "/4Zog4IDZYErPwP+oAQb/ffDINTJKRfV8lqQiAbOuYi9tALnXAvszKkJ1EnbITyLjr0TMjU1DSuGzpzKtXMFCjXYVM07rvjT"
    "xl7OJVMJj5Jd/TWkb/cMA+Y9i4bOlTsPy+koHmp4XQ3K+6u9PvovDvDIkNAC77jT77Q4GiHNhfwPhvbojHGfCvYYMx8DCMUD"
    "HGo8AoN9MyiBx3R46HOJhpxdGzAZ8doGWEZ5nJpz52chbq+tZxtKI50++Ve3QzQmGZdQ0fwsOZzOgtMpyFhtEJ59t2srE4Fb"
    "TzOHegqyZYxrscwCW6hzOeBqZBkvWHUl14NxoPUcLP4LrXAP16PmAOsVMRQDD91D7q6X8XoO/G01O7XvRoxvonbjruTKr0z+"
    "JsvoNSXPo/dNSMiK9sFgge3Dwwvdo5mCKORAX3wsL+7Im2N+E/O0g1d1Ihu2npHmBnxmHKKwTviRRdesNeQOPdewOLllzrzw"
    "kIjXOXt+sBhDH/GSk8tv9pUzkNlzHkN+wHhwT+y1h6/oNInm0GSTdzlGGO11iw4tCzY/lbAjjkhitaCgtV/OAoAHPlTb9lQ9"
    "NfpEP/r3ZLa80Ii8M45o4rztsGGPr6PKWsPJfHmdUSjgmQfcLfnLSZD33//zRUXsALfjshozqL6Pxl0tNYIL92jNmyH4J2m7"
    "X9PZDNFOLlMiMxws9VvZ3sVKV7WNxxA9wWQYgGDY6AzNjzx1WGXvVxzLxxw85wBjL2MEf3jDX3T92t5dOIhxaDVEfoAipEEB"
    "FBM0zmCsMdU1eHFJWc2H9WqON/owETpOiWPHppxk1Q9FYdcDZG/mLkwFNQ3+dqwS5jexnKi+82rNLgjdJMXoy9CuODorBMPl"
    "h82UcZS8Bkc2X/fuHjzgB3kVswYUhAyXFX1GqWbgC7yRp0PSJcTIGTAaFtCSnL8BL8kO1VLnx8TINOS0F9/iqKEdD7QS1E4k"
    "kh98J1+TXCzmw8P9fC3f2UqkUaaSx9JIqcS0d9gUe8KwA0+XmS5J4lC0AZIR12MujF+ztJW+GKNxSI1SQDwH2/Ji373YZ/fL"
    "9nrpVVVIiHD6jWDWJIDIcEHmQxx4uAzbJSeNdzA90bJ72R6tl/l3pKx4LEnEydD0cSj9M15Z0h0e/PRk4jcsLECzAurUdznB"
    "SziZserbcnQYG4U9bvzlzV+Qchzgw5bc1OIhts4fjLHzB7F2mv07yh+ODfoEfutzaw0SlOGT6x+pis+iYlWNKktEQQs8HAGR"
    "j/mbodzHpfRBIPQtQ6FPi5yHRYpQmXATgrA19M6jbGD9pGIDJ14koEFCfADzo0jnAu/WXnoJNYy6PjVamFPNO9SgXF8D9wu+"
    "ZtOZl/LFB2tktA3FB8sDgilt9kaGihZhGkdue8YMleKCDXLYYk1ASkqQY+EuwRhaa9ArRLYTFtlOVGTTjy8ZCjxFiLI72znx"
    "Km8tmZ5DACmagddsgj1ZzEbDqaIa0Bnr0rFZFkPCn/TUdxFQgpEaJfu5vACHoGlHaaaqSXlOtMqLauIwH99ysVqLDi5ZelTr"
    "gYm2cIDbbbXgePmC9iKdTVWrj2SYj0gZD7fKQmzRuiNLjdklzrJkvS2XM/Zlw0suGdtQc6n6wSiaLAXAWZ4dp9bBlAgnjnmi"
    "0eRfNr8R3ewyH6ZVgONrQjs9q5awHNrmMeypqUnxaxW9VlHRFvBFXYCxooklDp+B0OecNIY5LE7sxDMYpUrC+5I57L4ZzvuC"
    "lz4YnpWrMWz8dctNCUlINIngipNsUFZ/Fg2764cHlMABO7rMTjQcDC4EIfkgDhXuxPut+xI3fN+LFAIyWjjlXhpO8wnfAspf"
    "Q1UsxN+3qwjwcdRH8wkqQe0f1vSt2XgArhS/igh1N8hS5248eeKN436IcHg5/XPJvJL3PrK16Xc55WX0RFoa5mTzQRGCFE58"
    "8EQ12LawH5hpgyCofaGgsCFwtVQbfgbOpLaj/Clk4pNREn5AfzgkdCQ7fTf7QXxGxJqjVQ7FONxzNpDgY4EVxMo8Kf6vRXAG"
    "7EQT1K+XwpwzikFkQhJatv4SwdrzAhN5205KrKmh7+fGeSVEJ+ydFAt2FnZ6mQUjCuzE8sfvMM9+1G9YtyD62XGGWQRr/nOA"
    "xUY/w+e+pxeSDbzlQ2zaVLVXRNjLXP1+oRBCmGrcYX0SXnvwbezpTAdxfRClRsC1ntXINoDMJZoowaQkgO7DsIHFljwHPjjv"
    "q+E0ChulBTj+bKGj2wNGc9GihgGxmN1hnKhGh94+KtQ4aQeGQrEPQj8DQWR6zsK0yQzYNryVSSjmWCwvJcvT5RZrhtgFMQmR"
    "ZTCBd+baxMdgbnWHHz44rwLuxYXBdvaOBXV78sGdgzgS5A5hl9TlLMSvMWoVLAMf0knCuM1RdDIb2LAM8WzrsAaKFR/VJPSt"
    "n06HCyTCbLezIXr8fBNsc5SkvK9JyiXIK01U3tdE5fL8Kq+GwNa0mco7Eepzgu8KDEx9KuhGINrh7Qf52zuty3xpc7uQ/osX"
    "Yn+DYxpQorloABQNTIl2tIPZE+7p8tffTHqGTutVduQ3Oll/fl//rY7VXtZq58EH2/MrK3L4SlW9Jesr4/TXuONnwuKUxotI"
    "doRzQWI7mVneLsq6WnonIjYcxAoBUdfMxAyexzWzz1M7MIoWcY33EqSalOs2YG+gvmBFocrnDzAvLiwp+GJvAw/Hkp8wgP91"
    "AoIws9jJ43LOjLAwwYooBVIRDBeRX6mS9rm+PBkOl90oaGIx/EVsZhBoa1pL9TpzZkjpVybdug1ceuRFCA3WEtf0KCs4JpJm"
    "hkrg/RoBOlTVPv16zD8fmJ+bUKFPOf56xSoj1hchSDV0cA2grU8RtwGzBWNan/KBtVIU68xH7BYdmJgk7FO7SVNV4mBgzCwO"
    "Opnv4Ud3wHpIHoqPLalksIfnN3l9YkJU8HJum0DS4oA1XuISpidL9Lyke63n6gP4cW3QZm8AtFdNTyHasl/FvVAZL5zignEm"
    "nZcki8ulzWTWIzIxLifzocOnnhR7PlgbMbu8N2jicQCXq2W39Zb7IpYDSSNctw7XHa30KIb4WC0PpBJaq8+z6xMeZs8tBkG5"
    "xJpQED6X9j2EIjxnKMJeak1Sx9zD54wCyLW1n4uvlwe+K5M9kSwfReJtGyMGUm0Thf4zNcpvOI9F6JmchGMtGd7EUExs7qX7"
    "Dbe3Kjx77Ao/X5ULYfH08jG7xCGY4JHeio9X5v5+ZqDEHcff1z+XVwHD/16LIIBEnuHyRLqX1d4bI0QlIAyTDREng7XPePeH"
    "O990Ws8PR0eC7ZvDmBXAhoniNWQBYTkNPLVPjfWXEkSZA4OtaXuiw4XpzyG6iCbg71H3ImQxAqBa8MsYPv9doJM8579HtMqS"
    "dxOYlNCCEIDxtnkYGMTK9EAR9OQJhwHn+6YwuqZrHzd0znDkN0kFF5Xt38cNPdxagbRAV9UFLQldRNl3tNXyUV2b49m+WYMb"
    "gocUsV58Q6zXPH7v+3s0eIf32vNDvAWkgi4dObzdTmTt+IPq/PDna2xK2QABvgG3wrzN7h79mD3lYKBJnmh4uTWD1idRD6vs"
    "MYAcMeNr5v8P5XiZlItzmiXFtRSB41/B7Pxra9IJKHDNEUTjax9oE/69A4e7t0s7zioTXLp0LgcCLeHZyrJBSDi5DnBruBLG"
    "ycOHpWm0hWZGbw4tSms2ZQnOR62V0G74vC9D6U1b+Eogd9pvJM929oxQuv7mMKDiPowEu0TuJkiIygLthv5LJ7ti4iqZPtMv"
    "m2wOiK+7AT3z4Q+oHgFZKIpGBEwDaDDaVUADt+40D1LwecZuQILK3Y5JiNQOGmSfBy7R4YlzugIv+CZwCArIeF/I+BuLK9tg"
    "L/6tx/WMEqlMSPYbH6wY23t43j5FwozfgO+WISOez/wbC7IzvdKfIZSGp7EMZ+u3nnp0LXi66Gdff/YFf3+1DF+YXskL/CK+"
    "Jy/wi5noqdLLQHg6q12U/E4/QqYJm8IW2+BbbJYM26dlvAaA3PvH5Z863OUvuSNFUWRaOEED4/BHqm2XvWD4orWX8SewO83X"
    "n+12ex1l+Mc4CvRytuIQuXO4JNEZTvXCl5e+/BXf3WvRe6m7QHvB0VS9r4t0Pciq/K0BIckuDp7uQzOy6RAvWl9JQ83ApiOs"
    "RTKLaa6UQ2p9kMyXvsudl2ofxPPllQk+YDtLPcjM2ShA+9n1yciuVnlbSnKSwYIJQkBAH05o9hDFzihADGekV0Tg+uqZvfTv"
    "nvYNklLIenj0qs/C/VSG7gS/zDie8iNhavnDUrDvF+yHBfvRQRssBV4q84bTdMOx6Sn6pqsJC+LQ3eZdxk3yV2hpTXA0rN2J"
    "76XJGI4Aorop3odRK18RZ7PgUJ5/Jr5okaeqc05Ai+RLUWZc37kzXUGcQc8l/YMieZHuwKvrvPcEDEmeydDEXBhnLzFdZoB6"
    "aeNakJywOrGD18aa2NmgSIlElDBOySlXF9sikyCAfxEoaTlLEitqt1f1RVAVzEhJVfZxNHRto4WmRWetxWw/xggw4v6AGKQO"
    "VTBGYi1/aKP0H+LIp/4DUoWNxOto+KNn1ilSjyxPB++nRESP7hDJVYuH6xUQNGrxa70K02vxcvdyXUCxtN5D4RAtdZQt5BRR"
    "ywbYf+6ORdPPtRVJLCKjCYuRH4L8MNLOWxRUFaSFSYwssDSTnotkZAkOGKyndGR+37OQgiG0GLemAeLdnuBr3cte/iM6E4Tb"
    "rYFAN7cJK/wKSQZYbX9zlXkzdt2rr4xt8+oqi0VhaBURA65Hws440qwtgztZ87Ei6TEmK6IUqCt6/iUDrUaLGOW+QxtlEK84"
    "Du3qym/DUzyZoObvAbsxWScpmrgENw3aHVvS3lnHdHwx5IAbcb55Cm0hv7COVOXO0vwx3LrvPFv9D89+eff2mXMHsLYd9jlI"
    "Df17Kf1Uc39VB3pxZxVTEqFq8kgzHlblIoJAeALt+F4OgV2NRmyFxmSX91K0dbaNDQat+qKcD/1TICX8meC9MIAviPZjhyov"
    "Lz3Jgd3W9ybH0uVMrObpcHFIvkA3eS470Ena00x05ZKAj+2I9HS4JBm3qqMBYwnaEgJWkup8kMAqVy7BhFXrh5XcRse/53m6"
    "pPp7tzZf+qhxo0z+GKfqR8lRNz4ZrWOVsQa0UaiDoqDD+LMG0cqna+F6n7QkpRFdd4WK8yWRe6qWH2lla7lKcrvchgbnU5y8"
    "DDOcvDz8cNQN9Ihyp4MnJvsQG5Zz6Bc8e5JVet04khNLRp0Mm+rcxHxhKYrV83hkR6mIGCtcyVxd35m6Jmldk3xdk7QuB7gZ"
    "3L68qGiHtzGazM1y1ATXISCVnK+JvvrBR+CIsW+lvEW+9V7PLpu6x41u132mv/hZ2Pb3JLdcpAqmovZpsHoy4eyMOvzSbIpO"
    "S2A82i+9iG9whJULppHLl96c0qr+Hn6+tILETswtfam2ZLT3K+/Z2n+2zgrfOENeMts15quX+bxZEfC1Ona0z7CzzrCSoU34"
    "HgHnimdtSoxRYowS/WS/NoBSJ6JiHkkW8uN3jBwryEXO3bPmPGi7XweImmfuTB1wm2N82AhR1HTtqHm3M0YsDXS643NbtOzx"
    "AH84UlH2pcVzZRtDKSup7GGsEsjVQFHHuQxirNVYZXh4lO4zPWhCTLtPgGpNBXQu2dmOXxwjtzUBGZe6FTM4xoP1ViDjsu+9"
    "LbfcW5n972MWYQLYvptreJKfz1BnYPWwrujRH1y8mx3uAHLR07AYsNcIuDY1u3i5edKZ8N35Ymoon9EtnRDZ20x7bqL3vcab"
    "mSqFaJZKNCH8+SMZ77S4hz6Tzs6DjGns9uN82aheyfYhj+qbQeHNEouxO70GTL5i9N0EIzfcbupoze5W7CKPsjHti6RDV3XE"
    "qB+kKPqJO7VVhgBOzMO6da63Tm+igjw78CYmcMvHMuQOzOuVsc1YhCFbFZKElzZEQIuLACCeWGxQ8bOwwfvTU9hEPDE3uzDY"
    "QeLmnvoVmwxsMxO6qBJCxKuzM00odYDxpSNKOVfB3SgTVxuwz5FuyGf4NzrYzDKZspNOcgY64ptJUJAR9D3YU1HBDGvug9ZZ"
    "aNd1oNjLuQaZyhJxpdv6M8tCmPBQl6CpF2HsMtNbdzaMTFVbMcXVIlk0rRP5CWP/GQS8RdRV9TLvaO4S5OAjwWxFIk9Zm4ep"
    "tCF+JP9vJA6mzHilcLkijUAB641KGYxdvOtBEZP03uZCnMDWlHqwodRkL3h4k+Qoa98mSZkAY/+hZ3OTIbIzXvI6F7UNoFBj"
    "bKC+8z2weDzZCQuBpjYLlWzon6UpnGTsDzgbWA4bZLN6nUpltRMeVGjbaZlxGFcTcFJUdCfy9qInfXnyIHiSMkLswGAkQ/ZZ"
    "kB8NPNHKFoBdxmXc4wS8aA8ud6KEe+xy5btlSU/YgfIxj1OU6m8/dyRGn38Qfv4xf77vO4l9wucliVv8eX85m3exntnjAwtT"
    "bur6ZW+P4C6v14d2uj+fdM3bPeS3+VYiZbu7HVNim7Q9F7BF59kllWjoPzzBBrTQzqsjbvMhOswZU3HXfoUedychQxcEYTwI"
    "oUfxTSd17TYIaShl5TT+Eb4X8rTi3mbT53CuHBdCodFATZmhtkp93I4zdvdqlPukrYKEtlny8zwl2oeHZ2LB5M2P78qHkN+P"
    "flBl3W4XHe+0DsdirDMln8nn6A5+HB11lOX7PBxbiNnrYVxJTJIfKiOROmUtITx7joEyOJTwt2VflSyMpKvI0XDfALPfYtxK"
    "BnYwpyoi9U1AQQBuMAxz027M/a680myBUCtdD1xIOSbPczLO8z7DWIneEZ/hzASXjG4LV/+yFubCyyvVdZUdzBKlouJAyY+T"
    "1fT0QjgCl1xKISYNyEE3cr25rH/bEjhxxwhbxuYz4UD3Uv8DG+wToW5xUzioeAEAZ/6FJbaIQKPkCYx+Cw0bdqGqDahb67cC"
    "VqCdRAQP13KktIo+sa4Nner4GIDrmiH/juL0YPT6y+F1raFBqN8GA90i2IfeFgiwZcR9+WOnh0rDcEnwCg/X0uFd610MzrLI"
    "ABqtN0D5pGHEDbgUZippxnUYGkKIeVhkom4TQ7zwY4g3+0q76KxbB2chBuyNEHMOCXERiE9a2cAtYCMe3TJ66+WWLeS5JBRZ"
    "v+fk5TRWO4oPb0YwYn8ErLD2MrGFL24FtbCKIaCCZQMEy0jhhtDqXUU1yJxejLVxtdR12VGvQLpHY6/oFwrSsdv9msY9UQKJ"
    "IT4TM8ZGdQ7DXVkJFgHF15Z+s02JjUf3Ep5dMWROVksXcTXAGQOxUxHIFU6Hjox6Xo0Sq3wUyvqFg03k1S/kLEjVzSlM3M4o"
    "LAq1DxXS4MjRHlMTLqvaiKDa+UuYB+3xFIu+ndawe94VaPRIJJ05s56eYowSxq95UWhie9PSGPfbj0JEp3KCpgnKE4cOR7/g"
    "dqO2iL/8S1sKZUTKeh4M7690g1G7dGC3gGqlfmhwEJro5GS8uaZe1MflHm2FjhEZoSnWtc2uD+kCroenCNC1VlY7wLpyOaqb"
    "2YG6ta7gKDNwCPiJ+K8OJTrvNtJDp7v0QaQM9ptFAyhS4xmWB/XtC38ufZSy0ZRluvYIBJMuSRCnO0WCUps4Jo0KGk89yUfT"
    "FLMGhYiifEe1MsQtVTsR3YO06Qkn0cIdIXmGoh9+BIc76rB6as/TT9wcgXiHL+2HbQjm3baCv1fYN0m+Dr7LzEbQA1fLS8cO"
    "T4pMRoNLRuyCAsHh19aM2yWqytJDrmIF7WpykCSXyZ68YcjJYrjOR2jlDiJvxb+0B4tZ+nbynNOmwC4PSYzj5j3wc0eOROKn"
    "p+yS9JVxruM7HJmtbTvkQaLiXl6MkF2rzzkajL7wmHOw7PRpOvvMlx1A6/htuNBodEVQqZTaQ9OH86AMKJuHfKaiYsWqXHf4"
    "YlSEI+QDFtwgt9U8d2PkM4QZ+qeTY/2bPvqOSC9CkcTSgEgwiWWd1M/Ch5F3kK/8PuDYga0mcHYnw0jPabJDh/5R8qlQxdqM"
    "ESLgINvXWEJoQPv89da5pUumZW8YBcAL6acV4jABZORF6g6hATh/pHsqOAG5aoAaoAXDiVS39QhNwKs3UzyrobmNx6iy+ZdT"
    "KxLljq9P9ixNfEtxxMKvlHEz/GEBuoNgbgBoMfJCNQkLM5peqhlOm41ei00dCpIzwivIYfj9U+tkUZKIO1TAHT/9S5EwOKHr"
    "q4VbBENkN50n/od7kv2z4so0VSLTE6ILcjz5x6q1MpTwKlwMPEtDZuzPykmURk9z6LEtyAboOr4QOQqd7yanJU18N+02Qyee"
    "imEIAemrjKJfg0a2Wjt30CC1FprLpkjbxjj3lSJLAKXaBv4bOIn9pA6BADBgpx522liC03sB1xcW4GFU+HQa09PU1HsT/Tbe"
    "UHEQe8ZFxUnLv3ImJ4fj6A15e5WzfkhB9n900LYQtnaIgXpoGSjGdmWmyt6DZDXc+RM/YkCP3SY3g9OkIRwcLWnL+n7aMi+d"
    "XRYFD/SLvpkBw5OOa9D1RlM1H7GOtVAOjF3KuCJ2KQPYySWf8MpJs/wnXvfCVkd+xzeN+cHSYyiU9A8lxWpODE/PpYXRLoAK"
    "30q9Y1RZm1ybb8HJGVkdhwPD2hqwBvq1CI4Xzlm05YywVhxR7bAJozHWdyDGgwG+/UgC4OldEPKLini4Qf6YQhkq+5LbISf4"
    "oJA7Opx8xzaTm3M46MTPhfU8ypwm1OrgAw+SDzzwP8CdDD/woOEDMe4nB6nJUHGA2gZQ0wWbkhe1MSLR78c4FLkKTAt/DinR"
    "rIhBRb6juYSQPL0q5AtByVQgZWAGGWDq1hNE1h6qZeai4ivOKd9ie9OTlnm6J6W1CP30lA4Zlc9rXv7zhbiotKdXys8bx761"
    "/FoLGCk9NjewOPpJ5sNVAueiHShYuySNlE9JC/E1vcsJ6GfMvnzFvWXjBRXLIZ5K3VKr5jV0lZMk8aUVG2ylJgEi+pytz7RS"
    "63MNjOqTJm2uj5NuRg98qLiIA9mTlE3n5TywQChgn29cSPh2X9gJEuNVZ5ajaZXTa5ZCYeaK9BMbLB6puuDOvEtmyT2Vdf2k"
    "FU2YqMPMMO+1xCXgG3eP+KDvOQLdrm87Oem7D8J3M+0ogwzKT1E7cpoHcXt6O5fgk0/DTWjOvn2al0O5jwuisPQNc7Cvmg72"
    "BhbtdzBojezZ+rbs2VbmjE4iqx5o4s++Ff4MiV1p0vZiL+wITYGTxJq8gszLfB3kYOUkrEVzAtMfmviYVTMQwUrzlv4azGUj"
    "TyPMzDrHzGQDoTz1kO855m1AKF5Nzj7YGjvOL4VVboIQLxvMQ0kq5+UCMOmMBnoxGw+0Dk/6YXh6pj141QKXh4H5RIVeOTjZ"
    "aAPdgo9Rb95lLnJyiz4qHmVfKTUqqE51PxRlUuhvyIBuy1tlB+PE1HVz+0z9LMgtc+qMy4r1hKLTRb5g+JyPuuBd6efDXryw"
    "5Ysmbq5eTfZQBZ0yTL5Ei8bj/mVLuFAomSsi/VRPxAar47/WaALPJABAbh6Gz3Zau8TA0pB/teH5JWCO8k/7W96m55cN0ckz"
    "aChM32fzNsPfC5R7Y2XhZubi/P0HoFlzXO7r3Utz79LcmZo7022YTOztPbhqzNp2wpFX0jq3Rq+54XY48OHU4f0xnkzZ8aaD"
    "b4B5LpeHdHUkh9a3cmi1kZZEJ908D7DSPUrxE/RxxpN05mw2s+nQw5llz4GOS+NZL+H4uUixz7xEk9NB6wzSEjEOipss5p6y"
    "rgNeBDrW0ItgzMyAgK2W0+H3QJhhH7avO6A5y2G58p+/0VsoEtpRD3JGcV1B8ygNcQDIANWhfomZxr76wpt7RQq+wmXG0A98"
    "ybBo6MSX+Iz+07b+9POiwQANFehTVt+HsJ1/R8hOAdj/e6B2vhAX/TI4okRNbf2ndN1UHHzofH+jgGgDTmZ54OF0CWtIxTYq"
    "e5fOubUm/Kg5bZE4udTQg9cw+OZXs7Cs04xtM2CKXTokZA5edIKzWBX0akfwu+AggYOPgl+nKbXe5PcCOzOHcMpnY75/X2MZ"
    "kavVhy3kMMuSexLCKNKETzVXbLIrYWO8BFxz5F5UhNu1NFpBuyNVT2gTDobL/IRIg0TVidkz57WSCbKHxd/afc1KFti6o8Ah"
    "wKI6maf7EXlmdYGBzEqie8fVZLPAEWw2zykUW45e9pll4xLahNQJMcPsrnbAIrNaL3RT5dJ+Xz5nQx7criEyZCid2e12vG+H"
    "phEZspxBOzazxfbsjEnar8izYCfpkDwvBLaIK5WYFQlUR6+ZixuhcTFH6fzYPuJtte4W+8GLrOAJrMCurJifdzmRxKL8Da1z"
    "2kpvsPHCLTx4FRSht011GLn4ujfUwZduJO695l5Hnja59gLyH86WMKfSrHB+J+ILQJ9JNOG0TfTjqjL4qzNvmld57JTm+aCW"
    "ZNIdK22isR513bjKHHlgEyONU3Y9lM4Z9vEJXR9GrKn0F5KmhUhEwkziEDwhrQGiCIPu0S6hiG1uhXzZCgBw7/ecEUKNQYBf"
    "PhI3cWlVoVs17BC7ivPTDJbWcP2bRHJs7PNeiu/uqeQef6sVyVLItdB/HtfA7WOgv173m8ZJwrjJMNvdkS0HaM94OhI/jeyb"
    "3NDo1cY0djaKtsPe4qPa+oon45ccNeLd7VzfwOFaLjCI8S2co3dTcS/gN0UwnQbqp4edhtDeoomnlFNlepKJ4+P3FQAKgYrT"
    "kyIT/2t4y6YQ4C0BwOLpkPrj+TgPMhUTzetWR2yQX9UCZjFENZkccIn+VLQiLpwvZviCk2tYLsYVXLeRKGMJvYoKSLhzTuRu"
    "zLqWiXjmnA0vjVx1IKgYdQItQwcXHXoHBgaImsHfhpsesuaN8cVr1rosvCx3Vpf6KqdMTUBtUeWPCFQxMMYvpoeYRFSQrNWq"
    "fs1NULatARFxIxj554Uj96ysJlfXwl6dMnY83wLIPDwHbW8zIONEcbCP3s3GWSxE9SMCX9i+kp63rjbIj1eFY0KvkFrdl/+u"
    "sOz3Q86neWUg7c/2xXWX9WNWuFlEXMBf4Wnu15g7kqYxIjIL5f0YAzlyYGLBgPftW4TB+JnIvWP8FK04hCZWAkg6rClkIEH+"
    "V/7hf7/hf//A//7x66OgmsuB1vPQvvQHbmOhClzWKHe/BlNAZb8QsGbpkhKg0w49OSoaOCUPfGBUN6MPeNgDo9qBD4xqiz6Q"
    "YA0EZLnt4RIUWdgBAwnMCgOvNGd//abRXMI0Hd2F0M7dDgA+DefU6+IEZNMifwJZ/ISbAiCIDFeoJLQUJ4hIVxzHjBlik4kj"
    "VJvKhHBwOn+4yHuezOrlLUPteSduirZv2wIqFin9azdE3deTNmuNTjFVl6r3KGwofjiZX7aWbFyn7z1Qfc1NYlQxD2GActAH"
    "Env5dWFy0OMefW4nPPM9ewXq2eCBMUNmKbMadJw3OWFsDf9vRq7IwRnELlGJ6scBNLHgVzr6GHjkt1maaKxNUtvGZ3zg3SlJ"
    "3DINPhdoCt4MT1o9totzwkow5trMJ3b+eSjV1izXHBjHU7bXOohiKAK2p2FlnTcvoqNimzZamb/hJubv2Tbmz0wtQsoT7k9q"
    "gJYQrN8wA+bgcX5ZPIcgNhDyp0kBLcHkRhZiGQ52EA0JlaeHvtDEzvL+oGyOLQwiCiMrzQkO2smQ/aqZ8HihQJBfq2HWfUdC"
    "KD9IltUwL6OxjmHX6eVPxNrItwo/A2M9RB675VB9iRGIFDxfrQNZ2M4VlO2TuWbZMj8eQyOkP8I9ydUAWK4d9ZdVEB3byo5t"
    "UCJVXFTLXCND4s0gKxjC1XqTCkqEZRxoibnYGYjhirPsloNBexysocyQaWfsahI14xd4n9WIDHhTxBoTU1G3rv5tWISw/OZz"
    "0arioVutg2Sj7GwLrmcwPFmda1K36Eb7/qK8vN/hlaVVmgjC6Qlq1BBC+aFPBLEG993Asfu48n5E120awXtBWKwX4MleIRoZ"
    "y5oXz0ATCFPOZGyTCHoxqtXCRB6EhuTQjizmY4N1YdKgw2eFvck14hSpzq3ZWL7P1c2xBk9gl7wcMtTOgCSR2XI2rU5NPYvh"
    "+YJ42Go23TeY8YvVdMo+55HVQCgJPlPzd8D7Fn6ezoN3z96w9hfs53k5/1V+hMEoygSXk/k4l9KTwdElK4FLlTHS/Bghr5Mj"
    "OiuzWaJUgKrr6gWwXKu1ZP8g2oumw/u9H0pXVIIWj6eE8Er7MQcj5md7qZ7QxfChnz+NZ+Xym0eS3WsEMW3U452kYXwby/hE"
    "7H0SjmJA5Uc9TUg+6ieA8i7udERzgk64/av26/fUD7/Hu2BNaRTeM9eN3jN83Xvfi9dQqpK2UwmqhPLINLyivbc+0TtWxHsv"
    "iBvBuBaJxAxt0PoEKcRLP6ag3wnkRgngK9nMSKX5ugCv4LGxK8a4H/W4HSV9/Aw84QqlV2VClCPSat7NJQbb4JlzufQ+2uSc"
    "I9GfWLfsq+A7JxhiqdskIJYfqVqs1A6cXC59WF/dN05lyFlFRoB91x3kNJqcsWTUzyR5FiIlzrbm+7dwuGVI6cVwOjhYTdzq"
    "DNcmtcesTvo+LolJf+SWaEPUVGgBORESys1MVzfnHtVWn9tRiw4qpF2gTjFY4QiZUbo0Eo1+Kewa0JWlgLcicV2CsGzXg0Cs"
    "TBgWmu9FYvmJxk1EllCyo+ZE4/X5lNHw9JN+ZJZNjDxTJKRtx1XHQ0+oiK2nM3C2oIMCrP09TykiJ4o9SApOTTJBepH2fDYb"
    "t8rB+xKR+q11NSNuf7awQU1UAQe2nE//+h+r1n/+r/+Ns+Gv/2E6KtF4gEjSUF9OoBXk7V5Nl+X0nNPltlf18M/chjrQom1Z"
    "aDlCuMUXKlpnW9aXriuAi2Jh0W7nz8vK8j2kuM/139RJSj/R7CfFblK6mjviNeWGFfJY9xLZGG/vLYVMGdgi1ZF4TP0qHlMY"
    "mf/vNPUP5jSVrIbUfWojcmjOkcoKJt7q+9a4T+2H1FNIgedp5S2W/cZwkhtL2IjugDstiaQBtp+Dyv767/3WxHPasPGlRvnM"
    "ag8kJFqEDkF+JqOE+6LCxgAsyvVHCctVyaggJZcrTb9DeqNBxAL1ftrgffQ+0okzMhWNyHuLC4kz3X0FKwylHkgpmQZdXVSK"
    "WLB9jrYKM2BJllWZ69OY3YhzetwkjDYruw398632RDJQLw90m37Ak4SmHQy3P6ZdeMPQ85WdakPb27BHFi6ndwpQJKnFkame"
    "2Bw5sMoxnRWDaxFdoKuSBrDcLSWQ0zOeNHHY4YmTy8cmOzl94UDWypMnoSJelFd9tk3gnXCCt49QLR6GZnx87+jcCARuhk9b"
    "OJA99AfAbpxQzSKSibtgKXe4FJ4vGK8ANhAfsJAzmkXZjMsQBCEMVzDQh6WMVOU5erWtyyPNyUK8mCWN2WrOOaNPsK/YFyiQ"
    "aQthOVCvh800x0zqAI2vtWVGLn5Iu9tPuw5/F7HesI8VTYqXIJOT6lWaztVBNrKzCpssrbXTwJf4XWbIptDNK8F44ojXa0/i"
    "nknTpB5k9LR2RavLYNeu9axib0wf2CET/YZqYIV0CpJ/EKPh7bIYWwikBDvGeDZ69tK2b2rFGQBra3H0qXbGBSbiqYVytKP+"
    "lieIHWEffV2k+Bi32cGXuUOC9rI5JKAtG7f7OU1whuQ8ylISOSzK6fXPtAMGORDmZmZP25xnYOqL6my5pQNpaK3iYjbFu3jH"
    "n6smOf5i7UObWeQHQJIXNUTHylhpXlBWLMqOCLdDU8x6ixudhhkHYZWewx+HV8qywY/I6a8hnhrEDjs0aRl8M9C6Dhd5my3y"
    "QIrk46y/kKphOeQamrvppEHAl8troRgYAGpj/vX0P4dOrg07WzvXOu85/J2Y9pjAoF6RaXcm/2prYywyd1TAPDchKSxny3K8"
    "e6dF+0lLU5TXOkDNA67DzSfVS0NReQ+3ffvQQz8WytZaxHrDWzGA+rGEDXRdcmygVzbXSTuou75/y3t6v2LdhOmX6CPP2L6t"
    "S8YkqFNEe98ff7doWMf2C2ewYttfMqXEnNKA2Gss37ssHz0mp9apxrL1TLRmMvW3YtL5fA63AJjn6qiTkilq8gwMtWGT92Mw"
    "Ah3gRcVEE3PEdoeVSZqBzaWdro4y8XHaozbXUOAsNXdqRnfKL0zvsNiQIGHjfjDC+7fSeJBhwfOye0JVAt+2dnsbYvSynKzz"
    "itCGFjHByITWiNlFnVqtJzLwzvZ8nq4MoUPKqXq4zQLgz00cLkOxWygTPgfwJRu0wPX5udxTlrjTauCEW23hhI1Zx2d3lRfu"
    "mlgOP7BBOfplDJZSK9TYdd2arwJOXPlp4hYGQ47HEAYaUvHJ8Ewg44cT8MkZ9rg6C/j6WzDJ3D7x/wMY30W5oH7Snug24zB9"
    "YfwJZGYDxybhiz3HpixH/PT/c8SfwhHTomoYuebxyoUdm6b+PiAYGD1y/dvPuAzyskqou+hPvPDUbyJSP9rn43CU1ckY5wso"
    "JoTQwycEF7DXIKtN3zxBHfapEsQB59bo8zwHXe2Jr9bX4d2+3i1UE2O9Lvc3SC7itZSTTxokiYd/X0liuquHW5rT0Bpamc1v"
    "G1u/pyjHnvh4U6jLioL5eS4pozgdtPPUOx1ZhLhfiTz/UTjB6e4tOMDp7t2Fkpwggr1kN5KcmSKKSOvkhEyY79hFRkIu1kXI"
    "J40Yl1fAhv7AAYdhpblU3jFj1CCj3m2M7FHvvp8Lntach0C+BNhWrH4tgkPRTSAboTLzOxg3tFykahslsqkjHda9BJ4C0fRr"
    "rIX2qzDlK5L8xtLpNodRQIVj1kFTfgPG7tkV/lvr8T/7nYysZPna+lnL2fONDo5PxuBzzOd+lgluFOuTOb+bON+4Y6KebJaV"
    "foe0//QfVtp/ul3af/q3kPY9Cb4dSvuFE9d3/yHE899HlD+jOM5RPrt/B4HcEIL/XoJ4MFQ9HhOe1vc+r7XwyRsNEVG49/Ci"
    "6nfhmeK+/eW3jJi58Lu1aCB7nyZj/y30Bk8/g95gu+wPTon5Yftcf35WxYDHAsTqgL+pxK9exB99fxNe82LuE6MQ8nYwh+Fy"
    "kLTVBsTyeAeiKHGVkONVXpeqACHApyncYVrnq3KBfCYq4qodEQlBbmvrDEzHg+F4WQaWvWQ97rAhlEnOJvtxopWxk6Cv4yTB"
    "1+x0RAZUkZ2tnfxpbDF0SafzipDSmRkdtpmBbS09g2MnMDa6TMut0lgdiz1nc6t8R6Cak6KZ3NpLdiKqWVdyCa1GO8BdSFhI"
    "xzvyzJZcOU15R6bZakHorlkz+w3JYUgetr60xle7CBygeMmwHmbMbbuspgq1IvH2Gi953Xq/4rMQPfPzEvld3YvskOy9a11w"
    "V1Mvq58K9CZ4gwpzFgSgUKu5kSQPP/cM9EF2eMV4jeQ2sKZSKwazwTn0WYpoVZ6fDw3oPb7ke1kJOVtu1LJs1bB8Pu3K79Gs"
    "fFatyo3vuAzvJ3+EiOxMygUNcTBM2NoTJb29O236nLfuLTloj3debmeeNzLIgtJnEHA3cMmOP+475nfZxCDv5stkOGT0RWql"
    "meZXAy21PHoi9dP/MgUKMQhGWG7syyTg7E2E55u87wu/kHq/bHQbKaG+VJ7C6DDVYWQ35y9yJ72L+nCJErfRmSZcBOyi561Q"
    "2VjNToW3OsSkCcExdteDzFaRHGWhl2vTkabHvXXysalilR0gBmBUTUd1kXj/bJrE3c1TdFeHnmzjb2w4CU6VS2rd3i3O5C4d"
    "4hbdwz9PPF84//ik45IPI86bZxNhtj3TBKdiFv8bvGtw1ZsccEh8ijxvJKOZHGRy/rDnrjmb7rlsNp5HDCbGHrLu66oMSmER"
    "u/duOwd3c8n4XVv5UW4rb1KxfsI2v5uTxp1t3Z+glLnboSK8Ec02m8A4K6WC8O8isSaD9A90wXvI/2zSKu7dUntjZcndbq8T"
    "phXaptLJqnOWt9DnLLcpdO6izPGd+De5bSiwHZB3Gk9OdaXN+2qE1QUeIPYtqT7qTaIxavI7nuRtC5/kvnHn5XwLPdGkQf69"
    "je6ICQLkCYTVPHnSethpuXs/lackJvDtYot6Sc+uRTlYlWO1HbcT/8bs8v+buoS4QKtYv7RFKZVZ+r9HyeTrE3w3g8yS4xmf"
    "iEYhnW4kH9KISzndQqGLMTvovJrZvCF5UJq/iZZo+TvVRJ+q9sqplhQiPfQt+Xi7/dfgFdLPg3U1aqDuxjfGWqibe5u0T82a"
    "p5tIToafhOQ/ZECFDmcfVH2G8f9IlsjvYCVvzQZMmnzFP+eRv/WYrydq3+TMFvFDz/rpNFWTgH24ucV82TmxjiTMwrfasm/V"
    "wx0BLIyly/NQm3Q/Fx5Q9l0t5LfX9N1xWvrxtIAeNxxf7tzAEEoaEdF865g+kAvJ5slbt/91sfmAeHSro+GRORRQ/3udvPe3"
    "mbysXEPHQ03SWXkyZujjS+iuzirkN3PSWlsiAv7678QMIi7MEGaT5tPW5ecAnalyrFlK2o+FPQMGPhgq9ebsWJ8Q9fN7wn12"
    "/x7RPru3CvbZvWusz6ftojtRN8xOm/+pgUHyxwL/x0mQVedBw1OeLfks7v19SOEmYifNCi3O2Xcm9hVuvf9GFPrJnaN570si"
    "Be04OPpeX0iBBSK9o+VgsunUTDdyqKZA/Oh4vOerWDhqyAdbdsneRd63Sd895ToRcItgoQDLNaKD1kYNUOFbZx21FsxXnAvy"
    "pDwdse7CkQUc1JGagtGVLQC7ZEksbRZiVoSwUl6RcT3LEPQYxNiDY6w8vxWF3KDfOGE2KihsbA9V8ANwbejlxuCeuztw3dE9"
    "y8uJe0vHq1QgSkKiw3TPZ+XCRwu3NBqrIpfqVsCE01zPCbJwRw050IwRrRvATuFPikzWMkob7ZIRsrZKjSxYJrWGoNHE/Fxe"
    "FWnyX2b6pKVqoDGeun+QPIF+xFpHsxEtwzSE0L9Vdc12yeWMhpoGJU3OI02wAUn6UwKRbBwSVLTTA83EjTZk8vf6y2EE2Ka1"
    "JjjmJTGa5sW7KhRuR2sjlmo4birKVRYHMuJifM/GkZo1WQp4DIrKjX/i+rFnBt8Lf6+o1e7FJgCu1ieFWhm+f7kBs7mFpmxA"
    "ncq4Cc8Wiy1NYYIzDIf5Yc635BNCU2Q+HnModY/zUHCLhLjLvf6RUT8oJ8HGLlPeyO9oYiS22wxbPOH0gkMgYKSb5GPR8/yH"
    "wcfk68o04ibcTYB9GKQUvdVm+DjAWOCIwS3OAU+Nm0pC0UUmhzYqO3CYozkk0dzcjGRuRopRafuRYEh41tAKmSZ6OkrwIT6s"
    "4ObSN3eYed/gfVHJYqALIya4ca/6xPRXwPcYgGNpDzDK8Db+UnrY5hGveqykqfpyDQScQW9/G/LgndfhtmUoLbrdYtywGj91"
    "MTZ8fuuSLDYnoffFPrTh7pvayHKJgBxS9cpCdmwUEx7eSr576OS7S5HvHmZValujz4VJscYq3nSAeD5bBmag8zIbDN124NGc"
    "I5vZKY1sUdk+Zq6Kz8ExbRXpjfoYgB+5k2KbyN+6g75MtGTU6t52XcnmGbmxWEs86j+HPgbb+3/rNoeKiSPPicli0roWGNGG"
    "Zvg1WDDluGthpYSBgwi/WtqgJnWS4fRnyIrj48jJgkqg4e6O97YFDEoZtCXL6sC9Ca3qnZZTrxpHl5zSdm8LwKAP3Fb1RJ6t"
    "4C6BL/sqonsBKg4V5SNBQIS97EF4jc6cI4bKtz84i3fVc1KmqaaP473qNVTT96vpm2r6OztetqE3xpwsieHBi7NzlAUF7ISg"
    "ElPjt+WS03uxai550JLkrBpA3LxWNE+JEyhtDUVXlpWFpBK3NLDTy0U1eVdWY42Mm81rIz1vRLUQ/6gwE8+oYiLTnmdTXvnx"
    "UHMZsjBSRbO/CM4miVcZsLeedVbqJRmwPiloCrhxSCrRT5LGYK2d9YS3CNfDmbes0GVZB2c4DhXN+8xbRFxPn/mQuB5vXXn1"
    "9L16vFVkRWU3YfSetOWsn9Bwc/RRAdadvpdv0QXCKRhqy37yPTYcfXGnz4EWPd/b+Iy22ns9DBMPoPBLfXBperCCD3tvKGHj"
    "l/r+2XzWx5d2cl8yf8cJ7qlj7g6ZFtTj6nTYroQ+wNIGDK7DI6uisUT27GwHobDmBEXEJq9yLJ4ZlK6XrL3IqmwmPqm9qJa3"
    "pLTjql4yrR0LpfXKzKvh6VAe1cvgiToK0iMuE9PnRgRFgax9LMlLs5CaE845uxS6PuYdF3Wi1ZoEg92exOqQXhEAa3J1eGPc"
    "aU0CtZhdKQoPDGBgNrbRpc+BiAQ6rtbDp+Px4ZIzgs9nNV2l3VDowKc1gAKHAy7zsSkPgPf6Bi0KsPOqwbD2DaLvZ5wCDOV5"
    "NSh1hA9qWUPRcjndt1HA7FIrcN9lza6Ow4FfGZhApIAj8m4NrZ7OrNC0REJrg3WHIOlqGSRa0CjjktMlRtQ2mN1lMEsyNhOQ"
    "jwnjDPPBNmFYYrP8MZjYot5vBbSc+PjTi+FgRfvN6QLaHyBIfMeknTblBygxigIA/61wqmCg3g+RwoPJvbl3y95EffnMjU5N"
    "siZzgHAhuPoxk0PgM+z/KPcNF7FcZh3hfrY8SHSmqBfX8xmds3jpsFbRkSgkDYkcveZB33uQnMYDhe7/0WD2o6uDfdN/6VhK"
    "psPxR+Fbk19lL2Zz3pE2J6gWM1kOQYOtEjrIM9g2ju7KuviIV+pHBY+8EE3LJ+e0C2kawcUMeG04rsJLYsMi1VDa6ksPkqYy"
    "p7vW2QGxeKW8OdalHGje2jRo4Ye6XLgNuGo0qG0hqJtIKq6+8CcLTyKC2gjpiu/+2mZdOAoSn447v7k7oSmKpV0c/J3WgnHm"
    "5JpjVh1M9WCRzceR2w/a2TpnE66ZyVhy/2zP66i/9dEmsXWw8vqHojvUZWrg2uuk3F4v95tM0oM1hyH1uo+CbCjM3K6EocW1"
    "K8/5Svpd546XbSFvzZUFEVjRaAwYYJWHb7Dat0Nch7Ff+qKG3u/Im2N+E/Owg1d1our9DQkdsJ14CaOwTqhbuwIrW3PPNTJd"
    "bsneavszkODfo2Yj0SFii3/XswnotSImgznm+6yBwpqN6l0qB+0KpaN4OzK+hZC7/ZyuQW2UYZa+3dKe1u8/Dhp8NT/fkfCJ"
    "x0KT9yOqwivpkc1HhkdhfbP8TXSU/HAxVCunY+cWqzECqKx1qzJGqtoEwNns9PC9NlVdQAFnjx51lOk6ij+7fFOS/C5LBtsZ"
    "mSIt8dcwg+u3s8sGeWADuWYjtkejaXsatjdgjbl65tTksWgb5C4Yb3u346Selj4/958XYlBaply60SCJ+VpeTdV/fCbFhiCq"
    "fG4W1gxJp3yTUGAg6DO4tH+yJeYBaDqCGd1TZB861H959uL5P3//+te3L355nnLxRLsUoru8F5kaK2NY5WzKlzOtkmfeJv9U"
    "JuTkmsQBHIXFpuRi6Ci6cTg68roud1hPzndVoE/3vVlUvm+DRz7svjCfEEqSfyqfo0nStenqjHwTcnsG7BjtGTcm4KR8PTRH"
    "KZwMWyVSOU9tnAKzceqQwGb/sg6Tc9CYXkdhiSLl8BQViMXzHNis/E2SPFRR18aSTJ9kZbnbjyjhbUh5QXxduGqzPc1vW1ZG"
    "JWTNXsDNqJqud9slHQefic36okl0DVYSHTozFsHYmq67/4tqejZcLBKx1kb3hlo+YXfNFM2mFgyL7QGttvK+F+X4LMhT5U9g"
    "4az0ANBG7hRg0IZklOvzDc1mEkJ3Hj3HLn6GkpbI1fDpsk0ttoeNue7nTMZn4L1enKrJ68uWe5EkP7nf9+/LgXXxs9t+XDhT"
    "8Voq7jdU3G+quO9V3D9q5PfOVsY32OfqztYWw4jXaN6NyWc0BkRSBx8k79MhcckYscNd/QujHP729e8OXxzlXFlYe09n2Tum"
    "/W07MgjAmEN1c79zHyZR2zM8+FAkPgHCT7t06BFfvYFLnSuXCz71A1+z5s/bkDjbcwRv2UDqwDR6Gzz02Ev3FTXVbit7LaKA"
    "t8OCn00d2rjUh1dijkg5K1ib57SoSr3+AP803gTDa/dOyHS5d/reOxtWnrdbqCXBLhle5xaltwvMC/34hQ3rNX+gDD8gPsP6"
    "/JSqYRviYCHq47guPn0XBkEAh+69GA5JDhN4GgVZ9M6q5dLiGJgo906QOsq6qIP+h/WZ2Dvky5D0ezC/aiMliMNWDiOWh4GA"
    "A815S7U9a2tNe3c8ll7RPQtBWLijypyyMk5+bpZovcYagxKh0oe8dL4yjk6lpFDiX0jriZPrcKe8YK6P/vRcOlSFD6Ge/pzy"
    "pJ/pdIu3WHBwNakPoNBTKhtJgNzYhMOVu80cbktL5HjcQ0v36NyRJc+jhCBnWfE6dubhafgQO+MoZ9cPVyY28yksm6f91hXk"
    "gxNBNdDEuuNhOXVySDA/tKZfSRbv9l86rX/JWs84u9VfRJrmAv1IwXKqdtHTfpOTr05yhVn+Bn9zaHf1pXJTV/r32vw2N66u"
    "Y/yrv3TpI8+IU2zDBjEKoBEvUR+SOSGJBefouLzcR+18BS+ifXzD/PoXKXjlPdcyV9fBLSl4k+EeBkM4cNYoiHp28DFcJo5u"
    "VLBI4/R4/Nr6+rV9/Rq+LvTGvgx0u8ajU/YtvuJkm5eZM8FNmR0XS4DRAVTRM/Vc5bLrjkaB+0r3UUfVQ/PhArmCqvGwPey0"
    "vo5ApYduRtZuRngakBWM0/qM1PZJF1+11vsNSebVuHp4ykurk/Qn042jxJZqYgWFVNFOu5yd6JWc5E+XaUpJ5YU+dFqvmBPi"
    "DR7TpFcu5c83OWqDbwoVcOyY7DZ6lXsicQ0LSKr0pfAeSA//kyJNgrVqqKmfqWkXNe16tI5GwGtX/YEEaarU2iZqAxtSE0FZ"
    "07DSNLKH2sKqx/xWmVFUgkdj5q2PtCm8YFKSZmsRuZ7tiez5J5zLtS/Na3Lacl7nk4F6Qr6tNhD08Wo0M6YgLSnhe9wN46PG"
    "Tnp+uV6uXM+bMiWxDMoycVtQvEzbE04++7D36I9wR+n3eIzpT7RylyUbedsyJ22beO8J7arJkHjT6R59ou0N+lo2JSQdeWYt"
    "6t1ud80PyivvAe1uedC6oT0J/iDqAYuuHqfQhZDPwe6BJ7oer8PBgQbCe21a1MFK6DK/I4uBjblRHdX0fwSuANQ+OkmNmvf7"
    "2QxHmip4VTcbbJaY6fkYnNXHp7g9HOzJHpUB7bjNPT2mUsdnyz0Z/TZKFR2/imNaQl4BLKioAG2yk/HwGGm2aLvZOfOGhO5L"
    "/2XMO2ETlSE8ZoZwr+Vlc12ExFzHEjgqOvKq+N/92ver9Ye//RHfoEq7H/AaDzandWTeEff5oiNcKfeTFkv2S9ZYcFMEX4u3"
    "MZYM9nGXeWaXN4+Z2GNiro5Pro+JOznmhvlrTYqwp9r3UAhy+EOvE9J551knYOKD15dT4Rlm0+dQMqQ5DT/BG6BRpyIfccIK"
    "Xm5HRuPAyaHIWLxdy01FTtP8DmqoC07x1mr/eEBnkQVPYabOsfsXmgcuZvRPLyauc+VlyR5Xw3n7vl91WGnrP//n/7kfkQLR"
    "xlLtnrcdIquxvPdkINn5+qbTEl7x8GhjIN40gna2TiW1RW0eQ4L/hRV63ar+CUaSIbojcfrSoMPxkRB0ve8EczceUlL2QYaY"
    "2jVpiGpCUelk+1Mvvv8n3F/O5sn9P3nLfDJEhWv/iL2yR+yVHq/riBBZYpx4ED0zoPKqe1Z0eZcw3kiVkiDepIsXlzx1Arxn"
    "83JxZPrQRYFxtnn15xOtKi3Ra1qZUNKhABR6gcX87F4YHnQ63DPg/zTaAJYTCXUK7NZB3Xr944+d1rPfnv3SwWWLiDvJvfVM"
    "z1JrXQ+15u1QbT6sWDPMXea4NY4/Zs/BKBOUKi1FG+mNxYTeMBmfRc0M7DvfIM/g/W9kdB2nkVHEb5Ci+bMMhJKeX8mh9yI5"
    "9Pjt8JwDh9HJH5GZ0v2EH5mdnR3QFqpz6ct97ndJUu4cBpYPR8wE03tvZnViLypshZycfD63ur0PH4qEC59+ii7gFhYqG86B"
    "Bh/JcFMBQazDd5kSfygC9nzKUv0HFHrScjmOF2KTLLxsxQsW0ufi0kefmKccbCQ4HI5nndZFJUOHb3m21DnDc4vL4pz6elHR"
    "3xx+3EjUdG5EQ4WF6FdxkoygOEOcv5kKc7NZDcKydD2fLV/z4SWmtEghQmVw7BHlrOB0fHXNI0N/WDGSxfBoB7AdtTOqVOqw"
    "tme8yPmg8V3JqwlSQgZ2M/s2oBrZ5djDyLK7uog9kaacrlGMQK/P2lBn4rD7sVoIc//Bu8HCF/sgjG3UJSqIx4KKsA/HeEOI"
    "mkcwTKZVYrR12K73ZOQ6bPYQRifiv/iBhEjN5ckLfWIGYu/2vfKk6thwvRP9R7tlfE31C+31uYPXqyUNi4nmVEO2xxdooJ3c"
    "dzTSUbS7cvGOun06//+7eLw2nSLl7iEzbayDo59gqHe77DDT9i1lQVH4jhdNHq8Y4JrBUGhxvNHRbgun02nRgbuUeT6ZXWl9"
    "pndUFh10LDPdUGaeUU+zWVTE+jKZj6uz67dUjMt26dlpuWwf4gdUtQUAuL4pMhlNlE06PCXm5PRaXMHohwHZJOYOQQ+n14W5"
    "46tDb4oQzYX73rhrVEgel+ehOK+vCpnnx7Kl7r/+6afj529f/Hg/+Eqg+vWLv/jlp2dv3z778fint69/Pj548/SHF788D981"
    "Uxq++C+vf/3l+fG7t8+ehaXZWYW1z9+xo7z3ys/P3j6nLx28efXi3fEPb1//+Zfw1XK87HLQfPKxn1//Ri8+pXcODo6fP30T"
    "890X51jLhpmlpaeXulhsYYnXF9rj6BdJuvd/wAFysMTcq0TSnZeDA9DU9ted1v3efV8uw5S5n1jne63MxnBFHIHypBr3mDlk"
    "45/nbjtKqAr9J87UqaSRxYlYRPYJZfRiT198kX2Rx3xPhx7u1e37+37HZViPRQaA9I6Bf4J/u3IvqVHfINEgLE43msrSYIRl"
    "kZ+6oSxEh7gdSStuilgM5tCbN9iZ6pcgCCzuTkQpsyKZX8kDFqAqyS4WVEZPJmU94gd+nvuTYclme6e7UnXbspzuttd8Jq5Z"
    "r/Zlq/9HFoH4+RvM3MNvenB6pfvSUKVLH4N17uX1ap+vSBIAeI2LooCYMtUoZJVnWCAy8kxHGBIRVdjTPcwcy4XZJ5GhpnzY"
    "5lNGgGMEows6izTSKfJBpnWWdbQV0mo8+oScPBQa2z65/pHeZvbNuO9B0RcW3jMvsYzY+JT4CRkUhCKCKnvjNWwQITPiI5Q4"
    "eDIZAiPDFwLD4bID39ahEkGsMLAivvsGf/5Yvrrns02micSYo2H08GOsl1MbLzaFWCVDqrAeAtuvxuOP+gotC6Pt32udtG5C"
    "TZ1Xn/OTDYvoUj4eDM/3zLpul0VK/fIlpUm54szyHnPAqLwisaPNL3iNnVfL04tMkVM6zZZ7JmCp+rdhrprlNZza8PsAlx6p"
    "B4c1LZdD0Txi+GjQNNubPmItnE345t6VXXnMJ9yxjDcUpXste+4FRgZieqwSpL1mfsrjxcRCBO1KLzcQjHx5zM5fx9BC8Vdr"
    "+RQ/O2BQOAeodHZ2zOtDG+k8PIkcH9uu7Xmun+5lZhD4vKmPSciF5lhPWqOUPeWefOV4hq+6JIYt26ddPmqKItEyI6Bat9+O"
    "jQGqacWcXuyxXAbbPgdvT1tfsfcU4rON/sL6G0Zt5C6aWvDjgK8xuD6XyMUmJadbOBZPQ794F5evRx33Ga0TPfeKAfuFG3k8"
    "mx7bslGRn1Cg431c+5CvUh+aevVnrojUi4mF+hjbVNXXXlHGtgm44xUoW1BG73Vys+wV4zuurpt4dbDSvxyPmIr8mS7iAoNy"
    "MbJTgx9ScbaYVITLXE1YDMf1RTkYasFJNciVIyHpTEvgMiyCE+yCyM0xMWVEVsYV0Qxz7+Vwvowroxmu6Qibi/FkT+6Cn5zH"
    "Jc+IM6H9Vc/GK6yHPUDJDfPrMLe+XOnG9RUUucX68so3ra+0SOP68oo2ri+vzKb15RWT9dU6Ibb6uJ5V47BJ5m52AYLUHws6"
    "gxJfkDSAYR8b4O49L+A/PNucZ9Ge9QhuKnEMv6ZjoY97xtXXo//84Fgcpn0V6ZPWfUPr7DTeJ+p+3502PCz3O5FZ+Thuoee9"
    "ly0bNNC56kU8whzve1ZA410XF9OmHrMvmpTzygjdZPOYXEYzoodsmDr1SavNR8ef4fZN43LK0GM8GKbgfZgE79N4BQPCVTL+"
    "MGaXk6AdCx8ORmO6fDf7QZC540YQ68xk3lQ/nMoCQRDoMbumuTbiWXSeH7N8jwOz1OAsmOrcdIq6fzE8ZyyBQGQ8Npy2yI6/"
    "1tHaq70C+BmSHV1Ax2egTJ6GPbAeSiOUJAVW3+CkpV00rphjr6ZT3g5sDCkn1fi61YYpgs7Y1z/+WMCQsJzNRmD5O+qt50BQ"
    "FLjs0tZjtRnuHKZTvzwZV4i+PXaf8+7GNJD3tkfcvKLd8FlH6EtURu75VEgXHn99OPhhjMxJT4KfXS5ipEgxnWx5ga0rsZAq"
    "0xi9CRfy4F2RkaIKWbhI65M5SWvMtB4uupaDxcaazAa77aDgKcmnO2L0KtQdmPYcTTRvOMz7/dT+fuO7AohWiVb/e+LJsfZ5"
    "pPBvuFoD3pd2F++L49nZMXtmHovLPPaJGGmSF9X6i70lbziFipqwn/i27a/M3UgR4OSn8wkQXeUA9twfzk+UahxPdvfwU6jG"
    "z7uuRcPxcM0veo0s6yVzHBCmPrZWvGVZKFgM0eUDfuTJBC0pfCyPB/wxufVW7rim2gsWoo+ZcKC4r30ItU3aAVsyUEeERSXn"
    "+EcglsJAfdlRvcpe60Izq7jvs37D/IBKw3YRuoe3NAQIKXnCj4AbY3zSzSuizW14SR7mXlNNXvY9WvinFxNMPf2bvMvOD6zV"
    "v6ymNLTdN0MaiqdMU6vaur0wkSUxkAYDLA2P00ElN4i95SsmIgwuQ9c0fsshVldHAXgOVoszWrWd1o/P3j198er4zYu/PHt1"
    "II347dnbgxevf6HttNvb/Wanv7vT++aUzy1q3k0BK9//BTUNtSw="
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
