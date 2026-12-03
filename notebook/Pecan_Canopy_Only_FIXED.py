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
# the dashboard): their planting design replaces DESIGN_SPACING_FT, and the
# whole field is analysed. A field of two plantings ("blocks") is analysed
# block by block, each with its own planting grid and diagonals, joined into
# one result. False = always use the settings above.
USE_FIELD_PRESETS = True
FIELD_PRESETS = [
    # (file-name pattern, planting design ft, blocks or None)
    (r"barber", (20.0, 40.0), None),
    (r"bennett", (20.0, 40.0), None),
    (r"folkert.*north|north.*folkert", (25.0, 50.0), None),
    # older block: north of the cross alley, west of the two long young rows
    # (outline in UTM 17N); younger block: the rest, its spacing measured
    (r"folkert.*south|south.*folkert", (25.0, 50.0), {
        "outline": [(288222.0, 3440885.3), (288414.4, 3440885.3), (288414.4, 3441010.0), (288222.0, 3441010.0)],
        "inside": ("older block (north)", (25.0, 50.0)),
        "outside": ("younger block (south and the long east rows)", None),
    }),
    (r"harpe", (17.5, 35.0), None),
    (r"peters", (20.0, 40.0), None),
    (r"register", (20.0, 40.0), None),
]
# Row direction and diagonal angle are measured from the trees.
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
    { designFt: meta.designFt, directionHintDeg: meta.hint, youngTrees: meta.youngTrees !== false, returnRasters: true, chip, diagonalStyle: meta.diagonalStyle || "auto", rows: meta.rows || undefined, area: meta.area || undefined },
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
            for pattern, p_design, p_blocks in FIELD_PRESETS:
                if re.search(pattern, tif.name, re.IGNORECASE):
                    design, blocks = p_design, p_blocks
                    log(f"Field preset ({pattern}): design {p_design[0]} x {p_design[1]} ft, whole field"
                        + (f"; two planting blocks: {p_blocks['inside'][0]} and {p_blocks['outside'][0]}" if p_blocks else ""))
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
)
# ---- END EMBEDDED DASHBOARD ENGINE ----


# ==================== RUN ====================

RESULTS_FOLDERS = run_all()
RESULTS_FOLDER = RESULTS_FOLDERS[0] if RESULTS_FOLDERS else None
log("FINISHED — download the results ZIP(s) from Kaggle Output / Files.")
