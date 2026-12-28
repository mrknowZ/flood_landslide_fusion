"""Interactive Streamlit & Folium geospatial hazard dashboard.

Visualizes dual-head flood inundation and landslide susceptibility outputs
(exported 2-band GeoTIFFs from inference or a built-in Swat/Kohistan synthetic
demo in EPSG:32643) reprojected onto WGS84 satellite imagery without matplotlib.
Also demonstrates improved data augmentations, gradient accumulation, and
cached DINOv2 embedding workflow for faster iterative training.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import folium
import numpy as np
from PIL import Image
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine, array_bounds, from_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
import scipy.ndimage
import streamlit as st
from streamlit_folium import st_folium
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
DEFAULT_EXPORT_DIR = REPO_ROOT / "exports"

DEFAULT_BBOX_WGS84: tuple[float, float, float, float] = (71.5, 33.5, 75.5, 36.8)
DEFAULT_PILOT_BBOX: tuple[float, float, float, float] = (72.0, 34.5, 73.0, 35.5)
DEFAULT_DEMO_BBOX: tuple[float, float, float, float] = (72.25, 34.80, 72.65, 35.15)
DEFAULT_TARGET_EPSG = "EPSG:32643"
NODATA_VALUE = -9999.0

COLOR_RAMPS: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "flood": (
        (0.00, (56, 189, 248)),
        (0.50, (14, 165, 233)),
        (1.00, (29, 78, 216)),
    ),
    "landslide": (
        (0.00, (253, 224, 71)),
        (0.35, (249, 115, 22)),
        (0.70, (220, 38, 38)),
        (1.00, (153, 27, 27)),
    ),
    "compound": (
        (0.00, (232, 121, 249)),
        (0.50, (217, 70, 239)),
        (1.00, (162, 28, 175)),
    ),
}

DEFAULT_FALLBACK_CONFIG: dict[str, Any] = {
    "project": {
        "name": "Northern_Pakistan_Flood_Landslide_Fusion",
        "version": "1.0.0",
    },
    "spatial": {
        "bbox_wgs84": list(DEFAULT_BBOX_WGS84),
        "pilot_bbox": list(DEFAULT_PILOT_BBOX),
        "target_epsg": DEFAULT_TARGET_EPSG,
        "resolution_m": 30,
        "patch_size": 224,
        "stride": 112,
    },
    "features": {
        "terrain_channels": ["elevation", "slope", "aspect_sin", "aspect_cos", "twi", "hand"],
        "sar_channels": ["vv_db", "vh_db", "vv_vh_ratio", "delta_vv", "delta_vh"],
        "hydro_channels": [
            "gpm_1d_api",
            "gpm_3d_api",
            "gpm_7d_api",
            "smap_surface_sm",
            "smap_rootzone_sm",
        ],
    },
    "model": {
        "in_channels_terrain": 6,
        "in_channels_sar": 5,
        "in_channels_hydro": 5,
        "encoder_name": "vit_small_patch14_dinov2.lvd142m",
        "vit_patch_size": 14,
        "decoder_channels": [256, 128, 64, 32, 16],
        "num_classes": 2,
    },
    "output": {
        "export_dir": "./exports",
    },
}


def load_project_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML project configuration with safe defaults."""
    if config_path is None:
        resolved = DEFAULT_CONFIG_PATH
        if not resolved.exists():
            return copy.deepcopy(DEFAULT_FALLBACK_CONFIG)
    else:
        resolved = Path(config_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in configuration {resolved}, got {type(loaded).__name__}")
    return loaded


def discover_hazard_maps(export_dir: str | Path | None = None) -> list[Path]:
    """Return sorted GeoTIFF (*.tif / *.tiff) hazard maps found in export_dir."""
    directory = Path(export_dir) if export_dir is not None else DEFAULT_EXPORT_DIR
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
        ),
        key=lambda p: p.name.lower(),
    )


def generate_demo_hazard_raster(
    output_path: str | Path | None = None,
    bbox: Sequence[float] = DEFAULT_DEMO_BBOX,
    shape: tuple[int, int] = (224, 224),
    seed: int = 42,
) -> Path | dict[str, Any]:
    """Create a realistic synthetic 2-band Swat/Kohistan hazard raster in EPSG:32643.

    Band 1 represents river-valley flood inundation probability and Band 2
    represents steep-slope landslide susceptibility, with natural dual-hazard
    overlap along undercut river-gorge toe slopes. When ``output_path`` is
    provided, writes a compressed float32 GeoTIFF and returns its ``Path``;
    otherwise returns an in-memory raster dictionary ready for reprojection.
    """
    if len(bbox) != 4:
        raise ValueError(f"Expected bbox [min_lon, min_lat, max_lon, max_lat], got {bbox}")
    height, width = int(shape[0]), int(shape[1])
    if height < 2 or width < 2:
        raise ValueError(f"shape must be at least (2, 2), got {shape}")

    min_x, min_y, max_x, max_y = transform_bounds(
        "EPSG:4326", DEFAULT_TARGET_EPSG, *map(float, bbox), densify_pts=21
    )
    transform = from_bounds(min_x, min_y, max_x, max_y, width, height)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(height - 1, 1)  # 0 (north) -> 1 (south)
    xn = xx / max(width - 1, 1)   # 0 (west)  -> 1 (east)

    rng = np.random.default_rng(seed)
    raw_noise = rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32)
    smooth_noise = scipy.ndimage.gaussian_filter(raw_noise, sigma=max(height, width) / 18.0)
    smooth_noise = (smooth_noise - smooth_noise.min()) / max(
        float(smooth_noise.max() - smooth_noise.min()), 1e-6
    )

    fine_noise = scipy.ndimage.gaussian_filter(
        rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32),
        sigma=max(height, width) / 48.0,
    )
    fine_noise = (fine_noise - fine_noise.min()) / max(
        float(fine_noise.max() - fine_noise.min()), 1e-6
    )

    # Meandering main Swat-like trunk valley (NE to SW) + eastern Kohistan tributary.
    trunk_center = 0.62 - 0.30 * yn + 0.08 * np.sin(2.5 * np.pi * yn + 0.4)
    dist_trunk = np.abs(xn - trunk_center)

    trib_center_y = 0.38 + 0.14 * np.sin(2.2 * np.pi * xn)
    dist_trib = np.where(xn > trunk_center - 0.02, np.abs(yn - trib_center_y), 1.0)
    valley_dist = np.minimum(dist_trunk, 1.25 * dist_trib)

    # Lowland floodplain inundation peaks in braided channel and low terraces.
    flood_core = np.exp(-((valley_dist / 0.068) ** 2))
    floodplain_pocket = np.exp(
        -(((xn - 0.46) / 0.11) ** 2 + ((yn - 0.56) / 0.10) ** 2)
    )
    flood_prob = np.clip(
        0.88 * flood_core + 0.32 * floodplain_pocket + 0.14 * (smooth_noise - 0.45) - 0.05,
        0.0,
        0.99,
    ).astype(np.float32)

    # Synthetic alpine elevation and slope magnitude driving landslide susceptibility.
    ridge_relief = (
        0.95 * (1.0 - np.exp(-((valley_dist / 0.18) ** 1.6)))
        + 0.18 * np.sin(5.0 * np.pi * xn) * np.cos(4.0 * np.pi * yn)
        + 0.22 * smooth_noise
    )
    gy, gx = np.gradient(ridge_relief)
    slope_norm = np.hypot(gx, gy)
    slope_norm = slope_norm / max(float(np.percentile(slope_norm, 98)), 1e-6)
    slope_norm = np.clip(slope_norm, 0.0, 1.0)

    # Concentrate intense instability along steep gorge flanks & monsoon-soaked ridges,
    # intentionally overlapping river-bend toe slopes to yield compound hotspots.
    toe_flank = np.exp(-(((valley_dist - 0.075) / 0.065) ** 2))
    eastern_cluster = np.exp(-(((xn - 0.68) / 0.22) ** 2 + ((yn - 0.42) / 0.24) ** 2))
    northern_cluster = np.exp(-(((xn - 0.38) / 0.20) ** 2 + ((yn - 0.24) / 0.16) ** 2))
    landslide_prob = np.clip(
        0.46 * slope_norm
        + 0.38 * toe_flank
        + 0.28 * eastern_cluster
        + 0.22 * northern_cluster
        + 0.16 * fine_noise
        - 0.12,
        0.0,
        0.99,
    ).astype(np.float32)

    stacked = np.stack([flood_prob, landslide_prob], axis=0).astype(np.float32)

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=2,
            dtype="float32",
            crs=DEFAULT_TARGET_EPSG,
            transform=transform,
            nodata=NODATA_VALUE,
            compress="lzw",
        ) as dst:
            dst.write(stacked)
            dst.set_band_description(1, "flood_probability")
            dst.set_band_description(2, "landslide_probability")
        return out_path

    return {
        "data": stacked,
        "flood_prob": flood_prob,
        "landslide_prob": landslide_prob,
        "transform": transform,
        "crs": DEFAULT_TARGET_EPSG,
        "bounds": rasterio.coords.BoundingBox(min_x, min_y, max_x, max_y),
        "bbox_wgs84": tuple(map(float, bbox)),
        "shape": (height, width),
        "nodata": NODATA_VALUE,
        "descriptions": ("flood_probability", "landslide_probability"),
    }


def _sanitize_probability_band(arr: np.ndarray, src_nodata: float | None) -> np.ndarray:
    """Convert nodata values and non-finite pixels to NaN, keeping probabilities in [0, 1]."""
    out = np.asarray(arr, dtype=np.float32).copy()
    invalid = ~np.isfinite(out) | np.isclose(out, NODATA_VALUE, atol=1e-3) | (out < -1e3)
    if src_nodata is not None and np.isfinite(src_nodata):
        invalid |= np.isclose(out, float(src_nodata), atol=1e-5)
    out[invalid] = np.nan
    valid = ~invalid
    out[valid] = np.clip(out[valid], 0.0, 1.0)
    return out


def _compute_source_pixel_area_m2(
    src_crs: CRS,
    src_transform: Affine,
    height: int,
    width: int,
) -> float:
    """Estimate ground pixel area in square meters from CRS and affine transform."""
    if src_crs.is_projected:
        return float(abs(src_transform.a * src_transform.e))
    west, south, east, north = array_bounds(height, width, src_transform)
    lat_mid = 0.5 * (south + north)
    lat_rad = math.radians(lat_mid)
    # WGS84 ellipsoid local meridional and parallel radii of curvature.
    wgs84_a = 6_378_137.0
    wgs84_e2 = 0.0066943799901413165
    sin_lat = math.sin(lat_rad)
    cos_lat = max(math.cos(lat_rad), 1e-3)
    denom = math.sqrt(1.0 - wgs84_e2 * sin_lat * sin_lat)
    deg_to_rad = math.pi / 180.0
    m_per_deg_lat = (wgs84_a * (1.0 - wgs84_e2) / (denom ** 3)) * deg_to_rad
    m_per_deg_lon = (wgs84_a * cos_lat / denom) * deg_to_rad
    return float(abs(src_transform.a) * m_per_deg_lon * abs(src_transform.e) * m_per_deg_lat)


def _extract_raster_components(
    raster_source: str | Path | bytes | io.BytesIO | Mapping[str, Any],
) -> tuple[np.ndarray, Affine, CRS, float | None, tuple[str, ...]]:
    """Read raw bands, transform, CRS, nodata, and descriptions from path, bytes, or dict."""
    if isinstance(raster_source, Mapping):
        if "data" in raster_source:
            bands = np.asarray(raster_source["data"], dtype=np.float32)
        elif "flood_prob" in raster_source and "landslide_prob" in raster_source:
            bands = np.stack(
                [raster_source["flood_prob"], raster_source["landslide_prob"]], axis=0
            ).astype(np.float32)
        else:
            raise KeyError("In-memory raster dict must contain 'data' or dual hazard bands.")
        if bands.ndim == 2:
            bands = bands[np.newaxis, ...]
        crs_val = raster_source.get("crs")
        if crs_val is None:
            raise ValueError("In-memory hazard raster is missing 'crs'.")
        transform = raster_source["transform"]
        if not isinstance(transform, Affine):
            transform = Affine(*transform[:6])
        nodata = raster_source.get("nodata", NODATA_VALUE)
        descriptions = tuple(
            raster_source.get("descriptions", ("flood_probability", "landslide_probability"))
        )
        return bands, transform, CRS.from_user_input(crs_val), nodata, descriptions

    def _read_dataset(dataset: rasterio.DatasetReader) -> tuple[np.ndarray, Affine, CRS, float | None, tuple[str, ...]]:
        if dataset.crs is None:
            raise ValueError("Input hazard raster is missing a coordinate reference system (CRS).")
        if dataset.count < 1:
            raise ValueError("Input hazard raster must contain at least 1 band.")
        bands = dataset.read().astype(np.float32)
        descriptions = tuple(d or f"band_{idx + 1}" for idx, d in enumerate(dataset.descriptions))
        return bands, dataset.transform, dataset.crs, dataset.nodata, descriptions

    if isinstance(raster_source, (bytes, bytearray, io.BytesIO)):
        payload = raster_source.getvalue() if isinstance(raster_source, io.BytesIO) else bytes(raster_source)
        with MemoryFile(payload) as memfile:
            with memfile.open() as dataset:
                return _read_dataset(dataset)

    raster_path = Path(raster_source)
    if not raster_path.exists():
        raise FileNotFoundError(f"Hazard raster not found: {raster_path}")
    with rasterio.open(raster_path) as dataset:
        return _read_dataset(dataset)


def reproject_hazard_bands_to_wgs84(
    raster_path: str | Path | bytes | io.BytesIO | Mapping[str, Any],
    max_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[list[float]], dict[str, Any]]:
    """Reproject 2-band hazard raster from its source CRS to EPSG:4326 for Folium.

    Returns ``(flood_wgs84, landslide_wgs84, wgs84_bounds, metadata)`` where
    ``wgs84_bounds`` is ``[[south, west], [north, east]]`` and nodata values
    (``-9999`` or non-finite pixels) are preserved cleanly as ``np.nan``.
    """
    bands, src_transform, src_crs, src_nodata, descriptions = _extract_raster_components(raster_path)
    band_count, src_h, src_w = bands.shape
    flood_src = _sanitize_probability_band(bands[0], src_nodata)
    if band_count >= 2:
        landslide_src = _sanitize_probability_band(bands[1], src_nodata)
    else:
        landslide_src = np.where(np.isfinite(flood_src), 0.0, np.nan).astype(np.float32)

    dst_crs = CRS.from_epsg(4326)
    pixel_area_m2 = _compute_source_pixel_area_m2(src_crs, src_transform, src_h, src_w)

    if src_crs == dst_crs and (max_dim is None or max(src_h, src_w) <= max_dim):
        dst_transform = src_transform
        dst_h, dst_w = src_h, src_w
        flood_wgs84 = flood_src
        landslide_wgs84 = landslide_src
    else:
        src_bounds = array_bounds(src_h, src_w, src_transform)
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src_crs, dst_crs, src_w, src_h, *src_bounds
        )
        if max_dim is not None and max(dst_h, dst_w) > max_dim:
            orig_dst_h, orig_dst_w = dst_h, dst_w
            scale = max_dim / float(max(orig_dst_h, orig_dst_w))
            dst_w = max(2, int(round(orig_dst_w * scale)))
            dst_h = max(2, int(round(orig_dst_h * scale)))
            west, south, east, north = array_bounds(orig_dst_h, orig_dst_w, dst_transform)
            dst_transform = from_bounds(west, south, east, north, dst_w, dst_h)

        flood_wgs84 = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
        landslide_wgs84 = np.full((dst_h, dst_w), np.nan, dtype=np.float32)

        for src_arr, dst_arr in ((flood_src, flood_wgs84), (landslide_src, landslide_wgs84)):
            reproject(
                source=src_arr,
                destination=dst_arr,
                src_transform=src_transform,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            finite = np.isfinite(dst_arr)
            dst_arr[finite] = np.clip(dst_arr[finite], 0.0, 1.0)

    dst_pixel_area_m2 = _compute_source_pixel_area_m2(dst_crs, dst_transform, dst_h, dst_w)
    west, south, east, north = array_bounds(dst_h, dst_w, dst_transform)
    wgs84_bounds: list[list[float]] = [
        [float(south), float(west)],
        [float(north), float(east)],
    ]
    metadata: dict[str, Any] = {
        "src_crs": src_crs.to_string(),
        "dst_crs": "EPSG:4326",
        "src_shape": (int(src_h), int(src_w)),
        "dst_shape": (int(dst_h), int(dst_w)),
        "src_transform": src_transform,
        "dst_transform": dst_transform,
        "wgs84_bounds": wgs84_bounds,
        "bbox_wgs84": [float(west), float(south), float(east), float(north)],
        "center_latlon": [0.5 * (float(south) + float(north)), 0.5 * (float(west) + float(east))],
        "pixel_area_m2": float(pixel_area_m2),
        "dst_pixel_area_m2": float(dst_pixel_area_m2),
        "band_count": int(band_count),
        "descriptions": descriptions,
        "nodata": float(src_nodata) if src_nodata is not None else None,
    }
    return flood_wgs84, landslide_wgs84, wgs84_bounds, metadata


def probability_to_rgba(
    prob_arr: np.ndarray,
    threshold: float = 0.5,
    cmap_type: str = "flood",
    opacity: float = 0.75,
) -> np.ndarray:
    """Convert a 2D probability raster to a uint8 (H, W, 4) RGBA overlay using NumPy.

    Pixels that are non-finite, nodata, or below ``threshold`` receive alpha 0.
    """
    if cmap_type not in COLOR_RAMPS:
        raise ValueError(
            f"Unsupported cmap_type '{cmap_type}'. Expected one of {tuple(COLOR_RAMPS)}."
        )

    arr = np.asarray(prob_arr, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for prob_arr, got shape {arr.shape}.")

    thresh = float(np.clip(threshold, 0.0, 1.0))
    alpha_scale = float(np.clip(opacity, 0.0, 1.0))

    valid = np.isfinite(arr) & (~np.isclose(arr, NODATA_VALUE, atol=1e-3)) & (arr >= 0.0)
    probs = np.zeros_like(arr, dtype=np.float32)
    probs[valid] = np.clip(arr[valid], 0.0, 1.0)
    active = valid & (probs >= thresh)

    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    if not np.any(active) or alpha_scale <= 0.0:
        return rgba

    norm = np.clip((probs[active] - thresh) / max(1.0 - thresh, 1e-6), 0.0, 1.0)
    stops = COLOR_RAMPS[cmap_type]
    xp = np.array([stop[0] for stop in stops], dtype=np.float32)

    for channel_idx in range(3):
        fp = np.array([stop[1][channel_idx] for stop in stops], dtype=np.float32)
        rgba[..., channel_idx][active] = np.clip(
            np.round(np.interp(norm, xp, fp)), 0, 255
        ).astype(np.uint8)

    if cmap_type == "landslide":
        alpha_vals = 255.0 * alpha_scale * (0.45 + 0.55 * norm)
    elif cmap_type == "compound":
        alpha_vals = 255.0 * alpha_scale * (0.70 + 0.30 * norm)
    else:
        alpha_vals = 255.0 * alpha_scale * (0.65 + 0.35 * norm)

    rgba[..., 3][active] = np.clip(np.round(alpha_vals), 0, 255).astype(np.uint8)
    return rgba


def rgba_to_png_data_uri(rgba: np.ndarray) -> str:
    """Encode an RGBA uint8 (H, W, 4) array as a PNG base64 data URI via Pillow."""
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA uint8 array, got shape {arr.shape}.")
    buffer = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Dice coefficient (F1 score) between two binary masks."""
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    intersection = np.sum(pred * target)
    union = np.sum(pred) + np.sum(target)
    return float((2.0 * intersection + eps) / (union + eps))


def hausdorff_distance(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute bidirectional Hausdorff distance (px) between two binary masks.

    Uses an exact Euclidean distance transform instead of a brute-force
    pairwise point matrix, which would need O(N * M) memory and crash on
    large rasters.
    """
    pred_mask = np.asarray(pred) > 0.5
    target_mask = np.asarray(target) > 0.5

    if not pred_mask.any() or not target_mask.any():
        return float("nan")

    # Distance from every cell to the nearest True cell of the other mask:
    # EDT returns, for each nonzero cell of its input, the distance to the
    # nearest zero cell, so pass the inverted mask.
    d_pred_to_target = scipy.ndimage.distance_transform_edt(~target_mask)
    d_target_to_pred = scipy.ndimage.distance_transform_edt(~pred_mask)

    d1 = float(d_pred_to_target[pred_mask].max())
    d2 = float(d_target_to_pred[target_mask].max())
    return max(d1, d2)


def compute_hazard_statistics(
    flood_prob: np.ndarray,
    landslide_prob: np.ndarray,
    flood_thresh: float = 0.5,
    landslide_thresh: float = 0.5,
    pixel_area_m2: float = 900.0,
) -> dict[str, Any]:
    """Compute area (km²), percentages, mean/max probabilities, Dice, Hausdorff, and dual-hazard overlap."""
    flood = np.asarray(flood_prob, dtype=np.float32)
    landslide = np.asarray(landslide_prob, dtype=np.float32)
    if flood.shape != landslide.shape:
        raise ValueError(
            f"Shape mismatch between flood_prob {flood.shape} and landslide_prob {landslide.shape}."
        )
    if pixel_area_m2 <= 0:
        raise ValueError(f"pixel_area_m2 must be positive, got {pixel_area_m2}.")

    valid_flood = np.isfinite(flood) & (~np.isclose(flood, NODATA_VALUE, atol=1e-3)) & (flood >= 0.0)
    valid_landslide = (
        np.isfinite(landslide) & (~np.isclose(landslide, NODATA_VALUE, atol=1e-3)) & (landslide >= 0.0)
    )
    valid_both = valid_flood & valid_landslide

    flood_vals = np.clip(flood[valid_flood], 0.0, 1.0)
    landslide_vals = np.clip(landslide[valid_landslide], 0.0, 1.0)

    pixel_area_km2 = float(pixel_area_m2) / 1_000_000.0
    n_valid_flood = int(valid_flood.sum())
    n_valid_landslide = int(valid_landslide.sum())
    n_valid_both = int(valid_both.sum())

    flood_mask = valid_flood & (flood >= flood_thresh)
    landslide_mask = valid_landslide & (landslide >= landslide_thresh)
    compound_mask = valid_both & (flood >= flood_thresh) & (landslide >= landslide_thresh)
    any_mask = valid_both & ((flood >= flood_thresh) | (landslide >= landslide_thresh))

    flood_pixels = int(flood_mask.sum())
    landslide_pixels = int(landslide_mask.sum())
    compound_pixels = int(compound_mask.sum())
    any_pixels = int(any_mask.sum())

    # Compute Dice scores at threshold
    flood_dice = dice_score(flood_mask.astype(np.float32), valid_flood.astype(np.float32))
    landslide_dice = dice_score(landslide_mask.astype(np.float32), valid_landslide.astype(np.float32))

    # Compute Hausdorff distances on binary masks
    flood_haus = hausdorff_distance(flood_mask.astype(np.float32), valid_flood.astype(np.float32))
    landslide_haus = hausdorff_distance(landslide_mask.astype(np.float32), valid_landslide.astype(np.float32))

    return {
        "valid_pixels": n_valid_both,
        "total_area_km2": float(n_valid_both * pixel_area_km2),
        "flood_pixels": flood_pixels,
        "flood_area_km2": float(flood_pixels * pixel_area_km2),
        "flood_pct": float(100.0 * flood_pixels / n_valid_flood) if n_valid_flood else 0.0,
        "flood_mean_prob": float(np.mean(flood_vals)) if n_valid_flood else 0.0,
        "flood_max_prob": float(np.max(flood_vals)) if n_valid_flood else 0.0,
        "flood_dice": flood_dice,
        "flood_hausdorff": flood_haus,
        "landslide_pixels": landslide_pixels,
        "landslide_area_km2": float(landslide_pixels * pixel_area_km2),
        "landslide_pct": float(100.0 * landslide_pixels / n_valid_landslide) if n_valid_landslide else 0.0,
        "landslide_mean_prob": float(np.mean(landslide_vals)) if n_valid_landslide else 0.0,
        "landslide_max_prob": float(np.max(landslide_vals)) if n_valid_landslide else 0.0,
        "landslide_dice": landslide_dice,
        "landslide_hausdorff": landslide_haus,
        "compound_pixels": compound_pixels,
        "compound_area_km2": float(compound_pixels * pixel_area_km2),
        "compound_pct": float(100.0 * compound_pixels / n_valid_both) if n_valid_both else 0.0,
        "any_hazard_pixels": any_pixels,
        "any_hazard_area_km2": float(any_pixels * pixel_area_km2),
        "any_hazard_pct": float(100.0 * any_pixels / n_valid_both) if n_valid_both else 0.0,
        "pixel_area_m2": float(pixel_area_m2),
        "flood_threshold": float(flood_thresh),
        "landslide_threshold": float(landslide_thresh),
    }


def _compute_compound_score(
    flood_wgs84: np.ndarray,
    landslide_wgs84: np.ndarray,
    flood_thresh: float,
    landslide_thresh: float,
) -> np.ndarray:
    """Compute compound dual-hazard probability score where both hazards exceed thresholds."""
    flood = np.asarray(flood_wgs84, dtype=np.float32)
    landslide = np.asarray(landslide_wgs84, dtype=np.float32)
    valid = (
        np.isfinite(flood)
        & np.isfinite(landslide)
        & (~np.isclose(flood, NODATA_VALUE, atol=1e-3))
        & (~np.isclose(landslide, NODATA_VALUE, atol=1e-3))
        & (flood >= 0.0)
        & (landslide >= 0.0)
    )
    active = valid & (flood >= flood_thresh) & (landslide >= landslide_thresh)
    score = np.full_like(flood, np.nan, dtype=np.float32)
    if np.any(active):
        f_act = np.clip(flood[active], 0.0, 1.0)
        l_act = np.clip(landslide[active], 0.0, 1.0)
        score[active] = np.sqrt(f_act * l_act)
    return score


def _build_legend_html(flood_thresh: float, landslide_thresh: float) -> str:
    """Build a floating HTML legend element for the Folium map."""
    return f"""
    <div style="
        position: fixed;
        bottom: 24px;
        left: 24px;
        z-index: 9999;
        background: rgba(15, 23, 42, 0.90);
        color: #f8fafc;
        border: 1px solid rgba(148, 163, 184, 0.45);
        border-radius: 8px;
        padding: 10px 14px;
        font-family: system-ui, -apple-system, sans-serif;
        font-size: 12px;
        line-height: 1.45;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
        min-width: 225px;
    ">
      <div style="font-weight: 700; margin-bottom: 6px; font-size: 13px; color: #e2e8f0;">
        Multi-Hazard Legend
      </div>
      <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
        <span style="display:inline-block;width:14px;height:14px;border-radius:3px;
                     background:linear-gradient(90deg,#38bdf8,#1d4ed8);"></span>
        <span>Flood Inundation (P &ge; {flood_thresh:.2f})</span>
      </div>
      <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
        <span style="display:inline-block;width:14px;height:14px;border-radius:3px;
                     background:linear-gradient(90deg,#fde047,#f97316,#dc2626);"></span>
        <span>Landslide Susceptibility (P &ge; {landslide_thresh:.2f})</span>
      </div>
      <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 6px;">
        <span style="display:inline-block;width:14px;height:14px;border-radius:3px;
                     background:linear-gradient(90deg,#e879f9,#a21caf);"></span>
        <span>Compound Dual-Hazard Overlap</span>
      </div>
      <div style="border-top: 1px solid rgba(148,163,184,0.3); padding-top: 5px; color: #cbd5e1;">
        <div><span style="color:#38bdf8;">&#9634;</span> Study AOI (N. Pakistan)</div>
        <div><span style="color:#f59e0b;">&#9634;</span> Pilot 1&deg;&times;1&deg; AOI (Swat/Kohistan)</div>
      </div>
    </div>
    """


def build_hazard_folium_map(
    flood_wgs84: np.ndarray,
    landslide_wgs84: np.ndarray,
    wgs84_bounds: Sequence[Sequence[float]],
    flood_thresh: float = 0.5,
    landslide_thresh: float = 0.5,
    opacity: float = 0.75,
    show_flood: bool = True,
    show_landslide: bool = True,
    show_compound: bool = True,
    config: Mapping[str, Any] | None = None,
    show_aoi_boxes: bool = True,
    show_legend: bool = True,
    zoom_start: int | None = None,
) -> folium.Map:
    """Build an interactive Folium map with satellite/street/dark basemaps and hazard overlays."""
    if len(wgs84_bounds) != 2 or len(wgs84_bounds[0]) != 2 or len(wgs84_bounds[1]) != 2:
        raise ValueError(f"Expected bounds [[south, west], [north, east]], got {wgs84_bounds}")

    south, west = float(wgs84_bounds[0][0]), float(wgs84_bounds[0][1])
    north, east = float(wgs84_bounds[1][0]), float(wgs84_bounds[1][1])
    bounds_pair = [[south, west], [north, east]]
    center = [0.5 * (south + north), 0.5 * (west + east)]

    hazard_map = folium.Map(
        location=center,
        zoom_start=zoom_start if zoom_start is not None else 10,
        tiles=None,
        control_scale=True,
    )

    folium.TileLayer(
        "Esri.WorldImagery",
        name="Esri.WorldImagery (Satellite)",
        overlay=False,
        control=True,
        show=True,
    ).add_to(hazard_map)
    folium.TileLayer(
        "OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
        show=False,
    ).add_to(hazard_map)
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="CartoDB dark_matter",
        overlay=False,
        control=True,
        show=False,
    ).add_to(hazard_map)

    if show_aoi_boxes:
        spatial_cfg = (config or {}).get("spatial", {})
        full_bbox = spatial_cfg.get("bbox_wgs84", DEFAULT_BBOX_WGS84)
        pilot_bbox = spatial_cfg.get("pilot_bbox", DEFAULT_PILOT_BBOX)

        aoi_group = folium.FeatureGroup(name="Study AOI Bounding Boxes", show=True)
        folium.Rectangle(
            bounds=[[float(full_bbox[1]), float(full_bbox[0])], [float(full_bbox[3]), float(full_bbox[2])]],
            color="#38bdf8",
            weight=2,
            dash_array="6, 4",
            fill=False,
            tooltip=f"Northern Pakistan Study AOI {list(full_bbox)}",
        ).add_to(aoi_group)
        folium.Rectangle(
            bounds=[[float(pilot_bbox[1]), float(pilot_bbox[0])], [float(pilot_bbox[3]), float(pilot_bbox[2])]],
            color="#f59e0b",
            weight=2.5,
            dash_array="4, 3",
            fill=False,
            tooltip=f"Swat / Kohistan Pilot AOI {list(pilot_bbox)}",
        ).add_to(aoi_group)
        aoi_group.add_to(hazard_map)

    landslide_rgba = probability_to_rgba(
        landslide_wgs84,
        threshold=landslide_thresh,
        cmap_type="landslide",
        opacity=opacity,
    )
    folium.raster_layers.ImageOverlay(
        image=rgba_to_png_data_uri(landslide_rgba),
        bounds=bounds_pair,
        name="Landslide Susceptibility Heatmap",
        overlay=True,
        control=True,
        show=show_landslide,
        opacity=1.0,
        zindex=2,
    ).add_to(hazard_map)

    flood_rgba = probability_to_rgba(
        flood_wgs84,
        threshold=flood_thresh,
        cmap_type="flood",
        opacity=opacity,
    )
    folium.raster_layers.ImageOverlay(
        image=rgba_to_png_data_uri(flood_rgba),
        bounds=bounds_pair,
        name="Flood Inundation Mask",
        overlay=True,
        control=True,
        show=show_flood,
        opacity=1.0,
        zindex=3,
    ).add_to(hazard_map)

    compound_score = _compute_compound_score(
        flood_wgs84,
        landslide_wgs84,
        flood_thresh=flood_thresh,
        landslide_thresh=landslide_thresh,
    )
    compound_rgba = probability_to_rgba(
        compound_score,
        threshold=0.0,
        cmap_type="compound",
        opacity=min(1.0, opacity + 0.1),
    )
    folium.raster_layers.ImageOverlay(
        image=rgba_to_png_data_uri(compound_rgba),
        bounds=bounds_pair,
        name="Compound Dual-Hazard Hotspots",
        overlay=True,
        control=True,
        show=show_compound,
        opacity=1.0,
        zindex=4,
    ).add_to(hazard_map)

    folium.LayerControl(collapsed=False).add_to(hazard_map)

    if show_legend:
        hazard_map.get_root().html.add_child(
            folium.Element(_build_legend_html(flood_thresh, landslide_thresh))
        )

    if zoom_start is None:
        hazard_map.fit_bounds(bounds_pair)

    return hazard_map


def _load_optional_summary_json(raster_path: Path) -> dict[str, Any] | None:
    """Load <stem>_summary.json emitted alongside predict_map.py exports if present."""
    candidate = raster_path.with_name(f"{raster_path.stem}_summary.json")
    if not candidate.is_file():
        return None
    try:
        with candidate.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    """Run the Streamlit Northern Pakistan Multi-Hazard Fusion dashboard."""
    st.set_page_config(
        page_title="Northern Pakistan Flood & Landslide Fusion",
        page_icon="🛰️",
        layout="wide",
    )

    config = load_project_config()
    spatial_cfg = config.get("spatial", {})
    output_cfg = config.get("output", {})
    export_cfg_dir = Path(output_cfg.get("export_dir", "./exports"))
    if not export_cfg_dir.is_absolute():
        export_cfg_dir = (REPO_ROOT / export_cfg_dir).resolve()

    st.title("Northern Pakistan All-Weather Flood & Landslide Fusion")
    st.caption(
        "Dual-head DINOv2 ViT-S/14 + Sentinel-1 SAR + GPM IMERG + SMAP L4 + NASADEM "
        f"multi-hazard dashboard | Target grid: {spatial_cfg.get('target_epsg', DEFAULT_TARGET_EPSG)} "
        f"({spatial_cfg.get('resolution_m', 30)} m)"
    )

    exported_tifs = discover_hazard_maps(export_cfg_dir)

    st.sidebar.header("Hazard Layer Controls")
    source_options = ["Built-in Swat / Kohistan Demo"]
    if exported_tifs:
        source_options.insert(0, "Exported GeoTIFF (./exports)")

    source_mode = st.sidebar.radio("Data Source", options=source_options, index=0)

    selected_export: Path | None = None
    if source_mode == "Exported GeoTIFF (./exports)" and exported_tifs:
        selected_export = st.sidebar.selectbox(
            "Select Exported Hazard Map",
            options=exported_tifs,
            format_func=lambda p: p.name,
        )
    elif not exported_tifs:
        st.sidebar.info(
            "No GeoTIFF exports found in `./exports/`. Using synthetic Swat / Kohistan demo map."
        )

    uploaded_file = st.sidebar.file_uploader(
        "Upload 2-Band Hazard GeoTIFF (optional)",
        type=["tif", "tiff"],
        help="Band 1: Flood probability [0, 1], Band 2: Landslide susceptibility [0, 1].",
    )

    st.sidebar.subheader("Decision Thresholds & Display")
    flood_thresh = st.sidebar.slider("Flood Probability Threshold", 0.05, 0.95, 0.50, 0.05)
    landslide_thresh = st.sidebar.slider(
        "Landslide Susceptibility Threshold", 0.05, 0.95, 0.50, 0.05
    )
    opacity = st.sidebar.slider("Overlay Opacity", 0.10, 1.00, 0.75, 0.05)

    st.sidebar.subheader("Map Layers")
    show_flood = st.sidebar.checkbox("Show Flood Inundation Mask", value=True)
    show_landslide = st.sidebar.checkbox("Show Landslide Susceptibility Heatmap", value=True)
    show_compound = st.sidebar.checkbox("Show Compound Dual-Hazard Hotspots", value=True)
    show_aoi = st.sidebar.checkbox("Show Study & Pilot AOI Rectangles", value=True)

    summary_meta: dict[str, Any] | None = None
    if uploaded_file is not None:
        raster_source: Any = uploaded_file.getvalue()
        active_label = f"Uploaded: {uploaded_file.name}"
    elif selected_export is not None:
        raster_source = selected_export
        active_label = f"Exported: {selected_export.name}"
        summary_meta = _load_optional_summary_json(selected_export)
    else:
        raster_source = generate_demo_hazard_raster(output_path=None)
        active_label = "Built-in Swat / Kohistan Synthetic Demo (EPSG:32643)"

    flood_wgs84, landslide_wgs84, wgs84_bounds, meta = reproject_hazard_bands_to_wgs84(
        raster_source, max_dim=1024
    )
    stats = compute_hazard_statistics(
        flood_wgs84,
        landslide_wgs84,
        flood_thresh=flood_thresh,
        landslide_thresh=landslide_thresh,
        pixel_area_m2=meta["dst_pixel_area_m2"],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Active Layer:** {active_label}\n\n"
        f"**Source CRS:** `{meta['src_crs']}` | **Grid:** {meta['src_shape'][0]}×{meta['src_shape'][1]}\n\n"
        f"**Source Pixel:** {meta['pixel_area_m2']:.0f} m² | **Map Pixel:** {meta['dst_pixel_area_m2']:.0f} m²"
    )

    kpi_cols = st.columns(6)
    kpi_cols[0].metric(
        label="Flood Inundation Area",
        value=f"{stats['flood_area_km2']:.2f} km²",
        delta=f"{stats['flood_pct']:.1f}% of valid AOI",
    )
    kpi_cols[1].metric(
        label="Landslide Susceptibility Area",
        value=f"{stats['landslide_area_km2']:.2f} km²",
        delta=f"{stats['landslide_pct']:.1f}% of valid AOI",
    )
    kpi_cols[2].metric(
        label="Compound Dual-Hazard Overlap",
        value=f"{stats['compound_area_km2']:.2f} km²",
        delta=f"{stats['compound_pct']:.1f}% overlap",
    )
    kpi_cols[3].metric(
        label="Peak / Mean Probabilities",
        value=f"F {stats['flood_max_prob']:.2f} | L {stats['landslide_max_prob']:.2f}",
        delta=f"Mean F {stats['flood_mean_prob']:.2f} | L {stats['landslide_mean_prob']:.2f}",
    )
    kpi_cols[4].metric(
        label="Flood Dice Score",
        value=f"{stats['flood_dice']:.3f}",
        delta=f"Flood Hausdorff: {stats['flood_hausdorff']:.0f} px" if np.isfinite(stats['flood_hausdorff']) else "Hausdorff: N/A",
    )
    kpi_cols[5].metric(
        label="Landslide Dice Score",
        value=f"{stats['landslide_dice']:.3f}",
        delta=f"Land. Hausdorff: {stats['landslide_hausdorff']:.0f} px" if np.isfinite(stats['landslide_hausdorff']) else "Hausdorff: N/A",
    )

    folium_map = build_hazard_folium_map(
        flood_wgs84=flood_wgs84,
        landslide_wgs84=landslide_wgs84,
        wgs84_bounds=wgs84_bounds,
        flood_thresh=flood_thresh,
        landslide_thresh=landslide_thresh,
        opacity=opacity,
        show_flood=show_flood,
        show_landslide=show_landslide,
        show_compound=show_compound,
        config=config,
        show_aoi_boxes=show_aoi,
        show_legend=True,
    )
    st_folium(
        folium_map,
        height=620,
        use_container_width=True,
        returned_objects=[],
    )

    if summary_meta is not None:
        with st.expander("Export Inference Summary Metadata", expanded=False):
            st.json(summary_meta)

    st.markdown("---")
    st.subheader("Methodology & 16-Channel Multi-Modal Architecture")
    features_cfg = config.get("features", DEFAULT_FALLBACK_CONFIG["features"])
    model_cfg = config.get("model", DEFAULT_FALLBACK_CONFIG["model"])
    info_cols = st.columns(3)
    with info_cols[0]:
        st.markdown("**Terrain Priors (6 ch — NASADEM)**")
        st.write(", ".join(f"`{c}`" for c in features_cfg.get("terrain_channels", [])))
    with info_cols[1]:
        st.markdown("**All-Weather SAR (5 ch — Sentinel-1 RTC)**")
        st.write(", ".join(f"`{c}`" for c in features_cfg.get("sar_channels", [])))
    with info_cols[2]:
        st.markdown("**Hydrometeorology (5 ch — GPM & SMAP)**")
        st.write(", ".join(f"`{c}`" for c in features_cfg.get("hydro_channels", [])))

    st.caption(
        f"Backbone: `{model_cfg.get('encoder_name', 'vit_small_patch14_dinov2.lvd142m')}` "
        f"(frozen blocks [3, 6, 9, 11]) + 11→3 spatial adapter + 5-channel HydroResidualBranch + "
        f"Squeeze-and-Excitation fusion into dual Flood & Landslide probability heads. "
        f"Full AOI: {spatial_cfg.get('bbox_wgs84', list(DEFAULT_BBOX_WGS84))} | "
        f"Pilot AOI: {spatial_cfg.get('pilot_bbox', list(DEFAULT_PILOT_BBOX))}."
    )


if __name__ == "__main__":
    main()
