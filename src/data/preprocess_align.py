"""Geospatial preprocessing, alignment, feature engineering, and 16-channel stacking.

Reprojects NASADEM, Sentinel-1 RTC SAR, GPM IMERG, and SMAP L4 datasets onto a
unified EPSG:32643 30m grid, computes terrain, SAR speckle-filtered/dB, and
hydrometeorological API features, and exports 16-channel GeoTIFF tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds
import rioxarray  # noqa: F401 - registers .rio accessor on xarray objects
import scipy.ndimage
import xarray as xr


CHANNEL_NAMES: tuple[str, ...] = (
    "elevation",
    "slope",
    "aspect_sin",
    "aspect_cos",
    "twi",
    "hand",
    "vv_db",
    "vh_db",
    "vv_vh_ratio",
    "delta_vv",
    "delta_vh",
    "gpm_1d_api",
    "gpm_3d_api",
    "gpm_7d_api",
    "smap_surface_sm",
    "smap_rootzone_sm",
)


@dataclass(frozen=True)
class TargetGrid:
    """Reference projected grid specification."""

    crs: str
    transform: Affine
    width: int
    height: int
    resolution_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


def build_target_grid(
    bbox_wgs84: Sequence[float],
    target_crs: str = "EPSG:32643",
    resolution_m: float = 30.0,
) -> TargetGrid:
    """Construct a resolution-snapped target grid in target_crs from WGS84 bounds."""
    if len(bbox_wgs84) != 4:
        raise ValueError(f"Expected [min_lon, min_lat, max_lon, max_lat], got {bbox_wgs84}")
    min_x, min_y, max_x, max_y = transform_bounds(
        "EPSG:4326", target_crs, *map(float, bbox_wgs84), densify_pts=21
    )
    snap_min_x = math.floor(min_x / resolution_m) * resolution_m
    snap_min_y = math.floor(min_y / resolution_m) * resolution_m
    snap_max_x = math.ceil(max_x / resolution_m) * resolution_m
    snap_max_y = math.ceil(max_y / resolution_m) * resolution_m

    width = max(1, int(round((snap_max_x - snap_min_x) / resolution_m)))
    height = max(1, int(round((snap_max_y - snap_min_y) / resolution_m)))
    transform = from_origin(snap_min_x, snap_max_y, resolution_m, resolution_m)
    return TargetGrid(
        crs=target_crs,
        transform=transform,
        width=width,
        height=height,
        resolution_m=float(resolution_m),
    )


def _fill_nonfinite_with_local_mean(arr: np.ndarray, size: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Replace non-finite entries using local valid mean to prevent filter bleed."""
    data = np.asarray(arr, dtype=np.float32)
    valid = np.isfinite(data)
    if valid.all():
        return data, valid
    if not valid.any():
        return np.zeros_like(data, dtype=np.float32), valid

    global_mean = float(np.mean(data[valid]))
    filled_zero = np.where(valid, data, 0.0)
    weights = valid.astype(np.float32)
    sum_vals = scipy.ndimage.uniform_filter(filled_zero, size=size, mode="nearest")
    sum_weights = scipy.ndimage.uniform_filter(weights, size=size, mode="nearest")
    local_mean = np.where(sum_weights > 1e-6, sum_vals / np.maximum(sum_weights, 1e-6), global_mean)
    cleaned = np.where(valid, data, local_mean).astype(np.float32)
    return cleaned, valid


def _normalize_dataarray_spatial_coords(
    da: xr.DataArray,
    source_crs: str | None = None,
) -> xr.DataArray:
    """Ensure a 2D DataArray has ('y', 'x') spatial dims and a valid CRS."""
    arr = da.squeeze(drop=True)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D spatial DataArray after squeeze, got shape {arr.shape}")

    dims = list(arr.dims)
    x_candidates = [d for d in dims if str(d).lower() in ("x", "lon", "longitude")]
    y_candidates = [d for d in dims if str(d).lower() in ("y", "lat", "latitude")]

    x_dim = x_candidates[0] if x_candidates else dims[1]
    y_dim = y_candidates[0] if y_candidates else dims[0]

    rename_map: dict[Any, str] = {}
    if x_dim != "x":
        rename_map[x_dim] = "x"
    if y_dim != "y":
        rename_map[y_dim] = "y"
    if rename_map:
        arr = arr.rename(rename_map)

    arr = arr.transpose("y", "x").astype("float32")
    arr = arr.rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=False)
    if arr.rio.crs is None:
        arr = arr.rio.write_crs(source_crs or "EPSG:4326", inplace=False)
    return arr


def reproject_to_target_grid(
    source: str | Path | xr.DataArray,
    target_grid: TargetGrid,
    resampling: Resampling = Resampling.bilinear,
    band: int = 1,
    source_crs: str | None = None,
    nodata_fill: float | None = None,
) -> np.ndarray:
    """Reproject and resample a raster file or xarray DataArray onto target_grid."""
    if isinstance(source, (str, Path)):
        with rioxarray.open_rasterio(source, masked=True) as src_da:
            da = src_da.sel(band=band) if "band" in src_da.dims else src_da
            da = _normalize_dataarray_spatial_coords(da, source_crs=source_crs)
            reprojected = da.rio.reproject(
                dst_crs=target_grid.crs,
                shape=target_grid.shape,
                transform=target_grid.transform,
                resampling=resampling,
                nodata=np.nan,
            )
            arr = reprojected.to_numpy().astype(np.float32)
    elif isinstance(source, xr.DataArray):
        da = _normalize_dataarray_spatial_coords(source, source_crs=source_crs)
        reprojected = da.rio.reproject(
            dst_crs=target_grid.crs,
            shape=target_grid.shape,
            transform=target_grid.transform,
            resampling=resampling,
            nodata=np.nan,
        )
        arr = reprojected.to_numpy().astype(np.float32)
    else:
        raise TypeError(f"Unsupported raster source type: {type(source)}")

    if nodata_fill is not None:
        arr = np.where(np.isfinite(arr), arr, np.float32(nodata_fill))
    return arr


def lee_filter(img: np.ndarray, size: int = 5) -> np.ndarray:
    """Apply a size x size Lee speckle filter to linear SAR backscatter."""
    if size < 1 or size % 2 == 0:
        raise ValueError(f"Lee filter kernel size must be a positive odd integer, got {size}")

    cleaned, valid = _fill_nonfinite_with_local_mean(img, size=size)
    if not valid.any():
        return np.full_like(cleaned, np.nan, dtype=np.float32)

    img_mean = scipy.ndimage.uniform_filter(cleaned, size=(size, size), mode="nearest")
    img_sqr_mean = scipy.ndimage.uniform_filter(cleaned**2, size=(size, size), mode="nearest")
    img_variance = np.maximum(img_sqr_mean - img_mean**2, 0.0)
    overall_variance = float(np.var(cleaned[valid]))

    weights = img_variance / (img_variance + overall_variance + 1e-8)
    filtered = (img_mean + weights * (cleaned - img_mean)).astype(np.float32)
    return np.where(valid, filtered, np.nan).astype(np.float32)


def linear_to_db(img: np.ndarray, min_linear: float = 1e-5) -> np.ndarray:
    """Convert linear SAR intensity/amplitude values to decibels (10 * log10)."""
    data = np.asarray(img, dtype=np.float32)
    valid = np.isfinite(data)
    clipped = np.clip(np.where(valid, data, min_linear), min_linear, None)
    db = (10.0 * np.log10(clipped)).astype(np.float32)
    return np.where(valid, db, np.nan).astype(np.float32)


def compute_sar_features(
    vv_pre_linear: np.ndarray,
    vv_post_linear: np.ndarray,
    vh_pre_linear: np.ndarray,
    vh_post_linear: np.ndarray,
    lee_size: int = 5,
) -> dict[str, np.ndarray]:
    """Filter SAR backscatter and derive vv_db, vh_db, vv_vh_ratio, delta_vv, delta_vh."""
    vv_pre_db = linear_to_db(lee_filter(vv_pre_linear, size=lee_size))
    vv_post_db = linear_to_db(lee_filter(vv_post_linear, size=lee_size))
    vh_pre_db = linear_to_db(lee_filter(vh_pre_linear, size=lee_size))
    vh_post_db = linear_to_db(lee_filter(vh_post_linear, size=lee_size))

    return {
        "vv_db": vv_post_db,
        "vh_db": vh_post_db,
        "vv_vh_ratio": (vv_post_db - vh_post_db).astype(np.float32),
        "delta_vv": (vv_post_db - vv_pre_db).astype(np.float32),
        "delta_vh": (vh_post_db - vh_pre_db).astype(np.float32),
    }


def compute_slope_aspect(
    dem_arr: np.ndarray,
    cell_size: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute slope (degrees), aspect_sin, and aspect_cos from DEM elevation."""
    dem_clean, valid = _fill_nonfinite_with_local_mean(dem_arr, size=5)
    dy, dx = np.gradient(dem_clean, cell_size, cell_size)
    slope = np.degrees(np.arctan(np.hypot(dx, dy))).astype(np.float32)
    aspect = np.arctan2(-dx, dy)
    aspect_sin = np.sin(aspect).astype(np.float32)
    aspect_cos = np.cos(aspect).astype(np.float32)

    if not valid.all():
        slope = np.where(valid, slope, np.nan).astype(np.float32)
        aspect_sin = np.where(valid, aspect_sin, np.nan).astype(np.float32)
        aspect_cos = np.where(valid, aspect_cos, np.nan).astype(np.float32)
    return slope, aspect_sin, aspect_cos


def compute_twi(
    dem_arr: np.ndarray,
    slope_deg: np.ndarray,
    cell_size: float = 30.0,
    flow_accumulation: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Topographic Wetness Index: ln(a / tan(beta)).

    Uses an explicit flow accumulation grid when provided, or estimates specific
    contributing area from multi-scale concave topographic convergence via scipy.
    """
    dem_clean, valid = _fill_nonfinite_with_local_mean(dem_arr, size=5)
    slope_clean, _ = _fill_nonfinite_with_local_mean(slope_deg, size=5)
    slope_rad = np.radians(np.clip(slope_clean, 0.1, 89.0))

    if flow_accumulation is not None:
        specific_area = np.maximum(np.asarray(flow_accumulation, dtype=np.float32), 1.0) * cell_size
    else:
        local_relief = scipy.ndimage.gaussian_filter(dem_clean, sigma=5.0, mode="nearest") - dem_clean
        relief_scale = max(float(np.std(local_relief)), 1.0)
        convergence = np.clip(local_relief / relief_scale, 0.0, 5.0)
        specific_area = (cell_size * (1.0 + 30.0 * convergence)).astype(np.float32)

    twi = np.log(specific_area / np.tan(slope_rad)).astype(np.float32)
    return np.where(valid, twi, np.nan).astype(np.float32)


def compute_hand(
    dem_arr: np.ndarray,
    twi_arr: np.ndarray | None = None,
    drainage_mask: np.ndarray | None = None,
    drainage_quantile: float = 0.90,
) -> np.ndarray:
    """Compute Height Above Nearest Drainage (HAND) in meters using scipy EDT."""
    dem_clean, valid = _fill_nonfinite_with_local_mean(dem_arr, size=5)
    if not valid.any():
        return np.full_like(dem_clean, np.nan, dtype=np.float32)

    if drainage_mask is None:
        smooth_dem = scipy.ndimage.gaussian_filter(dem_clean, sigma=8.0, mode="nearest")
        valley_mask = valid & (dem_clean <= smooth_dem)
        if twi_arr is not None and np.isfinite(twi_arr).any():
            twi_thresh = float(np.nanquantile(twi_arr, drainage_quantile))
            drainage_mask = valley_mask & (twi_arr >= twi_thresh)
        else:
            drainage_mask = valley_mask
        if not np.any(drainage_mask):
            drainage_mask = valley_mask
        if not np.any(drainage_mask):
            min_idx = int(np.argmin(np.where(valid, dem_clean, np.inf)))
            drainage_mask = np.zeros_like(valid, dtype=bool)
            drainage_mask.ravel()[min_idx] = True
    else:
        drainage_mask = np.asarray(drainage_mask, dtype=bool) & valid

    _, indices = scipy.ndimage.distance_transform_edt(~drainage_mask, return_indices=True)
    nearest_drainage_elev = dem_clean[indices[0], indices[1]]
    hand = np.clip(dem_clean - nearest_drainage_elev, 0.0, None).astype(np.float32)
    return np.where(valid, hand, np.nan).astype(np.float32)


def compute_terrain_features(
    dem_arr: np.ndarray,
    cell_size: float = 30.0,
    flow_accumulation: np.ndarray | None = None,
    drainage_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute the 6 static terrain features from an aligned DEM array."""
    elevation = np.asarray(dem_arr, dtype=np.float32)
    slope, aspect_sin, aspect_cos = compute_slope_aspect(elevation, cell_size=cell_size)
    twi = compute_twi(elevation, slope, cell_size=cell_size, flow_accumulation=flow_accumulation)
    hand = compute_hand(elevation, twi_arr=twi, drainage_mask=drainage_mask)
    return {
        "elevation": elevation,
        "slope": slope,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
        "twi": twi,
        "hand": hand,
    }


def compute_api(
    daily_precip_list: Sequence[np.ndarray],
    decay: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1-day, 3-day, and 7-day Antecedent Precipitation Index (API).

    daily_precip_list should be ordered most-recent first: [P_t, P_{t-1}, ...].
    """
    if len(daily_precip_list) == 0:
        raise ValueError("daily_precip_list must contain at least 1 daily precipitation array.")

    stack = [np.clip(np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0), 0.0, None) for arr in daily_precip_list]
    ref_shape = stack[0].shape
    for arr in stack[1:]:
        if arr.shape != ref_shape:
            raise ValueError(f"Precipitation arrays must share shape {ref_shape}, got {arr.shape}")

    def _window_api(days: int) -> np.ndarray:
        acc = np.zeros(ref_shape, dtype=np.float32)
        for lag, precip in enumerate(stack[:days]):
            acc += (decay**lag) * precip
        return acc

    return _window_api(1), _window_api(3), _window_api(7)


def process_and_stack_tensors(
    dem_source: str | Path | xr.DataArray,
    vv_pre_source: str | Path | xr.DataArray,
    vv_post_source: str | Path | xr.DataArray,
    vh_pre_source: str | Path | xr.DataArray,
    vh_post_source: str | Path | xr.DataArray,
    gpm_daily_sources: Sequence[str | Path | xr.DataArray],
    smap_surface_source: str | Path | xr.DataArray,
    smap_rootzone_source: str | Path | xr.DataArray,
    target_grid: TargetGrid,
    output_path: str | Path,
    api_decay: float = 0.85,
    lee_size: int = 5,
    fill_nan_value: float = 0.0,
) -> Path:
    """Align all modalities onto EPSG:32643 30m grid and export a 16-channel GeoTIFF."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dem = reproject_to_target_grid(dem_source, target_grid, resampling=Resampling.bilinear)
    terrain = compute_terrain_features(dem, cell_size=target_grid.resolution_m)

    vv_pre = reproject_to_target_grid(vv_pre_source, target_grid, resampling=Resampling.bilinear)
    vv_post = reproject_to_target_grid(vv_post_source, target_grid, resampling=Resampling.bilinear)
    vh_pre = reproject_to_target_grid(vh_pre_source, target_grid, resampling=Resampling.bilinear)
    vh_post = reproject_to_target_grid(vh_post_source, target_grid, resampling=Resampling.bilinear)
    sar = compute_sar_features(vv_pre, vv_post, vh_pre, vh_post, lee_size=lee_size)

    gpm_aligned = [
        reproject_to_target_grid(src, target_grid, resampling=Resampling.bilinear)
        for src in gpm_daily_sources
    ]
    gpm_1d, gpm_3d, gpm_7d = compute_api(gpm_aligned, decay=api_decay)

    smap_surf = np.clip(
        reproject_to_target_grid(smap_surface_source, target_grid, resampling=Resampling.bilinear),
        0.0,
        1.0,
    )
    smap_root = np.clip(
        reproject_to_target_grid(smap_rootzone_source, target_grid, resampling=Resampling.bilinear),
        0.0,
        1.0,
    )

    channels: dict[str, np.ndarray] = {
        **terrain,
        **sar,
        "gpm_1d_api": gpm_1d,
        "gpm_3d_api": gpm_3d,
        "gpm_7d_api": gpm_7d,
        "smap_surface_sm": smap_surf,
        "smap_rootzone_sm": smap_root,
    }
    tensor_stack = np.stack([channels[name] for name in CHANNEL_NAMES], axis=0).astype(np.float32)
    if fill_nan_value is not None:
        tensor_stack = np.nan_to_num(
            tensor_stack, nan=fill_nan_value, posinf=fill_nan_value, neginf=fill_nan_value
        ).astype(np.float32)

    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": target_grid.height,
        "width": target_grid.width,
        "count": len(CHANNEL_NAMES),
        "dtype": "float32",
        "crs": target_grid.crs,
        "transform": target_grid.transform,
        "compress": "lzw",
        "tiled": True,
    }
    with rasterio.open(out_file, "w", **profile) as dst:
        dst.write(tensor_stack)
        for idx, name in enumerate(CHANNEL_NAMES, start=1):
            dst.set_band_description(idx, name)
        dst.update_tags(CHANNEL_NAMES=",".join(CHANNEL_NAMES))

    return out_file


def align_mask_to_target_grid(
    mask_source: str | Path | xr.DataArray,
    target_grid: TargetGrid,
    output_path: str | Path | None = None,
    positive_values: Sequence[int] | None = None,
) -> np.ndarray:
    """Reproject a binary or categorical hazard mask onto target_grid using nearest neighbor."""
    arr = reproject_to_target_grid(
        mask_source, target_grid, resampling=Resampling.nearest, nodata_fill=0.0
    )
    if positive_values is not None:
        binary = np.isin(np.rint(arr).astype(np.int32), list(positive_values)).astype(np.uint8)
    else:
        binary = (arr > 0.5).astype(np.uint8)

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        profile: dict[str, Any] = {
            "driver": "GTiff",
            "height": target_grid.height,
            "width": target_grid.width,
            "count": 1,
            "dtype": "uint8",
            "crs": target_grid.crs,
            "transform": target_grid.transform,
            "compress": "lzw",
            "tiled": True,
            "nodata": 255,
        }
        with rasterio.open(out_file, "w", **profile) as dst:
            dst.write(binary, 1)
    return binary
