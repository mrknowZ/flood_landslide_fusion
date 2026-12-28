"""Sliding-window geospatial inference and GeoTIFF hazard map generation.

Reads aligned 16-channel GeoTIFF feature stacks, handles arbitrary spatial
extents via reflection padding and overlapping Hann-windowed stitching,
supports modality ablation experiments, and exports georeferenced 2-band
flood/landslide probability GeoTIFFs with summary statistics.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds
import torch
from tqdm import tqdm
import yaml

from src.data.dataset import HYDRO_SLICE, SAR_SLICE, TERRAIN_SLICE
from src.data.preprocess_align import CHANNEL_NAMES
from src.models.fusion_net import DINOv2MultiModalFusionNet


OUTPUT_NODATA: float = -9999.0
VALID_EXPERIMENTS: tuple[str, ...] = ("full_fusion", "sar_terrain", "terrain_only")
BAND_DESCRIPTIONS: tuple[str, str] = ("flood_probability", "landslide_probability")
DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


def build_hann_weight_window(
    patch_size: int = 224,
    min_weight: float = 0.05,
) -> np.ndarray:
    """Create a smooth 2D Hann/cosine blending window for overlapping patch stitching.

    Args:
        patch_size: Spatial height and width of the square patch window.
        min_weight: Minimum corner/border weight in ``[0.0, 1.0]`` to prevent
            zero-weight divisions along non-overlapping tile edges.

    Returns:
        A ``float32`` NumPy array of shape ``(patch_size, patch_size)`` with
        values smoothly spanning ``[min_weight, 1.0]``.
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}.")
    if not (0.0 <= min_weight <= 1.0):
        raise ValueError(f"min_weight must be in [0.0, 1.0], got {min_weight}.")

    if patch_size == 1:
        return np.ones((1, 1), dtype=np.float32)

    hann_1d = np.hanning(patch_size).astype(np.float64)
    window_2d = np.outer(hann_1d, hann_1d)
    blended = min_weight + (1.0 - min_weight) * window_2d
    return blended.astype(np.float32)


def apply_experiment_ablation(
    x_terrain: torch.Tensor,
    x_sar: torch.Tensor,
    x_hydro: torch.Tensor,
    experiment: str = "full_fusion",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-mask modality tensors according to the requested ablation experiment."""
    exp = str(experiment).lower()
    if exp == "full_fusion":
        return x_terrain, x_sar, x_hydro
    if exp == "sar_terrain":
        return x_terrain, x_sar, torch.zeros_like(x_hydro)
    if exp == "terrain_only":
        return x_terrain, torch.zeros_like(x_sar), torch.zeros_like(x_hydro)
    raise ValueError(
        f"Unsupported experiment '{experiment}'. Expected one of {VALID_EXPERIMENTS}."
    )


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve explicit device or auto-select CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_config(config: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    """Load configuration from a mapping, YAML path, or default repository config."""
    if isinstance(config, Mapping):
        return dict(config)
    if config is not None:
        cfg_path = Path(config)
        with cfg_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        return dict(loaded) if isinstance(loaded, Mapping) else {}
    if DEFAULT_CONFIG_PATH.exists():
        with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        return dict(loaded) if isinstance(loaded, Mapping) else {}
    return {}


def _strip_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    """Strip leading 'module.' DDP/DataParallel prefixes if present."""
    cleaned: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        cleaned[clean_key] = value
    return cleaned


def _extract_checkpoint_state_and_config(
    checkpoint_path: str | Path,
) -> tuple[OrderedDict[str, torch.Tensor], Mapping[str, Any] | None]:
    """Load either a trainer metadata checkpoint dict or a raw model state_dict."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or len(payload) == 0:
        raise ValueError(
            f"Unsupported checkpoint payload type {type(payload).__name__} in {ckpt_file}."
        )

    ckpt_config: Mapping[str, Any] | None = None
    if "model_state_dict" in payload:
        raw_state = payload["model_state_dict"]
        if isinstance(payload.get("config"), Mapping):
            ckpt_config = payload["config"]
    elif "state_dict" in payload:
        raw_state = payload["state_dict"]
        if isinstance(payload.get("config"), Mapping):
            ckpt_config = payload["config"]
    elif all(isinstance(v, torch.Tensor) for v in payload.values()):
        raw_state = payload
    else:
        raise ValueError(
            f"Checkpoint {ckpt_file} does not contain 'model_state_dict', 'state_dict', "
            "or a raw tensor state_dict."
        )

    if not isinstance(raw_state, Mapping) or not all(
        isinstance(v, torch.Tensor) for v in raw_state.values()
    ):
        raise ValueError(f"Extracted state_dict from {ckpt_file} is invalid.")

    return _strip_module_prefix(raw_state), ckpt_config


def load_trained_model(
    config: Mapping[str, Any] | str | Path | None,
    checkpoint_path: str | Path | None = None,
    pretrained_dino: bool = False,
    device: str | torch.device | None = None,
    backbone_source: str = "timm",
) -> DINOv2MultiModalFusionNet:
    """Instantiate DINOv2MultiModalFusionNet in eval mode and optionally load weights.

    Supports both full training checkpoints (dicts containing ``model_state_dict``,
    ``epoch``, ``experiment``, ``val_loss``, ``val_metrics``, ``config``, etc.) and
    raw ``state_dict`` files.
    """
    resolved_device = _resolve_device(device)
    state_dict: OrderedDict[str, torch.Tensor] | None = None
    ckpt_config: Mapping[str, Any] | None = None

    if checkpoint_path is not None:
        state_dict, ckpt_config = _extract_checkpoint_state_and_config(checkpoint_path)

    cfg = _load_config(config if config is not None else ckpt_config)
    model = DINOv2MultiModalFusionNet.from_config(
        cfg,
        pretrained_dino=pretrained_dino,
        backbone_source=backbone_source,
    )

    if state_dict is not None:
        model.load_state_dict(state_dict, strict=True)

    model.to(resolved_device)
    model.eval()
    return model


def _prepare_input_stack(
    raw_stack: np.ndarray,
    band_nodatavals: Sequence[float | int | None],
    src_nodata: float | int | None,
    channel_means: Sequence[float] | np.ndarray | None,
    channel_stds: Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean non-finite/nodata inputs to 0.0, standardize if given, and build invalid mask."""
    num_channels, height, width = raw_stack.shape
    if (channel_means is None) != (channel_stds is None):
        raise ValueError("channel_means and channel_stds must either both be provided or both be None.")

    cleaned = raw_stack.astype(np.float32, copy=True)
    nonfinite_mask = ~np.all(np.isfinite(cleaned), axis=0)
    nodata_mask = np.zeros((height, width), dtype=bool)
    all_zero_nodata_check = np.zeros((num_channels, height, width), dtype=bool)
    has_zero_nodata = False

    for b in range(num_channels):
        band = cleaned[b]
        bad_vals = ~np.isfinite(band)
        nd = band_nodatavals[b] if b < len(band_nodatavals) else src_nodata
        if nd is None:
            nd = src_nodata

        if nd is not None and np.isfinite(nd):
            nd_f32 = np.float32(nd)
            is_nd = band == nd_f32
            bad_vals = bad_vals | is_nd
            if float(nd_f32) == 0.0:
                has_zero_nodata = True
                all_zero_nodata_check[b] = is_nd
            else:
                nodata_mask = nodata_mask | is_nd

        if np.any(bad_vals):
            band[bad_vals] = 0.0

    if has_zero_nodata:
        nodata_mask = nodata_mask | np.all(all_zero_nodata_check, axis=0)

    invalid_mask = nonfinite_mask | nodata_mask

    if channel_means is not None and channel_stds is not None:
        means = np.asarray(channel_means, dtype=np.float32)
        stds = np.asarray(channel_stds, dtype=np.float32)
        if means.shape != (num_channels,) or stds.shape != (num_channels,):
            raise ValueError(
                f"Expected channel_means and channel_stds of shape ({num_channels},), "
                f"got {means.shape} and {stds.shape}."
            )
        stds = np.maximum(stds, np.float32(1e-6))
        cleaned = ((cleaned - means.reshape(-1, 1, 1)) / stds.reshape(-1, 1, 1)).astype(np.float32)
        if np.any(invalid_mask):
            cleaned[:, invalid_mask] = 0.0

    cleaned = np.nan_to_num(cleaned, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return cleaned, invalid_mask


def _pad_to_min_patch_size(
    stack: np.ndarray,
    patch_size: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Reflection-pad spatial axes smaller than patch_size and return crop offsets."""
    _, height, width = stack.shape
    pad_h = max(0, patch_size - height)
    pad_w = max(0, patch_size - width)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    if pad_h == 0 and pad_w == 0:
        return stack, (0, height, 0, width)

    padded = np.pad(
        stack,
        ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
        mode="reflect",
    ).astype(np.float32)
    return padded, (pad_top, pad_top + height, pad_left, pad_left + width)


def _compute_sliding_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """Generate sliding-window start positions covering [0, length) completely."""
    starts = list(range(0, length - patch_size + 1, stride))
    last_start = length - patch_size
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def _compute_band_summary(arr: np.ndarray, valid_mask: np.ndarray) -> dict[str, float | None]:
    """Compute summary statistics over valid pixels for a single probability band."""
    if not np.any(valid_mask):
        return {
            "min": None,
            "max": None,
            "mean": None,
            "fraction_above_0_5": None,
        }
    vals = arr[valid_mask]
    return {
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "fraction_above_0_5": float(np.mean(vals >= 0.5)),
    }


def predict_geotiff(
    input_path: str | Path,
    output_path: str | Path,
    model: DINOv2MultiModalFusionNet | None = None,
    config: Mapping[str, Any] | str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    patch_size: int = 224,
    stride: int = 112,
    batch_size: int = 4,
    experiment: str = "full_fusion",
    channel_means: Sequence[float] | np.ndarray | None = None,
    channel_stds: Sequence[float] | np.ndarray | None = None,
    pretrained_dino: bool = False,
    device: str | torch.device | None = None,
    write_summary_json: bool = True,
    min_window_weight: float = 0.05,
    show_progress: bool = False,
) -> Path:
    """Run sliding-window Hann-blended inference on a 16-channel GeoTIFF scene.

    Args:
        input_path: Path to an aligned 16-channel GeoTIFF stack.
        output_path: Destination path for the 2-band float32 hazard probability GeoTIFF.
        model: Optional pre-loaded ``DINOv2MultiModalFusionNet`` (or compatible module).
        config: Config dict, YAML path, or None to use checkpoint/default config.
        checkpoint_path: Optional path to a trained checkpoint dict or raw ``state_dict``.
        patch_size: Square sliding window size (default 224).
        stride: Sliding window stride (must satisfy ``0 < stride <= patch_size``).
        batch_size: Number of patches evaluated per forward batch.
        experiment: Ablation mode (``"full_fusion"``, ``"sar_terrain"``, ``"terrain_only"``).
        channel_means: Optional 16-element per-channel normalization means.
        channel_stds: Optional 16-element per-channel normalization standard deviations.
        pretrained_dino: Whether to fetch pretrained DINOv2 weights if building a model.
        device: Target compute device (defaults to CUDA when available, else CPU).
        write_summary_json: Whether to write ``<output_stem>_summary.json`` alongside output.
        min_window_weight: Floor weight for 2D Hann blending window.
        show_progress: Whether to display a tqdm progress bar over patch batches.

    Returns:
        Path to the exported 2-band GeoTIFF.
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}.")
    if stride <= 0 or stride > patch_size:
        raise ValueError(f"stride ({stride}) must satisfy 0 < stride <= patch_size ({patch_size}).")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if str(experiment).lower() not in VALID_EXPERIMENTS:
        raise ValueError(
            f"Unsupported experiment '{experiment}'. Expected one of {VALID_EXPERIMENTS}."
        )

    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_device = _resolve_device(device)
    if model is None:
        active_model = load_trained_model(
            config=config,
            checkpoint_path=checkpoint_path,
            pretrained_dino=pretrained_dino,
            device=resolved_device,
        )
    else:
        active_model = model
        if checkpoint_path is not None:
            state_dict, _ = _extract_checkpoint_state_and_config(checkpoint_path)
            active_model.load_state_dict(state_dict, strict=True)
        if device is not None:
            active_model = active_model.to(resolved_device)
        else:
            try:
                resolved_device = next(active_model.parameters()).device
            except StopIteration:
                pass
        active_model.eval()

    expected_channels = (
        int(getattr(active_model, "in_terrain", 6))
        + int(getattr(active_model, "in_sar", 5))
        + int(getattr(active_model, "in_hydro", 5))
    )

    with rasterio.open(in_path) as src:
        if src.count != expected_channels:
            raise ValueError(
                f"Input GeoTIFF {in_path} has {src.count} bands; expected {expected_channels}."
            )
        height = src.height
        width = src.width
        src_crs = src.crs
        src_transform = src.transform
        src_nodata = src.nodata
        band_nodatavals = src.nodatavals
        raw_stack = src.read().astype(np.float32)

    cleaned_stack, invalid_mask = _prepare_input_stack(
        raw_stack=raw_stack,
        band_nodatavals=band_nodatavals,
        src_nodata=src_nodata,
        channel_means=channel_means,
        channel_stds=channel_stds,
    )

    padded_stack, (r0, r1, c0, c1) = _pad_to_min_patch_size(cleaned_stack, patch_size=patch_size)
    _, pad_h, pad_w = padded_stack.shape

    row_starts = _compute_sliding_starts(pad_h, patch_size=patch_size, stride=stride)
    col_starts = _compute_sliding_starts(pad_w, patch_size=patch_size, stride=stride)
    patch_coords = [(r, c) for r in row_starts for c in col_starts]

    hann_window = build_hann_weight_window(
        patch_size=patch_size, min_weight=min_window_weight
    ).astype(np.float64)

    flood_acc = np.zeros((pad_h, pad_w), dtype=np.float64)
    landslide_acc = np.zeros((pad_h, pad_w), dtype=np.float64)
    weight_acc = np.zeros((pad_h, pad_w), dtype=np.float64)

    batch_starts = range(0, len(patch_coords), batch_size)
    progress = tqdm(
        batch_starts,
        desc="Predicting hazard patches",
        disable=not show_progress,
    )

    active_model.eval()
    with torch.no_grad():
        for start_idx in progress:
            chunk = patch_coords[start_idx : start_idx + batch_size]
            batch_np = np.stack(
                [
                    padded_stack[:, r : r + patch_size, c : c + patch_size]
                    for r, c in chunk
                ],
                axis=0,
            )
            batch_t = torch.from_numpy(np.ascontiguousarray(batch_np)).to(
                device=resolved_device, dtype=torch.float32
            )
            x_terrain = batch_t[:, TERRAIN_SLICE]
            x_sar = batch_t[:, SAR_SLICE]
            x_hydro = batch_t[:, HYDRO_SLICE]
            x_terrain, x_sar, x_hydro = apply_experiment_ablation(
                x_terrain, x_sar, x_hydro, experiment=experiment
            )

            flood_prob, landslide_prob = active_model(x_terrain, x_sar, x_hydro)
            flood_np = np.clip(
                np.nan_to_num(
                    flood_prob[:, 0].detach().cpu().numpy(),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ),
                0.0,
                1.0,
            )
            landslide_np = np.clip(
                np.nan_to_num(
                    landslide_prob[:, 0].detach().cpu().numpy(),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ),
                0.0,
                1.0,
            )

            for idx, (r, c) in enumerate(chunk):
                flood_acc[r : r + patch_size, c : c + patch_size] += flood_np[idx] * hann_window
                landslide_acc[r : r + patch_size, c : c + patch_size] += (
                    landslide_np[idx] * hann_window
                )
                weight_acc[r : r + patch_size, c : c + patch_size] += hann_window

    safe_weights = np.maximum(weight_acc, 1e-8)
    flood_full = np.clip(flood_acc / safe_weights, 0.0, 1.0).astype(np.float32)
    landslide_full = np.clip(landslide_acc / safe_weights, 0.0, 1.0).astype(np.float32)

    flood_map = flood_full[r0:r1, c0:c1]
    landslide_map = landslide_full[r0:r1, c0:c1]

    if np.any(invalid_mask):
        nodata_f32 = np.float32(OUTPUT_NODATA)
        flood_map = np.where(invalid_mask, nodata_f32, flood_map).astype(np.float32)
        landslide_map = np.where(invalid_mask, nodata_f32, landslide_map).astype(np.float32)

    output_stack = np.stack([flood_map, landslide_map], axis=0).astype(np.float32)
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 2,
        "dtype": "float32",
        "crs": src_crs,
        "transform": src_transform,
        "compress": "lzw",
        "nodata": OUTPUT_NODATA,
    }
    if height >= 256 and width >= 256:
        profile["tiled"] = True

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(output_stack)
        dst.set_band_description(1, BAND_DESCRIPTIONS[0])
        dst.set_band_description(2, BAND_DESCRIPTIONS[1])
        dst.update_tags(
            experiment=str(experiment),
            patch_size=str(patch_size),
            stride=str(stride),
            bands=",".join(BAND_DESCRIPTIONS),
        )

    if write_summary_json:
        valid_mask = ~invalid_mask
        valid_count = int(np.count_nonzero(valid_mask))
        compound_frac: float | None
        if valid_count > 0:
            compound_hits = (flood_map[valid_mask] >= 0.5) & (landslide_map[valid_mask] >= 0.5)
            compound_frac = float(np.mean(compound_hits))
        else:
            compound_frac = None

        summary: dict[str, Any] = {
            "input_path": str(in_path),
            "output_path": str(out_path),
            "crs": str(src_crs) if src_crs is not None else None,
            "transform": list(src_transform)[:6] if isinstance(src_transform, Affine) else None,
            "height": int(height),
            "width": int(width),
            "patch_size": int(patch_size),
            "stride": int(stride),
            "num_patches": int(len(patch_coords)),
            "experiment": str(experiment),
            "nodata_value": float(OUTPUT_NODATA),
            "total_pixels": int(height * width),
            "valid_pixels": valid_count,
            "invalid_pixels": int(height * width - valid_count),
            "flood": _compute_band_summary(flood_map, valid_mask),
            "landslide": _compute_band_summary(landslide_map, valid_mask),
            "compound_fraction_above_0_5": compound_frac,
        }
        summary_path = out_path.with_name(f"{out_path.stem}_summary.json")
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    return out_path


def generate_synthetic_scene_geotiff(
    output_path: str | Path,
    height: int = 280,
    width: int = 310,
    bbox_wgs84: Sequence[float] = (72.0, 34.5, 72.12, 34.60),
    epsg: str = "EPSG:32643",
    resolution_m: float = 30.0,
    seed: int = 42,
) -> Path:
    """Create a realistic synthetic 16-channel GeoTIFF scene for inference testing.

    Args:
        output_path: Destination GeoTIFF path.
        height: Raster height in pixels.
        width: Raster width in pixels.
        bbox_wgs84: ``[min_lon, min_lat, max_lon, max_lat]`` used to anchor the
            projected top-left origin in ``epsg``.
        epsg: Target projected CRS string (default ``"EPSG:32643"``).
        resolution_m: Pixel spacing in meters (default 30.0).
        seed: Random seed for reproducible terrain/SAR/hydro noise.

    Returns:
        Path to the generated 16-channel ``float32`` GeoTIFF.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"height ({height}) and width ({width}) must be positive.")
    if len(bbox_wgs84) != 4:
        raise ValueError(f"Expected 4-element bbox_wgs84, got {bbox_wgs84}.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    min_x, _, _, max_y = transform_bounds(
        "EPSG:4326", epsg, *map(float, bbox_wgs84), densify_pts=21
    )
    snap_min_x = math.floor(min_x / resolution_m) * resolution_m
    snap_max_y = math.ceil(max_y / resolution_m) * resolution_m
    transform = from_origin(snap_min_x, snap_max_y, resolution_m, resolution_m)

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(1, height - 1)
    xn = xx / max(1, width - 1)

    # Synthetic Swat/Kohistan valley + steep mountain ridges
    valley_center = 0.5 + 0.14 * np.sin(2.5 * np.pi * yn)
    dist_valley = np.abs(xn - valley_center)
    elevation = (
        950.0
        + 1650.0 * np.power(np.clip(dist_valley / 0.5, 0.0, 1.5), 1.35)
        + 180.0 * np.sin(4.0 * np.pi * yn) * np.cos(3.0 * np.pi * xn)
        + rng.normal(0.0, 8.0, size=(height, width))
    ).astype(np.float32)

    dy, dx = np.gradient(elevation, resolution_m, resolution_m)
    slope = np.degrees(np.arctan(np.hypot(dx, dy))).astype(np.float32)
    aspect = np.arctan2(-dx, dy)
    aspect_sin = np.sin(aspect).astype(np.float32)
    aspect_cos = np.cos(aspect).astype(np.float32)

    valley_mask = np.exp(-((dist_valley / 0.12) ** 2)).astype(np.float32)
    hand = np.clip(elevation - 950.0, 0.0, None).astype(np.float32)
    twi = np.log(
        (resolution_m * (1.0 + 25.0 * valley_mask)) / np.tan(np.radians(np.clip(slope, 0.5, 89.0)))
    ).astype(np.float32)

    # Synthetic SAR backscatter & pre/post flood-landslide deltas
    vv_db = (
        -10.5 - 6.5 * valley_mask + rng.normal(0.0, 0.8, size=(height, width))
    ).astype(np.float32)
    vh_db = (
        -17.0 - 5.5 * valley_mask + rng.normal(0.0, 0.8, size=(height, width))
    ).astype(np.float32)
    vv_vh_ratio = (vv_db - vh_db).astype(np.float32)
    delta_vv = (-4.5 * valley_mask + rng.normal(0.0, 0.5, size=(height, width))).astype(np.float32)
    delta_vh = (-3.5 * valley_mask + rng.normal(0.0, 0.5, size=(height, width))).astype(np.float32)

    # Synthetic GPM API & SMAP soil moisture fields
    storm_core = np.exp(-(((xn - 0.6) / 0.35) ** 2 + ((yn - 0.45) / 0.35) ** 2)).astype(
        np.float32
    )
    gpm_1d_api = np.clip(18.0 + 42.0 * storm_core + rng.normal(0.0, 1.5, (height, width)), 0.0, None).astype(np.float32)
    gpm_3d_api = np.clip(45.0 + 85.0 * storm_core + rng.normal(0.0, 2.5, (height, width)), 0.0, None).astype(np.float32)
    gpm_7d_api = np.clip(80.0 + 135.0 * storm_core + rng.normal(0.0, 4.0, (height, width)), 0.0, None).astype(np.float32)
    smap_surface_sm = np.clip(0.18 + 0.24 * valley_mask + 0.10 * storm_core, 0.02, 0.65).astype(np.float32)
    smap_rootzone_sm = np.clip(0.22 + 0.18 * valley_mask + 0.12 * storm_core, 0.05, 0.65).astype(np.float32)

    stack = np.stack(
        [
            elevation,
            slope,
            aspect_sin,
            aspect_cos,
            twi,
            hand,
            vv_db,
            vh_db,
            vv_vh_ratio,
            delta_vv,
            delta_vh,
            gpm_1d_api,
            gpm_3d_api,
            gpm_7d_api,
            smap_surface_sm,
            smap_rootzone_sm,
        ],
        axis=0,
    ).astype(np.float32)

    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(CHANNEL_NAMES),
        "dtype": "float32",
        "crs": epsg,
        "transform": transform,
        "compress": "lzw",
    }
    if height >= 256 and width >= 256:
        profile["tiled"] = True

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)
        for idx, name in enumerate(CHANNEL_NAMES, start=1):
            dst.set_band_description(idx, name)
        dst.update_tags(CHANNEL_NAMES=",".join(CHANNEL_NAMES))

    return out_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sliding-window GeoTIFF flood & landslide hazard inference."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input 16-channel GeoTIFF stack.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to output 2-band float32 hazard probability GeoTIFF.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained checkpoint path (.pt).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.exists() else None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="full_fusion",
        choices=VALID_EXPERIMENTS,
        help="Modality ablation mode.",
    )
    parser.add_argument("--patch-size", type=int, default=224, help="Sliding window patch size.")
    parser.add_argument("--stride", type=int, default=112, help="Sliding window stride.")
    parser.add_argument("--batch-size", type=int, default=4, help="Inference batch size.")
    parser.add_argument(
        "--pretrained-dino",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to download/load pretrained DINOv2 weights when no checkpoint overrides them.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device (e.g., 'cpu' or 'cuda').",
    )
    parser.add_argument(
        "--no-summary-json",
        action="store_true",
        help="Disable writing <output_stem>_summary.json.",
    )
    parser.add_argument(
        "--synthetic-trial",
        action="store_true",
        help="Generate a synthetic 280x310 16-channel GeoTIFF and run end-to-end inference.",
    )
    return parser.parse_args(argv)


def _run_synthetic_trial(args: argparse.Namespace) -> Path:
    """Execute an end-to-end synthetic GeoTIFF generation + inference trial."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_path = args.input if args.input is not None else tmp / "synthetic_scene_16ch.tif"
        out_path = args.output if args.output is not None else tmp / "synthetic_hazard_probs.tif"
        if not in_path.exists() or args.input is None:
            generate_synthetic_scene_geotiff(in_path)

        exported = predict_geotiff(
            input_path=in_path,
            output_path=out_path,
            config=args.config,
            checkpoint_path=args.checkpoint,
            patch_size=args.patch_size,
            stride=args.stride,
            batch_size=args.batch_size,
            experiment=args.experiment,
            pretrained_dino=args.pretrained_dino,
            device=args.device,
            write_summary_json=not args.no_summary_json,
        )

        with rasterio.open(exported) as src:
            arr = src.read()
            print(
                json.dumps(
                    {
                        "synthetic_trial": "ok",
                        "input_path": str(in_path),
                        "output_path": str(exported),
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "crs": str(src.crs),
                        "compression": str(src.compression),
                        "nodata": src.nodata,
                        "descriptions": list(src.descriptions),
                        "flood_min": float(arr[0].min()),
                        "flood_max": float(arr[0].max()),
                        "landslide_min": float(arr[1].min()),
                        "landslide_max": float(arr[1].max()),
                        "all_finite": bool(np.isfinite(arr).all()),
                    },
                    indent=2,
                )
            )
        return exported


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for GeoTIFF sliding-window hazard mapping."""
    args = _parse_args(argv)
    if args.synthetic_trial:
        _run_synthetic_trial(args)
        return 0

    if args.input is None or args.output is None:
        raise SystemExit("Both --input and --output are required unless --synthetic-trial is set.")

    exported = predict_geotiff(
        input_path=args.input,
        output_path=args.output,
        config=args.config,
        checkpoint_path=args.checkpoint,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        experiment=args.experiment,
        pretrained_dino=args.pretrained_dino,
        device=args.device,
        write_summary_json=not args.no_summary_json,
    )
    print(f"Exported hazard prediction GeoTIFF to {exported}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
