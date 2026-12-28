"""Build the model's 16-band pilot stack from one aligned observation export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from .preprocess_align import CHANNEL_NAMES


RAW_BANDS = (
    "elevation", "pre_vv", "pre_vh", "event_vv", "event_vh",
    "rain1", "rain3", "rain7", "surface", "root",
)
UNITS = (
    "m", "degree", "1", "1", "1", "m", "dB", "dB", "dB", "dB", "dB",
    "mm", "mm", "mm", "m3/m3", "m3/m3",
)
METHODS = {
    "slope": "DEM gradient in degrees, with one-sided differences at tile borders.",
    "aspect_sin": "Sine of clockwise downslope azimuth from north. Zero on flats.",
    "aspect_cos": "Cosine of clockwise downslope azimuth from north. Zero on flats.",
    "twi": "Local relief convergence proxy for contributing area. Slope clipped to 0.1–89 degrees.",
    "hand": "Nonnegative elevation difference to the nearest in-tile high-TWI valley candidate.",
    "vv_vh_ratio": "Event VV minus event VH in dB, equivalent to a log power ratio.",
    "delta_vv": "Event VV minus pre-event VV in dB.",
    "delta_vh": "Event VH minus pre-event VH in dB.",
    "gpm_1d_api": "Unweighted 1-day IMERG precipitation sum.",
    "gpm_3d_api": "Unweighted 3-day IMERG precipitation sum.",
    "gpm_7d_api": "Unweighted 7-day IMERG precipitation sum.",
}


def _local_mean(dem: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Compute a Gaussian reference elevation from observed neighbors only."""
    weights = ndimage.gaussian_filter(valid.astype(np.float32), sigma, mode="constant")
    values = ndimage.gaussian_filter(np.where(valid, dem, 0.0), sigma, mode="constant")
    return np.divide(values, weights, out=np.full_like(dem, np.nan), where=weights > 0)


def _terrain_bands(dem: np.ndarray, cell_size: float) -> tuple[np.ndarray, ...]:
    valid = np.isfinite(dem)
    south_gradient, east_gradient = np.gradient(dem, cell_size)
    gradient = np.hypot(south_gradient, east_gradient)
    derivative_valid = valid & np.isfinite(gradient)
    slope = np.where(derivative_valid, np.degrees(np.arctan(gradient)), np.nan)
    aspect = np.arctan2(-east_gradient, south_gradient)
    aspect_sin = np.where(derivative_valid, np.where(gradient > 0, np.sin(aspect), 0), np.nan)
    aspect_cos = np.where(derivative_valid, np.where(gradient > 0, np.cos(aspect), 0), np.nan)

    # Match the existing TWI proxy, estimating its reference from valid DEM cells.
    relief = (_local_mean(dem, valid, sigma=5.0) - dem)[valid]
    twi = np.full_like(dem, np.nan)
    if relief.size:
        convergence = np.clip(relief / max(float(relief.std()), 1.0), 0.0, 5.0)
        specific_area = cell_size * (1.0 + 30.0 * convergence)
        slope_rad = np.radians(np.clip(slope[valid], 0.1, 89.0))
        twi[valid] = np.log(specific_area / np.tan(slope_rad))

    # Restrict drainage candidates to local valleys with high proxy TWI.
    hand = np.full_like(dem, np.nan)
    valleys = derivative_valid & (dem <= _local_mean(dem, valid, sigma=8.0))
    if valleys.any():
        drainage = valleys & (twi >= np.quantile(twi[valleys], 0.9))
        rows, cols = ndimage.distance_transform_edt(
            ~drainage, return_distances=False, return_indices=True
        )
        hand[valid] = np.maximum(dem[valid] - dem[rows[valid], cols[valid]], 0.0)

    return dem, slope, aspect_sin, aspect_cos, twi, hand


def _band_summary(data: np.ndarray, name: str, units: str) -> dict:
    values = data[np.isfinite(data)]
    summary = {
        "name": name,
        "units": units,
        "method": METHODS.get(name, "Copied from the aligned observation export."),
        "valid_pixels": int(values.size),
        "nodata_pixels": int(data.size - values.size),
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
    }
    if values.size:
        summary.update(
            min=float(values.min()), max=float(values.max()),
            mean=float(values.mean(dtype=np.float64)), std=float(values.std(dtype=np.float64)),
        )
    return summary


def build_stack(
    input_path: str | Path,
    output_path: str | Path,
    quality_path: str | Path | None = None,
) -> dict:
    """Build a georeferenced stack and report coverage and per-band statistics."""
    source = Path(input_path)
    output = Path(output_path)
    quality = Path(quality_path) if quality_path else output.with_name(f"{output.stem}_quality.json")
    if len({source.resolve(), output.resolve(), quality.resolve()}) != 3:
        raise ValueError("Input, output and quality paths must be distinct.")

    with rasterio.open(source) as src:
        if src.count != len(RAW_BANDS):
            raise ValueError(f"Expected {len(RAW_BANDS)} aligned bands in order {RAW_BANDS}.")
        if (
            src.crs is None or src.crs.to_epsg() != 32643
            or not np.allclose((src.transform.a, src.transform.b, src.transform.d, src.transform.e),
                               (30.0, 0.0, 0.0, -30.0))
            or min(src.shape) < 2
        ):
            raise ValueError("Expected a north-up EPSG:32643 30 m grid with at least two rows and columns.")
        if set(src.descriptions) == set(RAW_BANDS) and src.descriptions != RAW_BANDS:
            raise ValueError(f"The named input bands must appear in order {RAW_BANDS}.")
        raw = src.read(masked=True, out_dtype="float32").filled(np.nan)
        raw[~np.isfinite(raw)] = np.nan
        profile = {
            "driver": "GTiff", "height": src.height, "width": src.width,
            "count": len(CHANNEL_NAMES), "dtype": "float32", "crs": src.crs,
            "transform": src.transform, "nodata": np.nan, "compress": "deflate",
            "predictor": 3, "tiled": True,
        }
        report = {
            "input": str(source),
            "output": str(output),
            "input_band_order": list(RAW_BANDS),
            "input_band_descriptions": list(src.descriptions),
            "grid": {
                "width": src.width, "height": src.height, "crs": src.crs.to_string(),
                "resolution_m": list(src.res), "bounds": list(src.bounds),
            },
            "nodata": "NaN",
            "limitations": [
                "TWI and HAND are terrain proxies that use only the exported tile. Edge pixels "
                "have truncated neighborhoods and drainage outside the tile is unavailable.",
                "HAND candidates are the highest TWI decile within local valleys. Euclidean "
                "proximity can cross ridges and missing cells.",
                "The gpm_*_api names follow the model schema. Values are precipitation sums "
                "without antecedent decay weighting.",
                "IMERG rainfall and SMAP soil moisture are coarser than the 30 m output grid.",
            ],
        }

    dem, pre_vv, pre_vh, event_vv, event_vh, rain1, rain3, rain7, surface, root = raw
    stack = np.stack((
        *_terrain_bands(dem, cell_size=profile["transform"].a),
        event_vv, event_vh, event_vv - event_vh, event_vv - pre_vv, event_vh - pre_vh,
        rain1, rain3, rain7, surface, root,
    ))
    stack[~np.isfinite(stack)] = np.nan
    report["total_pixels"] = int(dem.size)
    report["complete_pixels"] = int(np.isfinite(stack).all(axis=0).sum())
    report["complete_fraction"] = report["complete_pixels"] / report["total_pixels"]
    report["bands"] = [
        _band_summary(data, name, units)
        for data, name, units in zip(stack, CHANNEL_NAMES, UNITS, strict=True)
    ]
    report["range_checks"] = {
        "negative_precipitation_pixels": int(((rain1 < 0) | (rain3 < 0) | (rain7 < 0)).sum()),
        "nonmonotonic_precipitation_pixels": int(((rain1 > rain3) | (rain3 > rain7)).sum()),
        "soil_moisture_out_of_range_pixels": int(
            ((surface < 0) | (surface > 1) | (root < 0) | (root > 1)).sum()
        ),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    quality.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(stack)
        for idx, (name, units) in enumerate(zip(CHANNEL_NAMES, UNITS, strict=True), start=1):
            dst.set_band_description(idx, name)
            dst.set_band_unit(idx, units)
            if name in METHODS:
                dst.update_tags(idx, method=METHODS[name])
    quality.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("exports/pilot/raw.tif"))
    parser.add_argument("--output", type=Path, default=Path("exports/pilot/stack.tif"))
    parser.add_argument("--quality", type=Path, help="Defaults to <output_stem>_quality.json.")
    args = parser.parse_args()
    report = build_stack(args.input, args.output, args.quality)
    print(f"Wrote {args.output} with {report['complete_pixels']:,}/{report['total_pixels']:,} complete pixels.")


if __name__ == "__main__":
    main()
