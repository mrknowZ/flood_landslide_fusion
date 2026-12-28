"""Score an exported probability scene against supplied, independent binary labels.

Run ``python -m src.evaluation.score_scene --help`` for the CLI. Labels must be
single-band GeoTIFFs with values 0 and 1 on the exact prediction grid; nodata
must explicitly identify unlabeled pixels. This tool cannot verify annotation
independence or that the scene was withheld from training. Those are the user's
responsibility. It never derives labels from features or predictions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError

from src.evaluation.metrics import compute_binary_metrics


def _check_grid(prediction: Any, labels: Any, task: str) -> None:
    if labels.crs is None or prediction.crs is None:
        raise ValueError(f"{task}: prediction and label rasters must have a CRS.")
    if (
        prediction.crs != labels.crs
        or prediction.transform != labels.transform
        or prediction.width != labels.width
        or prediction.height != labels.height
    ):
        raise ValueError(
            f"{task}: label grid must match prediction CRS, transform and dimensions exactly; "
            "align labels separately using nearest-neighbor resampling."
        )


def score_scene(
    prediction_path: str | Path,
    *,
    flood_label_path: str | Path | None = None,
    landslide_label_path: str | Path | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Score only the supplied tasks, masking invalid pixels independently per task.

    Band 1 is flood probability and band 2 is landslide probability. Raster
    masks, nodata, nonfinite values, and probabilities outside [0, 1] are
    excluded. Every finite, unmasked label must be exactly 0 or 1; other codes
    must be declared nodata upstream. No probabilities are clipped. Empty
    intersections raise an error instead of returning misleading metrics.
    """
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1].")
    label_paths = {"flood": flood_label_path, "landslide": landslide_label_path}
    if not any(path is not None for path in label_paths.values()):
        raise ValueError("Supply at least one independent flood or landslide label raster.")

    prediction_path = Path(prediction_path)
    with rasterio.open(prediction_path) as prediction:
        if prediction.count != 2:
            raise ValueError("Prediction GeoTIFF must have exactly 2 bands: flood, landslide.")
        if prediction.crs is None:
            raise ValueError("Prediction raster must have a CRS.")
        result: dict[str, Any] = {
            "prediction_path": str(prediction_path.resolve()),
            "threshold": float(threshold),
            "grid": {
                "crs": prediction.crs.to_string(),
                "width": prediction.width,
                "height": prediction.height,
                "transform": list(prediction.transform)[:6],
            },
            "label_independence": "User-supplied; annotation independence and heldout status are not verified.",
            "metric_conventions": {
                "pr_auc": "Average precision; 0 for no positive labels, 1 for all positive labels.",
                "roc_auc": "null when valid labels contain only one class.",
                "empty_union": "IoU, CSI, F1, precision and recall are 1 when labels and predictions are all negative.",
                "validity": "Per task: intersect raster masks, finite labels, and finite probabilities in [0, 1].",
                "threshold": "Positive when probability >= threshold; choose threshold without using heldout labels.",
            },
            "tasks": {},
        }
        for band, (task, label_path) in enumerate(label_paths.items(), start=1):
            if label_path is None:
                continue
            with rasterio.open(label_path) as labels:
                _check_grid(prediction, labels, task)
                if labels.count != 1:
                    raise ValueError(f"{task}: label raster must have exactly one band.")
                truth = labels.read(1, masked=True)
                label_data = np.asarray(truth.data, dtype=np.float64)
                label_valid = ~np.ma.getmaskarray(truth) & np.isfinite(label_data)
                if np.any(label_valid & ~np.isin(label_data, (0, 1))):
                    raise ValueError(f"{task}: valid labels must be binary 0 or 1; declare other codes nodata.")
                probabilities = prediction.read(band, masked=True)
                prob_data = np.asarray(probabilities.data, dtype=np.float64)
                prob_valid = (
                    ~np.ma.getmaskarray(probabilities)
                    & np.isfinite(prob_data)
                    & (prob_data >= 0)
                    & (prob_data <= 1)
                )
                valid = label_valid & prob_valid
                count = int(np.count_nonzero(valid))
                if count == 0:
                    raise ValueError(f"{task}: no valid labeled prediction pixels remain after masking.")
                metrics = compute_binary_metrics(prob_data[valid], label_data[valid], threshold)
                # Strict JSON has no NaN token. Undefined ROC-AUC is represented as null.
                metrics = {
                    key: None if isinstance(value, float) and not math.isfinite(value) else value
                    for key, value in metrics.items()
                }
                positives = int(np.count_nonzero(label_data[valid]))
                result["tasks"][task] = {
                    "label_path": str(Path(label_path).resolve()),
                    "prediction_band": band,
                    "total_pixels": int(valid.size),
                    "valid_pixels": count,
                    "excluded_pixels": int(valid.size - count),
                    "valid_label_pixels": int(np.count_nonzero(label_valid)),
                    "valid_probability_pixels": int(np.count_nonzero(prob_valid)),
                    "positive_pixels": positives,
                    "negative_pixels": count - positives,
                    "positive_fraction": positives / count,
                    "single_class_labels": positives in (0, count),
                    **metrics,
                }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", required=True, type=Path, help="Two-band GeoTIFF: flood, landslide probabilities.")
    parser.add_argument("--flood-label", type=Path, help="Independent single-band binary flood labels on the prediction grid.")
    parser.add_argument("--landslide-label", type=Path, help="Independent single-band binary landslide labels on the prediction grid.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Fixed decision threshold selected without heldout labels (default: 0.5).")
    parser.add_argument("--output", type=Path, help="Write strict JSON to this path; JSON is always printed to stdout.")
    args = parser.parse_args(argv)
    try:
        result = score_scene(
            args.prediction,
            flood_label_path=args.flood_label,
            landslide_label_path=args.landslide_label,
            threshold=args.threshold,
        )
        serialized = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized + "\n", encoding="utf-8")
    except (ValueError, OSError, RasterioIOError) as exc:
        parser.error(str(exc))
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
