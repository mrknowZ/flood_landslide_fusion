"""Evaluation metrics and validation runner for dual-head flood and landslide segmentation.

Computes thresholded binary segmentation metrics (IoU, F1, Precision, Recall, CSI),
threshold-free ranking/calibration metrics (PR-AUC, ROC-AUC, Brier Score), dual-head
aggregates, full-dataloader PyTorch evaluation, and a CLI trial runner.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml


def _to_numpy(array_like: Any) -> np.ndarray:
    """Convert a PyTorch tensor or array-like object into a NumPy array."""
    if isinstance(array_like, torch.Tensor):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


def _align_binary_arrays(
    preds: Any,
    targets: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and flatten predicted probabilities and binary targets to 1D float64."""
    preds_np = _to_numpy(preds)
    targets_np = _to_numpy(targets)

    if preds_np.shape != targets_np.shape:
        if (
            targets_np.ndim == preds_np.ndim - 1
            and preds_np.ndim >= 2
            and preds_np.shape[1] == 1
            and targets_np.shape == (preds_np.shape[0], *preds_np.shape[2:])
        ):
            preds_np = np.squeeze(preds_np, axis=1)
        elif (
            preds_np.ndim == targets_np.ndim - 1
            and targets_np.ndim >= 2
            and targets_np.shape[1] == 1
            and preds_np.shape == (targets_np.shape[0], *targets_np.shape[2:])
        ):
            targets_np = np.squeeze(targets_np, axis=1)
        else:
            raise ValueError(
                f"preds shape {preds_np.shape} does not match targets shape {targets_np.shape}."
            )

    y_prob = np.asarray(preds_np, dtype=np.float64).reshape(-1)
    y_true_raw = np.asarray(targets_np, dtype=np.float64).reshape(-1)

    if y_prob.size == 0:
        raise ValueError("preds and targets must be non-empty.")

    if not (np.all(np.isfinite(y_prob)) and np.all(np.isfinite(y_true_raw))):
        raise ValueError("preds and targets must contain only finite values.")

    return np.clip(y_prob, 0.0, 1.0), y_true_raw


def _nanmean_pair(first: float, second: float) -> float:
    """Average two floats while ignoring NaNs without emitting RuntimeWarnings."""
    finite_vals = [val for val in (first, second) if math.isfinite(val)]
    if not finite_vals:
        return float("nan")
    return float(sum(finite_vals) / len(finite_vals))


def compute_binary_metrics(
    preds: np.ndarray | torch.Tensor | Iterable[float],
    targets: np.ndarray | torch.Tensor | Iterable[int | float],
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> dict[str, float | int]:
    """Compute binary segmentation and calibration metrics for one hazard head.

    Edge-case conventions (consistent across ``iou`` and ``csi``):
    - When ``TP + FP + FN == 0`` (both predicted and target masks contain zero
      positive pixels), ``iou``, ``csi``, ``f1``, ``precision``, and ``recall``
      all evaluate to ``1.0`` (perfect negative agreement).
    - When ``TP + FP == 0`` with ``FN > 0``, ``precision`` is ``0.0``.
    - When ``TP + FN == 0`` with ``FP > 0``, ``recall`` is ``0.0``.
    - ``pr_auc`` returns ``0.0`` when targets have no positive pixels (avoiding
      sklearn warnings) and ``1.0`` when all target pixels are positive.
    - ``roc_auc`` returns ``float("nan")`` cleanly when targets contain fewer than
      two distinct classes.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` (1D or N-D tensor/array).
        targets: Binary ``{0, 1}`` target masks matching ``preds`` shape.
        threshold: Probability cutoff in ``[0, 1]`` for hard binary masks.
        eps: Non-negative denominator safety lower bound for division checks.

    Returns:
        Dictionary with JSON-serializable ``float``/``int`` metric entries:
        ``iou``, ``f1``, ``precision``, ``recall``, ``csi``, ``pr_auc``,
        ``roc_auc``, ``brier_score``, ``tp``, ``fp``, ``tn``, ``fn``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}.")
    if eps < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps}.")

    y_prob, y_true_raw = _align_binary_arrays(preds, targets)
    pred_pos_mask = y_prob >= float(threshold)
    true_pos_mask = y_true_raw > 0.5
    y_true = true_pos_mask.astype(np.int64)

    tp = int(np.count_nonzero(pred_pos_mask & true_pos_mask))
    fp = int(np.count_nonzero(pred_pos_mask & ~true_pos_mask))
    fn = int(np.count_nonzero(~pred_pos_mask & true_pos_mask))
    tn = int(y_prob.size - tp - fp - fn)

    union = tp + fp + fn
    pred_pos = tp + fp
    true_pos = tp + fn
    f1_denom = 2 * tp + fp + fn

    if union == 0:
        iou = 1.0
        csi = 1.0
        f1 = 1.0
        precision = 1.0
        recall = 1.0
    else:
        iou = float(tp / max(float(union), eps))
        csi = iou
        f1 = float((2.0 * tp) / max(float(f1_denom), eps))
        precision = float(tp / max(float(pred_pos), eps)) if pred_pos > 0 else 0.0
        recall = float(tp / max(float(true_pos), eps)) if true_pos > 0 else 0.0

    if true_pos == 0:
        pr_auc = 0.0
        roc_auc = float("nan")
    elif true_pos == y_true.size:
        pr_auc = 1.0
        roc_auc = float("nan")
    else:
        pr_auc = float(average_precision_score(y_true, y_prob))
        roc_auc = float(roc_auc_score(y_true, y_prob))

    brier_score = float(np.mean((y_prob - y_true.astype(np.float64)) ** 2))

    return {
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "csi": csi,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier_score,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_dual_head_metrics(
    pred_flood: np.ndarray | torch.Tensor,
    pred_landslide: np.ndarray | torch.Tensor,
    target_flood: np.ndarray | torch.Tensor,
    target_landslide: np.ndarray | torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute per-head metrics and dual-head means for flood and landslide heads."""
    flood_metrics = compute_binary_metrics(
        pred_flood, target_flood, threshold=threshold, eps=eps
    )
    landslide_metrics = compute_binary_metrics(
        pred_landslide, target_landslide, threshold=threshold, eps=eps
    )

    return {
        "flood": flood_metrics,
        "landslide": landslide_metrics,
        "mean_iou": float(0.5 * (flood_metrics["iou"] + landslide_metrics["iou"])),
        "mean_f1": float(0.5 * (flood_metrics["f1"] + landslide_metrics["f1"])),
        "mean_csi": float(0.5 * (flood_metrics["csi"] + landslide_metrics["csi"])),
        "mean_brier_score": float(
            0.5 * (flood_metrics["brier_score"] + landslide_metrics["brier_score"])
        ),
        "mean_pr_auc": float(
            0.5 * (flood_metrics["pr_auc"] + landslide_metrics["pr_auc"])
        ),
        "mean_roc_auc": _nanmean_pair(
            float(flood_metrics["roc_auc"]),
            float(landslide_metrics["roc_auc"]),
        ),
    }


def _unpack_eval_batch(
    batch: Any,
) -> tuple[str, tuple[Any, ...], torch.Tensor, torch.Tensor]:
    """Unpack a tuple/list or mapping batch for standard or cached forward evaluation."""
    if isinstance(batch, Mapping):
        if "y_flood" not in batch or "y_landslide" not in batch:
            raise ValueError(
                "Mapping batch for evaluation must include 'y_flood' and 'y_landslide'."
            )
        y_flood = batch["y_flood"]
        y_landslide = batch["y_landslide"]
        if "dino_embeddings" in batch:
            return (
                "cached",
                (
                    batch["dino_embeddings"],
                    batch["x_hydro"],
                    batch.get("x_spatial"),
                ),
                y_flood,
                y_landslide,
            )
        return (
            "standard",
            (batch["x_terrain"], batch["x_sar"], batch["x_hydro"]),
            y_flood,
            y_landslide,
        )

    if isinstance(batch, (tuple, list)) and len(batch) == 5:
        x_terrain, x_sar, x_hydro, y_flood, y_landslide = batch
        return "standard", (x_terrain, x_sar, x_hydro), y_flood, y_landslide

    raise ValueError(
        "Evaluation batch must be a 5-tuple (x_terrain, x_sar, x_hydro, y_flood, y_landslide) "
        "or a mapping containing target masks."
    )


def evaluate_model(
    model: nn.Module,
    dataloader: Iterable[Any],
    criterion: nn.Module | None = None,
    device: str | torch.device | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a dual-head segmentation model over a full DataLoader.

    Runs ``model.eval()`` inside ``torch.no_grad()``, accumulates predictions and
    targets across all batches so global IoU, F1, CSI, PR-AUC, ROC-AUC, and Brier
    score are exact over the full dataset, and optionally computes sample-weighted
    criterion loss.
    """
    if device is not None:
        target_device = torch.device(device)
    else:
        first_param = next(model.parameters(), None)
        target_device = (
            first_param.device if first_param is not None else torch.device("cpu")
        )

    model.eval()

    all_pred_flood: list[np.ndarray] = []
    all_pred_landslide: list[np.ndarray] = []
    all_target_flood: list[np.ndarray] = []
    all_target_landslide: list[np.ndarray] = []

    total_loss_sum = 0.0
    flood_loss_sum = 0.0
    landslide_loss_sum = 0.0
    has_loss_components = False
    total_samples = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            mode, inputs, y_flood, y_landslide = _unpack_eval_batch(batch)
            y_flood_dev = torch.as_tensor(y_flood, device=target_device, dtype=torch.float32)
            y_landslide_dev = torch.as_tensor(
                y_landslide, device=target_device, dtype=torch.float32
            )

            if mode == "cached":
                dino_emb, x_hydro, x_spatial = inputs
                dino_emb_dev = torch.as_tensor(
                    dino_emb, device=target_device, dtype=torch.float32
                )
                x_hydro_dev = torch.as_tensor(
                    x_hydro, device=target_device, dtype=torch.float32
                )
                x_spatial_dev = (
                    torch.as_tensor(x_spatial, device=target_device, dtype=torch.float32)
                    if x_spatial is not None
                    else None
                )
                pred_flood, pred_landslide = model.forward_cached(
                    dino_emb_dev, x_hydro_dev, x_spatial=x_spatial_dev
                )
            else:
                x_terrain, x_sar, x_hydro = inputs
                x_terrain_dev = torch.as_tensor(
                    x_terrain, device=target_device, dtype=torch.float32
                )
                x_sar_dev = torch.as_tensor(
                    x_sar, device=target_device, dtype=torch.float32
                )
                x_hydro_dev = torch.as_tensor(
                    x_hydro, device=target_device, dtype=torch.float32
                )
                pred_flood, pred_landslide = model(x_terrain_dev, x_sar_dev, x_hydro_dev)

            batch_size = int(pred_flood.shape[0])
            total_samples += batch_size
            num_batches += 1

            if criterion is not None:
                loss_out = criterion(
                    pred_flood, pred_landslide, y_flood_dev, y_landslide_dev
                )
                if isinstance(loss_out, (tuple, list)) and len(loss_out) == 3:
                    batch_total, batch_f, batch_l = loss_out
                    has_loss_components = True
                    flood_loss_sum += float(batch_f.item()) * batch_size
                    landslide_loss_sum += float(batch_l.item()) * batch_size
                elif isinstance(loss_out, (tuple, list)):
                    batch_total = loss_out[0]
                else:
                    batch_total = loss_out
                total_loss_sum += float(batch_total.item()) * batch_size

            # Align shapes before flattening so per-batch shape errors surface immediately.
            pf_np = pred_flood.detach().cpu().numpy()
            pl_np = pred_landslide.detach().cpu().numpy()
            tf_np = y_flood_dev.detach().cpu().numpy()
            tl_np = y_landslide_dev.detach().cpu().numpy()

            pf_flat, tf_flat = _align_binary_arrays(pf_np, tf_np)
            pl_flat, tl_flat = _align_binary_arrays(pl_np, tl_np)

            all_pred_flood.append(pf_flat.astype(np.float32, copy=False))
            all_pred_landslide.append(pl_flat.astype(np.float32, copy=False))
            all_target_flood.append(tf_flat.astype(np.uint8, copy=False))
            all_target_landslide.append(tl_flat.astype(np.uint8, copy=False))

    if num_batches == 0 or total_samples == 0:
        raise ValueError("dataloader yielded no batches.")

    results = compute_dual_head_metrics(
        pred_flood=np.concatenate(all_pred_flood, axis=0),
        pred_landslide=np.concatenate(all_pred_landslide, axis=0),
        target_flood=np.concatenate(all_target_flood, axis=0),
        target_landslide=np.concatenate(all_target_landslide, axis=0),
        threshold=threshold,
    )
    results["num_samples"] = total_samples
    results["num_batches"] = num_batches

    if criterion is not None:
        results["loss"] = float(total_loss_sum / total_samples)
        if has_loss_components:
            results["loss_flood"] = float(flood_loss_sum / total_samples)
            results["loss_landslide"] = float(landslide_loss_sum / total_samples)

    return results


def _load_config_dict(config_path: str | Path | None) -> dict[str, Any]:
    """Load YAML configuration when available, otherwise return empty defaults."""
    if config_path is None:
        default_path = Path("configs/config.yaml")
        if not default_path.exists():
            default_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
        if not default_path.exists():
            return {}
        config_path = default_path

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return dict(loaded or {})


def _load_checkpoint_into_model(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> None:
    """Load either wrapped training checkpoints or raw state_dict files."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, Mapping) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, Mapping) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict)


def _build_synthetic_trial_dataloader(
    num_samples: int = 4,
    batch_size: int = 2,
    in_terrain: int = 6,
    in_sar: int = 5,
    in_hydro: int = 5,
    patch_size: int = 224,
    seed: int = 42,
) -> DataLoader:
    """Create a deterministic synthetic multi-modal DataLoader for trial evaluation."""
    rng = np.random.default_rng(seed)
    x_terrain = torch.from_numpy(
        rng.standard_normal((num_samples, in_terrain, patch_size, patch_size), dtype=np.float32)
    )
    x_sar = torch.from_numpy(
        rng.standard_normal((num_samples, in_sar, patch_size, patch_size), dtype=np.float32)
    )
    x_hydro = torch.from_numpy(
        rng.standard_normal((num_samples, in_hydro, patch_size, patch_size), dtype=np.float32)
    )

    yy, xx = np.meshgrid(
        np.arange(patch_size),
        np.arange(patch_size),
        indexing="ij",
    )
    flood_base = ((yy >= patch_size // 3) & (yy < (2 * patch_size) // 3)).astype(np.float32)
    landslide_base = (
        ((xx - patch_size // 2) ** 2 + (yy - patch_size // 2) ** 2)
        <= (patch_size // 4) ** 2
    ).astype(np.float32)

    y_flood = np.repeat(flood_base[None, None, :, :], num_samples, axis=0)
    y_landslide = np.repeat(landslide_base[None, None, :, :], num_samples, axis=0)

    dataset = TensorDataset(
        x_terrain,
        x_sar,
        x_hydro,
        torch.from_numpy(y_flood),
        torch.from_numpy(y_landslide),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def _build_manifest_dataloader(
    manifest_path: str | Path,
    config: Mapping[str, Any],
    batch_size: int,
) -> DataLoader:
    """Build an evaluation DataLoader from a JSON list of aligned scene records."""
    from src.data.dataset import FloodLandslideDataset

    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        scenes = json.load(handle)

    spatial_cfg = config.get("spatial", {})
    dataset = FloodLandslideDataset(
        scenes=scenes,
        patch_size=int(spatial_cfg.get("patch_size", 224)),
        stride=int(spatial_cfg.get("stride", 112)),
        stratified_oversample=False,
        augment=False,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate dual-head DINOv2 flood & landslide fusion models."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (defaults to configs/config.yaml if present).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional model checkpoint path (.pt).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional JSON scene manifest for real GeoTIFF evaluation.",
    )
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Run end-to-end synthetic trial evaluation with pretrained_dino=False.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4,
        help="Number of synthetic samples when running --trial.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for binary metrics.",
    )
    parser.add_argument(
        "--pretrained-dino",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to load pretrained DINOv2 weights (default: False for offline safety).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device string (e.g. 'cpu' or 'cuda').",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write evaluation metrics JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point for model evaluation and synthetic trial verification."""
    args = _parse_args(argv)
    config = _load_config_dict(args.config)

    from src.models.fusion_net import DINOv2MultiModalFusionNet
    from src.training.losses import DualHeadMultiHazardLoss

    run_trial = bool(args.trial or args.manifest is None)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    pretrained = False if args.trial else bool(args.pretrained_dino)
    model = DINOv2MultiModalFusionNet.from_config(
        config,
        pretrained_dino=pretrained,
        backbone_source="timm",
    ).to(device)

    if args.checkpoint is not None:
        _load_checkpoint_into_model(model, args.checkpoint, device=device)

    if args.manifest is not None and not args.trial:
        dataloader = _build_manifest_dataloader(
            manifest_path=args.manifest,
            config=config,
            batch_size=args.batch_size,
        )
    else:
        dataloader = _build_synthetic_trial_dataloader(
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            in_terrain=model.in_terrain,
            in_sar=model.in_sar,
            in_hydro=model.in_hydro,
            patch_size=model.patch_size,
        )

    criterion = DualHeadMultiHazardLoss(return_components=True)
    metrics = evaluate_model(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        threshold=args.threshold,
    )
    metrics["mode"] = "trial" if run_trial else "manifest"

    formatted = json.dumps(metrics, indent=2)
    print(formatted)

    if args.output_json is not None:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted + "\n", encoding="utf-8")

    return metrics


if __name__ == "__main__":
    main()
