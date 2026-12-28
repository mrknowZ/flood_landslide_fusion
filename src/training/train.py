"""Training, ablation, AMP, cached-embedding, and checkpointing pipeline.

Trains :class:`~src.models.fusion_net.DINOv2MultiModalFusionNet` across controlled
multi-modal ablation experiments (``full_fusion``, ``sar_terrain``,
``terrain_only``) using AdamW over trainable parameters only, CosineAnnealingLR,
gradient norm clipping, CUDA-guarded AMP, DualHeadMultiHazardLoss, and
validation metrics from :mod:`src.evaluation.metrics`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.transform import from_origin
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import FloodLandslideDataset, SceneRecord
from src.data.preprocess_align import CHANNEL_NAMES
from src.evaluation.metrics import compute_dual_head_metrics
from src.models.fusion_net import CachedEmbeddingDataset, DINOv2MultiModalFusionNet
from src.training.losses import DualHeadMultiHazardLoss


VALID_EXPERIMENTS: tuple[str, ...] = ("full_fusion", "sar_terrain", "terrain_only")

DEFAULT_TRAINING_CONFIG: dict[str, Any] = {
    "project": {
        "name": "Northern_Pakistan_Flood_Landslide_Fusion",
        "version": "1.0.0",
    },
    "spatial": {
        "target_epsg": "EPSG:32643",
        "resolution_m": 30,
        "patch_size": 224,
        "stride": 112,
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
    "training": {
        "batch_size": 8,
        "num_workers": 4,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "epochs": 50,
        "mixed_precision": True,
        "checkpoint_dir": "./checkpoints",
    },
}


def validate_experiment(experiment: str) -> str:
    """Normalize and validate an ablation experiment identifier."""
    normalized = str(experiment).strip().lower()
    if normalized not in VALID_EXPERIMENTS:
        raise ValueError(
            f"Unsupported experiment '{experiment}'. Expected one of {VALID_EXPERIMENTS}."
        )
    return normalized


def _deep_merge_dicts(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mapping overrides into a copy of base."""
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_training_config(
    config: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Load configuration from a mapping, YAML path, or repository default."""
    if config is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
        if default_path.exists():
            with default_path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            return _deep_merge_dicts(DEFAULT_TRAINING_CONFIG, loaded)
        return deepcopy(DEFAULT_TRAINING_CONFIG)

    if isinstance(config, Mapping):
        return _deep_merge_dicts(DEFAULT_TRAINING_CONFIG, config)

    cfg_path = Path(config)
    if not cfg_path.exists():
        repo_relative = Path(__file__).resolve().parents[2] / cfg_path
        if repo_relative.exists():
            cfg_path = repo_relative
        else:
            raise FileNotFoundError(f"Configuration file not found: {config}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(loaded).__name__}.")
    return _deep_merge_dicts(DEFAULT_TRAINING_CONFIG, loaded)


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve explicit device or pick CUDA when available, otherwise CPU."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_builtin(obj: Any, *, allow_nonfinite: bool = True) -> Any:
    """Recursively convert tensors, NumPy scalars, and Paths into plain Python types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return _to_builtin(obj.item(), allow_nonfinite=allow_nonfinite)
        return [_to_builtin(x, allow_nonfinite=allow_nonfinite) for x in obj.tolist()]
    if isinstance(obj, np.generic):
        return _to_builtin(obj.item(), allow_nonfinite=allow_nonfinite)
    if isinstance(obj, np.ndarray):
        return [_to_builtin(x, allow_nonfinite=allow_nonfinite) for x in obj.tolist()]
    if isinstance(obj, float):
        if not allow_nonfinite and not math.isfinite(obj):
            return None
        return float(obj)
    if isinstance(obj, (int, bool, str)) or obj is None:
        return obj
    if isinstance(obj, Mapping):
        return {
            str(k): _to_builtin(v, allow_nonfinite=allow_nonfinite)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v, allow_nonfinite=allow_nonfinite) for v in obj]
    return str(obj)


def apply_experiment_ablation(
    x_terrain: torch.Tensor,
    x_sar: torch.Tensor,
    x_hydro: torch.Tensor,
    experiment: str = "full_fusion",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-mask sensor modalities according to the selected ablation experiment.

    - ``"full_fusion"``: retains ``x_terrain``, ``x_sar``, and ``x_hydro``.
    - ``"sar_terrain"``: zeros ``x_hydro`` while keeping ``x_terrain`` and ``x_sar``.
    - ``"terrain_only"``: zeros both ``x_sar`` and ``x_hydro``, keeping ``x_terrain``.
    """
    exp = validate_experiment(experiment)
    if exp == "full_fusion":
        return x_terrain, x_sar, x_hydro
    if exp == "sar_terrain":
        return x_terrain, x_sar, torch.zeros_like(x_hydro)
    return x_terrain, torch.zeros_like(x_sar), torch.zeros_like(x_hydro)


def _apply_cached_experiment_ablation(
    x_hydro: torch.Tensor,
    x_spatial: torch.Tensor | None,
    experiment: str,
    in_terrain: int = 6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply experiment masking to cached ``x_hydro`` and optional ``x_spatial`` tensors."""
    exp = validate_experiment(experiment)
    if exp == "full_fusion":
        return x_hydro, x_spatial

    masked_hydro = torch.zeros_like(x_hydro)
    if exp == "terrain_only" and x_spatial is not None:
        masked_spatial = x_spatial.clone()
        masked_spatial[:, in_terrain:] = 0.0
        return masked_hydro, masked_spatial
    return masked_hydro, x_spatial


def _unpack_training_batch(
    batch: Any,
    *,
    use_cached_embeddings: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Normalize standard or cached batches and move tensors onto ``device``."""
    non_blocking = device.type == "cuda"

    if isinstance(batch, Mapping) and "dino_embeddings" in batch:
        if "y_flood" not in batch or "y_landslide" not in batch:
            raise ValueError(
                "Cached embedding batch must include 'y_flood' and 'y_landslide'."
            )
        x_spatial = batch.get("x_spatial")
        return {
            "is_cached": True,
            "dino_embeddings": batch["dino_embeddings"].to(
                device=device, dtype=torch.float32, non_blocking=non_blocking
            ),
            "x_hydro": batch["x_hydro"].to(
                device=device, dtype=torch.float32, non_blocking=non_blocking
            ),
            "x_spatial": (
                x_spatial.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                if x_spatial is not None
                else None
            ),
            "y_flood": batch["y_flood"].to(
                device=device, dtype=torch.float32, non_blocking=non_blocking
            ),
            "y_landslide": batch["y_landslide"].to(
                device=device, dtype=torch.float32, non_blocking=non_blocking
            ),
        }

    if use_cached_embeddings:
        raise ValueError(
            "use_cached_embeddings=True requires mapping batches containing 'dino_embeddings'."
        )

    if isinstance(batch, Mapping):
        x_terrain = batch["x_terrain"]
        x_sar = batch["x_sar"]
        x_hydro = batch["x_hydro"]
        y_flood = batch["y_flood"]
        y_landslide = batch["y_landslide"]
    elif isinstance(batch, (tuple, list)) and len(batch) == 5:
        x_terrain, x_sar, x_hydro, y_flood, y_landslide = batch
    else:
        raise ValueError(
            "Expected batch as a 5-tuple (x_terrain, x_sar, x_hydro, y_flood, y_landslide) "
            "or a dict with matching keys."
        )

    return {
        "is_cached": False,
        "x_terrain": x_terrain.to(device=device, dtype=torch.float32, non_blocking=non_blocking),
        "x_sar": x_sar.to(device=device, dtype=torch.float32, non_blocking=non_blocking),
        "x_hydro": x_hydro.to(device=device, dtype=torch.float32, non_blocking=non_blocking),
        "y_flood": y_flood.to(device=device, dtype=torch.float32, non_blocking=non_blocking),
        "y_landslide": y_landslide.to(
            device=device, dtype=torch.float32, non_blocking=non_blocking
        ),
    }


def _unpack_criterion_output(
    loss_output: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, float, float]:
    """Normalize DualHeadMultiHazardLoss outputs with or without component terms."""
    if isinstance(loss_output, tuple):
        if len(loss_output) >= 3:
            total, loss_flood, loss_landslide = loss_output[0], loss_output[1], loss_output[2]
            return total, float(loss_flood.detach().item()), float(loss_landslide.detach().item())
        total = loss_output[0]
        val = float(total.detach().item())
        return total, val, val
    val = float(loss_output.detach().item())
    return loss_output, val, val


def _forward_batch(
    model: nn.Module,
    unpacked: Mapping[str, Any],
    *,
    experiment: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch forward pass for either raw multimodal inputs or cached DINOv2 features."""
    if unpacked["is_cached"]:
        in_terrain = int(getattr(model, "in_terrain", 6))
        x_hydro, x_spatial = _apply_cached_experiment_ablation(
            unpacked["x_hydro"],
            unpacked["x_spatial"],
            experiment=experiment,
            in_terrain=in_terrain,
        )
        return model.forward_cached(
            unpacked["dino_embeddings"],
            x_hydro,
            x_spatial=x_spatial,
        )

    x_terrain, x_sar, x_hydro = apply_experiment_ablation(
        unpacked["x_terrain"],
        unpacked["x_sar"],
        unpacked["x_hydro"],
        experiment=experiment,
    )
    return model(x_terrain, x_sar, x_hydro)


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device | str = "cpu",
    experiment: str = "full_fusion",
    scaler: torch.amp.GradScaler | None = None,
    mixed_precision: bool = False,
    grad_clip_norm: float = 1.0,
    gradient_accumulation_steps: int = 1,
    use_cached_embeddings: bool = False,
) -> dict[str, float]:
    """Run one training epoch over trainable parameters with CUDA-guarded AMP, clipping, and gradient accumulation.

    ``gradient_accumulation_steps`` > 1 accumulates gradients over multiple batches before an optimizer step,
    enabling effective batch sizes larger than GPU memory permits.
    """
    exp = validate_experiment(experiment)
    resolved_device = resolve_device(device)
    use_amp = bool(mixed_precision and resolved_device.type == "cuda")
    active_scaler = (
        scaler
        if scaler is not None
        else torch.amp.GradScaler("cuda", enabled=use_amp)
    )

    model.train(True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters (requires_grad=True).")

    total_loss_sum = 0.0
    flood_loss_sum = 0.0
    landslide_loss_sum = 0.0
    sample_count = 0

    # Accumulation state
    optimizer.zero_grad(set_to_none=True)
    accumulation_steps = max(1, int(gradient_accumulation_steps))

    for step, raw_batch in enumerate(dataloader):
        batch = _unpack_training_batch(
            raw_batch,
            use_cached_embeddings=use_cached_embeddings,
            device=resolved_device,
        )
        y_flood = batch["y_flood"]
        y_landslide = batch["y_landslide"]
        assert y_flood is not None and y_landslide is not None
        batch_size = int(y_flood.shape[0])

        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_flood, pred_landslide = _forward_batch(model, batch, experiment=exp)
            loss_out = criterion(pred_flood, pred_landslide, y_flood, y_landslide)
            total_loss, loss_flood_val, loss_landslide_val = _unpack_criterion_output(loss_out)

        # Scale loss for AMP and accumulate
        active_scaler.scale(total_loss / accumulation_steps).backward()

        # Step optimizer every accumulation_steps batches
        if (step + 1) % accumulation_steps == 0:
            if grad_clip_norm is not None and grad_clip_norm > 0.0:
                active_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(grad_clip_norm))
            active_scaler.step(optimizer)
            active_scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss_sum += float(total_loss.detach().item()) * batch_size
        flood_loss_sum += loss_flood_val * batch_size
        landslide_loss_sum += loss_landslide_val * batch_size
        sample_count += batch_size

    if sample_count == 0:
        raise ValueError("Training dataloader yielded zero batches.")

    # Note: if total steps not evenly divisible by accumulation_steps, remaining gradients are discarded
    # (or one could add a final step here; kept simple for this iteration)

    return {
        "loss": total_loss_sum / sample_count,
        "flood_loss": flood_loss_sum / sample_count,
        "landslide_loss": landslide_loss_sum / sample_count,
    }


def validate_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Any],
    criterion: nn.Module,
    device: torch.device | str = "cpu",
    experiment: str = "full_fusion",
    mixed_precision: bool = False,
    threshold: float = 0.5,
    use_cached_embeddings: bool = False,
) -> dict[str, Any]:
    """Evaluate one validation epoch and compute dual-head segmentation metrics."""
    exp = validate_experiment(experiment)
    resolved_device = resolve_device(device)
    use_amp = bool(mixed_precision and resolved_device.type == "cuda")

    model.eval()
    total_loss_sum = 0.0
    flood_loss_sum = 0.0
    landslide_loss_sum = 0.0
    sample_count = 0

    pred_flood_batches: list[torch.Tensor] = []
    pred_landslide_batches: list[torch.Tensor] = []
    target_flood_batches: list[torch.Tensor] = []
    target_landslide_batches: list[torch.Tensor] = []

    with torch.no_grad():
        for raw_batch in dataloader:
            batch = _unpack_training_batch(
                raw_batch,
                use_cached_embeddings=use_cached_embeddings,
                device=resolved_device,
            )
            y_flood = batch["y_flood"]
            y_landslide = batch["y_landslide"]
            assert y_flood is not None and y_landslide is not None
            batch_size = int(y_flood.shape[0])

            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_flood, pred_landslide = _forward_batch(model, batch, experiment=exp)
                loss_out = criterion(pred_flood, pred_landslide, y_flood, y_landslide)
                total_loss, loss_flood_val, loss_landslide_val = _unpack_criterion_output(loss_out)

            total_loss_sum += float(total_loss.detach().item()) * batch_size
            flood_loss_sum += loss_flood_val * batch_size
            landslide_loss_sum += loss_landslide_val * batch_size
            sample_count += batch_size

            pred_flood_batches.append(pred_flood.detach().float().cpu())
            pred_landslide_batches.append(pred_landslide.detach().float().cpu())
            target_flood_batches.append(y_flood.detach().float().cpu())
            target_landslide_batches.append(y_landslide.detach().float().cpu())

    if sample_count == 0:
        raise ValueError("Validation dataloader yielded zero batches.")

    dual_metrics = compute_dual_head_metrics(
        torch.cat(pred_flood_batches, dim=0),
        torch.cat(pred_landslide_batches, dim=0),
        torch.cat(target_flood_batches, dim=0),
        torch.cat(target_landslide_batches, dim=0),
        threshold=threshold,
    )

    return {
        "loss": total_loss_sum / sample_count,
        "flood_loss": flood_loss_sum / sample_count,
        "landslide_loss": landslide_loss_sum / sample_count,
        "metrics": _to_builtin(dual_metrics, allow_nonfinite=True),
    }


def _loader_has_cached_embeddings(loader: Iterable[Any]) -> bool:
    """Detect without exhausting generators whether a loader yields cached embeddings."""
    ds = getattr(loader, "dataset", None)
    if isinstance(ds, CachedEmbeddingDataset):
        return True
    if ds is not None:
        try:
            if len(ds) > 0:
                sample = ds[0]
                if isinstance(sample, Mapping) and "dino_embeddings" in sample:
                    return True
        except Exception:
            pass
    if isinstance(loader, (list, tuple)) and len(loader) > 0:
        first = loader[0]
        if isinstance(first, Mapping) and "dino_embeddings" in first:
            return True
    return False


def _ablated_batch_stream(
    dataloader: Iterable[Any],
    experiment: str,
) -> Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield experiment-masked 5-tuples from a standard dataloader for DINOv2 caching."""
    for raw_batch in dataloader:
        if isinstance(raw_batch, Mapping):
            x_t = raw_batch["x_terrain"]
            x_s = raw_batch["x_sar"]
            x_h = raw_batch["x_hydro"]
            y_f = raw_batch["y_flood"]
            y_l = raw_batch["y_landslide"]
        elif isinstance(raw_batch, (tuple, list)) and len(raw_batch) == 5:
            x_t, x_s, x_h, y_f, y_l = raw_batch
        else:
            raise ValueError(
                "Cannot cache embeddings from batch without 5-tuple or terrain/SAR/hydro mapping."
            )
        m_t, m_s, m_h = apply_experiment_ablation(x_t, x_s, x_h, experiment=experiment)
        yield m_t, m_s, m_h, y_f, y_l


def _prepare_cached_dataloader(
    model: DINOv2MultiModalFusionNet,
    dataloader: Iterable[Any],
    cache_split_dir: Path,
    *,
    experiment: str,
    device: torch.device,
    batch_size: int,
    shuffle: bool,
    include_spatial: bool = True,
    prefix: str = "sample",
) -> DataLoader:
    """Pre-extract frozen DINOv2 embeddings to disk and wrap them in a DataLoader."""
    if _loader_has_cached_embeddings(dataloader):
        if isinstance(dataloader, DataLoader):
            return dataloader
        return DataLoader(list(dataloader), batch_size=1, shuffle=False)

    cache_split_dir.mkdir(parents=True, exist_ok=True)
    for stale_file in list(cache_split_dir.glob("*.pt")) + list(cache_split_dir.glob("*.npz")):
        stale_file.unlink()

    model.cache_dino_embeddings(
        _ablated_batch_stream(dataloader, experiment=experiment),
        cache_dir=cache_split_dir,
        file_format="pt",
        include_spatial=include_spatial,
        device=device,
        prefix=prefix,
    )
    cached_dataset = CachedEmbeddingDataset(cache_split_dir)
    inferred_bs = getattr(dataloader, "batch_size", None) or batch_size
    return DataLoader(
        cached_dataset,
        batch_size=max(1, int(inferred_bs)),
        shuffle=shuffle,
        num_workers=0,
    )


def build_dataloaders_from_scenes(
    train_scenes: Sequence[SceneRecord | Mapping[str, Any]],
    val_scenes: Sequence[SceneRecord | Mapping[str, Any]] | None = None,
    *,
    patch_size: int = 224,
    stride: int = 112,
    batch_size: int = 8,
    num_workers: int = 0,
    stratified_oversample: bool = True,
    # Image gamma and geometric transforms can corrupt signed values and aspect.
    augment_train: bool = False,
    channel_means: Sequence[float] | np.ndarray | None = None,
    channel_stds: Sequence[float] | np.ndarray | None = None,
) -> tuple[DataLoader, DataLoader | None]:
    """Build PyTorch train and optional validation DataLoaders from scene records."""
    train_dataset = FloodLandslideDataset(
        scenes=list(train_scenes),
        patch_size=patch_size,
        stride=stride,
        stratified_oversample=stratified_oversample,
        augment=augment_train,
        channel_means=channel_means,
        channel_stds=channel_stds,
    )
    if stratified_oversample:
        sampler = train_dataset.create_weighted_sampler()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )

    val_loader: DataLoader | None = None
    if val_scenes:
        val_dataset = FloodLandslideDataset(
            scenes=list(val_scenes),
            patch_size=patch_size,
            stride=stride,
            stratified_oversample=False,
            augment=False,
            channel_means=channel_means,
            channel_stds=channel_stds,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

    return train_loader, val_loader


def _build_checkpoint_payload(
    *,
    epoch: int,
    experiment: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    val_loss: float,
    val_metrics: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct standardized checkpoint payload dictionary."""
    return {
        "epoch": int(epoch),
        "experiment": str(experiment),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "val_loss": float(val_loss),
        "val_metrics": _to_builtin(val_metrics, allow_nonfinite=True),
        "config": _to_builtin(config, allow_nonfinite=True),
    }


def run_training(
    config: Mapping[str, Any] | str | Path | None = None,
    train_loader: DataLoader | Iterable[Any] | None = None,
    val_loader: DataLoader | Iterable[Any] | None = None,
    model: nn.Module | None = None,
    experiment: str = "full_fusion",
    checkpoint_dir: str | Path | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    mixed_precision: bool | None = None,
    grad_clip_norm: float = 1.0,
    device: torch.device | str | None = None,
    pretrained_dino: bool = True,
    backbone_source: str = "timm",
    use_cached_embeddings: bool = False,
    cache_dir: str | Path | None = None,
    include_spatial_in_cache: bool = True,
    criterion: nn.Module | None = None,
    threshold: float = 0.5,
    train_scenes: Sequence[SceneRecord | Mapping[str, Any]] | None = None,
    val_scenes: Sequence[SceneRecord | Mapping[str, Any]] | None = None,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Run full training loop with CosineAnnealingLR, validation, and checkpointing."""
    exp = validate_experiment(experiment)
    cfg = load_training_config(config)
    spatial_cfg = cfg.get("spatial", {})
    training_cfg = cfg.get("training", {})

    eff_epochs = int(epochs if epochs is not None else training_cfg.get("epochs", 50))
    if eff_epochs <= 0:
        raise ValueError(f"epochs must be positive, got {eff_epochs}.")

    eff_batch_size = int(
        batch_size if batch_size is not None else training_cfg.get("batch_size", 8)
    )
    eff_lr = float(
        learning_rate
        if learning_rate is not None
        else training_cfg.get("learning_rate", 3e-4)
    )
    eff_wd = float(
        weight_decay
        if weight_decay is not None
        else training_cfg.get("weight_decay", 1e-4)
    )
    eff_mp = bool(
        mixed_precision
        if mixed_precision is not None
        else training_cfg.get("mixed_precision", True)
    )

    ckpt_dir = Path(
        checkpoint_dir
        if checkpoint_dir is not None
        else Path(training_cfg.get("checkpoint_dir", "./checkpoints")) / exp
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = resolve_device(device)
    use_amp = bool(eff_mp and resolved_device.type == "cuda")

    if model is None:
        model = DINOv2MultiModalFusionNet.from_config(
            cfg,
            pretrained_dino=pretrained_dino,
            backbone_source=backbone_source,
        )
    model = model.to(resolved_device)

    if train_loader is None:
        if not train_scenes:
            raise ValueError("Either train_loader or train_scenes must be provided.")
        train_loader, built_val_loader = build_dataloaders_from_scenes(
            train_scenes=train_scenes,
            val_scenes=val_scenes,
            patch_size=int(spatial_cfg.get("patch_size", 224)),
            stride=int(spatial_cfg.get("stride", 112)),
            batch_size=eff_batch_size,
            num_workers=int(num_workers),
        )
        if val_loader is None:
            val_loader = built_val_loader

    if val_loader is None and val_scenes:
        _, val_loader = build_dataloaders_from_scenes(
            train_scenes=val_scenes,
            val_scenes=val_scenes,
            patch_size=int(spatial_cfg.get("patch_size", 224)),
            stride=int(spatial_cfg.get("stride", 112)),
            batch_size=eff_batch_size,
            num_workers=int(num_workers),
            stratified_oversample=False,
            augment_train=False,
        )

    effective_val_loader = val_loader if val_loader is not None else train_loader

    if use_cached_embeddings:
        cache_root = Path(cache_dir) if cache_dir is not None else ckpt_dir / "dino_cache"
        if not isinstance(model, DINOv2MultiModalFusionNet) and not hasattr(
            model, "cache_dino_embeddings"
        ):
            raise TypeError(
                "use_cached_embeddings=True requires a model providing cache_dino_embeddings and forward_cached."
            )
        train_loader = _prepare_cached_dataloader(
            model,  # type: ignore[arg-type]
            train_loader,
            cache_root / exp / "train",
            experiment=exp,
            device=resolved_device,
            batch_size=eff_batch_size,
            shuffle=True,
            include_spatial=include_spatial_in_cache,
            prefix="train",
        )
        if val_loader is not None:
            effective_val_loader = _prepare_cached_dataloader(
                model,  # type: ignore[arg-type]
                val_loader,
                cache_root / exp / "val",
                experiment=exp,
                device=resolved_device,
                batch_size=eff_batch_size,
                shuffle=False,
                include_spatial=include_spatial_in_cache,
                prefix="val",
            )
        else:
            effective_val_loader = train_loader

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters (requires_grad=True).")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=eff_lr,
        weight_decay=eff_wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=eff_epochs,
        eta_min=1e-6,
    )
    active_criterion = criterion if criterion is not None else DualHeadMultiHazardLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_ckpt_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_model.pt"
    history_path = ckpt_dir / "training_history.json"

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    for epoch_idx in range(1, eff_epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_stats = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=active_criterion,
            device=resolved_device,
            experiment=exp,
            scaler=scaler,
            mixed_precision=use_amp,
            grad_clip_norm=grad_clip_norm,
            use_cached_embeddings=use_cached_embeddings,
        )
        val_stats = validate_one_epoch(
            model=model,
            dataloader=effective_val_loader,
            criterion=active_criterion,
            device=resolved_device,
            experiment=exp,
            mixed_precision=use_amp,
            threshold=threshold,
            use_cached_embeddings=use_cached_embeddings,
        )
        scheduler.step()

        val_loss = float(val_stats["loss"])
        val_metrics = val_stats["metrics"]
        payload = _build_checkpoint_payload(
            epoch=epoch_idx,
            experiment=exp,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            val_loss=val_loss,
            val_metrics=val_metrics,
            config=cfg,
        )
        torch.save(payload, last_ckpt_path)

        is_improved = (math.isfinite(val_loss) and val_loss < best_val_loss) or (
            not best_ckpt_path.exists()
        )
        if is_improved:
            best_val_loss = val_loss
            best_epoch = epoch_idx
            best_val_metrics = val_metrics
            torch.save(payload, best_ckpt_path)

        history.append(
            {
                "epoch": epoch_idx,
                "lr": current_lr,
                "next_lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": float(train_stats["loss"]),
                "train_flood_loss": float(train_stats["flood_loss"]),
                "train_landslide_loss": float(train_stats["landslide_loss"]),
                "val_loss": val_loss,
                "val_flood_loss": float(val_stats["flood_loss"]),
                "val_landslide_loss": float(val_stats["landslide_loss"]),
                "val_metrics": val_metrics,
            }
        )

    history_payload = _to_builtin(
        {
            "experiment": exp,
            "epochs": eff_epochs,
            "device": str(resolved_device),
            "mixed_precision_requested": eff_mp,
            "amp_enabled": use_amp,
            "use_cached_embeddings": bool(use_cached_embeddings),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_metrics": best_val_metrics,
            "best_checkpoint": str(best_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "history": history,
        },
        allow_nonfinite=False,
    )
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history_payload, handle, indent=2)

    return {
        "experiment": exp,
        "epochs": eff_epochs,
        "device": str(resolved_device),
        "amp_enabled": use_amp,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_metrics": best_val_metrics,
        "best_checkpoint_path": best_ckpt_path,
        "last_checkpoint_path": last_ckpt_path,
        "history_path": history_path,
        "history": history,
        "model": model,
    }


def _resolve_manifest_scene_path(raw_path: str | None, base_dir: Path) -> Path | None:
    """Resolve scene file paths relative to CWD or manifest directory."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    anchored = base_dir / candidate
    return anchored if anchored.exists() else candidate


def load_scene_manifest(
    manifest_path: str | Path,
) -> tuple[list[SceneRecord], list[SceneRecord]]:
    """Load train and validation SceneRecord lists from a JSON manifest file."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, Mapping) or "train" not in data:
        raise ValueError(
            f"Manifest {path} must be a JSON object with a 'train' list (and optional 'val' list)."
        )

    base_dir = path.parent

    def _parse_records(items: Sequence[Mapping[str, Any]]) -> list[SceneRecord]:
        records: list[SceneRecord] = []
        for entry in items:
            stack_path = _resolve_manifest_scene_path(entry.get("stack_path"), base_dir)
            if stack_path is None:
                raise ValueError(f"Manifest entry missing 'stack_path': {entry}")
            records.append(
                SceneRecord(
                    stack_path=stack_path,
                    flood_mask_path=_resolve_manifest_scene_path(
                        entry.get("flood_mask_path"), base_dir
                    ),
                    landslide_mask_path=_resolve_manifest_scene_path(
                        entry.get("landslide_mask_path"), base_dir
                    ),
                )
            )
        return records

    train_records = _parse_records(data["train"])
    val_records = _parse_records(data.get("val", []))
    return train_records, val_records


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    *,
    crs: str,
    transform: rasterio.Affine,
    dtype: str,
    descriptions: Sequence[str] | None = None,
) -> Path:
    """Write a single- or multi-band GeoTIFF cleanly to disk."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[None, ...]
    count, height, width = arr.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(arr.astype(dtype))
        if descriptions is not None:
            for band_idx, desc in enumerate(descriptions, start=1):
                dst.set_band_description(band_idx, desc)
    return path


def generate_synthetic_scenes(
    output_dir: str | Path,
    *,
    height: int = 256,
    width: int = 256,
    seed: int = 42,
    epsg: str = "EPSG:32643",
    resolution_m: float = 30.0,
) -> tuple[list[SceneRecord], list[SceneRecord], Path]:
    """Create synthetic 16-channel EPSG:32643 scenes, dual masks, and manifest.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def _build_split(split_name: str, offset_seed: int) -> SceneRecord:
        local_rng = np.random.default_rng(seed + offset_seed)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        yn = yy / max(1.0, float(height))
        xn = xx / max(1.0, float(width))

        stack = local_rng.normal(0.0, 0.25, size=(16, height, width)).astype(np.float32)

        # River corridor (low HAND, negative delta VV/VH, high GPM API) -> flood zone
        river_dist = np.abs((xn - 0.35) - 0.12 * np.sin(yn * math.pi * 2.0))
        flood_mask = (river_dist < 0.08).astype(np.uint8)
        stack[0] = 1200.0 + 500.0 * xn + 250.0 * np.sin(yn * 4.0)  # elevation
        stack[1] = 5.0 + 25.0 * xn  # slope
        stack[5] = np.clip(river_dist * 80.0, 0.0, 60.0)  # hand
        stack[9] = np.where(flood_mask > 0, -4.5, -0.4)  # delta_vv
        stack[11] = np.where(flood_mask > 0, 55.0, 12.0)  # gpm_1d_api

        # Steep slope + high soil moisture zone -> landslide zone
        slope_zone = ((xn > 0.62) & (xn < 0.85) & (yn > 0.25) & (yn < 0.72)).astype(np.uint8)
        landslide_mask = slope_zone
        stack[1] = np.where(landslide_mask > 0, 38.0, stack[1])
        stack[13] = np.where(landslide_mask > 0, 120.0, 25.0)  # gpm_7d_api
        stack[14] = np.where(landslide_mask > 0, 0.42, 0.20)  # smap_surface_sm
        stack[15] = np.where(landslide_mask > 0, 0.45, 0.24)  # smap_rootzone_sm

        # Standardize synthetic scene gently per channel so activations stay well-scaled
        means = stack.mean(axis=(1, 2), keepdims=True)
        stds = np.maximum(stack.std(axis=(1, 2), keepdims=True), 1e-3)
        stack = ((stack - means) / stds).astype(np.float32)

        transform = from_origin(260000.0, 3880000.0, resolution_m, resolution_m)
        stack_path = _write_geotiff(
            out_dir / f"{split_name}_stack_16ch.tif",
            stack,
            crs=epsg,
            transform=transform,
            dtype="float32",
            descriptions=CHANNEL_NAMES,
        )
        flood_path = _write_geotiff(
            out_dir / f"{split_name}_flood_mask.tif",
            flood_mask,
            crs=epsg,
            transform=transform,
            dtype="uint8",
        )
        ls_path = _write_geotiff(
            out_dir / f"{split_name}_landslide_mask.tif",
            landslide_mask,
            crs=epsg,
            transform=transform,
            dtype="uint8",
        )
        return SceneRecord(
            stack_path=stack_path,
            flood_mask_path=flood_path,
            landslide_mask_path=ls_path,
        )

    _ = rng.random()  # consume seed deterministically
    train_rec = _build_split("train", offset_seed=1)
    val_rec = _build_split("val", offset_seed=2)

    manifest_path = out_dir / "manifest.json"
    manifest_payload = {
        "train": [
            {
                "stack_path": str(train_rec.stack_path),
                "flood_mask_path": str(train_rec.flood_mask_path),
                "landslide_mask_path": str(train_rec.landslide_mask_path),
            }
        ],
        "val": [
            {
                "stack_path": str(val_rec.stack_path),
                "flood_mask_path": str(val_rec.flood_mask_path),
                "landslide_mask_path": str(val_rec.landslide_mask_path),
            }
        ],
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest_payload, handle, indent=2)

    return [train_rec], [val_rec], manifest_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for multi-modal fusion training and ablation runs."""
    parser = argparse.ArgumentParser(
        description="Train DINOv2MultiModalFusionNet for flood and landslide segmentation."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="full_fusion",
        choices=list(VALID_EXPERIMENTS),
        help="Modality ablation mode: full_fusion, sar_terrain, or terrain_only.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="JSON manifest containing 'train' and optional 'val' scene records.",
    )
    parser.add_argument(
        "--train-stack",
        type=str,
        default=None,
        help="Single training 16-channel GeoTIFF path (used if --manifest omitted).",
    )
    parser.add_argument("--train-flood-mask", type=str, default=None)
    parser.add_argument("--train-landslide-mask", type=str, default=None)
    parser.add_argument("--val-stack", type=str, default=None)
    parser.add_argument("--val-flood-mask", type=str, default=None)
    parser.add_argument("--val-landslide-mask", type=str, default=None)
    parser.add_argument(
        "--synthetic-trial",
        action="store_true",
        help="Generate synthetic 16-ch EPSG:32643 scenes and run a short offline trial.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional directory to store synthetic trial GeoTIFFs (uses temp dir if omitted).",
    )
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument(
        "--pretrained-dino",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load pretrained DINOv2 weights (defaults to False in --synthetic-trial, True otherwise).",
    )
    parser.add_argument(
        "--backbone-source",
        type=str,
        default="timm",
        choices=["timm", "torchhub", "auto"],
    )
    parser.add_argument(
        "--cache-embeddings",
        action="store_true",
        help="Pre-cache frozen DINOv2 intermediate features before training.",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument(
        "--mixed-precision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable CUDA AMP (automatically disabled on CPU).",
    )
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for training or running an end-to-end synthetic trial."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_training_config(args.config)
    exp = validate_experiment(args.experiment)

    pretrained_dino = (
        bool(args.pretrained_dino)
        if args.pretrained_dino is not None
        else not args.synthetic_trial
    )

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.synthetic_trial:
            if args.data_dir is not None:
                syn_dir = Path(args.data_dir)
            else:
                temp_ctx = tempfile.TemporaryDirectory(prefix="flood_landslide_train_")
                syn_dir = Path(temp_ctx.name) / "synthetic_data"

            train_scenes, val_scenes, _ = generate_synthetic_scenes(
                syn_dir,
                height=256,
                width=256,
                seed=args.seed,
                epsg=str(cfg.get("spatial", {}).get("target_epsg", "EPSG:32643")),
                resolution_m=float(cfg.get("spatial", {}).get("resolution_m", 30.0)),
            )
            eff_epochs = args.epochs if args.epochs is not None else 2
            eff_batch_size = args.batch_size if args.batch_size is not None else 2
            ckpt_dir = (
                Path(args.checkpoint_dir)
                if args.checkpoint_dir is not None
                else Path(cfg["training"].get("checkpoint_dir", "./checkpoints"))
                / f"synthetic_{exp}"
            )
        elif args.manifest is not None:
            train_scenes, val_scenes = load_scene_manifest(args.manifest)
            eff_epochs = args.epochs
            eff_batch_size = args.batch_size
            ckpt_dir = (
                Path(args.checkpoint_dir)
                if args.checkpoint_dir is not None
                else Path(cfg["training"].get("checkpoint_dir", "./checkpoints")) / exp
            )
        elif args.train_stack is not None:
            train_scenes = [
                SceneRecord(
                    stack_path=Path(args.train_stack),
                    flood_mask_path=Path(args.train_flood_mask)
                    if args.train_flood_mask
                    else None,
                    landslide_mask_path=Path(args.train_landslide_mask)
                    if args.train_landslide_mask
                    else None,
                )
            ]
            val_scenes = (
                [
                    SceneRecord(
                        stack_path=Path(args.val_stack),
                        flood_mask_path=Path(args.val_flood_mask)
                        if args.val_flood_mask
                        else None,
                        landslide_mask_path=Path(args.val_landslide_mask)
                        if args.val_landslide_mask
                        else None,
                    )
                ]
                if args.val_stack
                else []
            )
            eff_epochs = args.epochs
            eff_batch_size = args.batch_size
            ckpt_dir = (
                Path(args.checkpoint_dir)
                if args.checkpoint_dir is not None
                else Path(cfg["training"].get("checkpoint_dir", "./checkpoints")) / exp
            )
        else:
            parser.error(
                "Provide --manifest, --train-stack, or --synthetic-trial."
            )
            return 2

        summary = run_training(
            config=cfg,
            model=None,
            experiment=exp,
            checkpoint_dir=ckpt_dir,
            epochs=eff_epochs,
            batch_size=eff_batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            mixed_precision=args.mixed_precision,
            grad_clip_norm=args.grad_clip_norm,
            device=args.device,
            pretrained_dino=pretrained_dino,
            backbone_source=args.backbone_source,
            use_cached_embeddings=args.cache_embeddings,
            cache_dir=args.cache_dir,
            train_scenes=train_scenes,
            val_scenes=val_scenes,
            num_workers=args.num_workers,
        )

        printable = _to_builtin(
            {
                "experiment": summary["experiment"],
                "epochs": summary["epochs"],
                "device": summary["device"],
                "amp_enabled": summary["amp_enabled"],
                "best_epoch": summary["best_epoch"],
                "best_val_loss": summary["best_val_loss"],
                "best_val_metrics": summary["best_val_metrics"],
                "best_checkpoint_path": str(summary["best_checkpoint_path"]),
                "last_checkpoint_path": str(summary["last_checkpoint_path"]),
                "history_path": str(summary["history_path"]),
            },
            allow_nonfinite=False,
        )
        print(json.dumps(printable, indent=2))
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
