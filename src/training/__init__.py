"""Loss functions and training pipelines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.training.losses import (
    CombinedFocalDiceLoss,
    DiceLoss,
    DualHeadMultiHazardLoss,
    FocalLoss,
)

_TRAINING_EXPORTS = (
    "VALID_EXPERIMENTS",
    "apply_experiment_ablation",
    "build_dataloaders_from_scenes",
    "generate_synthetic_scenes",
    "load_scene_manifest",
    "load_training_config",
    "run_training",
    "train_one_epoch",
    "validate_one_epoch",
)

__all__ = [
    "FocalLoss",
    "DiceLoss",
    "CombinedFocalDiceLoss",
    "DualHeadMultiHazardLoss",
    *_TRAINING_EXPORTS,
]

if TYPE_CHECKING:
    from src.training.train import (
        VALID_EXPERIMENTS,
        apply_experiment_ablation,
        build_dataloaders_from_scenes,
        generate_synthetic_scenes,
        load_scene_manifest,
        load_training_config,
        run_training,
        train_one_epoch,
        validate_one_epoch,
    )


def __getattr__(name: str) -> Any:
    """Lazily expose training module symbols to avoid runpy import warnings on CLI runs."""
    if name in _TRAINING_EXPORTS:
        from src.training import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
