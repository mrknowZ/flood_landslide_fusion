"""Sliding-window geospatial inference utilities."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.inference.predict_map import (
        BAND_DESCRIPTIONS,
        OUTPUT_NODATA,
        VALID_EXPERIMENTS,
        apply_experiment_ablation,
        build_hann_weight_window,
        generate_synthetic_scene_geotiff,
        load_trained_model,
        predict_geotiff,
    )

__all__ = [
    "BAND_DESCRIPTIONS",
    "OUTPUT_NODATA",
    "VALID_EXPERIMENTS",
    "apply_experiment_ablation",
    "build_hann_weight_window",
    "generate_synthetic_scene_geotiff",
    "load_trained_model",
    "predict_geotiff",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = import_module("src.inference.predict_map")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
