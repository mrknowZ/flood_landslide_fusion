"""Evaluation metrics and validation utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "compute_binary_metrics",
    "compute_dual_head_metrics",
    "evaluate_model",
]

if TYPE_CHECKING:
    from src.evaluation.metrics import (
        compute_binary_metrics,
        compute_dual_head_metrics,
        evaluate_model,
    )


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.evaluation import metrics

        return getattr(metrics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
