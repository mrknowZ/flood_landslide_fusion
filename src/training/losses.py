"""Multi-hazard segmentation loss functions for flood and landslide probability heads.

Provides numerically stable Binary Focal Loss, Soft Dice Loss, their weighted
combination, and a dual-head wrapper tailored for imbalanced `(B, 1, H, W)`
probability maps and binary `{0.0, 1.0}` target masks.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _align_probs_and_targets(
    preds: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate shapes and cast predicted probabilities and targets to float32."""
    if preds.numel() == 0:
        raise ValueError("preds must be a non-empty tensor.")

    if (
        targets.ndim == preds.ndim - 1
        and preds.ndim >= 2
        and preds.shape[1] == 1
        and targets.shape == (preds.shape[0], *preds.shape[2:])
    ):
        targets = targets.unsqueeze(1)

    if preds.shape != targets.shape:
        raise ValueError(
            f"Expected preds and targets to have matching shapes, got "
            f"{tuple(preds.shape)} and {tuple(targets.shape)}."
        )

    return preds.float(), targets.float()


class FocalLoss(nn.Module):
    """Binary Focal Loss operating on predicted probabilities in ``[0, 1]``.

    Clamps probabilities to ``[eps, 1 - eps]`` in float32 to prevent ``log(0)``
    and AMP/float16 underflow, weights positives by ``alpha`` and negatives by
    ``1 - alpha``, and modulates easy examples by ``(1 - pt) ** gamma``.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
        if gamma < 0.0:
            raise ValueError(f"gamma must be non-negative, got {gamma}.")
        if not 0.0 < eps < 0.5:
            raise ValueError(f"eps must be in (0, 0.5), got {eps}.")

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs_raw, targets_f = _align_probs_and_targets(preds, targets)
        probs = probs_raw.clamp(min=self.eps, max=1.0 - self.eps)

        # Compute BCE manually in float32 so AMP autocast remains safe.
        bce = -(
            targets_f * torch.log(probs)
            + (1.0 - targets_f) * torch.log(1.0 - probs)
        )
        pt = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
        alpha_t = self.alpha * targets_f + (1.0 - self.alpha) * (1.0 - targets_f)
        focal_factor = (1.0 - pt).pow(self.gamma)

        loss = alpha_t * focal_factor * bce
        return loss.mean()


class DiceLoss(nn.Module):
    """Soft Dice Loss computed over predicted probabilities and binary targets."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        if smooth < 0.0:
            raise ValueError(f"smooth must be non-negative, got {smooth}.")
        self.smooth = float(smooth)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs_f, targets_f = _align_probs_and_targets(preds, targets)
        probs_flat = probs_f.reshape(-1)
        targets_flat = targets_f.reshape(-1)

        intersection = (probs_flat * targets_flat).sum()
        denominator = probs_flat.sum() + targets_flat.sum()
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice


class CombinedFocalDiceLoss(nn.Module):
    """Weighted sum of Binary Focal Loss and Soft Dice Loss."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        smooth: float = 1e-6,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if focal_weight < 0.0:
            raise ValueError(f"focal_weight must be non-negative, got {focal_weight}.")
        if dice_weight < 0.0:
            raise ValueError(f"dice_weight must be non-negative, got {dice_weight}.")

        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma, eps=eps)
        self.dice_loss = DiceLoss(smooth=smooth)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_focal = self.focal_loss(preds, targets)
        loss_dice = self.dice_loss(preds, targets)
        return self.focal_weight * loss_focal + self.dice_weight * loss_dice


class DualHeadMultiHazardLoss(nn.Module):
    """Dual-head loss combining flood and landslide CombinedFocalDiceLoss terms."""

    def __init__(
        self,
        flood_weight: float = 1.0,
        landslide_weight: float = 1.2,
        alpha: float = 0.25,
        gamma: float = 2.0,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
        return_components: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if flood_weight < 0.0:
            raise ValueError(f"flood_weight must be non-negative, got {flood_weight}.")
        if landslide_weight < 0.0:
            raise ValueError(
                f"landslide_weight must be non-negative, got {landslide_weight}."
            )

        self.flood_weight = float(flood_weight)
        self.landslide_weight = float(landslide_weight)
        self.return_components = bool(return_components)
        self.criterion = CombinedFocalDiceLoss(
            alpha=alpha,
            gamma=gamma,
            smooth=smooth,
            focal_weight=focal_weight,
            dice_weight=dice_weight,
            eps=eps,
        )

    def forward(
        self,
        pred_flood: torch.Tensor,
        pred_landslide: torch.Tensor,
        target_flood: torch.Tensor,
        target_landslide: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
        loss_flood = self.criterion(pred_flood, target_flood)
        loss_landslide = self.criterion(pred_landslide, target_landslide)
        total_loss = (
            self.flood_weight * loss_flood + self.landslide_weight * loss_landslide
        )
        if self.return_components:
            return total_loss, loss_flood, loss_landslide
        return total_loss
