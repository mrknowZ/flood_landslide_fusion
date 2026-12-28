"""PyTorch Dataset for multi-modal 224x224 flood and landslide patch sampling.

Slices aligned 16-channel GeoTIFF stacks and dual hazard target masks into
(x_terrain, x_sar, x_hydro, y_flood, y_landslide) tensors with stratified
oversampling of positive flood and landslide patches.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import albumentations as A
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


TERRAIN_SLICE = slice(0, 6)
SAR_SLICE = slice(6, 11)
HYDRO_SLICE = slice(11, 16)


@dataclass(frozen=True)
class SceneRecord:
    """Paths for a single aligned 16-channel scene and its hazard target masks."""

    stack_path: Path
    flood_mask_path: Path | None = None
    landslide_mask_path: Path | None = None


@dataclass(frozen=True)
class PatchIndex:
    """Coordinates and class stratum metadata for a single 224x224 patch."""

    scene_idx: int
    row: int
    col: int
    stratum: str
    flood_pixels: int
    landslide_pixels: int


def _compute_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """Generate sliding-window start offsets covering the raster extent."""
    if length < patch_size:
        raise ValueError(f"Raster dimension {length} is smaller than patch_size {patch_size}.")
    starts = list(range(0, length - patch_size + 1, stride))
    last_start = length - patch_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def _default_augmentations() -> A.Compose:
    """Create D4 geometric augmentations + SAR spectral augmentations applied consistently to stack and dual masks."""
    return A.Compose(
        [
            # D4 geometric transforms (applied to all channels together)
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # SAR spectral augmentations (applied independently per SAR channel)
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            # Terrain/hydro mild augmentations
            A.ElasticTransform(alpha_affine=1, p=0.2, border_mode=0),
            A.Blur(blur_limit=3, p=0.2),
        ],
        additional_targets={"landslide_mask": "mask"},
    )


class FloodLandslideDataset(Dataset):
    """Multi-modal patch dataset returning split terrain/SAR/hydro tensors and dual masks."""

    def __init__(
        self,
        scenes: Sequence[SceneRecord | dict[str, Any]],
        patch_size: int = 224,
        stride: int = 112,
        min_pos_pixels: int = 1,
        stratified_oversample: bool = True,
        flood_oversample_factor: int = 3,
        landslide_oversample_factor: int = 5,
        both_oversample_factor: int = 6,
        channel_means: Sequence[float] | np.ndarray | None = None,
        channel_stds: Sequence[float] | np.ndarray | None = None,
        augment: bool = False,
        expected_channels: int = 16,
    ) -> None:
        if patch_size <= 0 or stride <= 0:
            raise ValueError(f"patch_size ({patch_size}) and stride ({stride}) must be positive.")
        if len(scenes) == 0:
            raise ValueError("scenes must contain at least one aligned GeoTIFF record.")

        self.scenes: list[SceneRecord] = [
            s
            if isinstance(s, SceneRecord)
            else SceneRecord(
                stack_path=Path(s["stack_path"]),
                flood_mask_path=Path(s["flood_mask_path"]) if s.get("flood_mask_path") else None,
                landslide_mask_path=Path(s["landslide_mask_path"]) if s.get("landslide_mask_path") else None,
            )
            for s in scenes
        ]
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.min_pos_pixels = int(min_pos_pixels)
        self.stratified_oversample = bool(stratified_oversample)
        self.expected_channels = int(expected_channels)
        self.augment_fn = _default_augmentations() if augment else None

        self.channel_means = (
            np.asarray(channel_means, dtype=np.float32).reshape(-1, 1, 1)
            if channel_means is not None
            else None
        )
        self.channel_stds = (
            np.maximum(np.asarray(channel_stds, dtype=np.float32), 1e-6).reshape(-1, 1, 1)
            if channel_stds is not None
            else None
        )

        self.base_patches: list[PatchIndex] = self._index_patches()
        self.stratum_factors: dict[str, int] = {
            "background": 1,
            "flood_only": max(1, int(flood_oversample_factor)),
            "landslide_only": max(1, int(landslide_oversample_factor)),
            "both": max(1, int(both_oversample_factor)),
        }
        self.patches: list[PatchIndex] = (
            self._build_oversampled_schedule() if self.stratified_oversample else list(self.base_patches)
        )

    def _index_patches(self) -> list[PatchIndex]:
        """Scan aligned scenes to index sliding-window coordinates and hazard strata."""
        indexed: list[PatchIndex] = []
        for scene_idx, scene in enumerate(self.scenes):
            with rasterio.open(scene.stack_path) as src:
                if src.count != self.expected_channels:
                    raise ValueError(
                        f"{scene.stack_path} has {src.count} bands; expected {self.expected_channels}."
                    )
                height, width = src.height, src.width

            flood_arr = self._read_mask_array(scene.flood_mask_path, height, width)
            landslide_arr = self._read_mask_array(scene.landslide_mask_path, height, width)

            rows = _compute_starts(height, self.patch_size, self.stride)
            cols = _compute_starts(width, self.patch_size, self.stride)

            for r in rows:
                for c in cols:
                    f_win = flood_arr[r : r + self.patch_size, c : c + self.patch_size]
                    l_win = landslide_arr[r : r + self.patch_size, c : c + self.patch_size]
                    f_pos = int(np.count_nonzero(f_win > 0.5))
                    l_pos = int(np.count_nonzero(l_win > 0.5))

                    has_f = f_pos >= self.min_pos_pixels
                    has_l = l_pos >= self.min_pos_pixels
                    if has_f and has_l:
                        stratum = "both"
                    elif has_f:
                        stratum = "flood_only"
                    elif has_l:
                        stratum = "landslide_only"
                    else:
                        stratum = "background"

                    indexed.append(
                        PatchIndex(
                            scene_idx=scene_idx,
                            row=r,
                            col=c,
                            stratum=stratum,
                            flood_pixels=f_pos,
                            landslide_pixels=l_pos,
                        )
                    )
        return indexed

    @staticmethod
    def _read_mask_array(mask_path: Path | None, expected_h: int, expected_w: int) -> np.ndarray:
        """Read a single-band hazard mask or return zeros when omitted."""
        if mask_path is None:
            return np.zeros((expected_h, expected_w), dtype=np.uint8)
        with rasterio.open(mask_path) as m_src:
            if (m_src.height, m_src.width) != (expected_h, expected_w):
                raise ValueError(
                    f"Mask {mask_path} shape {(m_src.height, m_src.width)} does not match "
                    f"stack shape {(expected_h, expected_w)}."
                )
            arr = m_src.read(1)
            nodata = m_src.nodata
            if nodata is not None:
                arr = np.where(arr == nodata, 0, arr)
            return np.nan_to_num(arr, nan=0.0).astype(np.float32)

    def _build_oversampled_schedule(self) -> list[PatchIndex]:
        """Duplicate positive-hazard patch indices according to stratum oversampling factors."""
        schedule: list[PatchIndex] = []
        for patch in self.base_patches:
            repeats = self.stratum_factors[patch.stratum]
            schedule.extend([patch] * repeats)
        return schedule

    def get_stratum_counts(self, oversampled: bool = True) -> dict[str, int]:
        """Return patch counts per stratum before or after stratified oversampling."""
        source = self.patches if oversampled else self.base_patches
        counts = {"background": 0, "flood_only": 0, "landslide_only": 0, "both": 0}
        for p in source:
            counts[p.stratum] += 1
        return counts

    def get_sample_weights(self) -> torch.DoubleTensor:
        """Compute inverse-frequency stratified weights for WeightedRandomSampler."""
        counts = self.get_stratum_counts(oversampled=True)
        weights = [1.0 / max(counts[p.stratum], 1) for p in self.patches]
        return torch.tensor(weights, dtype=torch.float64)

    def create_weighted_sampler(self, num_samples: int | None = None) -> WeightedRandomSampler:
        """Build a PyTorch WeightedRandomSampler balanced across hazard strata."""
        weights = self.get_sample_weights()
        return WeightedRandomSampler(
            weights=weights,
            num_samples=num_samples or len(self.patches),
            replacement=True,
        )

    def __len__(self) -> int:
        return len(self.patches)

    def _read_patch_window(
        self,
        path: Path | None,
        window: Window,
        bands: int,
    ) -> np.ndarray:
        """Read a patch window from disk or return zeros when mask is absent."""
        if path is None:
            return np.zeros((bands, self.patch_size, self.patch_size), dtype=np.float32)
        with rasterio.open(path) as src:
            arr = src.read(window=window).astype(np.float32)
            nodata = src.nodata
            if nodata is not None and not np.isnan(nodata):
                arr = np.where(arr == nodata, 0.0, arr)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        patch = self.patches[idx]
        scene = self.scenes[patch.scene_idx]
        window = Window(patch.col, patch.row, self.patch_size, self.patch_size)

        stack = self._read_patch_window(scene.stack_path, window, bands=self.expected_channels)
        flood = (self._read_patch_window(scene.flood_mask_path, window, bands=1)[0] > 0.5).astype(np.float32)
        landslide = (
            self._read_patch_window(scene.landslide_mask_path, window, bands=1)[0] > 0.5
        ).astype(np.float32)

        if self.augment_fn is not None:
            hwc_stack = np.transpose(stack, (1, 2, 0))
            augmented = self.augment_fn(
                image=hwc_stack,
                mask=flood,
                landslide_mask=landslide,
            )
            stack = np.transpose(augmented["image"], (2, 0, 1)).astype(np.float32)
            flood = augmented["mask"].astype(np.float32)
            landslide = augmented["landslide_mask"].astype(np.float32)

        if self.channel_means is not None and self.channel_stds is not None:
            stack = ((stack - self.channel_means) / self.channel_stds).astype(np.float32)

        x_terrain = torch.from_numpy(np.ascontiguousarray(stack[TERRAIN_SLICE])).float()
        x_sar = torch.from_numpy(np.ascontiguousarray(stack[SAR_SLICE])).float()
        x_hydro = torch.from_numpy(np.ascontiguousarray(stack[HYDRO_SLICE])).float()
        y_flood = torch.from_numpy(np.ascontiguousarray(flood[None, ...])).float()
        y_landslide = torch.from_numpy(np.ascontiguousarray(landslide[None, ...])).float()

        return x_terrain, x_sar, x_hydro, y_flood, y_landslide
