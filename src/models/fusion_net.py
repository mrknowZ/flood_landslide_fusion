"""Multi-modal flood and landslide segmentation network built on frozen DINOv2.

Fuses static terrain/SAR features (via a learnable 11->3 spatial adapter and
frozen ViT-S/14 DINOv2 intermediate blocks [3, 6, 9, 11]) with full-resolution
hydrometeorological dynamics via Squeeze-and-Excitation channel attention and
dual probability segmentation heads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_DINO_LAYERS = (3, 6, 9, 11)


def _conv_bn_gelu(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    padding: int = 1,
) -> nn.Sequential:
    """Build a Conv2d -> BatchNorm2d -> GELU block."""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )


class ResidualConvBlock(nn.Module):
    """Lightweight 2D residual convolution block preserving spatial dimensions."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = _conv_bn_gelu(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        return self.act(out + residual)


class SqueezeAndExcitation(nn.Module):
    """Channel-wise Squeeze-and-Excitation attention gating block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}.")
        reduced = max(1, channels // max(1, reduction))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x))
        return x * scale


class HydroResidualBranch(nn.Module):
    """Parallel full-resolution residual CNN for dynamic hydrometeorological channels."""

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 32,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.stem = _conv_bn_gelu(in_channels, out_channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            *[ResidualConvBlock(out_channels) for _ in range(max(1, num_blocks))]
        )

    def forward(self, x_hydro: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x_hydro)
        return self.blocks(feat)


class SegmentationHead(nn.Module):
    """Binary pixel-wise segmentation head outputting probabilities in [0, 1]."""

    def __init__(self, in_channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        mid_channels = hidden_channels or max(8, in_channels // 2)
        self.head = nn.Sequential(
            _conv_bn_gelu(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.Conv2d(mid_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class MultiScaleDINOv2Decoder(nn.Module):
    """Progressive upsampling decoder fusing DINOv2 intermediate blocks [3, 6, 9, 11].

    Decodes `(B, embed_dim, 16, 16)` ViT features from deepest to shallowest
    (`11 -> 9 -> 6 -> 3`) across resolutions `16 -> 32 -> 64 -> 128 -> 224`
    with an optional fine spatial residual skip from the 11-channel input.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
        in_spatial: int = 11,
        use_spatial_skip: bool = True,
    ) -> None:
        super().__init__()
        channels = tuple(int(c) for c in decoder_channels)
        if len(channels) == 4:
            c0, c1, c2, c3 = channels
            c4 = c3
        elif len(channels) == 5:
            c0, c1, c2, c3, c4 = channels
        else:
            raise ValueError(
                f"decoder_channels must have 4 or 5 entries, got {len(channels)}."
            )

        self.out_channels = c4

        # Deepest block (block 11) at 16x16
        self.deep_proj = _conv_bn_gelu(embed_dim, c0, kernel_size=1, padding=0)
        self.deep_refine = ResidualConvBlock(c0)

        # Progressive skip stages for blocks 9 (32x32), 6 (64x64), and 3 (128x128)
        stage_specs = [
            (c0, c1, 2),
            (c1, c2, 4),
            (c2, c3, 8),
        ]
        self.skip_scales = [scale for _, _, scale in stage_specs]
        self.skip_projs = nn.ModuleList(
            _conv_bn_gelu(embed_dim, out_ch, kernel_size=1, padding=0)
            for _, out_ch, _ in stage_specs
        )
        self.fuse_stages = nn.ModuleList(
            nn.Sequential(
                _conv_bn_gelu(prev_ch + out_ch, out_ch, kernel_size=3, padding=1),
                ResidualConvBlock(out_ch),
            )
            for prev_ch, out_ch, _ in stage_specs
        )

        # Final upsampling from 128x128 to full target resolution (224x224)
        self.final_stage = nn.Sequential(
            _conv_bn_gelu(c3, c4, kernel_size=3, padding=1),
            ResidualConvBlock(c4),
        )

        self.spatial_skip: nn.Module | None
        if use_spatial_skip:
            self.spatial_skip = nn.Sequential(
                _conv_bn_gelu(in_spatial, c4, kernel_size=3, padding=1),
                ResidualConvBlock(c4),
            )
        else:
            self.spatial_skip = None

    def forward(
        self,
        dino_features: Sequence[torch.Tensor],
        x_spatial: torch.Tensor | None = None,
        target_size: tuple[int, int] = (224, 224),
    ) -> torch.Tensor:
        if len(dino_features) != 4:
            raise ValueError(
                f"Expected 4 intermediate DINOv2 feature maps [3, 6, 9, 11], got {len(dino_features)}."
            )

        f3, f6, f9, f11 = dino_features
        feat_h, feat_w = f11.shape[-2:]
        target_h, target_w = target_size

        x = self.deep_refine(self.deep_proj(f11))

        # Fuse from deepest (f9) to shallowest (f3)
        for skip_feat, scale, skip_proj, fuse_stage in zip(
            (f9, f6, f3), self.skip_scales, self.skip_projs, self.fuse_stages
        ):
            stage_size = (
                min(feat_h * scale, target_h),
                min(feat_w * scale, target_w),
            )
            x_up = F.interpolate(x, size=stage_size, mode="bilinear", align_corners=False)
            skip_up = F.interpolate(
                skip_proj(skip_feat), size=stage_size, mode="bilinear", align_corners=False
            )
            x = fuse_stage(torch.cat([x_up, skip_up], dim=1))

        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        x = self.final_stage(x)

        if self.spatial_skip is not None and x_spatial is not None:
            x = x + self.spatial_skip(x_spatial)

        return x


class CachedEmbeddingDataset(Dataset):
    """Dataset loader for pre-extracted DINOv2 embedding files (.pt or .npz)."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.files = sorted(
            list(self.cache_dir.glob("*.pt")) + list(self.cache_dir.glob("*.npz"))
        )
        if not self.files:
            raise FileNotFoundError(f"No cached .pt or .npz files found in {self.cache_dir}.")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        path = self.files[idx]
        if path.suffix == ".pt":
            data = torch.load(path, map_location="cpu", weights_only=True)
            return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in data.items()}
        with np.load(path) as npz_data:
            return {
                k: torch.from_numpy(np.asarray(npz_data[k], dtype=np.float32))
                for k in npz_data.files
            }


def _load_dinov2_backbone(
    backbone_source: str,
    encoder_name: str,
    pretrained_dino: bool,
    patch_size: int,
) -> nn.Module:
    """Load ViT-S/14 DINOv2 backbone via timm or torch.hub without unwanted network calls."""
    source = backbone_source.lower()
    if source == "timm":
        return timm.create_model(
            encoder_name,
            pretrained=pretrained_dino,
            num_classes=0,
            img_size=patch_size,
        )
    if source == "torchhub":
        return torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vits14",
            pretrained=pretrained_dino,
        )
    if source == "auto":
        try:
            return timm.create_model(
                encoder_name,
                pretrained=pretrained_dino,
                num_classes=0,
                img_size=patch_size,
            )
        except Exception:
            return torch.hub.load(
                "facebookresearch/dinov2",
                "dinov2_vits14",
                pretrained=pretrained_dino,
            )
    raise ValueError(
        f"Unsupported backbone_source '{backbone_source}'. Expected 'timm', 'torchhub', or 'auto'."
    )


class DINOv2MultiModalFusionNet(nn.Module):
    """Dual-head multi-modal flood and landslide segmentation network.

    Combines:
    - Learnable 11->3 spatial adapter + ImageNet normalization
    - Frozen ViT-S/14 DINOv2 spatial backbone extracting intermediate blocks [3, 6, 9, 11]
    - Progressive multi-scale CNN decoder (16->32->64->128->224) + optional spatial skip
    - Full-resolution 5-channel hydrometeorological residual CNN branch
    - Squeeze-and-Excitation channel attention fusion
    - Dual probability heads (`head_flood`, `head_landslide`) ending in Sigmoid
    """

    def __init__(
        self,
        in_terrain: int = 6,
        in_sar: int = 5,
        in_hydro: int = 5,
        patch_size: int = 224,
        vit_patch_size: int = 14,
        decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
        dino_layers: Sequence[int] = DEFAULT_DINO_LAYERS,
        hydro_channels: int = 32,
        fused_channels: int = 32,
        se_reduction: int = 8,
        use_spatial_skip: bool = True,
        pretrained_dino: bool = True,
        backbone_source: str = "timm",
        encoder_name: str = "vit_small_patch14_dinov2.lvd142m",
    ) -> None:
        super().__init__()
        if patch_size <= 0 or patch_size % vit_patch_size != 0:
            raise ValueError(
                f"patch_size ({patch_size}) must be a positive multiple of vit_patch_size ({vit_patch_size})."
            )
        if len(dino_layers) != 4:
            raise ValueError(f"Expected exactly 4 DINOv2 layer indices, got {len(dino_layers)}.")

        self.in_terrain = int(in_terrain)
        self.in_sar = int(in_sar)
        self.in_hydro = int(in_hydro)
        self.in_spatial = self.in_terrain + self.in_sar
        self.patch_size = int(patch_size)
        self.vit_patch_size = int(vit_patch_size)
        self.dino_layers = tuple(int(idx) for idx in dino_layers)
        self.backbone_source = backbone_source.lower()

        # Learnable spatial adapter projecting 11 terrain+SAR channels to 3 pseudo-RGB channels
        self.spatial_adapter = nn.Sequential(
            nn.Conv2d(self.in_spatial, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.GELU(),
        )
        self.register_buffer(
            "imagenet_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )

        # Frozen DINOv2 ViT-S/14 backbone
        self.dino_backbone = _load_dinov2_backbone(
            backbone_source=backbone_source,
            encoder_name=encoder_name,
            pretrained_dino=pretrained_dino,
            patch_size=self.patch_size,
        )
        for param in self.dino_backbone.parameters():
            param.requires_grad = False
        self.dino_backbone.eval()

        self.dino_embed_dim = int(getattr(self.dino_backbone, "embed_dim", 384))

        # Progressive multi-scale decoder
        self.decoder = MultiScaleDINOv2Decoder(
            embed_dim=self.dino_embed_dim,
            decoder_channels=decoder_channels,
            in_spatial=self.in_spatial,
            use_spatial_skip=use_spatial_skip,
        )

        # Parallel full-resolution hydro branch
        self.hydro_branch = HydroResidualBranch(
            in_channels=self.in_hydro,
            out_channels=hydro_channels,
            num_blocks=2,
        )

        # Squeeze-and-Excitation channel attention + fusion conv
        concat_channels = self.decoder.out_channels + hydro_channels
        self.se_fusion = SqueezeAndExcitation(concat_channels, reduction=se_reduction)
        self.fusion_conv = nn.Sequential(
            _conv_bn_gelu(concat_channels, fused_channels, kernel_size=3, padding=1),
            ResidualConvBlock(fused_channels),
        )

        # Dual segmentation heads
        self.head_flood = SegmentationHead(fused_channels)
        self.head_landslide = SegmentationHead(fused_channels)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        pretrained_dino: bool = True,
        backbone_source: str = "timm",
        **kwargs: Any,
    ) -> "DINOv2MultiModalFusionNet":
        """Instantiate DINOv2MultiModalFusionNet from a parsed configs/config.yaml mapping."""
        spatial_cfg = config.get("spatial", {})
        model_cfg = config.get("model", {})
        return cls(
            in_terrain=int(model_cfg.get("in_channels_terrain", 6)),
            in_sar=int(model_cfg.get("in_channels_sar", 5)),
            in_hydro=int(model_cfg.get("in_channels_hydro", 5)),
            patch_size=int(spatial_cfg.get("patch_size", 224)),
            vit_patch_size=int(model_cfg.get("vit_patch_size", 14)),
            decoder_channels=model_cfg.get("decoder_channels", (256, 128, 64, 32, 16)),
            encoder_name=str(
                model_cfg.get("encoder_name", "vit_small_patch14_dinov2.lvd142m")
            ),
            pretrained_dino=pretrained_dino,
            backbone_source=backbone_source,
            **kwargs,
        )

    def train(self, mode: bool = True) -> "DINOv2MultiModalFusionNet":
        """Override train() so the frozen DINOv2 backbone always remains in eval mode."""
        super().train(mode)
        self.dino_backbone.eval()
        return self

    def _extract_dino_from_spatial(self, x_spatial: torch.Tensor) -> list[torch.Tensor]:
        """Project 11-ch spatial inputs and extract intermediate DINOv2 feature maps."""
        x_rgb = self.spatial_adapter(x_spatial)
        x_norm = (x_rgb - self.imagenet_mean) / self.imagenet_std
        features = self.dino_backbone.get_intermediate_layers(
            x_norm,
            n=list(self.dino_layers),
            reshape=True,
            norm=True,
        )
        return list(features)

    def extract_dino_features(
        self,
        x_terrain: torch.Tensor,
        x_sar: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run spatial adapter and frozen DINOv2 backbone to get [(B, 384, 16, 16)] * 4."""
        self._validate_spatial_inputs(x_terrain, x_sar)
        x_spatial = torch.cat([x_terrain, x_sar], dim=1)
        return self._extract_dino_from_spatial(x_spatial)

    def _validate_spatial_inputs(
        self, x_terrain: torch.Tensor, x_sar: torch.Tensor
    ) -> None:
        if x_terrain.ndim != 4 or x_terrain.shape[1] != self.in_terrain:
            raise ValueError(
                f"Expected x_terrain shape (B, {self.in_terrain}, H, W), got {tuple(x_terrain.shape)}."
            )
        if x_sar.ndim != 4 or x_sar.shape[1] != self.in_sar:
            raise ValueError(
                f"Expected x_sar shape (B, {self.in_sar}, H, W), got {tuple(x_sar.shape)}."
            )
        if x_terrain.shape[0] != x_sar.shape[0] or x_terrain.shape[-2:] != x_sar.shape[-2:]:
            raise ValueError(
                f"x_terrain shape {tuple(x_terrain.shape)} and x_sar shape {tuple(x_sar.shape)} mismatch."
            )

    def forward_cached(
        self,
        dino_features: torch.Tensor | Sequence[torch.Tensor],
        x_hydro: torch.Tensor,
        x_spatial: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run decoder, hydro branch, SE fusion, and dual heads from cached DINOv2 features."""
        if x_hydro.ndim != 4 or x_hydro.shape[1] != self.in_hydro:
            raise ValueError(
                f"Expected x_hydro shape (B, {self.in_hydro}, H, W), got {tuple(x_hydro.shape)}."
            )

        if isinstance(dino_features, torch.Tensor):
            if dino_features.ndim != 5 or dino_features.shape[1] != len(self.dino_layers):
                raise ValueError(
                    f"Expected stacked dino_features shape (B, {len(self.dino_layers)}, C, H, W), "
                    f"got {tuple(dino_features.shape)}."
                )
            feature_list = list(torch.unbind(dino_features, dim=1))
        else:
            feature_list = list(dino_features)

        spatial_feat = self.decoder(
            feature_list,
            x_spatial=x_spatial,
            target_size=(x_hydro.shape[-2], x_hydro.shape[-1]),
        )
        hydro_feat = self.hydro_branch(x_hydro)

        fused = torch.cat([spatial_feat, hydro_feat], dim=1)
        fused = self.se_fusion(fused)
        fused = self.fusion_conv(fused)

        flood_prob = self.head_flood(fused)
        landslide_prob = self.head_landslide(fused)
        return flood_prob, landslide_prob

    def forward(
        self,
        x_terrain: torch.Tensor,
        x_sar: torch.Tensor,
        x_hydro: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning `(flood_prob, landslide_prob)` each `(B, 1, H, W)`."""
        self._validate_spatial_inputs(x_terrain, x_sar)
        if x_hydro.ndim != 4 or x_hydro.shape[1] != self.in_hydro:
            raise ValueError(
                f"Expected x_hydro shape (B, {self.in_hydro}, H, W), got {tuple(x_hydro.shape)}."
            )
        if x_hydro.shape[0] != x_terrain.shape[0] or x_hydro.shape[-2:] != x_terrain.shape[-2:]:
            raise ValueError(
                f"x_hydro shape {tuple(x_hydro.shape)} does not match spatial batch/resolution {tuple(x_terrain.shape)}."
            )

        x_spatial = torch.cat([x_terrain, x_sar], dim=1)
        dino_features = self._extract_dino_from_spatial(x_spatial)
        return self.forward_cached(dino_features, x_hydro, x_spatial=x_spatial)

    def cache_dino_embeddings(
        self,
        dataloader_or_batches: Iterable[Any],
        cache_dir: str | Path,
        file_format: str = "pt",
        include_spatial: bool = False,
        device: str | torch.device | None = None,
        prefix: str = "sample",
    ) -> list[Path]:
        """Pre-extract DINOv2 intermediate embeddings `(4, 384, 16, 16)` + hydro/masks to disk.

        Runs the spatial adapter and frozen DINOv2 backbone under `torch.no_grad()`
        in eval mode and saves one `.pt` or `.npz` file per sample for fast CPU training.
        """
        fmt = file_format.lower().lstrip(".")
        if fmt not in {"pt", "npz"}:
            raise ValueError(f"Unsupported file_format '{file_format}'. Expected 'pt' or 'npz'.")

        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target_device = (
            torch.device(device)
            if device is not None
            else next(self.parameters()).device
        )

        was_training = self.training
        saved_paths: list[Path] = []
        sample_idx = 0

        self.eval()
        try:
            with torch.no_grad():
                for batch in dataloader_or_batches:
                    x_terrain, x_sar, x_hydro, y_flood, y_landslide = _unpack_batch(batch)

                    if x_terrain.ndim == 3:
                        x_terrain = x_terrain.unsqueeze(0)
                    if x_sar.ndim == 3:
                        x_sar = x_sar.unsqueeze(0)
                    if x_hydro.ndim == 3:
                        x_hydro = x_hydro.unsqueeze(0)
                    if y_flood is not None and y_flood.ndim == 3:
                        y_flood = y_flood.unsqueeze(0)
                    if y_landslide is not None and y_landslide.ndim == 3:
                        y_landslide = y_landslide.unsqueeze(0)

                    self._validate_spatial_inputs(x_terrain, x_sar)
                    x_spatial = torch.cat([x_terrain, x_sar], dim=1)

                    feats = self._extract_dino_from_spatial(x_spatial.to(target_device))
                    stacked_embeddings = torch.stack(feats, dim=1).detach().cpu()

                    x_hydro_cpu = x_hydro.detach().cpu()
                    x_spatial_cpu = x_spatial.detach().cpu() if include_spatial else None
                    y_flood_cpu = y_flood.detach().cpu() if y_flood is not None else None
                    y_landslide_cpu = (
                        y_landslide.detach().cpu() if y_landslide is not None else None
                    )

                    batch_size = stacked_embeddings.shape[0]
                    for i in range(batch_size):
                        payload: dict[str, torch.Tensor] = {
                            "dino_embeddings": stacked_embeddings[i],
                            "x_hydro": x_hydro_cpu[i],
                        }
                        if y_flood_cpu is not None:
                            payload["y_flood"] = y_flood_cpu[i]
                        if y_landslide_cpu is not None:
                            payload["y_landslide"] = y_landslide_cpu[i]
                        if x_spatial_cpu is not None:
                            payload["x_spatial"] = x_spatial_cpu[i]

                        out_path = out_dir / f"{prefix}_{sample_idx:06d}.{fmt}"
                        if fmt == "pt":
                            torch.save(payload, out_path)
                        else:
                            np.savez(
                                out_path,
                                **{k: v.numpy() for k, v in payload.items()},
                            )
                        saved_paths.append(out_path)
                        sample_idx += 1
        finally:
            self.train(was_training)

        return saved_paths


def _unpack_batch(
    batch: Any,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Normalize tuple or dict batches into `(x_terrain, x_sar, x_hydro, y_flood, y_landslide)`."""
    if isinstance(batch, Mapping):
        return (
            batch["x_terrain"],
            batch["x_sar"],
            batch["x_hydro"],
            batch.get("y_flood"),
            batch.get("y_landslide"),
        )
    if isinstance(batch, (tuple, list)):
        if len(batch) == 5:
            return batch[0], batch[1], batch[2], batch[3], batch[4]
        if len(batch) == 3:
            return batch[0], batch[1], batch[2], None, None
    raise ValueError(
        "Batch must be a 3-tuple, 5-tuple, or mapping with keys 'x_terrain', 'x_sar', 'x_hydro'."
    )
