"""Unit and integration verification tests for DINOv2MultiModalFusionNet and DualHeadMultiHazardLoss."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.models import (
    CachedEmbeddingDataset,
    DINOv2MultiModalFusionNet,
    HydroResidualBranch,
    MultiScaleDINOv2Decoder,
    ResidualConvBlock,
    SegmentationHead,
    SqueezeAndExcitation,
)
from src.training import (
    CombinedFocalDiceLoss,
    DiceLoss,
    DualHeadMultiHazardLoss,
    FocalLoss,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


class TestDINOv2MultiModalFusionNet(unittest.TestCase):
    """Verify frozen DINOv2 fusion architecture, gradients, and embedding caching."""

    def test_from_config_architecture_and_dummy_forward(self) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)

        with patch("torch.hub.load", side_effect=AssertionError("torch.hub.load must not be called")):
            model = DINOv2MultiModalFusionNet.from_config(
                cfg,
                pretrained_dino=False,
                backbone_source="timm",
            )

        self.assertEqual(model.in_terrain, 6)
        self.assertEqual(model.in_sar, 5)
        self.assertEqual(model.in_hydro, 5)
        self.assertEqual(model.in_spatial, 11)
        self.assertEqual(model.dino_layers, (3, 6, 9, 11))

        # Verify 1x1 Conv + BN + GELU spatial adapter + ImageNet normalization buffers
        adapter_layers = list(model.spatial_adapter)
        self.assertIsInstance(adapter_layers[0], torch.nn.Conv2d)
        self.assertEqual(adapter_layers[0].in_channels, 11)
        self.assertEqual(adapter_layers[0].out_channels, 3)
        self.assertEqual(adapter_layers[0].kernel_size, (1, 1))
        self.assertIsInstance(adapter_layers[1], torch.nn.BatchNorm2d)
        self.assertEqual(adapter_layers[1].num_features, 3)
        self.assertIsInstance(adapter_layers[2], torch.nn.GELU)
        self.assertEqual(tuple(model.imagenet_mean.shape), (1, 3, 1, 1))
        self.assertEqual(tuple(model.imagenet_std.shape), (1, 3, 1, 1))

        # Verify core submodules and frozen backbone
        self.assertIsInstance(model.decoder, MultiScaleDINOv2Decoder)
        self.assertIsInstance(model.hydro_branch, HydroResidualBranch)
        self.assertIsInstance(model.se_fusion, SqueezeAndExcitation)
        self.assertIsInstance(model.head_flood, SegmentationHead)
        self.assertIsInstance(model.head_landslide, SegmentationHead)
        self.assertFalse(model.dino_backbone.training)
        self.assertTrue(
            all(not param.requires_grad for param in model.dino_backbone.parameters())
        )

        torch.manual_seed(0)
        x_terrain = torch.randn(2, 6, 224, 224, dtype=torch.float32)
        x_sar = torch.randn(2, 5, 224, 224, dtype=torch.float32)
        x_hydro = torch.randn(2, 5, 224, 224, dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            dino_feats = model.extract_dino_features(x_terrain, x_sar)
            self.assertEqual(len(dino_feats), 4)
            for feat in dino_feats:
                self.assertEqual(tuple(feat.shape), (2, 384, 16, 16))
                self.assertTrue(torch.isfinite(feat).all())

            flood_prob, landslide_prob = model(x_terrain, x_sar, x_hydro)

        for prob in (flood_prob, landslide_prob):
            self.assertEqual(tuple(prob.shape), (2, 1, 224, 224))
            self.assertEqual(prob.dtype, torch.float32)
            self.assertTrue(torch.isfinite(prob).all())
            self.assertGreaterEqual(float(prob.min().item()), 0.0)
            self.assertLessEqual(float(prob.max().item()), 1.0)

    def test_train_mode_backward_and_frozen_backbone_preserved(self) -> None:
        torch.manual_seed(42)
        model = DINOv2MultiModalFusionNet(pretrained_dino=False, backbone_source="timm")

        # Toggling eval -> train must keep dino_backbone locked in eval mode
        model.eval()
        model.train(True)
        self.assertTrue(model.training)
        self.assertFalse(model.dino_backbone.training)
        self.assertTrue(
            all(not submod.training for submod in model.dino_backbone.modules())
        )
        self.assertTrue(model.spatial_adapter.training)
        self.assertTrue(model.decoder.training)
        self.assertTrue(model.hydro_branch.training)
        self.assertTrue(model.se_fusion.training)
        self.assertTrue(model.fusion_conv.training)
        self.assertTrue(model.head_flood.training)
        self.assertTrue(model.head_landslide.training)

        x_terrain = torch.randn(2, 6, 224, 224, dtype=torch.float32)
        x_sar = torch.randn(2, 5, 224, 224, dtype=torch.float32)
        x_hydro = torch.randn(2, 5, 224, 224, dtype=torch.float32)
        y_flood = torch.randint(0, 2, (2, 1, 224, 224), dtype=torch.int64).float()
        y_landslide = torch.randint(0, 2, (2, 1, 224, 224), dtype=torch.int64).float()

        criterion = DualHeadMultiHazardLoss(return_components=True)
        flood_prob, landslide_prob = model(x_terrain, x_sar, x_hydro)
        total_loss, loss_flood, loss_landslide = criterion(
            flood_prob, landslide_prob, y_flood, y_landslide
        )

        for scalar in (total_loss, loss_flood, loss_landslide):
            self.assertEqual(scalar.ndim, 0)
            self.assertTrue(torch.isfinite(scalar).item())
            self.assertGreaterEqual(float(scalar.item()), 0.0)

        model.zero_grad(set_to_none=True)
        total_loss.backward()

        # Backbone remains frozen with no gradients
        for name, param in model.dino_backbone.named_parameters():
            self.assertFalse(param.requires_grad, msg=f"Backbone param {name} unfrozen")
            self.assertIsNone(param.grad, msg=f"Backbone param {name} received grad")

        # Trainable components receive finite, non-None, non-zero gradients
        trainable_modules = {
            "spatial_adapter": model.spatial_adapter,
            "decoder": model.decoder,
            "hydro_branch": model.hydro_branch,
            "se_fusion": model.se_fusion,
            "fusion_conv": model.fusion_conv,
            "head_flood": model.head_flood,
            "head_landslide": model.head_landslide,
        }
        for mod_name, module in trainable_modules.items():
            params = [p for p in module.parameters() if p.requires_grad]
            self.assertGreater(len(params), 0, msg=f"{mod_name} has no trainable params")
            grad_norm_sum = 0.0
            for idx, param in enumerate(params):
                self.assertIsNotNone(
                    param.grad, msg=f"{mod_name} param[{idx}] missing grad"
                )
                self.assertTrue(
                    torch.isfinite(param.grad).all().item(),
                    msg=f"{mod_name} param[{idx}] has non-finite grad",
                )
                grad_norm_sum += float(param.grad.abs().sum().item())
            self.assertGreater(
                grad_norm_sum, 0.0, msg=f"{mod_name} received all-zero gradients"
            )

    def test_cache_dino_embeddings_and_cached_forward(self) -> None:
        torch.manual_seed(7)
        model = DINOv2MultiModalFusionNet(pretrained_dino=False, backbone_source="timm")
        model.train(True)

        batches = [
            (
                torch.randn(2, 6, 224, 224),
                torch.randn(2, 5, 224, 224),
                torch.randn(2, 5, 224, 224),
                torch.randint(0, 2, (2, 1, 224, 224)).float(),
                torch.randint(0, 2, (2, 1, 224, 224)).float(),
            ),
            (
                torch.randn(1, 6, 224, 224),
                torch.randn(1, 5, 224, 224),
                torch.randn(1, 5, 224, 224),
                torch.randint(0, 2, (1, 1, 224, 224)).float(),
                torch.randint(0, 2, (1, 1, 224, 224)).float(),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Test .pt caching with spatial skip tensors included
            pt_dir = tmp_path / "cache_pt"
            pt_paths = model.cache_dino_embeddings(
                batches,
                cache_dir=pt_dir,
                file_format="pt",
                include_spatial=True,
                prefix="tile",
            )
            self.assertEqual(len(pt_paths), 3)
            self.assertTrue(all(p.exists() and p.suffix == ".pt" for p in pt_paths))

            # Outer training flag preserved, backbone still eval
            self.assertTrue(model.training)
            self.assertFalse(model.dino_backbone.training)

            pt_dataset = CachedEmbeddingDataset(pt_dir)
            self.assertEqual(len(pt_dataset), 3)
            sample = pt_dataset[0]
            self.assertEqual(tuple(sample["dino_embeddings"].shape), (4, 384, 16, 16))
            self.assertEqual(tuple(sample["x_hydro"].shape), (5, 224, 224))
            self.assertEqual(tuple(sample["x_spatial"].shape), (11, 224, 224))
            self.assertEqual(tuple(sample["y_flood"].shape), (1, 224, 224))
            self.assertEqual(tuple(sample["y_landslide"].shape), (1, 224, 224))
            for tensor in sample.values():
                self.assertTrue(torch.isfinite(tensor).all())

            # Test .npz caching without spatial skip tensors
            npz_dir = tmp_path / "cache_npz"
            npz_paths = model.cache_dino_embeddings(
                batches,
                cache_dir=npz_dir,
                file_format="npz",
                include_spatial=False,
                prefix="tile",
            )
            self.assertEqual(len(npz_paths), 3)
            self.assertTrue(all(p.exists() and p.suffix == ".npz" for p in npz_paths))
            with np.load(npz_paths[0]) as npz_data:
                self.assertEqual(
                    set(npz_data.files),
                    {"dino_embeddings", "x_hydro", "y_flood", "y_landslide"},
                )
                self.assertEqual(npz_data["dino_embeddings"].shape, (4, 384, 16, 16))

            # Verify CachedEmbeddingDataset + DataLoader + forward_cached + loss backward
            loader = DataLoader(pt_dataset, batch_size=2, shuffle=False)
            batch = next(iter(loader))
            flood_prob, landslide_prob = model.forward_cached(
                batch["dino_embeddings"],
                batch["x_hydro"],
                x_spatial=batch["x_spatial"],
            )
            self.assertEqual(tuple(flood_prob.shape), (2, 1, 224, 224))
            self.assertEqual(tuple(landslide_prob.shape), (2, 1, 224, 224))
            self.assertTrue(torch.isfinite(flood_prob).all())
            self.assertTrue(torch.isfinite(landslide_prob).all())
            self.assertGreaterEqual(float(flood_prob.min().item()), 0.0)
            self.assertLessEqual(float(flood_prob.max().item()), 1.0)
            self.assertGreaterEqual(float(landslide_prob.min().item()), 0.0)
            self.assertLessEqual(float(landslide_prob.max().item()), 1.0)

            loss = DualHeadMultiHazardLoss(return_components=False)(
                flood_prob,
                landslide_prob,
                batch["y_flood"],
                batch["y_landslide"],
            )
            self.assertTrue(torch.isfinite(loss).item())
            model.zero_grad(set_to_none=True)
            loss.backward()
            for mod in (
                model.decoder,
                model.hydro_branch,
                model.se_fusion,
                model.head_flood,
                model.head_landslide,
            ):
                for param in mod.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())

    def test_exported_building_blocks(self) -> None:
        block = ResidualConvBlock(16)
        x = torch.randn(2, 16, 32, 32)
        self.assertEqual(tuple(block(x).shape), (2, 16, 32, 32))


class TestDualHeadMultiHazardLoss(unittest.TestCase):
    """Verify Binary Focal Loss, Soft Dice Loss, and DualHeadMultiHazardLoss behavior."""

    def test_focal_dice_reference_math_and_dual_weights(self) -> None:
        preds_f = torch.tensor([[[[0.8, 0.2], [0.6, 0.1]]]], dtype=torch.float32)
        targets_f = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]], dtype=torch.float32)
        preds_l = torch.tensor([[[[0.3, 0.7], [0.4, 0.9]]]], dtype=torch.float32)
        targets_l = torch.tensor([[[[0.0, 1.0], [1.0, 1.0]]]], dtype=torch.float32)

        focal = FocalLoss(alpha=0.25, gamma=2.0, eps=1e-6)
        dice = DiceLoss(smooth=1e-6)
        combined = CombinedFocalDiceLoss(
            alpha=0.25,
            gamma=2.0,
            smooth=1e-6,
            focal_weight=0.5,
            dice_weight=0.5,
        )
        dual_components = DualHeadMultiHazardLoss(
            flood_weight=1.0,
            landslide_weight=1.2,
            alpha=0.25,
            gamma=2.0,
            focal_weight=0.5,
            dice_weight=0.5,
            smooth=1e-6,
            return_components=True,
        )
        dual_scalar = DualHeadMultiHazardLoss(
            flood_weight=1.0,
            landslide_weight=1.2,
            alpha=0.25,
            gamma=2.0,
            focal_weight=0.5,
            dice_weight=0.5,
            smooth=1e-6,
            return_components=False,
        )

        # Independent Focal reference calculation
        pt = preds_f * targets_f + (1.0 - preds_f) * (1.0 - targets_f)
        alpha_t = 0.25 * targets_f + 0.75 * (1.0 - targets_f)
        expected_focal = (-alpha_t * ((1.0 - pt) ** 2.0) * torch.log(pt)).mean()
        self.assertAlmostEqual(
            float(focal(preds_f, targets_f).item()),
            float(expected_focal.item()),
            places=6,
        )

        # Independent Soft Dice reference calculation
        inter = (preds_f * targets_f).sum()
        denom = preds_f.sum() + targets_f.sum()
        expected_dice = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
        self.assertAlmostEqual(
            float(dice(preds_f, targets_f).item()),
            float(expected_dice.item()),
            places=6,
        )

        expected_comb_f = 0.5 * expected_focal + 0.5 * expected_dice
        self.assertAlmostEqual(
            float(combined(preds_f, targets_f).item()),
            float(expected_comb_f.item()),
            places=6,
        )

        total, loss_f, loss_l = dual_components(preds_f, preds_l, targets_f, targets_l)
        self.assertAlmostEqual(
            float(loss_f.item()), float(combined(preds_f, targets_f).item()), places=6
        )
        self.assertAlmostEqual(
            float(loss_l.item()), float(combined(preds_l, targets_l).item()), places=6
        )
        self.assertAlmostEqual(
            float(total.item()),
            float((1.0 * loss_f + 1.2 * loss_l).item()),
            places=6,
        )
        scalar_out = dual_scalar(preds_f, preds_l, targets_f, targets_l)
        self.assertIsInstance(scalar_out, torch.Tensor)
        self.assertEqual(scalar_out.ndim, 0)
        self.assertAlmostEqual(float(scalar_out.item()), float(total.item()), places=6)

    def test_edge_cases_zero_one_masks_and_extreme_probs(self) -> None:
        criterion = DualHeadMultiHazardLoss(return_components=True)
        focal = FocalLoss(alpha=0.25, gamma=2.0)
        dice = DiceLoss(smooth=1e-6)

        all_zeros = torch.zeros((2, 1, 224, 224), dtype=torch.float32)
        all_ones = torch.ones((2, 1, 224, 224), dtype=torch.float32)
        mixed_targets = torch.cat(
            [
                torch.zeros((1, 1, 224, 224), dtype=torch.float32),
                torch.ones((1, 1, 224, 224), dtype=torch.float32),
            ],
            dim=0,
        )

        target_cases = [
            ("all_zeros", all_zeros, all_zeros),
            ("all_ones", all_ones, all_ones),
            ("mixed", mixed_targets, 1.0 - mixed_targets),
        ]

        prob_builders = [
            ("exact_zero", lambda: torch.zeros((2, 1, 224, 224), dtype=torch.float32)),
            ("exact_one", lambda: torch.ones((2, 1, 224, 224), dtype=torch.float32)),
            ("near_zero", lambda: torch.full((2, 1, 224, 224), 1e-8, dtype=torch.float32)),
            (
                "near_one",
                lambda: torch.full((2, 1, 224, 224), 1.0 - 1e-7, dtype=torch.float32),
            ),
            (
                "sigmoid_neg30",
                lambda: torch.full((2, 1, 224, 224), -30.0, dtype=torch.float32),
            ),
            (
                "sigmoid_pos30",
                lambda: torch.full((2, 1, 224, 224), 30.0, dtype=torch.float32),
            ),
            (
                "interior_probs",
                lambda: torch.linspace(-4.0, 4.0, 2 * 224 * 224, dtype=torch.float32).view(
                    2, 1, 224, 224
                ),
            ),
        ]

        for target_name, y_flood, y_landslide in target_cases:
            for prob_name, make_tensor in prob_builders:
                is_logit = prob_name.startswith("sigmoid_") or prob_name == "interior_probs"

                raw_f = make_tensor().detach().requires_grad_(True)
                raw_l = make_tensor().detach().requires_grad_(True)
                pred_f = torch.sigmoid(raw_f) if is_logit else raw_f
                pred_l = torch.sigmoid(raw_l) if is_logit else raw_l

                total_loss, loss_f, loss_l = criterion(
                    pred_f, pred_l, y_flood, y_landslide
                )

                for loss_val in (total_loss, loss_f, loss_l):
                    self.assertEqual(loss_val.ndim, 0)
                    self.assertTrue(
                        torch.isfinite(loss_val).item(),
                        msg=f"Non-finite dual loss for {target_name}/{prob_name}",
                    )
                    self.assertGreaterEqual(float(loss_val.item()), 0.0)

                total_loss.backward()
                self.assertIsNotNone(raw_f.grad)
                self.assertIsNotNone(raw_l.grad)
                self.assertTrue(
                    torch.isfinite(raw_f.grad).all().item(),
                    msg=f"Non-finite flood grad for {target_name}/{prob_name}",
                )
                self.assertTrue(
                    torch.isfinite(raw_l.grad).all().item(),
                    msg=f"Non-finite landslide grad for {target_name}/{prob_name}",
                )

                # Verify standalone FocalLoss and DiceLoss also stay finite
                raw_standalone = make_tensor().detach().requires_grad_(True)
                pred_standalone = (
                    torch.sigmoid(raw_standalone) if is_logit else raw_standalone
                )
                loss_focal = focal(pred_standalone, y_flood)
                loss_dice = dice(pred_standalone, y_flood)
                self.assertTrue(torch.isfinite(loss_focal).item())
                self.assertTrue(torch.isfinite(loss_dice).item())
                (loss_focal + loss_dice).backward()
                self.assertIsNotNone(raw_standalone.grad)
                self.assertTrue(torch.isfinite(raw_standalone.grad).all().item())


if __name__ == "__main__":
    unittest.main()
