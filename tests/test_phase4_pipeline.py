"""Comprehensive Phase 4 verification tests for evaluation, training, inference, and dashboard."""

from __future__ import annotations

import ast
import base64
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import warnings

import folium
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Compression
from rasterio.transform import from_origin
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from streamlit.testing.v1 import AppTest
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

from app.dashboard import (
    build_hazard_folium_map,
    compute_hazard_statistics,
    discover_hazard_maps,
    generate_demo_hazard_raster,
    load_project_config,
    probability_to_rgba,
    reproject_hazard_bands_to_wgs84,
    rgba_to_png_data_uri,
)
from src.evaluation.metrics import (
    compute_binary_metrics,
    compute_dual_head_metrics,
    evaluate_model,
    main as metrics_cli_main,
)
from src.inference.predict_map import (
    BAND_DESCRIPTIONS,
    OUTPUT_NODATA,
    build_hann_weight_window,
    generate_synthetic_scene_geotiff,
    load_trained_model,
    predict_geotiff,
)
from src.models.fusion_net import DINOv2MultiModalFusionNet
from src.training.losses import DualHeadMultiHazardLoss
from src.training.train import (
    apply_experiment_ablation,
    generate_synthetic_scenes,
    run_training,
    train_one_epoch,
    validate_one_epoch,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def _load_repo_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class TestNoMatplotlibImports(unittest.TestCase):
    """Ensure zero matplotlib imports exist anywhere in src/, app/, or tests/."""

    def test_zero_matplotlib_imports(self) -> None:
        offending: list[tuple[str, int]] = []
        for folder in ("src", "app", "tests"):
            for py_path in sorted((REPO_ROOT / folder).rglob("*.py")):
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import) and any(
                        "matplotlib" in alias.name for alias in node.names
                    ):
                        offending.append((str(py_path.relative_to(REPO_ROOT)), node.lineno))
                    elif isinstance(node, ast.ImportFrom) and node.module and "matplotlib" in node.module:
                        offending.append((str(py_path.relative_to(REPO_ROOT)), node.lineno))
        self.assertEqual(offending, [], msg=f"Unexpected matplotlib imports: {offending}")


class TestEvaluationMetrics(unittest.TestCase):
    """Verify binary metrics, edge cases, dual-head metrics, and evaluate_model."""

    def test_binary_metrics_match_manual_and_sklearn(self) -> None:
        preds = np.array([[0.90, 0.70, 0.20], [0.60, 0.40, 0.10]], dtype=np.float32)
        targets = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        # threshold=0.5 -> pred=[1,1,0,1,0,0], true=[1,0,1,1,0,0]
        # TP=2, FP=1, FN=1, TN=2
        expected_iou = 2.0 / (2.0 + 1.0 + 1.0)
        expected_f1 = (2.0 * 2.0) / (2.0 * 2.0 + 1.0 + 1.0)
        expected_precision = 2.0 / 3.0
        expected_recall = 2.0 / 3.0

        y_true_flat = targets.reshape(-1).astype(np.int64)
        y_prob_flat = preds.reshape(-1).astype(np.float64)
        expected_pr_auc = float(average_precision_score(y_true_flat, y_prob_flat))
        expected_roc_auc = float(roc_auc_score(y_true_flat, y_prob_flat))
        expected_brier = float(brier_score_loss(y_true_flat, y_prob_flat))

        for pred_in, target_in in (
            (preds, targets),
            (torch.from_numpy(preds).view(1, 1, 2, 3), torch.from_numpy(targets).view(1, 1, 2, 3)),
        ):
            res = compute_binary_metrics(pred_in, target_in, threshold=0.5)
            self.assertEqual(res["tp"], 2)
            self.assertEqual(res["fp"], 1)
            self.assertEqual(res["fn"], 1)
            self.assertEqual(res["tn"], 2)
            self.assertAlmostEqual(res["iou"], expected_iou, places=6)
            self.assertAlmostEqual(res["csi"], expected_iou, places=6)
            self.assertAlmostEqual(res["f1"], expected_f1, places=6)
            self.assertAlmostEqual(res["precision"], expected_precision, places=6)
            self.assertAlmostEqual(res["recall"], expected_recall, places=6)
            self.assertAlmostEqual(res["pr_auc"], expected_pr_auc, places=6)
            self.assertAlmostEqual(res["roc_auc"], expected_roc_auc, places=6)
            self.assertAlmostEqual(res["brier_score"], expected_brier, places=6)

    def test_single_class_and_degenerate_edge_cases_no_warnings(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Case 1: All negative targets and all negative predictions (empty union)
            m_empty = compute_binary_metrics(
                np.array([0.1, 0.2, 0.05, 0.3], dtype=np.float32),
                np.zeros(4, dtype=np.float32),
            )
            self.assertEqual(m_empty["iou"], 1.0)
            self.assertEqual(m_empty["csi"], 1.0)
            self.assertEqual(m_empty["f1"], 1.0)
            self.assertEqual(m_empty["precision"], 1.0)
            self.assertEqual(m_empty["recall"], 1.0)
            self.assertEqual(m_empty["pr_auc"], 0.0)
            self.assertTrue(math.isnan(m_empty["roc_auc"]))
            self.assertTrue(math.isfinite(m_empty["brier_score"]))

            # Case 2: All negative targets with false positives
            m_fp_only = compute_binary_metrics(
                np.array([0.8, 0.2, 0.9, 0.1], dtype=np.float32),
                np.zeros(4, dtype=np.float32),
            )
            self.assertEqual(m_fp_only["iou"], 0.0)
            self.assertEqual(m_fp_only["csi"], 0.0)
            self.assertEqual(m_fp_only["f1"], 0.0)
            self.assertEqual(m_fp_only["precision"], 0.0)
            self.assertEqual(m_fp_only["recall"], 0.0)
            self.assertEqual(m_fp_only["pr_auc"], 0.0)
            self.assertTrue(math.isnan(m_fp_only["roc_auc"]))

            # Case 3: All positive targets
            m_all_pos = compute_binary_metrics(
                np.array([0.9, 0.6, 0.2, 0.8], dtype=np.float32),
                np.ones(4, dtype=np.float32),
            )
            self.assertAlmostEqual(m_all_pos["iou"], 0.75, places=6)
            self.assertAlmostEqual(m_all_pos["recall"], 0.75, places=6)
            self.assertEqual(m_all_pos["precision"], 1.0)
            self.assertEqual(m_all_pos["pr_auc"], 1.0)
            self.assertTrue(math.isnan(m_all_pos["roc_auc"]))

            # Case 4: Dual-head where one head is single-class and the other is mixed
            dual_partial = compute_dual_head_metrics(
                pred_flood=np.array([0.9, 0.1, 0.8, 0.2], dtype=np.float32),
                pred_landslide=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
                target_flood=np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
                target_landslide=np.zeros(4, dtype=np.float32),
            )
            self.assertEqual(dual_partial["mean_roc_auc"], dual_partial["flood"]["roc_auc"])
            self.assertTrue(math.isnan(dual_partial["landslide"]["roc_auc"]))

            # Case 5: Dual-head where both heads are single-class
            dual_both_single = compute_dual_head_metrics(
                pred_flood=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
                pred_landslide=np.array([0.6, 0.7, 0.8, 0.9], dtype=np.float32),
                target_flood=np.zeros(4, dtype=np.float32),
                target_landslide=np.ones(4, dtype=np.float32),
            )
            self.assertTrue(math.isnan(dual_both_single["mean_roc_auc"]))

        bad_warnings = [
            w for w in caught if issubclass(w.category, (RuntimeWarning, UserWarning))
        ]
        self.assertEqual(bad_warnings, [], msg=[str(w.message) for w in bad_warnings])

    def test_evaluate_model_standard_and_cli_trial(self) -> None:
        torch.manual_seed(11)
        cfg = _load_repo_config()
        model = DINOv2MultiModalFusionNet.from_config(
            cfg, pretrained_dino=False, backbone_source="timm"
        )
        model.train(True)

        # Unequal batch sizes (2 + 1 = 3 samples) to verify exact sample weighting
        x_t = torch.randn(3, 6, 224, 224)
        x_s = torch.randn(3, 5, 224, 224)
        x_h = torch.randn(3, 5, 224, 224)
        y_f = torch.randint(0, 2, (3, 1, 224, 224)).float()
        y_l = torch.randint(0, 2, (3, 1, 224, 224)).float()

        loader = DataLoader(TensorDataset(x_t, x_s, x_h, y_f, y_l), batch_size=2, shuffle=False)
        criterion = DualHeadMultiHazardLoss(return_components=True)

        eval_res = evaluate_model(model, loader, criterion=criterion, device="cpu", threshold=0.5)
        self.assertFalse(model.training)
        self.assertEqual(eval_res["num_samples"], 3)
        self.assertEqual(eval_res["num_batches"], 2)
        for key in ("loss", "loss_flood", "loss_landslide", "mean_iou", "mean_f1", "mean_csi", "mean_brier_score"):
            self.assertIn(key, eval_res)
            self.assertTrue(math.isfinite(eval_res[key]))

        # Cross-check concatenated global metrics and sample-weighted loss
        with torch.no_grad():
            pf_all, pl_all = model(x_t, x_s, x_h)
        expected_metrics = compute_dual_head_metrics(pf_all, pl_all, y_f, y_l, threshold=0.5)
        self.assertAlmostEqual(eval_res["mean_iou"], expected_metrics["mean_iou"], places=5)
        self.assertAlmostEqual(eval_res["mean_brier_score"], expected_metrics["mean_brier_score"], places=5)

        l1, lf1, ll1 = criterion(pf_all[:2], pl_all[:2], y_f[:2], y_l[:2])
        l2, lf2, ll2 = criterion(pf_all[2:], pl_all[2:], y_f[2:], y_l[2:])
        expected_loss = (2.0 * float(l1.item()) + 1.0 * float(l2.item())) / 3.0
        self.assertAlmostEqual(eval_res["loss"], expected_loss, places=5)

        # Dict-batch evaluation without criterion
        dict_loader = [
            {"x_terrain": x_t[:2], "x_sar": x_s[:2], "x_hydro": x_h[:2], "y_flood": y_f[:2], "y_landslide": y_l[:2]},
        ]
        dict_res = evaluate_model(model, dict_loader, criterion=None, device="cpu")
        self.assertEqual(dict_res["num_samples"], 2)
        self.assertNotIn("loss", dict_res)

        # Cached-embedding evaluation via model.forward_cached
        with torch.no_grad():
            dino_feats = model.extract_dino_features(x_t[:2], x_s[:2])
        cached_loader = [
            {
                "dino_embeddings": torch.stack(dino_feats, dim=1),
                "x_hydro": x_h[:2],
                "x_spatial": torch.cat([x_t[:2], x_s[:2]], dim=1),
                "y_flood": y_f[:2],
                "y_landslide": y_l[:2],
            }
        ]
        cached_res = evaluate_model(model, cached_loader, criterion=criterion, device="cpu")
        self.assertEqual(cached_res["num_samples"], 2)
        self.assertAlmostEqual(cached_res["mean_brier_score"], dict_res["mean_brier_score"], places=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "metrics_trial.json"
            cli_metrics = metrics_cli_main(
                ["--trial", "--num-samples", "2", "--batch-size", "2", "--output-json", str(out_json)]
            )
            self.assertTrue(out_json.is_file())
            loaded_json = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_json["mode"], "trial")
            self.assertEqual(loaded_json["num_samples"], cli_metrics["num_samples"])


class TestTrainingPipeline(unittest.TestCase):
    """Verify ablation masking, AMP CPU guard, LR scheduler, checkpointing, and cached training."""

    def test_apply_experiment_ablation(self) -> None:
        x_t = torch.ones(2, 6, 8, 8)
        x_s = torch.full((2, 5, 8, 8), 2.0)
        x_h = torch.full((2, 5, 8, 8), 3.0)

        t_f, s_f, h_f = apply_experiment_ablation(x_t, x_s, x_h, "full_fusion")
        self.assertTrue(torch.equal(t_f, x_t))
        self.assertTrue(torch.equal(s_f, x_s))
        self.assertTrue(torch.equal(h_f, x_h))

        t_st, s_st, h_st = apply_experiment_ablation(x_t, x_s, x_h, "sar_terrain")
        self.assertTrue(torch.equal(t_st, x_t))
        self.assertTrue(torch.equal(s_st, x_s))
        self.assertTrue(torch.equal(h_st, torch.zeros_like(x_h)))

        t_to, s_to, h_to = apply_experiment_ablation(x_t, x_s, x_h, "terrain_only")
        self.assertTrue(torch.equal(t_to, x_t))
        self.assertTrue(torch.equal(s_to, torch.zeros_like(x_s)))
        self.assertTrue(torch.equal(h_to, torch.zeros_like(x_h)))
        # Ensure original inputs were not mutated
        self.assertTrue(torch.all(x_s == 2.0))
        self.assertTrue(torch.all(x_h == 3.0))

        with self.assertRaises(ValueError):
            apply_experiment_ablation(x_t, x_s, x_h, "invalid_exp")

    def test_run_training_amp_cpu_guard_lr_and_checkpoints(self) -> None:
        torch.manual_seed(17)
        cfg = _load_repo_config()
        model = DINOv2MultiModalFusionNet.from_config(
            cfg, pretrained_dino=False, backbone_source="timm"
        )
        backbone_before = {
            k: v.detach().clone() for k, v in model.dino_backbone.state_dict().items()
        }
        decoder_before = model.decoder.deep_proj[0].weight.detach().clone()

        x_t = torch.randn(2, 6, 224, 224)
        x_s = torch.randn(2, 5, 224, 224)
        x_h = torch.randn(2, 5, 224, 224)
        y_f = torch.randint(0, 2, (2, 1, 224, 224)).float()
        y_l = torch.randint(0, 2, (2, 1, 224, 224)).float()
        loader = DataLoader(TensorDataset(x_t, x_s, x_h, y_f, y_l), batch_size=2, shuffle=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "checkpoints_sar_terrain"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                summary = run_training(
                    config=cfg,
                    train_loader=loader,
                    val_loader=loader,
                    model=model,
                    experiment="sar_terrain",
                    checkpoint_dir=ckpt_dir,
                    epochs=2,
                    learning_rate=3e-4,
                    mixed_precision=True,
                    device="cpu",
                )
            bad_warnings = [
                w for w in caught if issubclass(w.category, (RuntimeWarning, UserWarning))
            ]
            self.assertEqual(bad_warnings, [], msg=[str(w.message) for w in bad_warnings])

            self.assertFalse(summary["amp_enabled"])
            self.assertEqual(summary["device"], "cpu")
            self.assertEqual(summary["experiment"], "sar_terrain")
            self.assertEqual(len(summary["history"]), 2)

            # Verify CosineAnnealingLR progression: epoch 1 -> epoch 2 -> eta_min=1e-6
            ep1, ep2 = summary["history"][0], summary["history"][1]
            self.assertAlmostEqual(ep1["lr"], 3e-4, places=8)
            self.assertLess(ep2["lr"], ep1["lr"])
            self.assertAlmostEqual(ep2["next_lr"], 1e-6, places=8)

            # Verify frozen backbone untouched while trainable decoder updated
            for key, before_tensor in backbone_before.items():
                self.assertTrue(
                    torch.equal(model.dino_backbone.state_dict()[key], before_tensor),
                    msg=f"Frozen backbone weight {key} changed during training",
                )
            self.assertFalse(
                torch.allclose(model.decoder.deep_proj[0].weight.detach(), decoder_before)
            )
            self.assertFalse(model.dino_backbone.training)

            # Verify checkpoints and training_history.json
            best_path = ckpt_dir / "best_model.pt"
            last_path = ckpt_dir / "last_model.pt"
            history_path = ckpt_dir / "training_history.json"
            self.assertTrue(best_path.is_file())
            self.assertTrue(last_path.is_file())
            self.assertTrue(history_path.is_file())

            ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
            expected_keys = {
                "epoch",
                "experiment",
                "model_state_dict",
                "optimizer_state_dict",
                "scheduler_state_dict",
                "val_loss",
                "val_metrics",
                "config",
            }
            self.assertEqual(set(ckpt.keys()), expected_keys)
            self.assertEqual(ckpt["experiment"], "sar_terrain")
            self.assertIn(ckpt["epoch"], (1, 2))
            self.assertTrue(math.isfinite(ckpt["val_loss"]))

            history_json = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history_json["experiment"], "sar_terrain")
            self.assertFalse(history_json["amp_enabled"])
            self.assertEqual(len(history_json["history"]), 2)

    def test_train_val_helpers_and_cached_embeddings_flow(self) -> None:
        torch.manual_seed(23)
        cfg = _load_repo_config()
        model = DINOv2MultiModalFusionNet.from_config(
            cfg, pretrained_dino=False, backbone_source="timm"
        )
        criterion = DualHeadMultiHazardLoss(return_components=True)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_scenes, val_scenes, _ = generate_synthetic_scenes(
                tmp / "scenes", height=256, width=256, seed=7
            )
            # Standalone train_one_epoch & validate_one_epoch check
            x_t = torch.randn(2, 6, 224, 224)
            x_s = torch.randn(2, 5, 224, 224)
            x_h = torch.randn(2, 5, 224, 224)
            y_f = torch.randint(0, 2, (2, 1, 224, 224)).float()
            y_l = torch.randint(0, 2, (2, 1, 224, 224)).float()
            quick_loader = DataLoader(TensorDataset(x_t, x_s, x_h, y_f, y_l), batch_size=2)

            train_res = train_one_epoch(
                model, quick_loader, optimizer, criterion, device="cpu", mixed_precision=True
            )
            val_res = validate_one_epoch(
                model, quick_loader, criterion, device="cpu", mixed_precision=True
            )
            self.assertTrue(math.isfinite(train_res["loss"]))
            self.assertTrue(math.isfinite(val_res["loss"]))
            self.assertIn("mean_iou", val_res["metrics"])

            # Cached embedding training flow from synthetic scenes
            cache_dir = tmp / "dino_cache"
            ckpt_dir = tmp / "cached_ckpts"
            cached_summary = run_training(
                config=cfg,
                train_scenes=train_scenes,
                val_scenes=val_scenes,
                experiment="terrain_only",
                checkpoint_dir=ckpt_dir,
                epochs=2,
                batch_size=2,
                mixed_precision=False,
                device="cpu",
                pretrained_dino=False,
                use_cached_embeddings=True,
                cache_dir=cache_dir,
            )
            self.assertEqual(cached_summary["experiment"], "terrain_only")
            self.assertTrue((ckpt_dir / "best_model.pt").is_file())
            self.assertTrue(list((cache_dir / "terrain_only" / "train").glob("*.pt")))
            self.assertTrue(list((cache_dir / "terrain_only" / "val").glob("*.pt")))
            hist = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))
            self.assertTrue(hist["use_cached_embeddings"])


class TestInferencePredictMap(unittest.TestCase):
    """Verify Hann stitching, checkpoint loading from train.py, and GeoTIFF export."""

    def test_hann_window_and_synthetic_280x310_from_train_checkpoint(self) -> None:
        hann = build_hann_weight_window(patch_size=224, min_weight=0.05)
        self.assertEqual(hann.shape, (224, 224))
        self.assertEqual(hann.dtype, np.float32)
        self.assertAlmostEqual(float(hann[0, 0]), 0.05, places=6)
        self.assertAlmostEqual(float(hann[-1, -1]), 0.05, places=6)
        self.assertGreater(float(hann[112, 112]), 0.99)
        self.assertTrue(np.allclose(hann, hann[::-1, ::-1], atol=1e-6))

        torch.manual_seed(31)
        cfg = _load_repo_config()
        x_t = torch.randn(1, 6, 224, 224)
        x_s = torch.randn(1, 5, 224, 224)
        x_h = torch.randn(1, 5, 224, 224)
        y_f = torch.randint(0, 2, (1, 1, 224, 224)).float()
        y_l = torch.randint(0, 2, (1, 1, 224, 224)).float()
        loader = DataLoader(TensorDataset(x_t, x_s, x_h, y_f, y_l), batch_size=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_dir = tmp / "ckpts"
            train_summary = run_training(
                config=cfg,
                train_loader=loader,
                val_loader=loader,
                experiment="full_fusion",
                checkpoint_dir=ckpt_dir,
                epochs=1,
                device="cpu",
                pretrained_dino=False,
                mixed_precision=False,
            )
            best_ckpt = train_summary["best_checkpoint_path"]

            # Load wrapped trainer checkpoint via load_trained_model
            loaded_model = load_trained_model(
                config=None,
                checkpoint_path=best_ckpt,
                pretrained_dino=False,
                device="cpu",
            )
            self.assertFalse(loaded_model.training)

            # Generate 280x310 EPSG:32643 synthetic 16-ch GeoTIFF (non-multiple of 224/112)
            scene_tif = generate_synthetic_scene_geotiff(
                tmp / "scene_280x310.tif",
                height=280,
                width=310,
                epsg="EPSG:32643",
                resolution_m=30.0,
            )
            out_tif = tmp / "hazard_280x310.tif"
            exported = predict_geotiff(
                input_path=scene_tif,
                output_path=out_tif,
                config=CONFIG_PATH,
                checkpoint_path=best_ckpt,
                patch_size=224,
                stride=112,
                batch_size=2,
                experiment="full_fusion",
                pretrained_dino=False,
                device="cpu",
                write_summary_json=True,
            )
            self.assertEqual(exported, out_tif)
            self.assertTrue(out_tif.is_file())

            with rasterio.open(scene_tif) as src, rasterio.open(out_tif) as dst:
                self.assertEqual((dst.count, dst.height, dst.width), (2, 280, 310))
                self.assertEqual(dst.crs, src.crs)
                self.assertEqual(str(dst.crs), "EPSG:32643")
                self.assertEqual(dst.transform, src.transform)
                self.assertEqual(dst.dtypes, ("float32", "float32"))
                self.assertEqual(dst.compression, Compression.lzw)
                self.assertEqual(dst.nodata, OUTPUT_NODATA)
                self.assertEqual(dst.descriptions, BAND_DESCRIPTIONS)
                arr = dst.read()
                self.assertEqual(arr.shape, (2, 280, 310))
                self.assertTrue(np.isfinite(arr).all())
                self.assertGreaterEqual(float(arr.min()), 0.0)
                self.assertLessEqual(float(arr.max()), 1.0)

            summary_json = json.loads((tmp / "hazard_280x310_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json["height"], 280)
            self.assertEqual(summary_json["width"], 310)
            self.assertEqual(summary_json["num_patches"], 4)
            self.assertEqual(summary_json["valid_pixels"], 280 * 310)

            # Raw state_dict loading check + terrain_only ablation
            raw_ckpt = tmp / "raw_state.pt"
            torch.save(loaded_model.state_dict(), raw_ckpt)
            out_raw = tmp / "hazard_raw_terrain_only.tif"
            predict_geotiff(
                input_path=scene_tif,
                output_path=out_raw,
                config=cfg,
                checkpoint_path=raw_ckpt,
                experiment="terrain_only",
                device="cpu",
                write_summary_json=False,
            )
            with rasterio.open(out_raw) as dst_raw:
                self.assertEqual(dst_raw.read().shape, (2, 280, 310))

    def test_hann_stitching_blending_and_small_scene_nodata(self) -> None:
        class _PatchConstantModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_terrain = 6
                self.in_sar = 5
                self.in_hydro = 5
                self.call_idx = 0

            def forward(
                self,
                x_terrain: torch.Tensor,
                x_sar: torch.Tensor,
                x_hydro: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                bsz, _, h, w = x_terrain.shape
                f_list = []
                l_list = []
                for _ in range(bsz):
                    val_f = 0.2 if self.call_idx % 2 == 0 else 0.8
                    val_l = 0.3 if self.call_idx % 2 == 0 else 0.7
                    f_list.append(torch.full((1, h, w), val_f, dtype=torch.float32))
                    l_list.append(torch.full((1, h, w), val_l, dtype=torch.float32))
                    self.call_idx += 1
                return torch.stack(f_list, dim=0), torch.stack(l_list, dim=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # 1) Verify exact Hann blending across two horizontally overlapping patches (224 x 336, stride=112)
            scene_blend = generate_synthetic_scene_geotiff(
                tmp / "blend_224x336.tif", height=224, width=336
            )
            out_blend = tmp / "out_blend.tif"
            predict_geotiff(
                input_path=scene_blend,
                output_path=out_blend,
                model=_PatchConstantModel(),
                patch_size=224,
                stride=112,
                batch_size=2,
                device="cpu",
                write_summary_json=False,
            )
            hann = build_hann_weight_window(224, min_weight=0.05).astype(np.float64)
            w0 = hann[:, 112:224]
            w1 = hann[:, 0:112]
            expected_overlap = (0.2 * w0 + 0.8 * w1) / (w0 + w1)
            with rasterio.open(out_blend) as dst:
                arr = dst.read()
                self.assertTrue(np.allclose(arr[0, :, :112], 0.2, atol=1e-5))
                self.assertTrue(np.allclose(arr[0, :, 224:], 0.8, atol=1e-5))
                self.assertTrue(np.allclose(arr[0, :, 112:224], expected_overlap, atol=1e-5))

            # 2) Verify small scene (<224) reflection pad/crop and NaN/-9999 nodata masking
            small_data = np.ones((16, 128, 160), dtype=np.float32) * 0.5
            small_data[0, :10, :10] = np.nan
            small_data[3, 20:30, 20:30] = -9999.0
            small_tif = tmp / "small_128x160.tif"
            with rasterio.open(
                small_tif,
                "w",
                driver="GTiff",
                height=128,
                width=160,
                count=16,
                dtype="float32",
                crs="EPSG:32643",
                transform=from_origin(260000.0, 3880000.0, 30.0, 30.0),
                nodata=-9999.0,
            ) as dst:
                dst.write(small_data)

            out_small = tmp / "out_small.tif"
            predict_geotiff(
                input_path=small_tif,
                output_path=out_small,
                model=_PatchConstantModel(),
                patch_size=224,
                stride=112,
                batch_size=1,
                device="cpu",
                write_summary_json=True,
            )
            with rasterio.open(out_small) as dst:
                out_arr = dst.read()
                self.assertEqual(out_arr.shape, (2, 128, 160))
                self.assertTrue(np.all(out_arr[:, :10, :10] == OUTPUT_NODATA))
                self.assertTrue(np.all(out_arr[:, 20:30, 20:30] == OUTPUT_NODATA))
                self.assertTrue(np.allclose(out_arr[0, 40:, 40:], 0.2, atol=1e-5))


class TestDashboardUI(unittest.TestCase):
    """Verify geospatial helpers, Folium overlays, and headless Streamlit AppTest."""

    def test_demo_raster_reprojection_rgba_stats_and_folium(self) -> None:
        cfg = load_project_config(CONFIG_PATH)
        self.assertIn("spatial", cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            demo_tif = generate_demo_hazard_raster(
                output_path=tmp / "swat_demo.tif", shape=(128, 128)
            )
            self.assertIsInstance(demo_tif, Path)
            discovered = discover_hazard_maps(tmp)
            self.assertEqual(discovered, [demo_tif])

            with rasterio.open(demo_tif) as src:
                self.assertEqual((src.count, src.height, src.width), (2, 128, 128))
                self.assertEqual(str(src.crs), "EPSG:32643")
                self.assertEqual(src.descriptions, ("flood_probability", "landslide_probability"))

            flood_wgs84, landslide_wgs84, wgs84_bounds, meta = reproject_hazard_bands_to_wgs84(
                demo_tif
            )
            self.assertEqual(meta["dst_crs"], "EPSG:4326")
            self.assertEqual(flood_wgs84.shape, landslide_wgs84.shape)
            south, west = wgs84_bounds[0]
            north, east = wgs84_bounds[1]
            self.assertLess(south, north)
            self.assertLess(west, east)
            self.assertGreater(south, 34.0)
            self.assertLess(north, 36.0)
            self.assertGreater(west, 71.5)
            self.assertLess(east, 73.5)

            finite_f = flood_wgs84[np.isfinite(flood_wgs84)]
            finite_l = landslide_wgs84[np.isfinite(landslide_wgs84)]
            self.assertGreater(finite_f.size, 0)
            self.assertGreater(finite_l.size, 0)
            self.assertGreaterEqual(float(finite_f.min()), 0.0)
            self.assertLessEqual(float(finite_f.max()), 1.0)
            self.assertGreaterEqual(float(finite_l.min()), 0.0)
            self.assertLessEqual(float(finite_l.max()), 1.0)

            # Verify nodata preservation on synthetic raster containing -9999 and NaN
            nodata_mem = {
                "flood_prob": np.array([[0.8, -9999.0], [np.nan, 0.2]], dtype=np.float32),
                "landslide_prob": np.array([[0.6, 0.7], [0.9, 0.1]], dtype=np.float32),
                "crs": "EPSG:4326",
                "transform": from_origin(72.3, 35.1, 0.01, 0.01),
            }
            nf, nl, _, _ = reproject_hazard_bands_to_wgs84(nodata_mem)
            self.assertTrue(np.isnan(nf[0, 1]))
            self.assertTrue(np.isnan(nf[1, 0]))
            self.assertAlmostEqual(float(nf[0, 0]), 0.8, places=5)

            # Verify downsampled reprojection preserves physical area via dst_pixel_area_m2
            big_600 = {
                "flood_prob": np.full((600, 600), 0.85, dtype=np.float32),
                "landslide_prob": np.full((600, 600), 0.10, dtype=np.float32),
                "crs": "EPSG:32643",
                "transform": from_origin(260000.0, 3880000.0, 30.0, 30.0),
            }
            bf, bl, _, bmeta = reproject_hazard_bands_to_wgs84(big_600, max_dim=128)
            self.assertLessEqual(max(bf.shape), 128)
            self.assertAlmostEqual(bmeta["pixel_area_m2"], 900.0, places=3)
            self.assertGreater(bmeta["dst_pixel_area_m2"], bmeta["pixel_area_m2"])
            bstats = compute_hazard_statistics(
                bf, bl, flood_thresh=0.5, landslide_thresh=0.5, pixel_area_m2=bmeta["dst_pixel_area_m2"]
            )
            true_area_km2 = 600 * 600 * 900.0 / 1_000_000.0  # 324.0 km^2
            self.assertAlmostEqual(bstats["flood_area_km2"], true_area_km2, delta=true_area_km2 * 0.03)

            # Verify EPSG:4326 raster within max_dim skips resampling
            wgs_arr = np.full((32, 48), 0.65, dtype=np.float32)
            wgs_mem = {
                "flood_prob": wgs_arr,
                "landslide_prob": wgs_arr * 0.5,
                "crs": "EPSG:4326",
                "transform": from_origin(72.3, 35.1, 0.001, 0.001),
            }
            wf, _, _, wmeta = reproject_hazard_bands_to_wgs84(wgs_mem, max_dim=1024)
            self.assertEqual(wmeta["dst_shape"], (32, 48))
            self.assertTrue(np.allclose(wf, wgs_arr, atol=1e-6))

            # Verify RGBA overlay generation & PNG encoding without matplotlib
            for cmap in ("flood", "landslide", "compound"):
                rgba = probability_to_rgba(
                    np.array([[0.2, 0.8], [np.nan, -9999.0]], dtype=np.float32),
                    threshold=0.5,
                    cmap_type=cmap,
                    opacity=0.8,
                )
                self.assertEqual(rgba.shape, (2, 2, 4))
                self.assertEqual(rgba.dtype, np.uint8)
                self.assertEqual(int(rgba[0, 0, 3]), 0)
                self.assertEqual(int(rgba[1, 0, 3]), 0)
                self.assertEqual(int(rgba[1, 1, 3]), 0)
                self.assertGreater(int(rgba[0, 1, 3]), 0)

                uri = rgba_to_png_data_uri(rgba)
                self.assertTrue(uri.startswith("data:image/png;base64,"))
                decoded_bytes = base64.b64decode(uri.split(",", 1)[1])
                with Image.open(io.BytesIO(decoded_bytes)) as img:
                    self.assertEqual(img.mode, "RGBA")
                    self.assertEqual(img.size, (2, 2))

            # Verify hazard statistics exact pixel counts & areas
            stats_f = np.array([[0.9, 0.6], [0.2, -9999.0]], dtype=np.float32)
            stats_l = np.array([[0.7, 0.3], [0.8, 0.9]], dtype=np.float32)
            stats = compute_hazard_statistics(
                stats_f, stats_l, flood_thresh=0.5, landslide_thresh=0.5, pixel_area_m2=1000.0
            )
            self.assertEqual(stats["valid_pixels"], 3)
            self.assertEqual(stats["flood_pixels"], 2)
            self.assertEqual(stats["landslide_pixels"], 3)
            self.assertEqual(stats["compound_pixels"], 1)
            self.assertAlmostEqual(stats["flood_area_km2"], 0.002, places=6)
            self.assertAlmostEqual(stats["compound_area_km2"], 0.001, places=6)
            self.assertAlmostEqual(stats["flood_max_prob"], 0.9, places=6)

            # Verify Folium map structure and HTML layers
            fmap = build_hazard_folium_map(
                flood_wgs84=flood_wgs84,
                landslide_wgs84=landslide_wgs84,
                wgs84_bounds=wgs84_bounds,
                flood_thresh=0.5,
                landslide_thresh=0.5,
                opacity=0.75,
                config=cfg,
            )
            self.assertIsInstance(fmap, folium.Map)
            html = fmap.get_root().render()
            for expected_fragment in (
                "Esri.WorldImagery",
                "OpenStreetMap",
                "CartoDB dark_matter",
                "Flood Inundation Mask",
                "Landslide Susceptibility Heatmap",
                "Compound Dual-Hazard Hotspots",
                "Multi-Hazard Legend",
                "Study AOI Bounding Boxes",
            ):
                self.assertIn(expected_fragment, html)

    def test_streamlit_apptest_interactive_reruns(self) -> None:
        at = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=f"AppTest raised exceptions: {at.exception}")
        self.assertEqual(len(at.metric), 4)
        initial_flood_area = float(at.metric[0].value.split()[0])

        # Increase flood threshold slider from 0.50 -> 0.80 and verify area decreases cleanly
        flood_slider = next(
            s for s in at.sidebar.slider if s.label == "Flood Probability Threshold"
        )
        flood_slider.set_value(0.80).run()
        self.assertEqual(len(at.exception), 0, msg=f"Rerun raised exceptions: {at.exception}")
        updated_flood_area = float(at.metric[0].value.split()[0])
        self.assertLess(updated_flood_area, initial_flood_area)


if __name__ == "__main__":
    unittest.main()
