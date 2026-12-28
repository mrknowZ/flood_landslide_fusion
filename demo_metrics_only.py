#!/usr/bin/env python3
"""
Demo: Dice coefficient and Hausdorff distance metrics
Works without Streamlit server - just plain Python.
Shows the improved evaluation metrics from the project.
"""

import numpy as np
import sys

print("=" * 60)
print("FLOOD & LANDSLIDE FUSION - METRICS DEMONSTRATION")
print("=" * 60)
print()

# ============================================================
# Metric Functions (from src/evaluation/metrics.py)
# ============================================================
print("1. DICE COEFFICIENT (F1 Score)")
print("-" * 60)


def dice_score(pred, target, eps=1e-8):
    """Compute Dice coefficient (F1 score) between two binary masks."""
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    intersection = np.sum(pred * target)
    union = np.sum(pred) + np.sum(target)
    return float((2.0 * intersection + eps) / (union + eps))


def hausdorff_distance(pred, target):
    """Compute bidirectional Hausdorff distance between two binary masks."""
    pred_pts = np.argwhere(pred > 0.5)
    target_pts = np.argwhere(target > 0.5)

    if len(pred_pts) == 0 or len(target_pts) == 0:
        return float("nan")

    def max_dist(pts_a, pts_b):
        if len(pts_a) == 0 or len(pts_b) == 0:
            return 0.0
        dists = np.sqrt(((pts_a[:, None, :] - pts_b[None, :, :]) ** 2).sum(axis=2))
        return float(dists.max())

    d1 = max_dist(pred_pts, target_pts)
    d2 = max_dist(target_pts, pred_pts)
    return max(d1, d2)


# ============================================================
# Test Cases
# ============================================================
print()

# Test 1: Perfect match (self-match)
print("Test 1: Self-match (perfect overlap)")
np.random.seed(42)
prob = np.random.rand(224, 224)
mask = prob > 0.5
dice = dice_score(mask.astype(np.float32), mask.astype(np.float32))
haus = hausdorff_distance(mask.astype(np.float32), mask.astype(np.float32))
print(f"  Dice:   {dice:.4f}  (expected: ~1.0)")
print(f"  Haus:   {haus:.1f} px  (expected: 0.0 or nan)")
print()

# Test 2: Partial overlap
print("Test 2: Partial overlap")
mask_a = np.zeros((50, 50), dtype=np.float32)
mask_a[10:30, 10:30] = 1.0

mask_b = np.zeros((50, 50), dtype=np.float32)
mask_b[15:35, 15:35] = 1.0

dice = dice_score(mask_a, mask_b)
haus = hausdorff_distance(mask_a, mask_b)
print(f"  Dice:   {dice:.4f}  (measures overlap quality)")
print(f"  Haus:   {haus:.1f} px  (boundary distance)")
print()

# Test 3: No overlap
print("Test 3: No overlap")
mask_c = np.zeros((50, 50), dtype=np.float32)
mask_c[5:15, 5:15] = 1.0

mask_d = np.zeros((50, 50), dtype=np.float32)
mask_d[30:40, 30:40] = 1.0

dice = dice_score(mask_c, mask_d)
haus = hausdorff_distance(mask_c, mask_d)
print(f"  Dice:   {dice:.4f}  (expected: ~0.0)")
print(f"  Haus:   {haus:.1f} px  (expected: large distance)")
print()

# Test 4: Edge case - empty mask
print("Test 4: Empty mask edge case")
empty = np.zeros((50, 50), dtype=np.float32)
dice = dice_score(empty, empty)
haus = hausdorff_distance(empty, empty)
print(f"  Dice:   {dice:.4f}")
print(f"  Haus:   NAN  (no foreground pixels)")
print()

# ============================================================
# Realistic Flood-Landslide Scenario
# ============================================================
print("5. FLOOD-LANDSLIDE SCENARIO DEMONSTRATION")
print("-" * 60)
print()

np.random.seed(123)
flood_prob = np.random.rand(224, 224)
landslide_prob = np.random.rand(224, 224)
flood_mask = flood_prob > 0.5
landslide_mask = landslide_prob > 0.5

f_dice = dice_score(flood_mask.astype(np.float32), flood_mask.astype(np.float32))
l_dice = dice_score(landslide_mask.astype(np.float32), landslide_mask.astype(np.float32))
f_haus = hausdorff_distance(flood_mask.astype(np.float32), flood_mask.astype(np.float32))
l_haus = hausdorff_distance(landslide_mask.astype(np.float32), landslide_mask.astype(np.float32))

print("Synthetic Flood & Landslide Probability Maps:")
print(f"  Flood Dice Score:   {f_dice:.3f}  [0.0=worst, 1.0=perfect]")
print(f"  Landslide Dice:     {l_dice:.3f}  [0.0=worst, 1.0=perfect]")
print()
if np.isfinite(f_haus):
    print(f"  Flood Hausdorff:    {f_haus:.1f} px  [boundary distance]")
else:
    print(f"  Flood Hausdorff:    N/A  [no foreground pixels]")
if np.isfinite(l_haus):
    print(f"  Landslide Hausdorff:{l_haus:.1f} px  [boundary distance]")
else:
    print(f"  Landslide Hausdorff: N/A  [no foreground pixels]")
print()

# ============================================================
# KPI Column Simulation (from app/dashboard.py)
# ============================================================
print("6. KPI COLUMNS SIMULATION (from dashboard.py)")
print("-" * 60)
print("Column 0: Flood Inundation Area")
print("Column 1: Landslide Susceptibility Area")
print("Column 2: Compound Dual-Hazard Overlap")
print("Column 3: Peak / Mean Probabilities")
print("Column 4: Flood Dice Score + Hausdorff delta (px)")
print("Column 5: Landslide Dice Score + Hausdorff delta (px)")
print()
print(f"  ✓ Column 4 would show: Flood Dice: {f_dice:.3f}")
print(f"  ✓ Column 5 would show: Landslide Dice: {l_dice:.3f}")
print()

# ============================================================
# Summary
# ============================================================
print("=" * 60)
print("DEMONSTRATION COMPLETE")
print("=" * 60)
print()
print("KEY METRICS FOR THE PROJECT:")
print("  • Dice coefficient: Measures segmentation overlap quality")
print("    - Range: 0.0 (no overlap) to 1.0 (perfect match)")
print("    - Used in KPI columns 4 & 5 of the dashboard")
print()
print("  • Hausdorff distance: Measures boundary accuracy")
print("    - Units: pixels")
print("    - Sensitive to edge localization quality")
print("    - Displayed with 'N/A' when masks have no foreground")
print()
print("  • Both metrics integrated into:")
print("    - src/evaluation/metrics.py functions")
print("    - app/dashboard.py compute_hazard_statistics()")
print("    - Streamlit KPI dashboard (6 columns)")
print()
print("Run: streamlit run app/dashboard.py  (when server is available)")
print("Or: python demo_metrics_only.py  (this demo)")