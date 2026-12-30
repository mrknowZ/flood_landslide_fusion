"""Compare saved spatial holdouts. Ranks are relative to one evaluation strip."""
import csv
from pathlib import Path

import numpy as np
import rasterio
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.training.swat_proxy import DAY, ROOT, read_pair, spatial_folds

VARIANTS = ("raw", "context", "water", "both")
SEEDS = (42, 142, 242)


def metrics(y, score, budget):
    """Fixed review fraction, with row-major order breaking exact ties."""
    if not 0 < budget <= 1 or not np.isfinite(score).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Need finite scores, both binary classes and a valid budget")
    k = int(np.ceil(budget * len(y)))
    tp = int(y[np.argsort(-score.astype(float), kind="stable")[:k]].sum())
    positives = int(y.sum())
    return dict(n=len(y), positives=positives, selected=k, tp=tp, fp=k-tp, fn=positives-tp,
                ap=average_precision_score(y, score), precision=tp/k, recall=tp/positives,
                f1=2*tp/(k+positives), iou=tp/(k+positives-tp))


def load(path, profile, valid):
    with rasterio.open(path) as ds:
        score = ds.read(1, masked=True).filled(np.nan)
        if (ds.crs != profile["crs"] or ds.transform != profile["transform"] or ds.count != 1
                or not np.array_equal(np.isfinite(score), valid)):
            raise ValueError(f"Different evaluation grid or coverage in {path}")
    return score


def models(profile, valid, x):
    sources = {"forest": ROOT / "blocked_full.tif", "forest_water": "exports/swat_history/blocked_fusion.tif",
               "unet": "exports/swat_deep/blocked_unet.tif", "dilated": "exports/swat_deep/blocked_dilated_cnn.tif"}
    result = {k: load(p, profile, valid) for k, p in sources.items()}
    result["dark_vv"] = -x[..., 6]
    result["vv_drop"] = -x[..., 9]
    for v in VARIANTS:
        result["boost_"+v] = load(f"exports/paper/boost_{v}.tif", profile, valid)
        runs = []
        for seed in SEEDS:
            run = load(f"exports/ablation/{v}_{seed}.tif", profile, valid)
            result[f"cnn_{v}_{seed}"] = run
            runs.append(run)
        result["cnn_"+v] = np.mean(runs, axis=0)
    return result


def rankings(fields, mask):
    values = {key: field[mask] for key, field in fields.items()}
    for variant in ("context", "both"):
        values["blend_"+variant] = (rankdata(values["boost_"+variant]) +
                                      rankdata(values["cnn_"+variant])) / (2 * mask.sum())
    return values


def save(rows, target):
    with Path(target).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    x, y, valid, profile = read_pair(ROOT / DAY / "full/stack.tif", ROOT / "unosat/full.tif")
    fields = models(profile, valid, x)
    rows = []
    for fold, _, test in spatial_folds(valid):
        for key, vals in rankings(fields, test).items():
            for fraction in (0.01, 0.02, 0.05):
                rows.append(dict(model=key, fold=fold, budget=fraction, **metrics(y[test], vals, fraction)))
    save(rows, "paper/spatial.csv")
    summary = []
    for name in sorted({r["model"] for r in rows}):
        parts = [r for r in rows if r["model"] == name and r["budget"] == .02]
        summary.append(dict(model=name, **{r["fold"]:r["ap"] for r in parts},
                            **{k:np.mean([r[k] for r in parts]) for k in ("ap","precision","recall","f1","iou")}))
    save(sorted(summary, key=lambda r:-r["ap"]), "paper/summary.csv")


if __name__ == "__main__":
    main()
