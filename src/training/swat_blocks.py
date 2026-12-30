"""Paired spatial block resampling of fixed August predictions, conditional on one event."""
import numpy as np

from src.training.swat_paper import models, save
from src.training.swat_proxy import ROOT, DAY, spatial_folds, read_pair


def weighted_ap(y, scores):
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(y)-1]
    labels = y[order]

    def evaluate(weights):
        w = weights[order]
        total = np.cumsum(w)[ends]
        hits = np.cumsum(w*labels)[ends]
        precision = np.divide(hits, total, out=np.zeros(len(total)), where=total > 0)
        return (np.sum(np.diff(hits, prepend=0)*precision)/hits[-1]) if hits[-1] else np.nan
    return evaluate


def main():
    x, y, valid, profile = read_pair(ROOT / DAY / "full/stack.tif", ROOT / "unosat/full.tif")
    fields = models(profile, valid, x)
    names = ["cnn_both", "cnn_context", "cnn_raw"]
    rng = np.random.default_rng(2025)
    rows = []
    for size in (32, 64):
        samples = []
        for _, _, test in spatial_folds(valid):
            r, c = np.nonzero(test)
            _, inv = np.unique((r//size)*1000+c//size, return_inverse=True)
            n = inv.max()+1
            funcs = [weighted_ap(y[test], fields[name][test]) for name in names]
            results = []
            for _ in range(500):
                weights = np.bincount(rng.integers(n, size=n), minlength=n)[inv]
                results.append([f(weights) for f in funcs])
            samples.append(results)
        draws = np.mean(samples, axis=0)
        for i in (1, 2):
            delta = draws[:, 0]-draws[:, i]
            lo, med, hi = np.nanpercentile(delta, [2.5, 50, 97.5])
            rows.append(dict(block_m=size*30, contrast=names[0]+" minus "+names[i],
                             usable=int(np.isfinite(delta).sum()), p025=lo, median=med, p975=hi))
    save(rows, "paper/block_sensitivity.csv")


if __name__ == "__main__":
    main()
