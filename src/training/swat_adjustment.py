"""Exploratory score-level water prior, with matched controls and block sensitivity."""
import numpy as np
import rasterio
from sklearn.metrics import average_precision_score

from src.data.extra_extent import ROOT as VIIRS
from src.training.swat_blocks import weighted_ap
from src.training.swat_historical import coarsen, OUT
from src.training.swat_history import inputs
from src.training.swat_paper import metrics, save, SEEDS
from src.training.swat_proxy import DAY, ROOT, spatial_folds
from src.training.swat_transfer import JULY


def raster(path):
    with rasterio.open(path) as ds:
        return ds.read(1)


def water_weight(history, length=300):
    """A bounded boost near frequently wet cells, attenuated in persistent water."""
    occurrence = history[..., 0] / 100
    distance = history[..., 3]
    return (1 + np.exp(-distance / length)) * (1 - .75 * occurrence)


def cases():
    with rasterio.open(ROOT / DAY / "full/stack.tif") as ds:
        profile = ds.profile
        history = inputs(ds.read().transpose(1, 2, 0), profile)["history"]
    priors = {length:water_weight(history,length) for length in (150,300,600)}
    aug = raster(ROOT / "unosat/full.tif")
    july = raster("exports/june/full.tif")
    for product in (3649,3906):
        y = raster(VIIRS / f"{product}_375m.tif")
        yield (str(product), y, y!=255, np.load(OUT/f"{product}_average_cnn_context.npy"),
               np.load(OUT/f"{product}_average_centered.npy"),
               {k:coarsen(a,profile) for k,a in priors.items()}, coarsen(history[...,0],profile))
    for train,test,y in [(JULY,DAY,aug),(DAY,JULY,july)]:
        base = raster(f"exports/transfer/{train}_{test}_cnn_context.tif")
        centered = raster(f"exports/robust/{train}_{test}_full_centered_ensemble.tif")
        yield test,y,y!=255,base,centered,priors,history[...,0]
    base = np.mean([raster(f"exports/ablation/context_{s}.tif") for s in SEEDS],axis=0)
    for fold,_,mask in spatial_folds(aug!=255):
        centered = raster(f"exports/robust/{DAY}_{DAY}_{fold}_centered_ensemble.tif")
        yield fold,aug,mask,base,centered,priors,history[...,0]


def adjusted(base, centered, weights):
    consensus = np.sqrt(base * centered)
    fields = dict(context=base, centered=centered, consensus=consensus,
                  prior=weights[300], context_prior=base*weights[300])
    for length, weight in weights.items():
        fields[f"adjusted_{length}"] = consensus * weight
    return fields


def paired_blocks(y, candidate, baseline, mask, side, rng, repeats=500):
    row, col = np.nonzero(mask)
    _, index = np.unique((row//side)*mask.shape[1]+col//side,return_inverse=True)
    n = index.max()+1
    left = weighted_ap(y[mask],candidate[mask])
    right = weighted_ap(y[mask],baseline[mask])
    draws = []
    for _ in range(repeats):
        weight = np.bincount(rng.integers(n,size=n),minlength=n)[index]
        draws.append(left(weight)-right(weight))
    lo,mid,hi = np.nanpercentile(draws,[2.5,50,97.5])
    return dict(blocks=n, usable=int(np.isfinite(draws).sum()), p025=lo, median=mid, p975=hi)


def main():
    rows, comparisons = [], []
    rng = np.random.default_rng(2026)
    for name,y,mask,base,centered,weights,occurrence in cases():
        fields = adjusted(base,centered,weights)
        fields["occurrence"] = occurrence
        for method,score in fields.items():
            for budget in (.01,.02,.05):
                rows.append(dict(target=name, model=method, budget=budget,
                                 **metrics(y[mask],score[mask],budget)))
        print(name, {r["model"]:round(r["ap"],4) for r in rows if r["target"]==name and r["budget"]==.02},flush=True)
    save(rows,"paper/score_adjustment.csv")
    for name,y,mask,base,centered,weights,occurrence in cases():
        if name in ("west","central","east"):
            continue
        fields = adjusted(base,centered,weights)
        side = 4 if name.isdigit() else 50
        for model,control in (("adjusted_300","context"),("adjusted_300","consensus"),("consensus","context")):
            delta = average_precision_score(y[mask],fields[model][mask])-average_precision_score(y[mask],fields[control][mask])
            comparisons.append(dict(target=name,model=model,control=control,delta=delta,
                                    **paired_blocks(y,fields[model],fields[control],mask,side,rng)))
    save(comparisons,"paper/paired_blocks.csv")


if __name__ == "__main__":
    main()
