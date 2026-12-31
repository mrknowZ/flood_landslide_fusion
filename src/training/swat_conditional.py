"""Same-area scoring, repeat-detection exclusion and resampling support."""
import numpy as np

from src.training.swat_adjustment import cases, raster, VIIRS
from src.training.swat_paper import metrics, save
from src.training.swat_proxy import DAY, spatial_folds
from src.training.swat_transfer import JULY, OUT as TRANSFER
from src.training.swat_historical import OUT as HISTORICAL


def block_counts(mask, y, size):
    row,col = np.nonzero(mask)
    index = (row//size)*mask.shape[1] + col//size
    return len(np.unique(index)), len(np.unique(index[y[mask]==1]))


def main():
    rows, blocks = [], []
    for name,y,mask,base,centered,weights,occurrence in cases():
        coarse = name.isdigit()
        spatial = name in ("west","central","east")
        scores = dict(context=base, centered=centered, consensus=np.sqrt(base*centered), occurrence=occurrence)
        subsets = {"all":mask}
        if coarse:
            scores["combined"] = np.load(HISTORICAL/f"{name}_average_cnn_both.npy")
            other = raster(VIIRS / ("3906_375m.tif" if name=="3649" else "3649_375m.tif"))
            subsets["other_observed_negative"] = mask & (other==0)
        else:
            subsets["below_90pct"] = mask & (occurrence<90)
            subsets["zero_detected_history"] = mask & (occurrence==0)
            if spatial:
                scores["combined"] = np.mean([raster(f"exports/ablation/both_{s}.tif") for s in (42,142,242)], axis=0)
            else:
                train = JULY if name==DAY else DAY
                scores["combined"] = raster(TRANSFER/f"{train}_{name}_cnn_both.tif")
                for fold, _, test in spatial_folds(mask):
                    subsets[fold] = test
        for side in ((32,64) if spatial else (4,) if coarse else (50,)):
            n,k = block_counts(mask,y,side)
            blocks.append(dict(target=name, side_cells=side, occupied=n, with_positives=k))
        for subset,inside in subsets.items():
            truth = y[inside]
            for key,field in scores.items():
                row = dict(target=name,subset=subset,model=key,n=int(inside.sum()),
                           positive=int(truth.sum()),prevalence=truth.mean(),ap=None,tp=None,recall=None)
                if np.unique(truth).size==2:
                    m = metrics(truth,field[inside],.02)
                    row.update(ap=m["ap"],tp=m["tp"],recall=m["recall"])
                rows.append(row)
    save(rows,"paper/conditional.csv")
    save(blocks,"paper/block_counts.csv")


if __name__=="__main__":
    main()
