"""Perturb the within-cell sampling point of all three VIIRS polygon layers."""
from itertools import product

import numpy as np
from rasterio import Affine

from src.data.extra_extent import AFFINE, DATES, ROOT, mask
from src.training.swat_adjustment import raster
from src.training.swat_historical import OUT
from src.training.swat_paper import metrics, save


def main():
    rows = []
    for event in DATES:
        scores = {key:np.load(OUT/f"{event}_average_{key}.npy")
                  for key in ("cnn_context","centered","cnn_both")}
        scores["occurrence"] = np.load(OUT/f"{event}_static_occurrence.npy")
        scores["consensus"] = np.sqrt(scores["cnn_context"]*scores["centered"])
        for dx,dy in product((-.25,0,.25),repeat=2):
            labels = mask(event,sample_transform=AFFINE*Affine.translation(dx,dy))
            if dx==dy==0:
                np.testing.assert_array_equal(labels,raster(ROOT/f"{event}_375m.tif"))
            valid = labels!=255
            for key,score in scores.items():
                rows.append(dict(event=event, east_m=375*dx, north_m=-375*dy, model=key,
                                 **metrics(labels[valid],score[valid],.02)))
    save(rows,"paper/registration.csv")


if __name__=="__main__":
    main()
