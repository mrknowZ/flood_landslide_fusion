"""Fixed tree benchmark. Same inputs and spatial exclusion as the matched CNN."""
from pathlib import Path

import numpy as np
import rasterio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.training.swat_context import context_features
from src.training.swat_history import inputs
from src.training.swat_proxy import DAY, ROOT, read_pair, spatial_folds

OUT = Path("exports/paper")


def benchmark_data():
    x, y, valid, profile = read_pair(ROOT / DAY / "full/stack.tif", ROOT / "unosat/full.tif")
    contextual = context_features(x)
    history = inputs(x, profile)["history"]
    return dict(raw=x, context=contextual, water=np.dstack((x, history)),
                both=np.dstack((contextual, history))), y, valid, profile


def boosted():
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1,
                                          early_stopping=False, random_state=42)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants, y, valid, profile = benchmark_data()
    profile.update(count=1, nodata=np.nan)
    with threadpool_limits(limits=2):
        for key, data in variants.items():
            score = np.full(y.shape, np.nan, dtype=np.float32)
            for fold, train, test in spatial_folds(valid):
                model = boosted().fit(data[train], y[train])
                score[test] = model.predict_proba(data[test])[:, 1]
                print(key, fold, average_precision_score(y[test], score[test]), flush=True)
            with rasterio.open(OUT / f"boost_{key}.tif", "w", **profile) as dst:
                dst.write(score, 1)


if __name__ == "__main__":
    main()
