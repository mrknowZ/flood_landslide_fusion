"""Test whether neighborhood radar changes add information beyond local relief alone."""
import numpy as np
import torch
from scipy.ndimage import uniform_filter
from threadpoolctl import threadpool_limits

from src.training.swat_robust import DAY, JULY, OUT, experiment_rows, robust_features, save, scene


def change_features(context):
    local = robust_features(context)["local"]
    terrain = local[..., [0, 3, 4, 5]]
    change = local[..., 1:3]
    smooth = [uniform_filter(change, size=(size, size, 1), mode="nearest") for size in (5, 13, 33)]
    return {"relief_only": terrain, "change": np.dstack([local, *smooth])}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scenes = {}
    for day in (DAY, JULY):
        features, y, valid, profile = scene(day)
        context = features["context"]
        if not np.isfinite(context).all():
            raise ValueError("Neighborhood comparison needs complete inputs")
        scenes[day] = change_features(context), y, valid, profile
    rows = []
    for name in ("change", "relief_only"):
        for source, target in ((DAY, JULY), (JULY, DAY), (DAY, DAY)):
            rows.extend(experiment_rows(name, source, target, scenes[source], scenes[target]))
            save(rows, "paper/change.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
