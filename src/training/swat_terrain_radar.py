"""Exploratory follow-up retaining the terrain proxies in the 25-band model."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.training.swat_change import change_features
from src.training.swat_robust import DAY, JULY, OUT, experiment_rows, save, scene


def terrain_radar(data):
    base = np.dstack([data[..., :11], data[..., 16:]])
    return {"no_weather": base,
            "no_weather_change": np.dstack([base, change_features(data)["change"][..., -6:]])}


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True, parents=True)
    scenes = {}
    for day in (DAY, JULY):
        features, y, valid, profile = scene(day)
        scenes[day] = terrain_radar(features["context"]), y, valid, profile
    rows = []
    for name in ("no_weather", "no_weather_change"):
        for source, target in ((DAY, JULY), (JULY, DAY), (DAY, DAY)):
            rows.extend(experiment_rows(name, source, target, scenes[source], scenes[target]))
            save(rows, "paper/terrain_radar.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
