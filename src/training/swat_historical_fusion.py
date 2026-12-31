"""Apply the fixed context/centered rank blend before 375 m aggregation."""
import numpy as np
import rasterio
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import torch

from src.training.swat_historical import DAY, JULY, OUT, ROOT, coarsen, metrics, save, scene, target_images, train_apply
from src.training.swat_robust import robust_features


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    averages = {}
    for day in (DAY, JULY):
        source, y, mask, profile = scene(day)
        source.update(robust_features(source["context"]))
        targets = target_images(profile)
        for features, _ in targets.values():
            features.update(robust_features(features["context"]))
        for key in ("context", "centered", "local"):
            train_apply(source, y, mask, targets, key)
        for product, (_, scores) in targets.items():
            ctx, centered = scores["cnn_context"], scores["cnn_centered"]
            if not np.allclose(coarsen(ctx, profile), np.load(OUT/f"{product}_{day}_cnn_context.npy")):
                raise ValueError("Context predictions changed")
            ranks = (rankdata(ctx,axis=None)+rankdata(centered,axis=None)).reshape(ctx.shape)/(2*ctx.size)
            for key, field in [("local",scores["cnn_local"]), ("centered",centered), ("rank_fusion",ranks)]:
                averages[product,day,key] = coarsen(field,profile)
    for product in targets:
        with rasterio.open(ROOT/f"{product}_375m.tif") as ds:
            labels = ds.read(1)
        valid = labels!=255
        for key in ("local", "centered", "rank_fusion"):
            averages[product,"average",key] = (averages[product,DAY,key]+averages[product,JULY,key])/2
            for day in (DAY,JULY,"average"):
                field = averages[product,day,key]
                np.save(OUT/f"{product}_{day}_{key}.npy",field)
                for b in (.02,.05):
                    rows.append(dict(product=product,training=day,model=key,budget=b,
                                     **metrics(labels[valid],field[valid],b)))
    save(rows,"paper/historical_fusion.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
