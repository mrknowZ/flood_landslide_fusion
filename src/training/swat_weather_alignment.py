"""Source-trained CNN with label-free target weather moment alignment at inference."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.training.swat_historical import DAY, JULY, OUT, ROOT, coarsen, metrics, save, scene, target_images, train_apply
from src.training.swat_adjustment import raster

WEATHER = slice(11,16)


def align(source, target):
    """Use the entire same-sized observation window for both moments, never the labels."""
    a,b = [x[...,WEATHER].astype("float64") for x in (source,target)]
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.shape != b.shape:
        raise ValueError("Need complete weather on the same footprint")
    result = target.copy()
    mean,std = b.mean((0,1)), b.std((0,1))
    z = np.divide(b-mean,std,out=np.zeros_like(b),where=std>1e-8)
    result[...,WEATHER] = a.mean((0,1)) + z*a.std((0,1))
    return result


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows, coarse = [], {}
    scenes = {d:scene(d) for d in (DAY,JULY)}
    for source,target in [(DAY,JULY),(JULY,DAY)]:
        src,y,mask,profile = scenes[source]
        dst,truth,valid,_ = scenes[target]
        targets = target_images(profile)
        targets[target] = (dst,{})
        for key in list(targets):
            features = targets[key][0]
            targets[str(key)+"_aligned"] = ({"context":align(src["context"],features["context"])},{})
        train_apply(src,y,mask,targets,"context")
        for method,suffix in [("context",""),("aligned","_aligned")]:
            scores = targets[target+suffix][1]["cnn_context"]
            if not suffix:
                ref = raster(f"exports/transfer/{source}_{target}_cnn_context.tif")
                np.testing.assert_allclose(scores[valid],ref[valid],rtol=1e-5,atol=1e-12)
            np.save(OUT/f"{target}_{method}.npy",scores)
            rows.append(summary(target,method,truth,valid,scores))
            for product in (3649,3906):
                fields = targets[str(product)+suffix if suffix else product][1]
                coarse[product,method,source] = coarsen(fields["cnn_context"],profile)
    for product in (3649,3906):
        y = raster(ROOT / f"{product}_375m.tif")
        for method in ("context","aligned"):
            averaged = (coarse[product,method,DAY]+coarse[product,method,JULY])/2
            np.save(OUT/f"{product}_{method}.npy",averaged)
            rows.append(summary(product,method,y,y!=255,averaged))
    save(rows,"paper/weather_alignment.csv")


def summary(target, model, truth, valid, score):
    values = score[valid]
    return dict(target=target,model=model,median=float(np.median(values)),maximum=float(values.max()),
                above_half=int((values>=.5).sum()),**metrics(truth[valid],values,.02))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
