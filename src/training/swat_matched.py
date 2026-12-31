"""Match training location, sample counts and held-out August geography across source dates."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.training.swat_robust import DAY, JULY, scene, robust_features, save, OUT
from src.training.swat_proxy import spatial_folds
from src.training.swat_context import context_model, training_samples, fit
from src.training.swat_ablation import normalize
from src.training.swat_paper import metrics, SEEDS


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True,parents=True)
    scenes = {day:scene(day) for day in (DAY,JULY)}
    for fields,_,_,_ in scenes.values():
        fields["centered"] = robust_features(fields["context"])["centered"]
    target, truth, valid, _ = scenes[DAY]
    common = valid & scenes[JULY][2]
    rows = []
    for day,(source,y,_,_) in scenes.items():
        for i,(fold,area,held) in enumerate(spatial_folds(np.ones_like(valid))):
            train, test = common & area, valid & held
            count = int(y[train].sum())
            if not 0 < count < train.sum():
                raise ValueError("Training needs both classes")
            weight = torch.tensor(float(np.sqrt((train.sum()-count)/count)))
            labels = torch.from_numpy(np.where(train,y,255))
            for key in ("context","both","centered"):
                x = source[key]
                observed = x[train].astype("float64")
                mean, std = observed.mean(0).astype("float32"), observed.std(0).astype("float32")
                std[std<1e-8] = 1
                scaled = normalize(x,train)
                cols = np.flatnonzero(held[0])
                strip = slice(cols[0],cols[-1]+1)
                z = np.clip((target[key][:,strip]-mean)/std,-6,6)
                xb = torch.from_numpy(z.transpose(2,0,1).copy())[None]
                runs = []
                for base in SEEDS:
                    seed = base+i
                    torch.manual_seed(seed)
                    model = context_model(x.shape[2])
                    fit(model,scaled,labels,training_samples(y,train,area[0],seed),weight,f"{day}/{fold}/{key}")
                    model.eval()
                    with torch.inference_mode():
                        score = model(xb)[0,0].sigmoid().numpy()[test[:,strip]]
                    runs.append(score)
                for seed, scores in zip((*SEEDS,"ensemble"),[*runs,np.mean(runs,axis=0)]):
                    rows.append(dict(train=day,fold=fold,training_n=int(train.sum()),training_positive=count,
                                     model=key,seed=seed,**metrics(truth[test],scores,.02)))
                np.save(OUT/f"matched_{day}_{fold}_{key}.npy",np.mean(runs,axis=0))
                save(rows,"paper/matched_training.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
