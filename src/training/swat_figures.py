"""Render the two manuscript figures from measured CSV rows and transfer GeoTIFFs."""
import csv
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from sklearn.metrics import average_precision_score
from src.training.swat_paper import save

from src.training.swat_transfer import JULY, DAY, OUT

PAPER = Path("paper")


def chart():
    with (PAPER / "summary.csv").open() as f:
        spatial = {r["model"]: float(r["ap"]) for r in csv.DictReader(f)}
    with (PAPER / "transfer.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = [spatial] + [{r["model"]: float(r["ap"]) for r in rows
                           if r["test_radar"] == d and float(r["budget"]) == .02} for d in (JULY, DAY)]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 290" font-family="Arial" font-size="15" fill="#183744">']
    for i, (group, title) in enumerate(zip(groups, ["August spatial", "August to July", "July to August"])):
        x = 155 + 254*i
        svg.append(f'<text x="{x}" y="26" font-weight="bold">{title}</text>')
        for t in range(4):
            u = x+t*72
            svg.append(f'<path d="M{u} 42v190" stroke="#d9e1e5"/><text x="{u}" y="255" text-anchor="middle">{t/10:.1f}</text>')
        for j, (key, label) in enumerate(zip(["raw", "water", "context", "both"],
                                              ["Original", "+ Water history", "+ Local context", "+ Both"])):
            y = 54+j*47
            if i == 0:
                svg.append(f'<text x="4" y="{y+17}">{label}</text>')
            ap = group["cnn_"+key]
            color = ["#8194a0", "#49689a", "#047464", "#b25122"][j]
            svg.append(f'<rect x="{x}" y="{y}" width="{720*ap}" height="23" fill="{color}"/>')
            svg.append(f'<text x="{x+720*ap+5}" y="{y+17}">{ap:.3f}</text>')
    svg.append('<text x="490" y="285" text-anchor="middle">Average precision</text></svg>')
    (PAPER / "comparison.svg").write_text("".join(svg))


def errors(train, test, ref):
    with rasterio.open(OUT / f"{train}_{test}_cnn_context.tif") as ds, rasterio.open(ref) as src:
        score = ds.read(1)
        truth = src.read(1)
        valid = truth != 255
        assert np.array_equal(np.isfinite(score), valid) and ds.transform == src.transform
    chosen = np.zeros_like(valid)
    ix = np.flatnonzero(valid)
    chosen.flat[ix[np.argsort(-score[valid], kind="stable")[:int(np.ceil(.02*len(ix)))]]] = True
    rgb = np.full((*valid.shape, 3), 255, dtype=np.uint8)
    rgb[valid] = [226, 233, 235]
    rgb[chosen] = [57, 92, 171]
    rgb[truth == 1] = [211, 104, 34]
    rgb[chosen & (truth == 1)] = [6, 59, 50]
    rgb[-26:-22, 20:120] = 0
    Image.fromarray(rgb).save(PAPER / f"errors_{test}.png")


def common_footprint():
    with rasterio.open("exports/june/full.tif") as ds, rasterio.open("exports/swat2025/unosat/full.tif") as other:
        assert ds.transform == other.transform and ds.crs == other.crs
        july, august = ds.read(1), other.read(1)
    common = (july != 255) & (august != 255)
    rows = []
    for train, test, truth in [(DAY, JULY, july), (JULY, DAY, august)]:
        for model in ("cnn_context", "cnn_both"):
            with rasterio.open(OUT / f"{train}_{test}_{model}.tif") as ds:
                scores = ds.read(1)
            rows.append(dict(target_radar=test, model=model, n=int(common.sum()),
                             positives=int(truth[common].sum()), positive_both=int(((july==1)&(august==1)).sum()),
                             ap=average_precision_score(truth[common], scores[common])))
    save(rows, PAPER / "common.csv")


if __name__ == "__main__":
    common_footprint()
    chart()
    errors(DAY, JULY, "exports/june/full.tif")
    errors(JULY, DAY, "exports/swat2025/unosat/full.tif")
