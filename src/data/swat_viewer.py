"""Build a self-contained review of measured rainfall and held-out flood scores."""
import json

import numpy as np
import rasterio

from src.data.pilot_viewer import png
from src.data.swat_grid import GRIDS
from src.training.swat_proxy import ROOT, DAY, MODES


def image(path, band, high, colors, alt):
    with rasterio.open(path) as ds:
        arr = ds.read(band, masked=True).astype("float32").filled(np.nan)
    src = png(arr, 0, high, colors)
    return f'<img alt="{alt}" src="data:image/png;base64,{src}">'


def main():
    result = json.loads((ROOT / "proxy_results.json").read_text())
    ref = json.loads((ROOT / "unosat/sources.json").read_text())["windows"]["full"]
    if result["positive"] != ref["pixel_counts"]["1"]:
        raise ValueError("Reference and result differ. Rebuild the experiment.")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Swat Valley | August 2025</title><style>
    body{{font:16px/1.5 system-ui;background:#eff2ee;color:#132f36;max-width:1250px;padding:3%;margin:auto}}
    h1{{font-size:clamp(36px,5vw,68px);letter-spacing:-.055em;line-height:1;margin:.3em 0}}
    h2{{margin:1.7em 0 .2em}}small{{letter-spacing:.13em;font-weight:bold;color:#176962}}
    main,article{{display:grid;gap:16px;grid-template-columns:repeat(2,minmax(0,1fr))}}
    article{{grid-template-columns:repeat(4,minmax(0,1fr))}}
    figure{{margin:0;padding:14px;background:white;border-radius:10px}}
    img{{width:100%;display:block;margin:.7em 0}}table{{border-collapse:collapse;width:100%;text-align:right}}
    td,th{{padding:8px;border-bottom:1px solid #b6c7c5}}th:first-child,td:first-child{{text-align:left}}
    button{{color:inherit;background:white;border:1px solid #8ca59f;padding:9px 15px;border-radius:30px;cursor:pointer;margin:4px}}
    button[aria-pressed=true]{{color:white;background:#155d59}}
    @media(max-width:750px){{main{{grid-template-columns:1fr}}article{{grid-template-columns:1fr 1fr}}table{{font-size:12px}}td,th{{padding:4px}}}}
    </style><small>PAKISTAN &nbsp; / &nbsp; AUGUST 2025 &nbsp; / &nbsp; RESEARCH ONLY</small>
    <h1>Flood mapping in Swat</h1>
    <p>20 August &nbsp; · &nbsp; {ref['analysis_km2']:.1f} km² analyzed &nbsp; · &nbsp;
    {ref['flood_km2']:.2f} km² mapped flood &nbsp; · &nbsp; {ref['exposed_building_points']:,} potentially exposed building records</p>
    <h2>Where does the model agree with UNOSAT?</h2>
    <p>Compare the preliminary optical interpretation with held-out radar and terrain model scores. Each third was predicted using the other two with a 1.5 km training margin. Black indicates unknown coverage. North is up.</p>
    <nav></nav><main><figure><b>UNOSAT · Sentinel-2</b>"""
    page += image(ROOT / "unosat/full.tif", 1, 1, ["e2e9e5","0068b2"], "UNOSAT flood reference")
    page += "Blue marks mapped flood. Pale grey indicates no detection.</figure>"
    for mode, title in zip(MODES, ("Terrain", "Terrain + radar", "All 16 inputs")):
        page += f'<figure hidden data-name="{title}"><b>{title} · Random forest</b>'
        page += image(ROOT / f"blocked_{mode}.tif", 1, 1,
                      ["e2e9e5","91caba","3f94b3","155595","002553"], title)
        page += "Light to dark blue shows increasing rank score (0–1). Scores are uncalibrated.</figure>"
    page += """</main><h2>Average precision against satellite labels</h2>
    <p>Higher values indicate better ranking of mapped flood pixels. The positive share is a reference for random ranking.</p>
    <table><tr><th>Held out</th><th>Positive share</th><th>Terrain</th><th>+ Radar</th><th>All inputs</th></tr>"""
    for name, row in result["folds"].items():
        page += f'<tr><td>{name.title()}</td><td>{row["prevalence"]:.3f}</td>'
        page += "".join(f'<td>{row["average_precision"][m]:.3f}</td>' for m in MODES) + "</tr>"
    page += "</table><h2>Rainfall before each radar pass</h2><p>IMERG 24-hour totals. Pale yellow to dark blue spans 0–100 mm. The coarse cells represent source resolution. Madyan and Bahrain overlap.</p>"
    for day in ("2025-08-15", DAY):
        page += f"<h3>{day}</h3><article>"
        for site in GRIDS:
            folder = ROOT / day / site
            band = json.loads((folder / "stack_quality.json").read_text())["bands"][11]
            page += f"<figure><b>{site.title()}</b>"
            page += image(folder / "stack.tif", 12, 100, ["fff3cc","50b4ac","153e7c"], site)
            page += f"{band['min']:.1f}–{band['max']:.1f} mm</figure>"
        page += "</article>"
    page += """<p>UNOSAT covers the Mingora reach only. These results cannot establish performance on other floods, landslide risk, actual building damage or safe routes.</p>
    <a href="https://unosat.org/products/4177">UNOSAT 4177</a> · Copernicus Sentinel-1 and Sentinel-2 · NASA IMERG, SMAP and NASADEM
    <script>const panels=[...document.querySelectorAll('[data-name]')];
    panels.forEach((p,i)=>{const b=document.createElement('button');b.textContent=p.dataset.name;
    b.onclick=()=>panels.forEach((q,j)=>{q.hidden=i!==j;document.querySelectorAll('button')[j].setAttribute('aria-pressed',i===j)});
    document.querySelector('nav').append(b)});document.querySelectorAll('button')[2].click()</script></html>"""
    (ROOT / "viewer.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
