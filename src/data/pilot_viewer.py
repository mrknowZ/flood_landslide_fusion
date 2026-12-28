"""Render the three Mingora observation stacks as an offline comparison page."""
import base64
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile


def png(values, low, high, colors):
    rgb = np.array([list(bytes.fromhex(c)) for c in colors])
    stops = np.linspace(low, high, len(rgb))
    valid = np.isfinite(values)
    data = np.stack([np.interp(np.where(valid, values, low), stops, c) for c in rgb.T])
    data[:, ~valid] = 24
    with MemoryFile() as mem:
        with mem.open(driver="PNG", width=values.shape[1], height=values.shape[0], count=3, dtype="uint8") as dst:
            dst.write(data.astype("uint8"))
        return base64.b64encode(mem.read()).decode()


def main():
    root = Path("exports/pilot")
    days = []
    for folder in (root / "2022-08-25", root, root / "2022-09-05"):
        meta = json.loads((folder / "sources.json").read_text())
        with rasterio.open(folder / "stack.tif") as ds:
            data = ds.read(masked=True).filled(np.nan)
            assert data.shape == (16, 448, 448)
        days.append((meta, data))
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Mingora | Satellite observations</title>
    <style>body{font:16px/1.55 system-ui;color:#163338;background:#f3f5f1;max-width:1360px;margin:4% auto;padding:0 3%}
    h1{font-size:clamp(32px,5vw,60px);letter-spacing:-.05em;line-height:1;margin:.35em 0}
    small{color:#24655d;font-weight:700;letter-spacing:.1em}button{font:inherit;padding:.55em 1em;
    border:1px solid #96aca8;background:white;border-radius:30px;margin:3px;cursor:pointer}
    button[aria-pressed=true]{background:#135d54;color:white}
    article{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px}
    img{width:100%;display:block;margin:8px 0}figure{margin:0;background:white;padding:16px;border-radius:12px}
    section[hidden]{display:none}aside{display:flex;align-items:center;gap:10px;margin:18px 0}
    span{width:160px;height:12px;border-radius:4px}footer{margin:24px 0;color:#455e60}</style>
    <small>SWAT VALLEY &nbsp; / &nbsp; 2022 MONSOON</small><h1>Mingora from orbit</h1>
    <p>Compare three observations of the same 13.44 km square. North is up. Black marks missing observations.
    These layers show measured or derived inputs, not predicted hazards.</p><nav></nav>"""
    for idx, title, unit, colors, note in [
        (9, "Radar change", "dB", ["08658c","f4f1e7","c65526"],
         "VV change from 12 days earlier on the same orbit. Blue indicates a decrease. Viewing geometry differs across dates."),
        (13, "7-day rain", "mm", ["fff7dd","5abcb0","15467a"],
         "IMERG totals over complete half hours preceding each acquisition. Large blocks reflect coarse source cells."),
        (14, "Surface moisture", "m³/m³", ["eeb268","ebf6e6","16618a"],
         "SMAP surface soil moisture from the preceding completed interval. The native grid is much coarser than 30 m."),
        (0, "Elevation", "m", ["164948","7da878","edd698","fffaf1"],
         "NASADEM elevation is static. Each panel uses the same terrain grid.")]:
        vals = np.stack([data[idx] for _, data in days])
        lo, hi = (-8, 8) if idx == 9 else (np.nanmin(vals), np.nanmax(vals))
        gradient = ",".join("#" + c for c in colors)
        page += f'<section hidden data-name="{title}"><aside>{lo:.3g} {unit}<span style="background:linear-gradient(90deg,{gradient})"></span>{hi:.3g} {unit}</aside><article>'
        for (meta, data), layer in zip(days, vals):
            day = meta["event_utc"][:10]
            coverage = np.isfinite(data).all(axis=0).mean()
            page += f"""<figure><b>{day}</b> &nbsp; {meta['event_utc'][11:16]} UTC
                <img alt="{title} on {day}" src="data:image/png;base64,{png(layer,lo,hi,colors)}">
                Orbit {meta['orbit']} &middot; {coverage:.2%} complete across 16 bands</figure>"""
        page += f"</article><p>{note} Colors saturate at the displayed limits.</p></section>"
    page += """<footer>EPSG 32643 &middot; 30 m output spacing &middot; Copernicus Sentinel-1, NASA IMERG, SMAP and NASADEM via Earth Engine</footer>
    <script>const tabs=[...document.querySelectorAll('section')];
    tabs.forEach((s,i)=>{let b=document.createElement('button');b.textContent=s.dataset.name;
    b.onclick=()=>tabs.forEach((t,j)=>{t.hidden=i!==j;document.querySelectorAll('button')[j].setAttribute('aria-pressed',i===j)});
    document.querySelector('nav').append(b)});document.querySelector('button').click()</script></html>"""
    (root / "viewer.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
