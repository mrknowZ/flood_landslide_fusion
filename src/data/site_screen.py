"""Exploratory proximity screen. Not a hazard model or a count of people at risk."""
import argparse
import csv
from pathlib import Path

import ee

# Approximate town centers, latitude and longitude. Circles may overlap.
SITES = {
    "Mingora": (34.78,72.36), "Khwazakhela": (34.936,72.467),
    "Madyan": (35.14,72.54), "Bahrain": (35.207,72.547),
    "Kalam": (35.49,72.58), "Alpuri": (34.92,72.63),
    "Daggar": (34.51,72.48), "Chitral": (35.85,71.79),
    "Dir": (35.21,71.88), "Timergara": (34.83,71.84),
    "Mansehra": (34.33,73.20), "Balakot": (34.55,73.35),
    "Besham": (34.92,72.87), "Muzaffarabad": (34.37,73.47),
    "Bagh": (33.98,73.776), "Gilgit": (35.92,74.31),
    "Dadu": (26.73,67.78), "Nowshera": (34.01,71.98),
    "Charsadda": (34.15,71.73), "Dera Ghazi Khan": (30.05,70.64),
    "Sialkot": (32.49,74.53), "Quetta": (30.18,66.98),
    "Peshawar": (34.01,71.57), "Hyderabad": (25.39,68.36),
    "Rajanpur": (29.10,70.33), "Sukkur": (27.71,68.86),
    "Skardu": (35.30,75.63), "Sibi": (29.54,67.88)
}


SCENARIOS = [(area, distance, f"km2_{area}_m_{distance}")
             for area in (10, 50, 100) for distance in (300, 500, 800)]
BASE = "km2_50_m_500_both"


def screen():
    pop = ee.Image("JRC/GHSL/P2023A/GHS_POP/2020").select("population_count")
    proj = pop.projection()
    slope = ee.Terrain.slope(ee.Image("NASA/NASADEM_HGT/001").select("elevation"))
    steep = slope.gte(25).reduceResolution(ee.Reducer.max(), maxPixels=128).reproject(proj)
    up = ee.Image("MERIT/Hydro/v1_0_1").select("upa")
    layers = [pop.rename("total")]
    for size, radius, name in SCENARIOS:
        stream = up.gte(size).reproject(proj).focalMax(radius, "circle", "meters")
        hill = steep.focalMax(radius, "circle", "meters")
        layers.extend([pop.multiply(stream).rename(name + "_stream"),
                       pop.multiply(hill).rename(name + "_slope"),
                       pop.multiply(stream.And(hill)).rename(name + "_both")])
    towns = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lon,lat]).buffer(5000,10),
                                  dict(town=town,lat=lat,lon=lon)) for town,(lat,lon) in SITES.items()])
    result = ee.Image.cat(*layers).reduceRegions(collection=towns, reducer=ee.Reducer.sum().unweighted(),
                crs=proj, tileScale=2)
    rows = [f["properties"] for f in result.map(lambda f:f.setGeometry(None)).getInfo()["features"]]
    for r in rows:
        for k in r.keys() - {"lat","lon","town"}:
            r[k] = round(r[k])
        for _, _, name in SCENARIOS:
            both = r[name + "_both"]
            for kind in ("_stream", "_slope"):
                assert 0 <= both <= r[name + kind] <= r["total"], r["town"]
    assert len(rows) == len(SITES) and {r["town"] for r in rows} == set(SITES)
    return sorted(rows, key=lambda r: -r[BASE])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    ee.Initialize(project=parser.parse_args().project)
    rows = screen()
    path = Path("exports/site_screen.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["town"], r["total"], r[BASE])
