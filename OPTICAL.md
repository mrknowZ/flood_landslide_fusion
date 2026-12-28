# Swat 20 August 2025 optical proxy

Run `venv/Scripts/python -m src.data.swat_optical --project YOUR_PROJECT_ID`.
This reads Earth Engine Sentinel-2 surface reflectance scene classification
(`COPERNICUS/S2_SR_HARMONIZED`) and writes one 448 × 448, 30 m EPSG:32643
GeoTIFF per shared Swat site under `exports/swat2025/optical/`.

The pre-event window is 20 July through 13 August 2025 UTC. The event window
is 20 August UTC. Only SCL vegetation (4), bare land (5), and water (6) are
accepted, eroded 60 m around uncertain pixels to reduce cloud/shadow edges.
Event tiles are mosaicked in acquisition-time order; overlapping valid pixels
use the last image. SCL is sampled onto the shared grid with nearest neighbour.

Values: **1** means event SCL water with at least one clear baseline observation
and no baseline observation classified as water. **0** means both periods were
observed but this new-water rule was not met, including baseline water.
**255** is unknown because either period lacks a clear observation. Unknowns
must remain excluded from training/evaluation; zero is not verified dry land.
The JSON sidecars record contributing scene IDs, time windows, grid, counts,
method, and raster checksum.

Each `{site}_water.tif` separately retains event-day clear open water: **0**
for SCL4/5, **1** for SCL6, **255** for unknown, using the same mask and grid.
This includes baseline/permanent water and does not require clear baseline
coverage. Its counts and checksum are recorded under `event_water` in the
site's JSON sidecar. It is a water-presence proxy, not a new-flood label.

This independent-sensor proxy is not ground truth, verified flood extent,
or UNOSAT's interpretation. SCL can miss turbid or narrow water, confuse
terrain shadows, and overlook floodwater that receded before 20 August.
Sparse clear baseline observations cannot establish permanent-water absence.
The four windows overlap; do not sum pixel counts across sites as district area.

The completed acquisition returned the following counts (200,704 cells per site):

| Site | Possible new water | Observed no transition | Unknown |
| --- | ---: | ---: | ---: |
| Mingora | 3 | 198,717 | 1,984 |
| Khwazakhela | 0 | 193,412 | 7,292 |
| Madyan | 0 | 158,573 | 42,131 |
| Bahrain | 0 | 168,157 | 32,547 |

Event-only open-water counts from the retained `_water.tif` files:

| Site | Clear open water | Clear SCL4/5 | Unknown |
| --- | ---: | ---: | ---: |
| Mingora | 625 | 198,564 | 1,515 |
| Khwazakhela | 65 | 194,772 | 5,867 |
| Madyan | 0 | 177,900 | 22,804 |
| Bahrain | 0 | 177,302 | 23,402 |

These very sparse positive transitions cannot support robust flood accuracy
estimates. No-transition cells must not be interpreted as evidence that flooding
did not occur. Event scenes were acquired on 20 August at 05:56:39 UTC;
full tile identifiers are retained in each sidecar. The offline classification
test checks clear land-to-water transitions, baseline water exclusion, and
unknown preservation (`python -m unittest tests.test_swat_optical`).
