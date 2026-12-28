# Where to start field validation

Prioritize Muzaffarabad for a new joint flood and landslide field study. Keep Mingora as the existing comparison. A 2025 [NDMA assessment, p. 107](https://www.ndma.gov.pk/storage/publications/November2025/FweqUWhEX19cob8DvM4L.pdf#page=107) documents both flood impacts and slope failures in the Muzaffarabad and Neelum area. [Swat field research](https://nhess.copernicus.org/articles/25/1071/2025/) also documents debris and bridge losses, including at Bahrain.

## What we measured

For each of 28 selected towns, count modeled residents within a 5 km circle around an approximate center. Use 2020 [JRC GHSL population](https://developers.google.com/earth-engine/datasets/catalog/JRC_GHSL_P2023A_GHS_POP) on its native 100 m grid. Count residents near both a drainage cell and a steep cell. A steep cell contains at least one [NASADEM](https://developers.google.com/earth-engine/datasets/catalog/NASA_NASADEM_HGT_001) slope of 25 degrees or more. A drainage cell exceeds or equals a specified upstream area in [MERIT Hydro](https://developers.google.com/earth-engine/datasets/catalog/MERIT_Hydro_v1_0_1) (Yamazaki et al., 2019, CC BY-NC 4.0 for this noncommercial research). Distances are approximate grid distances. No storm frequency or probability enters these calculations.

| Minimum upstream area | 300 m proximity leader | 500 m | 800 m |
| --- | --- | --- | --- |
| 10 square km | Muzaffarabad | Mingora | Mingora |
| 50 square km | Muzaffarabad | Mingora | Mingora |
| 100 square km | Muzaffarabad | Muzaffarabad | Muzaffarabad |

The central setting puts about 227,000 of 719,000 modeled residents near both features in Mingora (32%) and 155,000 of 255,000 in Muzaffarabad (61%). Muzaffarabad leads at the shortest distance in every scenario. Mingora reaches more residents when smaller channels are included at 500 or 800 m. The nine settings are correlated sensitivity checks. They do not represent nine independent events.

Run python -m src.data.site_screen --project YOUR_PROJECT_ID to generate exports/site_screen.csv. A column such as km2_50_m_500_both uses a 50 square km drainage cutoff and a 500 m distance. The stream and slope columns count each condition separately. Do not sum overlapping towns.

## Decision limits

This purposive sample favors mountainous catchments. It cannot rank Pakistan nationally. Flat floodplains can score zero even when losses are severe. Sindh accounted for close to 70% of 2022 flood damage and losses according to the [joint needs assessment](https://www.worldbank.org/en/news/press-release/2022/10/28/pakistan-flood-damages-and-economic-losses-over-usd-30-billion-and-reconstruction-needs-over-usd-16-billion-new-assessme).

Before moving the pilot, test whether each candidate has dated independent flood boundaries and slope-failure inventories, surveyed negatives, and local partners. Compare the number of residents losing access to a clinic when a road or bridge closes. Include low-population settlements with only one access route. No such service-access analysis, vulnerability survey or benefit estimate is included here.
