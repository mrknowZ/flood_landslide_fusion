# Independent flood-map screening and historical tests

## VIIRS assessments retained for testing

| Product | Analysis dates | Sentinel-1A pass UTC | Covered cells | Mapped positive | Excluded |
|---|---|---|---:|---:|---:|
| [UNOSAT 3649](https://unosat.org/static/unosat_filesystem/3649/UNOSAT_A3_Natural_Landscape_FL20220808PAK_20230726_20230730_V1.pdf) | 26–30 July 2023 | 26 July 13:13:54 | 2,109 | 59 | 26 outside |
| [UNOSAT 3906](https://unosat.org/static/unosat_filesystem/3906/UNOSAT_A3_Natural_Landscape_FL20240804PAK_20240721_20240803_Pakistan.pdf) | 21 July–3 August 2024 | 1 August 13:13:52 | 2,097 | 66 | 38 cloud |

The [VIIRS manifest](../references/viirs_windows.json) links the actual vector archives and records their SHA-256 digests. The [input manifest](../references/viirs_pairs.json) lists orbit-173 passes and their 12-day pairs. Both complete 448 × 768 stacks were checked on all 16 channels. The NOAA-20 maps use multi-day maximum water extent. These are separate satellite interpretations from earlier years. Neither proves a flood at a particular instant or confirms impacts in the field. Do not treat neighboring updates from the same flooding as new independent cases.

Each map was clipped to its analysis area, rasterized by cell centre in EPSG:32643 and masked for cloud. We used FloodExtent for 3649 and MaximumFloodExtent for 3906. The project grid starts at easting 248760 and northing 3853200. We retained only the complete 61 × 35 cell rectangle at 375 m. Its origin is aligned with the project, not necessarily the original VIIRS detector grid. The 30 m predictions contribute to each cell in proportion to their overlap. We never upsampled a VIIRS label for training. Mapped positives are scarce, and the geographic footprint overlaps model development. No significance claim across storms follows from this comparison.

The two 2025 assessment dates were used separately for fitting and as development data for selecting follow-up comparisons. The historical labels did not enter model fitting. Historical scores for each source model, the equal-source average and independent simple controls remain in the supplementary CSVs. The 2023 and 2024 snapshots used the first matching ascending pass on track 173 within each window. Different sensor, label definition, timing, acquisition geometry and true flood dynamics can all change the ranking.

## MODIS archive

[Global Flood Database v1](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) maps maximum water extent for historical event intervals. The code samples the flooded, permanent-water and clear-observation layers on a 250 m grid. We require a valid classification and a positive clear-view count, then remove JRC permanent water. The archive's masks restrict coverage, especially over mountain terrain.

We screened 34 footprints across the five overlapping project windows. Eight records had a non-permanent water detection in at least one window. The [129 cell-centre records](../references/gfd_cells.geojson) are unique per event and sample location. Several dates overlap, so neither eight independent storms nor 129 field observations can be inferred. Positive records end in 2014 and are unsuitable for the matched 2025 model protocol. The [full audit](../references/gfd_swat.csv) retains zero counts and coverage. Do not equate no coverage with observed dry land. Do not use through-2021 water history as a predictor in a pre-2022 historical test.

Source attribution: Tellman et al. (2021), [Satellite imaging reveals increased proportion of population exposed to floods](https://doi.org/10.1038/s41586-021-03695-w). The cell inventory is a derived screening aid. Use the original Earth Engine imagery for further analysis.
