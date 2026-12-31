# Flood and landslide mapping in Northern Pakistan

**[Flood paper draft](paper/Swat-flood-study.pdf) · [Editable manuscript](paper/Swat-flood-study.docx)** · [Reproduce the experiments](paper/README.md) · [Cross-date scores](paper/transfer.csv)

[Revision tests](paper/revision_methods.md) compare a geometric mean of two CNNs against the context model, direct historical water occurrence and alternatives. The new ranking improved average precision over context on each observed transfer but reduced August recovery at the 2% quota.

The study compares two 2025 Sentinel-2 assessments and two earlier [375 m VIIRS windows](paper/extent_audit.md). A locally centered radar CNN improved over the context CNN on both historical maps. Static water occurrence remained competitive. On withheld August sections the combined CNN ensemble reached 0.2425 mean average precision. In both cross-date tests the local-context CNN outperformed the combined CNN. The July optical and radar observations are over two days apart. These exploratory results measure satellite agreement in one valley.

## Earlier six-model dashboard

**[Swat Observatory dashboard](docs/index.html)** · [Deep learning results](DEEP.md) · [Field survey evidence](LANDSLIDES.md)

Download docs/index.html from the private repository and open it in a browser. The dashboard works offline without a server or credentials. It displays the 20 August 2025 flood comparison, rainfall across six dates, five historical road survey sites and [three 2025 landslide reports](FIELD.md) with before-and-after Sentinel-2 imagery. The [source audit](SCAR_SOURCES.md) found no dated, surveyed scar geometry suitable for supervised landslide training. Source links require an internet connection.

![Swat Observatory flood comparison](docs/preview.png)

The [selected study area](SITE_SELECTION.md) covers the Swat Valley in Pakistan. UNOSAT satellite interpretation covers the Mingora reach. The [context CNN](CONTEXT.md) led on mean average precision (0.1485). The forest with historical water features led in two of three sections. All scores measure agreement with UNOSAT for one storm. The comparison is exploratory because the same spatial folds were used to assess earlier designs. Generalization to new storms remains unknown.

| Model | West | Central | East | Mean AP |
|---|---:|---:|---:|---:|
| Context CNN | 0.0819 | 0.3249 | 0.0389 | 0.1485 |
| Forest + historical water | 0.1077 | 0.1050 | 0.1076 | 0.1068 |
| Original random forest | 0.0744 | 0.0972 | 0.0874 | 0.0864 |
| Compact U-Net | 0.0985 | 0.1481 | 0.0059 | 0.0841 |
| Dilated CNN | 0.0597 | 0.0734 | 0.0045 | 0.0459 |
| Historical water alone | 0.0341 | 0.0205 | 0.0053 | 0.0200 |

The [historical water experiment](references/swat_history_results.json) reuses the original forest settings and 1.5 km gap. It adds [JRC Global Surface Water v1.4](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_GlobalSurfaceWater) (EC JRC / Google, 1984-2021) occurrence, distances to occurrence of at least 1, 10, 50 and 90 percent capped at 1500 m, and mean occurrence over 9, 33 and 99 pixel squares. A 50-pixel border supplies edge context. Masked values count as zero detected water, which can conflate missing observations with dry land. Past water alone performs poorly. The [context CNN results](references/swat_context_results.json) use terrain and radar neighborhoods without JRC. For a new event, evaluate both models unchanged before selecting one for deployment.

The separate dual-head Streamlit demo and hazard_map_2024.tif use synthetic data. Do not use these research outputs for emergency decisions.

## Rebuild the real-data dashboard

Follow [the August 2025 setup](SWAT2025.md) to obtain the four town windows, complete flood reference and random forest results. Then run the following from the repository root in the same environment.

    python -m src.data.swat_events --project YOUR_PROJECT_ID
    python -m src.data.road_terrain --project YOUR_PROJECT_ID
    python -m src.training.swat_deep
    python -m src.training.swat_context
    python -m src.training.swat_history --project YOUR_PROJECT_ID
    python -m src.data.slide_review --project YOUR_PROJECT_ID
    python -m app.build_explorer

The build checks the model grids, nodata coverage and average precision from the predicted rasters before writing docs/index.html. The nine neural checkpoints and raw inputs remain local. See [the results JSON](references/swat_deep_results.json), [additional flood events](FLOOD_EVENTS.md), [satellite acquisition manifest](references/swat_passes.csv), [verified JICA sites](references/swat_landslides.csv) and [remaining event-label gaps](EVENT_LABELS.md). The April 2024 window records rain and road disruption. It is excluded from the confirmed flood inventory.

## Start here

* [Study protocol and end-to-end workflow](EXPERIMENT.md) covers labels, storm and basin splits, training commands, evaluation and release criteria.
* [Inventory template](configs/inventory_template.csv) and [configuration](configs/config.yaml) define the scene list, time windows and input channels.
* [Earlier research review](RESEARCH_IMPROVEMENT_PLAN.md) records prior findings. Its test counts and dashboard descriptions are historical. Follow the study protocol for new experiments.

The model combines six NASADEM terrain features, five Sentinel-1 radar features and five IMERG rainfall and SMAP soil moisture features. A DINOv2 encoder and convolutional branches feed two segmentation heads. The 30 m grid is the output spacing. Rainfall and soil moisture have coarser source resolution.

## Reproduce a software trial

From the repository root on Windows with Python 3.12:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -q
    python -m src.training.train --synthetic-trial --epochs 2 --checkpoint-dir checkpoints/demo
    python -m src.inference.predict_map --synthetic-trial --checkpoint checkpoints/demo/best_model.pt --output exports/synthetic_demo.tif
    python -m streamlit run app/dashboard.py

Keep real credentials outside Git. Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD in your local environment for acquisition. The synthetic trial does not require them. Raw data, checkpoints, exports and logs are excluded from Git.

## Next joint experiment

Test whether rainfall and soil moisture improve mapping over radar and terrain alone. The three input combinations and split checks are implemented. The next milestone is an independently reviewed scene inventory with dated flood and landslide labels. Additional architecture baselines, partial-label support and a held-out event scorer remain planned work. Do not use the dashboard for emergency decisions.

## Optional Earth Engine inventory

Register a [Cloud project for Earth Engine](https://developers.google.com/earth-engine/guides/access), enable the API and replace YOUR_PROJECT_ID below. Sign in through Google when prompted. Omit --authenticate on later runs with saved credentials.

    python -m pip install earthengine-api
    python -m src.data.check_earth_engine --project YOUR_PROJECT_ID --authenticate

The default query uses pilot_bbox and 1 July through 30 September 2022 UTC. It lists intersecting IW VV/VH radar scenes, counts IMERG and SMAP images and lists NASADEM bands. These metadata checks do not confirm pixel coverage, download imagery or supply labels. No NASA password is needed for this route.

## Mingora pilot results

See [PILOT.md](PILOT.md) for the three observed dates, local comparison viewer, source limitations and commands. See [LABELS.md](LABELS.md) for candidate field observations and an unsent data request.
