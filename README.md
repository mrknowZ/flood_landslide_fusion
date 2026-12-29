# Flood and landslide mapping in Northern Pakistan

**[Swat Observatory dashboard](docs/index.html)** · [Deep learning results](DEEP.md) · [Field survey evidence](LANDSLIDES.md)

Download docs/index.html from the private repository and open it in a browser. The dashboard works offline without a server or credentials. It displays the 20 August 2025 flood comparison, rainfall across six dates, and five historical road survey sites. Source links require an internet connection.

![Swat Observatory flood comparison](docs/preview.png)

The [selected study area](SITE_SELECTION.md) covers the Swat Valley in Pakistan. UNOSAT satellite interpretation covers the Mingora reach. The random forest had the highest mean average precision (0.0864), followed by compact U-Net (0.0841) and dilated CNN (0.0459). All three were evaluated on withheld sections of one event. Flood accuracy on other storms and landslide predictions remain unverified.

The separate dual-head Streamlit demo and hazard_map_2024.tif use synthetic data. Do not use these research outputs for emergency decisions.

## Rebuild the real-data dashboard

Follow [the August 2025 setup](SWAT2025.md) to obtain the four town windows, complete flood reference and random forest results. Then run the following from the repository root in the same environment.

    python -m src.data.swat_events --project YOUR_PROJECT_ID
    python -m src.data.road_terrain --project YOUR_PROJECT_ID
    python -m src.training.swat_deep
    python -m app.build_explorer

The build checks the model grids, nodata coverage and average precision from the predicted rasters before writing docs/index.html. The six model checkpoints and raw inputs remain local. See [the results JSON](references/swat_deep_results.json), [additional flood events](FLOOD_EVENTS.md), [satellite acquisition manifest](references/swat_passes.csv), [verified JICA sites](references/swat_landslides.csv) and [remaining event-label gaps](EVENT_LABELS.md). The April 2024 window records rain and road disruption. It is excluded from the confirmed flood inventory.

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
