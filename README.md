# Flood and landslide mapping in Northern Pakistan

This research prototype produces two maps from the same satellite observations. One estimates flood inundation. The other scores terrain for rainfall-related landslides. The [selected study area](SITE_SELECTION.md) is the Swat River corridor from Mingora to Bahrain, including tributary settlements. Muzaffarabad is a candidate for external validation.

**[August 2025 Swat study](SWAT2025.md)** — nine real feature stacks and a spatially blocked flood experiment using UNOSAT satellite reference polygons are complete. The dual-head network and hazard_map_2024.tif remain synthetic demonstrations. No field-validated accuracy or warning capability has been established.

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
