# flood_landslide_fusion

Multi-modal Earth observation deep learning project for all-weather flash flood inundation and rainfall-induced landslide susceptibility mapping in Northern Pakistan (Sentinel-1 SAR + GPM IMERG + SMAP L4 + NASADEM terrain priors).

## Repository Structure

```text
flood_landslide_fusion/
├── configs/
│   └── config.yaml
├── src/
│   ├── __init__.py
│   ├── data/
│   │   └── __init__.py
│   ├── models/
│   │   └── __init__.py
│   ├── training/
│   │   └── __init__.py
│   ├── evaluation/
│   │   └── __init__.py
│   └── inference/
│       └── __init__.py
├── app/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

1. Activate the Python virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. Copy `.env.example` to `.env` and populate your NASA Earthdata credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Configuration parameters (bounding boxes, `EPSG:32643`, `30m` grid, `224x224` patch size, `112` stride, and 16 input feature channels) live in `configs/config.yaml`.
