# Project Plan: Flood & Landslide Fusion Model

## Overview
Multi-modal Earth observation deep learning project for all-weather flash flood inundation and rainfall-induced landslide susceptibility mapping in Northern Pakistan using Sentinel-1 SAR + GPM IMERG + SMAP L4 + NASADEM terrain priors.

## Project Structure

### Repository Layout
```
flood_landslide_fusion/
├── configs/
│   └── config.yaml              # Main configuration (spatial, temporal, model, training)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── dataset.py           # PyTorch Dataset with patch indexing & stratified oversampling
│   │   ├── download_earthdata.py # Earthdata download utilities
│   │   └── preprocess_align.py # Channel alignment utilities
│   ├── models/
│   │   └── fusion_net.py        # DINOv2MultiModalFusionNet - dual-head segmentation network
│   ├── training/
│   │   └── train.py             # Full training pipeline (ablations, checkpointing, caching)
│   ├── evaluation/
│   │   └── metrics.py           # Dual-head metrics (IoU, F1, Precision, Recall, CSI, PR-AUC, ROC-AUC, Brier)
│   └── inference/               # (to be created) Inference/evaluation scripts
├── app/                         # (to be created) Application/UI layer
├── .env.example                # NASA Earthdata credential template
├── .gitignore
├── requirements.txt
└── README.md
```

### Core Components

#### 1. Data Pipeline (`src/data/`)
- **FloodLandslideDataset**: PyTorch Dataset loading aligned 16-channel GeoTIFF stacks
  - 6 terrain channels (elevation, slope, aspect_sin, aspect_cos, TWI, HAND)
  - 5 SAR channels (vv_db, vh_db, vv_vh_ratio, delta_vv, delta_vh)
  - 5 hydro channels (gpm_1d_api, gpm_3d_api, gpm_7d_api, smap_surface_sm, smap_rootzone_sm)
  - Dual hazard masks (flood + landslide)
  - Sliding window patch extraction (224x224, stride 112)
  - Stratified oversampling of positive patches (flood_only: 3x, landslide_only: 5x, both: 6x)

- **SceneRecord**: Dataclass holding paths for stack and masks

#### 2. Model Architecture (`src/models/fusion_net.py`)
- **DINOv2MultiModalFusionNet**: Dual-head segmentation network
  - Frozen DINOv2 ViT-S/14 backbone (extracts intermediate layers [3, 6, 9, 11])
  - Learnable 11→3 spatial adapter (Conv2d + BN + GELU) + ImageNet normalization
  - Progressive multi-scale decoder (16→32→64→128→224 resolution)
  - Full-resolution 5-channel hydrometeorological residual CNN branch
  - Squeeze-and-Excitation channel attention fusion
  - Dual probability segmentation heads (flood + landslide), Sigmoid activation

- **Abation experiments** (via `apply_experiment_ablation`):
  - `full_fusion`: retains all modalities
  - `sar_terrain`: zeros hydro branch
  - `terrain_only`: zeros SAR + hydro, keeps only terrain

#### 3. Training Pipeline (`src/training/train.py`)
- **run_training()**: Main training loop
  - CosineAnnealingLR scheduler
  - CUDA-guarded AMP (mixed precision)
  - Gradient clipping (norm 1.0)
  - WeightedRandomSampler for stratified sampling
  - Checkpointing (best + last model)
  - Training history JSON logging
  - Supports `use_cached_embeddings` mode

- **Experiment configurations**:
  - 3 experiment modes: full_fusion, sar_terrain, terrain_only
  - 50 epochs default
  - Batch size 8, LR 3e-4, weight decay 1e-4

#### 4. Evaluation (`src/evaluation/metrics.py`)
- **compute_dual_head_metrics()**: Per-head and mean metrics
  - Binary metrics at threshold: IoU, F1, Precision, Recall, CSI
  - Calibration metrics: PR-AUC, ROC-AUC, Brier Score
  - Handles edge cases (zero positives, single-class targets)

- **evaluate_model()**: Full-dataloader evaluation
  - Accumulates predictions/targets across all batches
  - Returns comprehensive metrics dict
  - Optional criterion loss computation

- **CLI trial runner**: `_parse_args` + `main()` for quick synthetic trials

#### 5. Loss Functions (`src/training/losses.py`)
- **CombinedFocalDiceLoss**: Weighted sum of Binary Focal Loss + Soft Dice Loss
- **DualHeadMultiHazardLoss**: Combines flood + landslide losses with configurable weights (flood: 1.0, landslide: 1.2)

### Configuration (`configs/config.yaml`)
- **Spatial**: bbox [71.5, 33.5, 75.5, 36.8], pilot bbox [72.0, 34.5, 73.0, 35.5], EPSG:32643, 30m resolution, 224x224 patches, stride 112
- **Temporal**: Train on 2022 Pakistan floods + 2023 spring events; Val on 2024 spring; Test on 2024 summer
- **Features**: 6 terrain + 5 SAR + 5 hydro = 16 input channels
- **Model**: DINOv2 ViT-S/14, decoder channels [256, 128, 64, 32, 16], 2 output classes (flood + landslide)
- **Training**: batch_size 8, num_workers 4, LR 0.0003, weight_decay 0.0001, 50 epochs, mixed_precision

## Immediate Priorities

### 1. Set Up Development Environment
- Activate virtual environment: `.\venv\Scripts\Activate.ps1`
- Install dependencies: `pip install -r requirements.txt`
- Copy `.env.example` to `.env` and add NASA Earthdata credentials

### 2. Generate Synthetic Trial Data
- Run: `python -m src.training.train --synthetic-trial`
- This generates synthetic 16-channel EPSG:32643 scenes and runs a short offline trial
- Validates the full pipeline end-to-end

### 3. Train on Real Data
- Prepare manifest JSON with aligned scene records
- Ensure NASA Earthdata credentials are working
- Download Sentinel-1, GPM IMERG, SMAP, and NASADEM data for Northern Pakistan bbox
- Run training: `python -m src.training.train --manifest manifest.json`

### 4. ablation Experiments
- Compare the three experiment modes:
  - full_fusion (all modalities)
  - sar_terrain (SAR + terrain only)
  - terrain_only (terrain only)
- Evaluate using metrics from `src/evaluation/metrics.py`

### 5. Model Interpretation & Analysis
- Visualize DINOv2 intermediate feature maps
- Analyze spatial adapter learned weights
- Hydro branch feature importance
- Per-hazard head performance analysis

### 6. Export & Deployment
- Export trained model to ONNX or TorchScript
- Create inference script for new area predictions
- Set up API endpoint if needed
- Create visualization outputs (flood/landslide probability maps)

## Success Metrics
- Model achieves IoU > 0.5 on validation set for both flood and landslide
- PR-AUC > 0.7 for both heads
- Comparable or improved performance vs. single-modality baselines
- Stable training with no NaN losses
- Reproducible synthetic trial that runs end-to-end

## Risks & Mitigations
- **Earthdata auth failures**: Test credentials early; have fallback synthetic data
- **Data alignment issues**: Verify GeoTIFF registration before training
- **Class imbalance**: Stratified oversampling already configured; monitor loss weights
- **Memory constraints**: Can reduce batch size; gradient accumulation possible
- **DINOv2 download**: Cached after first run; `backbone_source="timm"` preferred over torchhub