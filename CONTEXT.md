# Swat local context CNN

The fixed context model improves mean spatially held-out average precision from the existing compact U-Net's 0.08415 to **0.14855** on the full 20 August 2025 scene. These scores measure agreement with UNOSAT satellite interpretation, not independently verified flood detection.

| Held-out strip | Positive prevalence | U-Net AP | Context CNN AP |
|---|---:|---:|---:|
| West | 0.02162 | 0.09845 | 0.08192 |
| Central | 0.01731 | 0.14809 | 0.32486 |
| East | 0.00464 | 0.00590 | 0.03886 |
| Unweighted mean | | 0.08415 | 0.14855 |

The design was fixed before running: original 16 channels plus log relative elevation above the local minimum in 510 m, 1470 m and 2910 m square windows; VV/VH 3-pixel medians and 13-pixel local means and standard deviations. These relative elevations describe local valley relief. They are **not hydrologically routed HAND** and should not be described as measured height above a connected river channel. Existing stack HAND is retained as supplied.

A 1x1 projection followed by two 3x3 convolution layers and a 1x1 output learns local flood scores. Training uses the existing balanced patch-center sampler and weighted binary cross entropy plus soft Dice loss. The positive weight is the square root of the negative/positive ratio in each training fold. The sampler changes patch-center frequency; it does not balance every pixel in each patch. Scores are uncalibrated.

The existing three west/central/east folds, 50-pixel (1500 m) training exclusion gap, seed sequence 42/43/44, 48-pixel patches and eight epochs of 24 batches of eight are reused. Normalization and positive class weighting use training pixels only. Preprocessing sees no labels. Its largest spatial radius is 48 pixels, and the CNN adds two pixels: the complete dependency radius cannot cross the 50-pixel exclusion gap. Entire sampled training patches remain inside permitted training columns. Tests explicitly verify this support bound, elevation offset invariance and output shape.

Run from the project root:

```powershell
& '.\venv\Scripts\python.exe' -m src.training.swat_context
& '.\venv\Scripts\python.exe' -m unittest tests.test_swat_context
```

The run uses two CPU threads, no new dependency, no pretrained weights and no hyperparameter sweep. All 276895 valid pixels are scored once; 4055 are reference-positive. Outputs are `exports/swat_context/blocked_context.tif`, `context_results.json` and one checkpoint per fold. The JSON follows the existing deep result structure with model key `context` and adds design metadata.

The improvement is concentrated in the central strip, while west degrades. This is one scene and one fixed seed per fold, with highly imbalanced labels, coarse meteorological predictors and possible reference/source alignment limitations. No independent event, external basin, calibration, routed terrain analysis or field observations were evaluated. No claim of operational accuracy or causal contribution of an individual new feature is supported; that would need separate ablations and independent validation.
