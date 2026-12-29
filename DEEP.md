# Swat flood segmentation on 20 August 2025

The models use the existing 16-band Sentinel-1, NASADEM, IMERG and SMAP stack on the native 30 m grid. The reference is the UNOSAT Sentinel-2 interpretation at 08:35 UTC. Sentinel-1 observed the same reach at 13:13:43 UTC, 4 hours 38 minutes and 43 seconds later. Flood extent may have changed between acquisitions. [UNOSAT product 4177](https://unosat.org/products/4177)

## Spatially held-out average precision

| Held-out strip | Mapped flood share | Full random forest | Compact U-Net | Dilated CNN |
|---|---:|---:|---:|---:|
| West | 0.0216 | 0.0744 | 0.0985 | 0.0597 |
| Central | 0.0173 | 0.0972 | 0.1481 | 0.0734 |
| East | 0.0046 | 0.0874 | 0.0059 | 0.0045 |
| Mean across strips | 0.0145 | 0.0864 | 0.0841 | 0.0459 |

The U-Net ranked mapped flood better than the full random forest in the west and central strips. Its performance fell close to the mapped flood share in the east, where the random forest ranked flood better. The random forest had the highest mean AP across the three strips. The experiment measures agreement with a single satellite interpretation. It provides no independent-event or field validation.

## Training and reproduction

```powershell
.\venv\Scripts\python.exe -m src.training.swat_deep
```

- Both models use the random-forest experiment's west, central and east folds and leave a 50-pixel (1.5 km) margin between training and testing. There are 276,895 tested pixels, of which 4,055 are mapped flood. Class `255` is excluded from training loss and evaluation.
- Training windows are 48 × 48 pixels and stay within a contiguous permitted training interval. Prediction uses only the held-out strip as model input. The mean and standard deviation for each band come from eligible training pixels. Standardized values are clipped to ±6 and missing predictors are represented by zero after scaling. The input stack contains terrain derivatives computed across the scene before the split.
- The compact U-Net has two pooling levels and skip connections. The dilated CNN uses 3 × 3 kernels with dilation factors 1, 2, 4 and 2. Both train on two CPU threads for eight epochs of 24 batches of eight patches. Half the patches are anchored on a mapped flood pixel and half on a reference background pixel. Training uses AdamW at a learning rate of 0.002, weighted binary cross-entropy with positive weight 8, and seed 42 plus the fold index.
- `exports/swat_deep/deep_results.json` gives per-fold AP and sample counts. `blocked_unet.tif` and `blocked_dilated_cnn.tif` contain one held-out score per eligible pixel at 30 m in EPSG:32643. NaN marks pixels outside eligible reference coverage. The scores are uncalibrated. The six `.pt` checkpoints store model weights, band order and fold-specific scaling parameters.
