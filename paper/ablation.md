# Matched Swat CNN feature ablation

On the 20 August 2025 Swat scene, adding both local context and historical surface water increased mean held-out average precision (AP) from 0.09063 to 0.21780. The combined input had the highest strip-averaged AP at all three seeds. The added features yielded the largest absolute gain in the central strip. AP measures agreement with the UNOSAT 4177 satellite interpretation for this scene.

| Input | Channels | West AP | Central AP | East AP | Mean AP | SD across seeds |
|---|---:|---:|---:|---:|---:|---:|
| Original stack | 16 | 0.08770 | 0.12297 | 0.06121 | 0.09063 | 0.01400 |
| Original + local context | 25 | 0.11591 | 0.30903 | 0.04831 | 0.15775 | 0.01322 |
| Original + historical water | 24 | 0.08989 | 0.18609 | 0.05918 | 0.11172 | 0.01388 |
| Original + both groups | 33 | 0.17061 | 0.39638 | 0.08640 | 0.21780 | 0.02808 |

Strip columns average three seed runs. Mean AP gives equal weight to the three strips and three seeds. SD is the sample standard deviation of the three seed-level strip means. West, central, and east contain 87,690, 101,120, and 88,085 valid pixels, with reference-positive prevalences of 2.16%, 1.73%, and 0.46%, respectively.

## Feature groups and controls

Local context comprises log elevation above the local minimum in 510, 1,470, and 2,910 m square windows plus the VV and VH 3-pixel median and 13-pixel mean and standard deviation. Historical water comprises JRC Global Surface Water occurrence, distances to occurrence thresholds of 1%, 10%, 50%, and 90% clipped at 1,500 m, and the 9-, 33-, and 99-pixel mean occurrence. Feature construction uses no reference labels.

All variants used the original context CNN and the same AdamW learning rate of 0.002. The first layer's parameter count varied with the number of input channels. Each fold used 48 × 48 pixel patches, eight epochs, 24 batches per epoch, and eight patches per batch. Models minimized weighted binary cross-entropy plus soft Dice loss. The positive weight was the square root of the training negative-to-positive ratio. The base seeds were 42, 142, and 242, each offset by the zero-based west-to-east fold index for initialization and patch sampling. Within each seed and fold, the patch sequence was identical across the four variants. Training pixels alone supplied normalization and class weights. The model scored each held-out strip in isolation, and training windows stayed within columns beyond its 50-pixel exclusion gap. The added local and historical feature values at those training pixels depend on inputs at most 48 and 49 pixels away in column coordinates, respectively.

The context seed-42 raster exactly reproduced the previous context run. The three repeated seeds characterize training variability within one set of spatial folds. The shared reference, single scene, and differing input projection sizes limit inference to these feature-group comparisons. See [the separate cross-date evaluation](transfer.csv) for transfer results. Probability calibration remains unevaluated.

Reproduce with `./venv/Scripts/python.exe -m src.training.swat_ablation` from the project root. Per-seed strip AP and raster paths are in [`references/ablation.json`](../references/ablation.json). Each of the 12 GeoTIFFs under `exports/ablation/` contains held-out scores on the shared 30 m grid, with NaN outside valid evaluation pixels.
