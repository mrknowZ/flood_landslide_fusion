# Weather and terrain group dropout for the Swat context CNN

Group dropout improved average precision (AP) for July-to-August transfer and reduced it for August-to-July transfer. The mean of the two source-date score fields had lower AP than the existing context CNN on both historical VIIRS assessments. These results show no consistent gain across dates.

| Evaluation | Context AP | Dropout AP | Context recall at 2% | Dropout recall at 2% | Context recall at 5% | Dropout recall at 5% |
|---|---:|---:|---:|---:|---:|---:|
| Aug 20 → Jul 3 | 0.23082 | 0.22638 | 0.13034 | 0.11265 | 0.28416 | 0.26629 |
| Jul 3 → Aug 20 | 0.17594 | 0.19735 | 0.32355 | 0.32503 | 0.56942 | 0.60247 |
| 2023 VIIRS, two-source mean | 0.36977 | 0.17583 | 0.30508 | 0.08475 | 0.67797 | 0.27119 |
| 2024 VIIRS, two-source mean | 0.27388 | 0.24437 | 0.12121 | 0.12121 | 0.40909 | 0.40909 |

The July-to-August dropout ensemble AP of 0.19735 matches the seed-42 AP to five decimals. The other two seed runs scored 0.07040 and 0.09884, and their largest scores were about six orders of magnitude smaller than the maximum for seed 42. On the 2023 VIIRS assessment, the July-trained dropout scores also have a much smaller scale than the August-trained scores. The two-source average there gives the same AP and fixed-budget recall as August training alone. Arithmetic averaging gives each score field the same coefficient, but its influence on the ranking still depends on score scale.

## Experimental design

The CNN uses the original 25 channels. During training, each 48 × 48 patch independently has a 25% chance of losing the weather group and a 25% chance of losing the terrain-proxy group. The weather group includes 1-, 3-, and 7-day GPM antecedent precipitation indices and SMAP surface and root-zone soil moisture. The terrain-proxy group includes elevation, sine and cosine of aspect, topographic wetness index, and height above nearest drainage. When a group is selected, all its values in the patch are set to zero after source-only standardization and clipping. Radar, slope, local relief, and radar texture remain available in every patch. Inference uses all channels and applies no dropout or dropout scaling. The probability was fixed for this run.

Each source date uses the existing three-seed training schedule with seeds 42, 142 and 242, eight epochs of 24 batches, eight patches per batch, AdamW at 0.002, and class-weighted binary cross-entropy plus soft Dice. Only source labels determine training windows and class weights. Transfer evaluates the mean of the three sigmoid score fields on the other date's known UNOSAT footprint. The July 3 radar is paired with the July 1 UNOSAT 4143 interpretation, and August 20 uses UNOSAT 4177. Both dates have been used for project development.

For the historical comparison, each 2025 source ensemble predicts the matching 30 m, orbit-173 stacks for the 2023 and 2024 VIIRS assessments. Rasterio average resampling places the ensemble scores on the 375 m reference grid. The July and August coarse score fields then receive equal weights. Metrics use known VIIRS cells, with no VIIRS labels in training. AP uses the full ranking. Fixed-budget recall evaluates the top 2% or 5% of valid pixels or cells, rounded up with stable raster-order ties. All results measure agreement with satellite interpretation.

Run from the project root with `./venv/Scripts/python.exe -m src.training.swat_dropout`. [dropout.csv](dropout.csv) records transfer seed and ensemble metrics and historical source and average metrics. Context controls come from [transfer.csv](transfer.csv) and [historical.csv](historical.csv). The local `exports/dropout/` directory contains eight masked transfer GeoTIFFs and six coarse NumPy score fields.
