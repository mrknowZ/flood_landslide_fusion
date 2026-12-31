# Cross-date Swat CNN feature ablation

Locally centering the radar inputs improved transfer average precision (AP) over the uncentered local ablation in both directions. The centered ensemble also improved on the original context-plus-historical-water ensemble in both directions. The existing context-only ensemble had the highest transfer AP in both directions. On August-to-July transfer, the centered ensemble retrieved 14.12% of mapped flood pixels at a 2% review budget, compared with 13.03% for the context-only ensemble.

| Training radar → test radar | Input | AP | Recall | Precision | IoU | F1 |
|---|---|---:|---:|---:|---:|---:|
| Aug 20 → Jul 3 | Context control | 0.23082 | 0.13034 | 0.26225 | 0.09537 | 0.17414 |
| Aug 20 → Jul 3 | Context + historical water control | 0.17748 | 0.10827 | 0.21784 | 0.07796 | 0.14465 |
| Aug 20 → Jul 3 | Local | 0.10841 | 0.06062 | 0.12196 | 0.04220 | 0.08098 |
| Aug 20 → Jul 3 | Centered | 0.21284 | 0.14121 | 0.28410 | 0.10415 | 0.18865 |
| Jul 3 → Aug 20 | Context control | 0.17594 | 0.32355 | 0.23691 | 0.15843 | 0.27353 |
| Jul 3 → Aug 20 | Context + historical water control | 0.06484 | 0.01973 | 0.01445 | 0.00841 | 0.01668 |
| Jul 3 → Aug 20 | Local | 0.08430 | 0.10703 | 0.07837 | 0.04739 | 0.09048 |
| Jul 3 → Aug 20 | Centered | 0.11780 | 0.18002 | 0.13182 | 0.08236 | 0.15219 |

| August spatial input | West AP | Central AP | East AP | Mean AP | Mean recall | Mean precision | Mean IoU | Mean F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Context control | 0.12067 | 0.32254 | 0.05791 | 0.16704 | 0.27013 | 0.17999 | 0.11370 | 0.19984 |
| Context + historical water control | 0.21826 | 0.42349 | 0.08582 | 0.24252 | 0.37965 | 0.26229 | 0.17213 | 0.28734 |
| Local | 0.15379 | 0.28376 | 0.08535 | 0.17430 | 0.32827 | 0.21681 | 0.13944 | 0.24061 |
| Centered | 0.11140 | 0.32563 | 0.09396 | 0.17700 | 0.32766 | 0.20506 | 0.13527 | 0.23187 |

The tables use three-seed ensembles. The spatial means give equal weight to the three held-out strips. AP uses the full ranking. Recall, precision, intersection over union (IoU), and F1 use the top 2% of valid test pixels in each scene or strip, rounded up, with stable raster-order ties.

## Inputs and evaluation

The 12-channel local input retains slope, VV and VH post-minus-pre change, log relative relief over 17-, 49-, and 97-pixel windows, and VV and VH texture comprising a 3-pixel median plus 13-pixel mean and standard deviation. It excludes absolute elevation, aspect, TWI, HAND, coarse weather, historical-water predictors and standalone post-event radar channels. The centered input replaces each radar median and mean with median-minus-local-mean and pixel-minus-local-mean. It keeps both 13-pixel standard deviations. The centered texture features are invariant to a spatially uniform additive offset in post-event backscatter. The unchanged post-minus-pre channels can still carry any offset that differs between the two acquisitions.

The comparison uses the existing context CNN with the same 48 × 48 pixel patches, eight epochs, 24 batches per epoch, eight patches per batch, AdamW learning rate of 0.002 and weighted binary cross-entropy plus soft Dice. Source-only valid labels set class weights and training patches. Source features supply scaling and clipping. Transfer trains on one full reference footprint and scores the other. August spatial evaluation uses the three established west-to-east strips with a 1.5 km exclusion gap and runs inference on each held-out strip in isolation. Initialization and sampling use base seeds 42, 142 and 242, offset by the zero-based strip index for spatial runs. The first CNN layer adjusts to the channel count. Transfer and spatial controls come from [transfer.csv](transfer.csv) and [spatial.csv](spatial.csv).

The July 3 radar uses the July 1 UNOSAT 4143 interpretation. The August 20 radar uses the UNOSAT 4177 interpretation. Both dates were already used in project development, so these are exploratory comparisons of agreement with satellite interpretations. The two dates and grouped feature changes limit conclusions about future storms and about the effect of any single removed channel.

Run `./venv/Scripts/python.exe -m src.training.swat_robust` from the project root. [robust.csv](robust.csv) contains per-seed and ensemble metrics and confusion counts. The 40 ablation GeoTIFFs in `exports/robust/` contain uncalibrated ranking scores on the shared 30 m grid, with NaN outside the evaluated footprint.
