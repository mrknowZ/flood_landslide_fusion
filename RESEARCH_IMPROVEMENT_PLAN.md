# Research and Project Improvement Plan

## 1. Current assessment

This is a promising engineering prototype with a clear modular structure, a dual-head model, modality ablations, georeferenced inference, synthetic smoke tests, and a dashboard. It is not yet a validated research study.

- No project manuscript was found in the repository.
- The available checkpoint is a two-epoch synthetic trial (`checkpoints/synthetic_full_fusion/training_history.json`).
- The exported map was generated from a temporary synthetic scene (`exports/hazard_map_2024_summary.json`). It should not be interpreted as a real 2024 hazard map.
- The very high synthetic scores are software-test outputs, not evidence of real-world skill.
- `python -m unittest discover -q` ran 21 tests: 19 passed, one failed, and one errored. The failing dashboard test expects four KPIs although the dashboard now has six. The error involves non-finite predictions/targets and is accompanied by augmentation warnings.

## 2. Most relevant papers and datasets

No exact published match for this complete architecture was found in the searches. The closest work should be used to position—not inflate—the contribution.

1. **Dasgupta, Hybbeneth, and Waske (2022), “Towards Daily High-resolution Inundation Observations using Deep Learning and EO.”** This is the closest flood-focused study because it combines Sentinel-derived flood maps with GPM, SMAP, and topographic/hydrological predictors and evaluates UNet/SegNet using PR-AUC. https://arxiv.org/abs/2208.09135
2. **Mundayatt and Sreevalsan-Nair (2026), “FL-MHSM: Spatially-adaptive Fusion and Ensemble Learning for Flood-Landslide Multi-Hazard Susceptibility Mapping at Regional Scale.”** This recent preprint is directly relevant to joint flood–landslide susceptibility, spatial heterogeneity, early/late fusion, and uncertainty. It is a susceptibility workflow, not the same event-segmentation task. https://arxiv.org/abs/2604.16265
3. **Bonafilia et al. (2020), “Sen1Floods11.”** Use this as a flood benchmark/pretraining resource and as an example of explicit label-source evaluation. https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html
4. **Ghorbanzadeh et al. (2022), “Landslide4Sense.”** Use its 3,799 annotated patches and 11 model baselines for landslide pretraining/benchmarking and its spatially separated evaluation as a methodological reference. https://arxiv.org/abs/2206.00515
5. **Li et al. (2023), “Assessment of a new GeoAI foundation model for flood inundation mapping.”** This provides a Prithvi comparison and evaluates transfer to unseen regions. https://arxiv.org/abs/2309.14500
6. **Jakubik et al. (2025), “TerraMind.”** This is a strong Earth-observation foundation-model alternative to natural-image DINOv2 features. https://openaccess.thecvf.com/content/ICCV2025/html/Jakubik_TerraMind_Large-Scale_Generative_Multimodality_for_Earth_Observation_ICCV_2025_paper.html
7. **Roberts et al. (2017), “Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.”** This supports blocked spatial/temporal evaluation rather than random pixel or patch splits. https://doi.org/10.1111/ecog.02881
8. **Roth et al. (2023), “Sentinel-1-based analysis of the severe flood over Pakistan 2022.”** The accompanying open 20 m maps cover southern Pakistan and may support external experiments; they are not ground truth for the northern study area. https://nhess.copernicus.org/articles/23/3305/2023/ and https://researchdata.tuwien.ac.at/records/zvvmh-nan78

## 3. Priority 0: fix correctness before running experiments

### 3.1 Make augmentation modality-aware

`_default_augmentations()` in `src/data/dataset.py` currently applies noise, gamma, elastic deformation, and blur to the complete 16-channel scientific raster. It is not limited to SAR despite the comments.

- Remove `RandomGamma` from signed/scientific channels. Negative values can produce NaNs through fractional powers.
- Update the unsupported Albumentations `var_limit` and `alpha_affine` arguments for the installed API, and pin tested dependency versions.
- Apply geometric transforms jointly to features, labels, and valid masks.
- Do not independently perturb derived channels and destroy physical relationships such as VV–VH ratios, slope/aspect, TWI, or HAND.
- Transform aspect vectors correctly after rotations/flips, or recompute terrain derivatives after augmentation.
- If SAR speckle is simulated, use a physically justified model in linear backscatter followed by conversion to dB; do not use generic image gamma as a substitute.
- Add finite-value assertions immediately after augmentation and before every optimizer step.

### 3.2 Remove invalid dashboard accuracy metrics

In `app/dashboard.py`, `compute_hazard_statistics()` compares predicted masks with `valid_flood` and `valid_landslide`, which are valid-pixel masks, not ground-truth hazard masks. Consequently, the displayed Dice and Hausdorff values are not accuracy measures.

- Hide these KPIs unless actual reference masks are supplied.
- Accept separate ground-truth arrays for evaluation and add known-answer tests.
- Report HD95 in metres rather than maximum Hausdorff distance in pixels if boundary evaluation is needed.
- Without ground truth, show valid coverage, probability summaries, uncertainty, and area above a clearly stated threshold only.

### 3.3 Preserve unknown/nodata labels

`src/data/dataset.py` and `src/data/preprocess_align.py` convert absent masks and nodata values into zero. This incorrectly treats “unknown” as a confirmed non-hazard observation.

- Return a per-head label-validity mask and an input-validity mask.
- Exclude unknown pixels from each head’s loss and metrics rather than assigning negative labels.
- Allow flood-only or landslide-only scenes without teaching the other head that every pixel is negative.
- Preserve nodata through preprocessing, augmentation, stitching, checkpointing, and inference.

### 3.4 Evaluate each test pixel once

Validation currently uses the overlapping patch stride and concatenates all patch predictions. This duplicates pixels and can bias scores and confidence intervals.

- Use non-overlapping patches for simple validation, or stitch predictions to complete scenes before metric computation.
- Keep train, validation, and test scenes spatially and temporally separated before patch generation.
- Compute confidence intervals by event/scene, not by assuming pixels are independent.

### 3.5 Repair cached training and gradient accumulation

- Cached embeddings are extracted after the learnable spatial adapter under `no_grad`; cached training therefore cannot update that adapter. Either freeze/document the entire adapter-plus-DINO front end before caching, or do not cache through a trainable adapter. Do not compare cached and uncached experiments as if they were equivalent.
- `train_one_epoch()` explicitly discards a final incomplete gradient-accumulation group. Apply a correctly scaled final optimizer step and test non-divisible batch counts.
- Store training-only channel means/stds in the checkpoint and apply them automatically during inference. The current inference CLI leaves normalization optional, which can create train/inference mismatch.

### 3.6 Restore a reliable test suite

- Update the stale dashboard test from four to six KPIs, but only after correcting their semantics.
- Add regression tests for negative scientific channels, missing labels, nodata, incomplete accumulation, cached-adapter equivalence, normalization round trips, and stitched-scene metrics.
- Document the built-in test command: `python -m unittest discover -q`.
- Add a locked development environment or tested dependency constraints; broad `>=` requirements allowed incompatible augmentation APIs.

## 4. Strengthen the scientific design

### 4.1 Define the target precisely

Choose and use consistent terminology:

- **Event-based flood inundation mapping:** flood extent at a stated acquisition time.
- **Event-based landslide detection/mapping:** mapped landslides associated with a stated event/inventory.
- **Landslide susceptibility:** relative spatial likelihood under a defined inventory and sampling design, not an observed landslide extent.

A landslide head trained on event polygons should not automatically be called susceptibility. Likewise, “area above susceptibility threshold” is not observed landslide area. If both hazards are predicted at the same time, define whether the compound output means co-location, interaction, or merely two independent co-predictions.

### 4.2 Build a credible event-aligned label inventory

Create a manifest containing event ID, scene ID, acquisition timestamps, pre/post SAR orbit details, label source, label timestamp, quality flags, region, and split group.

- Use independently checked reference masks where possible. Labels generated from the same Sentinel-1 inputs can create circular evaluation unless manually validated or independently sourced.
- Use Sen1Floods11 and Landslide4Sense for pretraining/external benchmarks, not as substitutes for local validation.
- Use NASA COOLR to discover local landslide events; point reports alone are not segmentation polygons.
- Seek northern-Pakistan inventories from NDMA, the Geological Survey of Pakistan, published studies, and carefully validated manual digitization.
- Include permanent-water, radar layover/shadow, cloud, snow, and unobserved-area masks where appropriate.

### 4.3 Respect native sensor scales and timing

| Input | Approximate native scale | Correct research role |
|---|---:|---|
| NASADEM terrain | 30 m | Local terrain/boundary context |
| Sentinel-1 SAR | Finer than the 30 m working grid, depending on product | Local event/surface information |
| GPM IMERG | 0.1 degree, roughly 10 km; 30 min | Regional storm/antecedent-rainfall context |
| SMAP L4 | 9 km; 3-hourly | Regional surface/root-zone wetness context from a land-data-assimilation product |

A 224-pixel patch at 30 m spans only 6.72 km. Upsampling IMERG/SMAP to 30 m does not create 30 m hydrological information. Preserve native grids for a regional hydro encoder and fuse its context with the local SAR/terrain encoder.

Ensure every rainfall/soil-moisture window ends before the target observation. IMERG Final is appropriate for retrospective research but not a near-real-time claim; use the operationally available product and account for latency if making that claim. “All-weather” also does not imply continuous or real-time coverage.

Official scale references: https://gpm.nasa.gov/data/faq and https://gmao.gsfc.nasa.gov/gmao-products/smap-l4/

### 4.4 Validate hydrological feature engineering

The fallback TWI/HAND implementations are approximations based on filters, Euclidean nearest drainage, and inferred drainage cells. Validate them against established hydrological conditioning and flow-routing tools, or use flow accumulation and drainage masks from a verified workflow. Report the algorithm, sink filling, flow direction, contributing area, drainage threshold, and sensitivity.

Treat the API decay of 0.85 as a tunable assumption, not a universal constant. Evaluate sensitivity and consider short-duration maximum intensity, longer antecedent accumulation, soil-moisture anomalies, and rainfall deficits where supported by the data.

### 4.5 Use stronger validation splits

At minimum, include:

1. A held-out event from a seen region for temporal generalization.
2. A held-out geographic block/watershed for spatial generalization.
3. Ideally, an event-and-region-held-out test for operational transfer.

Split scenes/events/watersheds before generating patches. Add buffers where spatial autocorrelation warrants them. Do not rely only on the date ranges in the configuration while allowing the same terrain and overlapping spatial footprints across splits.

## 5. Improve the model only after the baseline is trustworthy

### Recommended main idea: dual-scale, hazard-aware fusion

- **Local branch:** 30 m SAR and terrain features for spatial boundaries.
- **Regional branch:** native-resolution GPM/SMAP time context for event likelihood.
- **Fusion:** cross-attention or quality-aware gating from regional context to local features.
- **Heads:** flood and landslide outputs with explicit valid-label masks.
- **Robustness:** modality dropout and sensor-quality masks for missing or degraded inputs.

This is a clearer contribution than DINOv2 plus squeeze-and-excitation alone. It also gives each sensor a physically sensible role.

### Required comparisons

| Comparison | Research question |
|---|---|
| SAR threshold/change detection and logistic regression or random forest | Does deep learning beat simple defensible baselines? |
| U-Net/DeepLabv3+ for each hazard separately | Does the proposed architecture add value? |
| Two independent models versus one dual-head model | Does joint training help either hazard? |
| Early concatenation, late fusion, and proposed fusion | Is the fusion mechanism itself useful? |
| Full model without SAR, hydro, or terrain | Which modality groups help on unseen events/regions? |
| DINOv2 frozen, LoRA/partial fine-tuning, and a CNN baseline | Is natural-image pretraining worth its cost? |
| Prithvi or TerraMind if resources permit | Is EO-specific pretraining more suitable? |
| Upsampled hydro CNN versus native-scale regional context | Does the proposed scale treatment matter? |

Retrain every ablation under the same split, budget, and model-selection rules. Do not rely only on zeroing inputs of an already trained full model.

## 6. Metrics and statistical reporting

- Use PR-AUC as a primary imbalance-sensitive metric, with CSI/IoU, precision, recall, and F1 at thresholds selected on validation data only.
- Report per-event and per-region macro results as well as pooled results.
- Add flood-area relative error and landslide object-level detection/area metrics where appropriate.
- Report Brier score, reliability diagrams, and expected calibration error before interpreting probabilities operationally.
- Use event/scene bootstrap confidence intervals and several fixed random seeds. Report mean, variability, and paired differences against baselines.
- Evaluate failure modes by slope, land cover, orbit, rainfall intensity, season, and sensor availability.
- Replace arbitrary targets such as “IoU > 0.5” with a pre-registered hypothesis of meaningful improvement over a stated baseline.

## 7. Paper positioning and structure

### Possible title

**Dual-Scale Multimodal Learning for Event-Based Flood Inundation and Rainfall-Induced Landslide Mapping in Northern Pakistan**

Use “susceptibility” instead of “mapping” only if the labels and evaluation genuinely support that task.

### Defensible contribution statement

The study would investigate whether native-scale hydrometeorological context and joint dual-hazard learning improve cloud-independent event mapping over strong single-hazard and single-modality baselines under event- and region-held-out evaluation in northern Pakistan. Do not claim “first,” operational superiority, or real-time readiness without a systematic review and real experiments.

### Suggested paper organization

1. Introduction: hazard problem, label scarcity, multimodal scale mismatch, research questions.
2. Related work: flood fusion, landslide detection/susceptibility, joint multi-hazard learning, EO foundation models.
3. Study area and event inventory: include a timeline and independent label-quality description.
4. Data and preprocessing: native-resolution table, timestamps, masks, hydrological derivatives.
5. Method: local and regional branches, fusion, losses, valid-label handling.
6. Experimental protocol: splits, baselines, ablations, thresholds, seeds, statistical tests.
7. Results: main comparison, generalization, ablations, calibration, qualitative successes and failures.
8. Discussion: physical interpretation, scale limitations, label uncertainty, computational cost.
9. Conclusions and data/code availability.

Keep synthetic results in a software-verification appendix, not the empirical results section.

## 8. Dashboard improvements

- Rename synthetic outputs explicitly and show a persistent **SYNTHETIC DEMO — NOT A VALIDATED HAZARD MAP** banner.
- Display acquisition time, model/checkpoint ID, threshold source, valid-data coverage, and uncertainty.
- Do not show accuracy metrics without ground truth.
- Compute scientific area statistics on the original projected raster, not a downsampled display overlay.
- Treat predicted compound overlap as co-prediction unless joint reference labels establish actual compound occurrence.

## 9. Recommended execution order

1. Fix augmentation, nodata/unknown labels, dashboard metrics, cached training, gradient accumulation, normalization, and scene-level evaluation.
2. Make all 21-plus tests pass and add scientific regression tests.
3. Build a small, high-quality real pilot inventory with explicit event/region splits.
4. Run simple baselines and independent single-hazard models first.
5. Add the dual-scale native-resolution hydro branch and conduct fair ablations.
6. Run multi-seed evaluation, calibration, error analysis, and external validation.
7. Write the manuscript around the demonstrated research questions; keep the dashboard as a communication tool rather than evidence.
