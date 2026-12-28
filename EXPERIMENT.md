# Northern Pakistan multi-hazard study

**Status — proposed joint protocol.** The [2025 flood-only experiment](SWAT2025.md) is a separate development study. Exclude that event from future untouched tests. Freeze a dated copy and the inventory checksum before fitting models. This study maps conditions at an observation time. It cannot demonstrate advance warning.

## 1. Define the endpoints and check feasibility

Use the [selected Swat corridor](SITE_SELECTION.md) from Mingora to Bahrain. The configured box is for acquisition only. Verify district and basin boundaries before reporting. Reserve Muzaffarabad for external comparison if independent labels become available. Use one Sentinel-1 acquisition time T per scene. Map new inundation at T excluding permanent water, and rank terrain for documented rainfall-triggered landslides in the preceding seven days through T. The second endpoint is event-conditioned and retrospective. Post-failure SAR may reveal scars. Evaluate a pre-event SAR variant before making any claim about prospective susceptibility.

Build a catalog of storms independently of model scores. Include surveyed negative areas and quiet dates. Record storm ID, basin polygon, UTC times, sensor scene IDs, processing version, data release time, coverage, license, annotator and review status. Keep a log of rejected scenes and reasons.

* Flood labels should come from independently interpreted imagery or surveyed boundaries. Require observation within 24 hours of T, flag rapidly changing water levels and exclude uncertain edges, cloud and shadow. Keep SAR-derived labels using the same input imagery in a separate weak-label analysis.
* Use dated landslide polygons with verified rainfall attribution and surveyed coverage. Double-review a sample and adjudicate disagreements. Points alone support a separate presence study. Unmapped terrain is unknown.
* For the first pilot use only fully surveyed common footprints with binary 0/1 labels for both tasks. Clip to fully valid rectangular tiles. Before using partial coverage implement per-task validity masks throughout sampling, losses and scoring. Never turn unknown into background.
* Count independent events, mapped positives, surveyed negatives and coverage per basin and split. If either endpoint lacks usable labels in any split, stop the joint analysis and document a single-hazard pilot or obtain more data. Restrict conclusions to observed coverage.

## 2. Split scenes before making patches

| Set | Inclusive dates | Use |
| --- | --- | --- |
| train | June–September 2022 and April–August 2023 | Fit weights and normalization |
| val | March–May 2024 | Select checkpoints and thresholds |
| test | 1 June–1 September 2024 | Later storms in development basins |
| transfer | Same dates as test | Later storms in reserved basins |

Choose whole transfer catchments before inspecting predictions. Exclude their earlier scenes from development. Keep each storm in one time window and exclude storms straddling boundaries. Test and transfer may share a storm, so do not count them as independent replicates. Audit footprints against polygons and remove tiles crossing basin boundaries. Apply a 6.72 km exclusion buffer between development and transfer footprints. Check duplicate file hashes, source acquisitions and temporal windows manually. Temporal testing permits repeated locations.

Copy configs/inventory_template.csv to data/inventory.csv. One row per audited scene, with stable IDs, ISO date of T and paths relative to data/. Run the following from the repository root.

    python -m src.prepare_study

The script checks dates, declared storm and basin IDs, file existence and path reuse across splits. It writes data/development.json and data/heldout.json. It cannot verify physical boundaries, raster contents or label independence. Archive read-only copies and checksums separately. Keep heldout.json out of training.

## 3. Prepare inputs and audit one scene

Acquire matched pre-event and event Sentinel-1 VV/VH observations with consistent orbit and processing. Document calibration, terrain correction, SAR shadow and layover exclusions. Compute changes using the same units. Aggregate IMERG over the preceding 1, 3 and 7 days ending at T. Record the precise accumulation or decay formula. Use the latest SMAP surface and root-zone values available by T. Derive the six terrain features in configs/config.yaml from NASADEM and verify drainage against mapped channels.

Use EPSG:32643 on the shared 30 m grid. Retain native resolutions in metadata. Resampling rainfall and soil moisture adds no local observations. Resample continuous inputs appropriately and labels by nearest neighbor. Inspect overlays, band order, units, time cutoffs, finite values, CRS, transform and nodata. Confirm train-only scaling and apply it unchanged elsewhere. Keep augmentation and feature caching off. Use 224 × 224 patches at stride 112. Verify one scene through training, stitching and export before scaling up.

## 4. Run matched comparisons

Primary hypothesis for each hazard separately — adding rainfall and moisture improves mean event-level precision–recall AUC over SAR plus terrain. Secondary contrasts test the contribution of SAR, model architecture and joint training.

| Model | Inputs | Implementation |
| --- | --- | --- |
| terrain_only | 6 terrain channels | Existing ablation |
| sar_terrain | Terrain and 5 radar channels | Existing primary comparator |
| full_fusion | All 16 channels | Existing candidate |
| U-Net and DeepLabV3+ | All 16, two heads | To implement |
| Separate single-task models | All 16, one loss each | To implement |

Run three matched seeds per condition. Use the same folds, preprocessing, loss settings and budget. Start with AdamW, learning rate 0.0003, weight decay 0.0001, batch 8 and 50 epochs. Use the lowest validation loss checkpoint. Record effective batch size, weight source, package versions, Git revision, seed, hardware, training time and peak memory. Compare validation metrics on reconstructed scenes. Do not select seeds.

PowerShell for the nine existing training runs after the data audit and pretrained weight setup:

    foreach ($mode in 'terrain_only','sar_terrain','full_fusion') {
      foreach ($seed in 17,42,83) {
        python -m src.training.train --manifest data/development.json --experiment $mode --seed $seed --epochs 50 --batch-size 8 --pretrained-dino --checkpoint-dir "checkpoints/study/$mode/$seed"
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $mode seed $seed" }
      }
    }

## 5. Evaluate once and report

Implement a held-out scene scorer before opening test results. Apply src.inference.predict_map with the matching mode and checkpoint. Stitch overlapping predictions, deduplicate footprint overlaps per event and score each surveyed pixel once. On validation choose a threshold per model, seed and hazard maximizing event-mean F1 on a 0.01–0.99 grid in 0.01 steps, breaking ties toward higher thresholds. Freeze settings.

* Report event-level PR-AUC using the same integration method throughout. Average seeds within each event, then weight storms equally. List single-class events separately, report false-positive area for negative events and disclose all exclusions.
* Also report IoU, precision, recall, F1, Brier score, reliability plots and mapped area error. Stratify by basin, slope and event severity. Report test and transfer separately.
* For each hazard resample paired storms 10,000 times with replacement and report the mean full-minus-comparator difference and 95% percentile interval. Report seed spread separately. With few storms present individual results and treat intervals as exploratory. Claim improvement for both only if both contrasts support it. Report adverse results.
* Compute overlap from two thresholded masks on jointly valid pixels. It is descriptive. Do not infer joint probability, damage or population risk from overlap.

## 6. Deliverables and release conditions

1. **Data audit** — inventory, provenance, label handbook, coverage table, split map and exclusions.
2. **Reproducibility** — passing software tests, environment lock, run logs, checkpoints and configuration hashes.
3. **Evidence** — baseline and ablation tables, event-level scores, uncertainty intervals, calibration plots and annotated failure cases.
4. **Maps** — two-band GeoTIFFs with acquisition times, coverage masks and model IDs. Calculate areas on the projected grid. Label synthetic exports prominently and separate them from real products.
5. **Research release** — manuscript, model card, limitations, permitted data links and a dashboard reviewed against reference maps. Require a separate prospective study with actual data latency and operational review before warning use.
