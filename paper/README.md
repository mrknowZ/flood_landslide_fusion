# Swat flood study

[Read the nine-page paper](Swat-flood-study.pdf) or edit [the Word document](Swat-flood-study.docx) or [the HTML source](manuscript.html). Open the HTML alongside its figures and print on A4 with CSS page size, background graphics enabled and browser headers off. This is a research draft. No journal submission has been made.

## Internal review and revision

[Simulated review](reviewer_report.md) · [Responses, methods and commands](revision_methods.md) · [Reference audit](reference_audit.md)

The geometric mean improved average precision against the context CNN on the four existing target maps. At 2% review capacity the new method found fewer mapped flood cells in August. The paired spatial ranges for both 2025 AP gains include zero. All four maps informed development. See [scores](score_adjustment.csv) and [matched fits](matched_training.csv) before interpreting the changes.

## Evidence and replication

The two fine-grid assessments are [UNOSAT 4143](june.md) and [UNOSAT 4177](../UNOSAT.md). See the [July geodatabase digest](../references/july_reference.json), [supplementary radar scene IDs, weather timestamps and raw digests](../references/paper_passes.json), [additional storm reports](events.md) and [runtime versions](versions.json). The reference grid is the same for both dates. Each product has its own observed area. The June 29 acquisition has incomplete radar coverage. The 2016 window had no matching earlier dual-polarization pass at a 12-day lag in our search. The 2020 Madyan and 2021 Mingora stacks are complete but lack verified pixel labels. Historical water through 2021 must be replaced by a pre-event version for future tests on those years.

From the repository root use Python 3.12 and authenticate with your Earth Engine project. Download the [July geodatabase](https://unosat.org/static/unosat_filesystem/4143/FL20250630PAK_gdb.zip) unchanged to `exports/june/FL20250630PAK_gdb.zip`. Verify its SHA-256 against the July digest above. The archive size for this run was 14,692,956 bytes. The following commands regenerate the comparisons and figures. Retraining results may vary with platform.

    python -m pip install -r requirements.txt
    python -m src.data.check_earth_engine --project YOUR_PROJECT_ID --authenticate --start 2025-08-15 --end 2025-08-20
    python -m src.data.swat2025 --project YOUR_PROJECT_ID
    python -m src.data.unosat_swat
    python -m src.data.june_reference
    python -m src.data.paper_passes --project YOUR_PROJECT_ID
    python -m src.training.swat_proxy
    python -m src.training.swat_deep
    python -m src.training.swat_history --project YOUR_PROJECT_ID
    python -m src.training.swat_ablation
    python -m src.training.swat_boost
    python -m src.training.swat_paper
    python -m src.training.swat_blocks
    python -m src.training.swat_transfer
    python -m src.training.swat_figures
    python -m unittest discover -s tests -q

The spatial experiment fits 36 CNNs and 12 boosted-tree models. The temporal experiment fits 24 CNNs and eight boosted-tree models. The August-trained models score both July-related passes without refitting. Each acquisition uses a 12-day radar pair. All comparisons use project inputs and satellite interpretations. Local raw data and large rasters are excluded from Git.

## Reading the outputs

* [Individual runs](ablation.md) give equal weight to seeds and strips. [Spatial summary](summary.csv) first averages CNN prediction scores across seeds for rows without seed suffixes, then averages metrics across strips. These operations give different AP values. The August context ensemble improved on the original inputs, and the combined ensemble led within August.
* [Spatial metrics](spatial.csv) and [temporal metrics](transfer.csv) report counts, AP, precision, recall, F1 and intersection over union. AP uses the entire ranking. Confusion counts use the budget column. Budget 0.02 is an illustrative 2% review capacity. Scores are uncalibrated. The source_flood control ranks previously mapped flood cells above all other cells. Tied scores break in raster order for budget measures, so prefer AP for this binary control.
* In transfer.csv the test_radar field identifies the pass, not the optical date. Both June 29 and July 3 use the July 1 reference. July 3 rows ending in _common use exactly the June 29 valid subset. [Common-footprint results](common.csv) instead intersect the July and August reference footprints. These are sensitivity tests, not additional events.
* [Block resampling](block_sensitivity.csv) uses paired fixed predictions, samples occupied square blocks within each strip with replacement, and drops draws missing positives in any strip. Neither spatial intervals nor seed SD quantify storm-to-storm uncertainty.
* [Figure 1](comparison.svg) and the [July](errors_2025-07-03.png) and [August](errors_2025-08-20.png) maps use the ensemble rows. Green identifies selected mapped flood, blue selection outside mapped flood, orange missed flood and white excluded coverage.

## Before submission

Confirm the author list, contributions, funding, conflicts, source terms, any journal AI disclosure and a durable data/code access statement. For broader claims reserve additional storms and a separate basin before further tuning. The current result is an exploratory two-date case study. Report the temporal reversal even if later designs improve.


## Historical extension and model sensitivity

[Historical data audit](extent_audit.md) · [Supplementary Table S1](table_s1.csv) · [Journal checklist](journal_check.md) · [Cover letter draft](cover_letter.md)

After the commands above, run the following from the repository root. The second historical model command verifies that the first context control is reproducible. The Global Flood Database command is a separate archive audit.

    python -m src.training.swat_robust
    python -m src.training.swat_change
    python -m src.training.swat_terrain_radar
    python -m src.training.swat_rank_fusion
    python -m src.data.extra_extent --project YOUR_PROJECT_ID
    python -m src.training.swat_historical
    python -m src.training.swat_historical_fusion
    python -m src.training.swat_scale
    python -m src.data.swat_gfd --project YOUR_PROJECT_ID

Table S1 collects the ensemble rows in [robust.csv](robust.csv), [change.csv](change.csv), [terrain_radar.csv](terrain_radar.csv) and [rank_fusion.csv](rank_fusion.csv). July and August name the target reference. Spatial mean AP weights the three withheld strips equally. The rank blend was developed after inspecting 2025 results. Compare [historical.csv](historical.csv) and [historical_fusion.csv](historical_fusion.csv) at the same product and budget. The training field names the source radar date, or average for equal weights across the two 2025 training dates. Static occurrence and a single radar-change band require no fitting. [Scale sensitivity](scale.csv) recomputes 2025 transfer scores with three definitions of a flooded coarse cell.

The original 60 CNN fits are supplemented by 90 development fits (six feature sets × five splits × three seeds). Historical scoring separately refits three seeds per training date for raw, context, combined and centered models. Context scores are reproduced in the rank-fusion run. Candidates are exploratory. Do not count seeds or acquisitions from one window as independent floods.

After the study files are present, run `python -m src.training.swat_supplement` to recreate the local reviewer ZIP at `exports/Swat-supplement.zip`. Four binary masks record coverage only. Check upstream license terms before sharing the package.
