# Mingora pilot | August and September 2022

The pilot covers a 13.44 km square near 34.78 N, 72.36 E. The grid is 448 by 448 at 30 m in EPSG:32643. Open exports/pilot/viewer.html locally after building. It embeds all panels and works offline.

| UTC observation | Earlier pass | Orbit | Complete pixels | Seven-day IMERG range |
| --- | --- | --- | ---: | --- |
| 25 Aug 01:15 | 13 Aug | 5 descending | 200,704 | 52.9 to 70.3 mm |
| 31 Aug 13:05 | 19 Aug | 100 ascending | 187,601 | 49.6 to 82.9 mm |
| 5 Sep 13:13 | 24 Aug | 173 ascending | 200,704 | 6.3 to 23.4 mm |

All three are observations of one region during one season. Keep these data in development. Splitting the three dates into training, validation and test would overstate generalization.

## Reproduce with PowerShell

Use the repository environment with Earth Engine access. Set $project to your registered project ID. The read-only API returns the raster bytes directly. No Drive export is involved. Running again replaces the generated pilot outputs.

    python -m pip install earthengine-api==1.7.57
    $project = 'YOUR_PROJECT_ID'
    foreach ($date in '2022-08-25','2022-08-31','2022-09-05') {
        $out = if ($date -eq '2022-08-31') { 'exports/pilot' } else { "exports/pilot/$date" }
        python -m src.data.fetch_pilot --project $project --date $date --out $out
        if ($LASTEXITCODE -ne 0) { throw "Fetch failed for $date" }
        python -m src.data.build_pilot --input "$out/raw.tif" --output "$out/stack.tif"
        if ($LASTEXITCODE -ne 0) { throw "Stack failed for $date" }
    }
    python -m src.data.compare_optical --project $project
    python -m src.data.pilot_viewer

Each folder contains raw.tif, sources.json with raw checksum and acquisition IDs, stack.tif with 16 named bands, and stack_quality.json. The stack uses NaN for missing features. Rainfall and moisture range checks passed across dates. The checks do not establish accuracy. The August 31 footprint leaves 13,103 incomplete pixels. Exclude incomplete pixels from inference and supervised losses.

## Interpretation

* Radar change compares two Sentinel-1 IW VV/VH acquisitions from the same platform, relative orbit and pass 12 days apart. Different dates use different look directions. Values are sampled on the output grid without dedicated speckle filtering or layover correction. The earlier date may already contain water.
* IMERG precipitation rates are multiplied by 0.5 hour and summed over the preceding 48, 144 and 336 complete intervals. Despite legacy API channel names these are totals without decay. SMAP uses a preceding three-hour interval. This is a retrospective analysis with no reconstruction of operational data latency.
* Nearest sampling preserves coarse rainfall and soil cells. TWI and HAND are local proxies. Replace them with catchment-scale drainage calculations before scientific evaluation.
* The 31 August Sentinel-2 scene classification at 05:56 UTC and Sentinel-1 at 13:05 UTC yielded 186,860 comparable pixels. Optical class 6 marked 640 as water. Only classes 4 and 5 were used as comparison land. Ranking by negative VV gave average precision 0.00498 against water prevalence 0.00343. This weak separation cautions against a simple darkness rule. Permanent water, cloud classification errors, terrain and the acquisition gap complicate interpretation. No flood labels were inferred.

## Validation gate

Obtain independent observations and surveyed footprints following [the label review](LABELS.md). Collect distinct events and basins for [the study](EXPERIMENT.md). Keep real features away from the synthetic checkpoint. A trained two-band probability raster can be scored against either or both independent binary label rasters using the command below. Mask unknown areas explicitly. Use a threshold chosen on development data. The scorer cannot verify provenance.

    python -m src.evaluation.score_scene --prediction prediction.tif --flood-label flood.tif --landslide-label landslide.tif --threshold 0.5 --output exports/scene_metrics.json

Scene scoring does not implement paired storm-level aggregation or confidence intervals. U-Net, DeepLabV3+ and separate task comparisons remain outstanding.
