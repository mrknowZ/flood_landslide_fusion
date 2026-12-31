# Revision experiments and responses to the internal review

The review concerns commit c6e6632. It is a simulated referee exercise, with no editorial decision or independent external peer review. The manuscript remains exploratory. The comparison maps had already been examined before the new model proposals. We did not reserve an untouched storm for this revision.

## Reproduction

Run the original and historical pipelines in [README.md](README.md) first, including the updated historical fusion driver. Its local control adds the uncentered 12-channel model to historical_fusion.csv. From the repository root run the following in the same environment.

    python -m src.training.swat_adjustment
    python -m src.training.swat_conditional
    python -m src.training.swat_matched
    python -m src.training.swat_registration
    python -m src.training.swat_dropout
    python -m src.training.swat_weather_alignment
    python -m unittest discover -s tests -q
    python -m src.training.swat_supplement

The comparisons reuse source-only learning, the same three base seeds and existing acquisition records. All quotas are fractions of the target footprint or subset with count rounded up. Probabilities are uncalibrated. A tie is broken in raster order, so the quota counts for static occurrence require particular caution.

## Responses

1. **Match evaluation geometry.** Table 4 uses identical August targets. [Conditional scores](conditional.csv) include the three July-trained rankings on August strips. The equal-strip average favors context over context plus history (0.1544 vs 0.1163), matching the sign of the pooled comparison. In the central strip the ordering differs. The [54 matched fits](matched_training.csv) use the August–July footprint intersection for training, then test all eligible August cells of each held-out strip. Common cells fix geography and sample counts. Class frequencies, selected patch centres, source appearance and date still vary. Only three positive July cells survive training exclusions for the west test. This severely limits inference. Seed IDs in spatial files are base seeds, with a 0/1/2 strip offset at training.
2. **Compare persistent water and test outside it.** Tables 2 and 3 compare occurrence alone with the surveyed methods. The 90% exclusion was almost empty, so zero detected historical occurrence is also reported. Zero blends true absence and missing history. In conditional.csv the subset other_observed_negative requires coverage and zero mapped flood on the opposite VIIRS map. This uses reference labels for retrospective analysis only. Missing AP denotes a subset with a single class, including July east.
3. **Separate centering from channel removal.** The [historical control](historical_fusion.csv) compares local and centered models of identical width using the same folds, seeds and source averaging. The centered feature set improves both historical APs. The broader comparison with 25 channels changes multiple factors. We cannot attribute that comparison to one channel.
4. **Check dates and registration.** See the [source audit](reference_audit.md) and [supporting measurements](reference_audit_numbers.json). The published August optical time and separate retained granule time differ. No assumption of simultaneous acquisition is justified. The [offset test](registration.csv) moves the polygon sampling points, including cloud and coverage masks, while leaving the area-averaged predictions fixed. The centre position must reproduce the stored reference exactly. The experiment tests sensitivity within each cell, rather than full sensor geolocation uncertainty.
5. **Qualify uncertainty.** [Block counts](block_counts.csv) give occupied and positive-bearing block counts. [Paired resamples](paired_blocks.csv) use one common set of sampled blocks for each method pair in a draw. Blocks are 50 fine or four coarse cells per side, anchored at the upper-left corner. Reported endpoints are 2.5th and 97.5th percentiles from 500 draws, conditional on fitted fields. The random generator starts at 2026. Repeated geographic coverage, arbitrary block boundaries and selection after inspection limit interpretation. No population-level significance across storms is claimed.

## Model selection and negative results

The revised [score table](score_adjustment.csv) uses the geometric mean of context and centered ensemble scores (consensus). We compared this with each component and a static weight W = (1 + exp(-d/L)) × (1 - 0.75p), where p is fractional historical occurrence and d is distance in metres to at least 50% occurrence, capped at 1500 m. L was 300 m, with 150 and 600 m sensitivity checks. The coarse comparisons average the weight over the target cell before multiplying. The weight hurt both fine-grid transfer APs. We present consensus as a candidate because its AP improved over context on the four observed transfers. This choice is post hoc. It did not beat every comparator or increase recall consistently.

[Group dropout](dropout.md) randomly zeroed standardized weather and absolute-terrain groups separately during fitting. [Weather alignment](weather_alignment.csv) used no target labels. For each of five weather channels we standardized the complete target grid using its own mean and population standard deviation, then rescaled it to the complete source grid's mean and standard deviation before applying the original source-trained model. Constant target channels take the source mean. The code also reruns the control with identical weights. Aligning weather raised the maximum August score but reduced AP. The score range alone cannot justify operational thresholding.

## Remaining decision

Reserve a future event or a separate valley before further tuning. Freeze the three candidate rankings, georeferencing conventions, 2% quota and prespecified AP and recovery metrics before inspecting that reference. Use a time-matched map of transient flooding with verified coverage. The current evidence does not establish performance on a new storm.
