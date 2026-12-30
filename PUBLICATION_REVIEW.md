# Swat publication feasibility

Targeted web search, 2026-12-30 (workspace date). Selected local flood mapping and matched cross-event evaluation. Excluded hazard susceptibility studies, forecasts and unverified snippets. This is a feasibility check, not a systematic review or a priority claim.

- Swat Pakistan flood mapping Sentinel 1 deep learning 2025 Swat Valley inundation
- Sentinel 1 flood mapping terrain HAND CNN generalization unseen events flood segmentation historical water
- flood mapping SAR mountainous terrain errors shadow flood extent deep learning Pakistan

| Evidence | Data and comparison | Limitation for our question |
|---|---|---|
| [2022 Swat case study](https://journal.moripublishing.com/index.php/injoes/article/view/1398) (abstract only) | Sentinel-2 supervised classification and flood-index analysis | Cross-storm validation and uncertainty unknown. Overall accuracy cannot be compared directly with AP. |
| [Multisource deep learning study](https://www.mdpi.com/2072-4292/18/21/3769) | Sen1Floods11, matched architectures and inputs, five seeds, three held-out events | Reported 24-26 point IoU decline on unseen events. The Swat-specific value of local relief against historical water remains open in this review. |
| Swat pilot | Three strips of one August 2025 event. Context CNN wins mean AP, forest plus water wins two strips. | One seed per fold, satellite interpretation, architecture and features changed together. No storm-level uncertainty estimate. |

For post-event mapping, test whether relief and radar texture improve ranking over historical-water features on independent storms. Missing flooded settlements and false alarms both matter. Freeze each architecture and compare original inputs, added local context, added historical water and both. Keep training choices matched, include a simple radar threshold and report AP, precision, recall and IoU at development-selected thresholds. Audit errors near settlements and in radar shadow. Report each storm separately, seed variability and storm-level uncertainty when sample size supports it. Keep August 2025 exploratory. Drop the general improvement claim if the advantage disappears outside the central reach or fails on new storms.
