# Local reference audit

This audit checks the retained files and acquisition sidecars, rather than assuming that different dates or sensors imply independent flood validation. Numerical results are retained in `reference_audit_numbers.json`. Source code and the original archive metadata take precedence over graph summaries. No source archives or labels were changed.

## Findings that affect interpretation

1. **The retained optical new-water proxy has no positive example inside the manuscript's full UNOSAT reference rectangle.** Mingora contains three positive transitions, but all three pixel centres lie outside that rectangle. Its rectangle intersects the full reference rectangle over 108.864 km². Khwazakhela, Madyan and Bahrain have no intersection with that rectangle and no positive transitions. This is a geographic limitation in addition to the already documented sparse positives. The optical files cannot establish positive flood detection performance within the full evaluation footprint. Event-only water files include baseline water and answer a different question.

2. **The two historical VIIRS maps have considerable repeated positive geography.** There are 42 shared positive cells, 83 positive cells in their union, and 2,090 jointly observed cells. Shared positives are 71.2% of the 59 positives in 2023 and 63.6% of the 66 positives in 2024; intersection over union is 50.6%. This does not prove permanent water or duplicate storms, but repeated mapped river geography may reward location-dependent scores. Describe these as two historical satellite-map comparisons, not two independent geographic validations. A static-water control is particularly relevant.

3. **Historical positive geography differs sharply from the 2025 flood labels.** Only 2 of 59 positive 2023 cells overlap any 2025 mapped-positive pixel after overlap-weighted averaging to the coarse grid; none of the 66 positive 2024 cells does. The mean 2025 positive-area fraction across positive 2023 cells is 0.00678, and zero across positive 2024 cells. These are spatial overlap diagnostics, not estimates of reference correctness. They support caution when interpreting year-to-year rank changes as sensor fusion skill.

4. **Observation times are not equivalent.** The 2023 radar pass is 26 July at 13:13:54 UTC against the 26–30 July composite; the 2024 pass is 1 August at 13:13:52 against 21 July–3 August. Water mapped later or earlier within a composite need not be present at the radar pass. The 20 August 2025 optical proxy scenes are at 05:56:39 UTC, whereas radar is at 13:13:43 UTC: a gap of 7 h 17 m 04 s. The UNOSAT sidecar separately reports 08:35 UTC; that reported time differs from the retained Sentinel-2 scene timestamp and should remain explicitly attributed to UNOSAT, pending reconciliation with its source imagery. Same calendar day does not imply simultaneous observation.

## Checks that passed

The 2023 and 2024 retained ZIP checksums match `references/viirs_windows.json`. Their raster counts reproduce 2,109 valid/59 positive/26 unknown and 2,097 valid/66 positive/38 unknown, respectively. All four optical new-water TIFF checksums match their sidecars and their class counts reproduce `OPTICAL.md`.

Both VIIRS rasters use EPSG:32643, 35 rows × 61 columns and bounds (248760, 3840075, 271635, 3853200). The 2025 full reference uses bounds (248760, 3839760, 271800, 3853200), 448 × 768 at 30 m. Thus the coarse rectangle is fully inside the fine rectangle, excluding 165 m at its east edge and 315 m at its south edge. A 375 m cell spans 12.5 fine pixels: overlap-weighted average resampling in `swat_historical.coarsen` is appropriate; simple integer block reduction would not be.

The 2023 archive's flood metadata names `VIIRS_20230726_20230730_FloodExtent_PAK` and records sensor date 30 July 2023. The 2024 archive names `VIIRS_20240721_20240803_MaximumFloodExtent_PAK`; its XML processing history explicitly sets Water_Class to Flood Water, Water_Status to New Water / Water Increase, Confidence to To be evaluated, and Field_Validation to Not yet field validated. Neither supplies field-verified truth. The XML inspected here identifies NOAA_VIIRS for 2024; it alone does not substantiate a more specific NOAA-20 platform claim.

## Scope and remaining uncertainty

The audit inspected cached raster grids, classifications, checksums, source manifests, archive XML metadata and relevant acquisition/evaluation code. It did not independently re-download source products, visually adjudicate flood polygons, or establish whether repeated positives are permanent water. The optical baseline counts and SCL classifications were not reconstructed from Earth Engine; final class counts and checksums were verified locally. Source-scene and UNOSAT timing reconciliation remains necessary before making a precise sensor-to-reference lag claim.
