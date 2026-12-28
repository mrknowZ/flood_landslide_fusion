# Independent event-label search: Swat, August 2022

For 2025 see the [UNOSAT satellite reference](UNOSAT.md) and [field evidence](FIELD.md). Those observations do not label the 2022 scenes.

Pilot centre: 72.36° E, 34.78° N (Mingora). Search conducted 2026-12-28. No geographically and temporally verified, downloadable ground-truth labels were obtained. Satellite-derived masks are reference products, not field ground truth, and independence from a model's input imagery must be established before using them for validation.

- **UNOSAT flood polygons, served by UNICEF:** [Feature service and metadata](https://gis.unicef.org/server/rest/services/Hosted/pak_flood_extent/FeatureServer/0) identifies cumulative VIIRS flood extent for 1 July–31 August 2022. Its Pakistan-wide bounding box includes Mingora, but that does not establish any polygon or observable flood-free coverage at the pilot. Classes include flood water, possible saturated soil and probable flash-flood-affected land; retain class distinctions. Temporal accumulation, coarse VIIRS resolution and mountain-valley terrain limit suitability for pixel-level validation. A query for 72.2–72.5° E, 34.65–34.9° N failed both in web access and directly (connection closed); no local data were downloaded and local coverage remains unverified. [Related UNOSAT August product metadata](https://catalog.riskdatalibrary.org/datasets/rdls_hel-pak_unosat_detectedwaterextentsbetwe_20220831/).
- **Swat field survey:** [2025 NHESS study](https://nhess.copernicus.org/articles/25/1071/2025/) examines the 2022 Swat River flood, including field surveys, flood marks and debris flows. It reports raw data are available on request; no public geospatial inventory was confirmed. The paper's measurements in its tables are useful corroboration, but are not a ready-to-use pixel label set; exact pilot overlap and measurement coordinates must be checked with the authors.
- **Landslides:** [Swat susceptibility study](https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2022.1027423/full) describes a field-validated satellite inventory, but an August 2022 event-specific downloadable inventory was not established. [NASA COOLR](https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_Reports_Points/MapServer) contains reported landslide points; a matching event and pilot overlap were not verified. Reported points are incomplete and positional uncertainty precludes assuming unreported areas are negatives.
- **Unsuitable southern Pakistan sources:** [TU Wien flood maps](https://researchdata.tuwien.ac.at/records/zvvmh-nan78) cover 10 August–23 September 2022 but explicitly describe a southern Pakistan study area. [Copernicus EMS rapid mapping](https://mapping.emergency.copernicus.eu/news/information-bulletin-162-the-copernicus-emergency-management-service-monitors-the-flooding-event-in-pakistan/) identifies mapped southern areas, not the Swat pilot. Do not treat these as local labels without confirmed overlap.

## Draft request to the Swat field study authors (unsent)

Subject — Georeferenced August 2022 observations for the Mingora reach

Dear authors,

I am studying flood inundation and rainfall-related landslides in Swat using satellite radar, rainfall, soil moisture and terrain. Your field study of the 2022 Swat River flood could help us check how closely these observations match conditions on the ground.

Could you share georeferenced flood boundaries, high-water marks or dated landslide and debris-flow observations for the reach around Mingora (34.78 N, 72.36 E, roughly 13 km across)? Our radar observations are from 25 August, 31 August and 5 September 2022. It would be particularly helpful to distinguish peak-water evidence from conditions on specific dates.

If available, could you include the survey footprint, observation dates, coordinate system, positional uncertainty and terms for research use and attribution? Even a coverage map would help us identify where comparisons are appropriate.

Thank you for considering this request.
