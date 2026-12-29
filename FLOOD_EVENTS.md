# Additional Swat flood events

These records identify event windows and reported locations, not observed inundation polygons. The [CSV](references/swat_flood_events.csv) records the evidence and source links. Rows sharing an event ID are the same storm, not independent events. Dates are local calendar dates; they do not establish an acquisition time or duration.

| Event | Reported locations and evidence | Use and limitations |
| --- | --- | --- |
| 26 August 2022 | The [contemporaneous report](https://dunyanews.tv/en/Pakistan/665140-flash-floods-wreak-havoc-in-swat%2C-damage-houses-and-block-roads) describes floodwater on Mingora bypass and in houses and hotels. [Dawn](https://www.dawn.com/news/1706887) reports high to very high flows at Khwazakhela. A [field study](https://nhess.copernicus.org/articles/25/1071/2025/nhess-25-1071-2025.html) documents debris and flooding at Bahrain Bazaar during the August flood. | Valid event search date; Bahrain timing is supported at the event level, not as an exact timestamp. One storm across multiple towns. |
| 18 April 2023 | [A report](https://www.newswire.lk/2023/05/08/jilted-because-of-climate-crisis/) dates flooding at Daral Khwar and Bahrain Bazaar to 18 April; [Dawn](https://www.dawn.com/news/amp/1748579) corroborates flooded shops and the submerged temporary bridge. | Reported location, not a surveyed extent. This is a separate event. |
| 27 June 2025 | [NDMA situation report](https://ndma.gov.pk/public/storage/sitreps/June2025/POmrubURNXLaCzPb9NDt.pdf), p. 3, locates a sudden flash flood on the Swat River at Bypass Road, Babuzai, in the morning. [APP](https://www.app.com.pk/domestic/18-tourists-swept-away-by-flash-flood-in-swat-river-4-bodies-recovered-dg-rescue-1122/) corroborates the bypass location. | The river surge was transient; an image on the same date may miss its peak. The report supplies no pixel boundary. |

A [13 April 2024 Radio Pakistan report](https://www.radio.gov.pk/13-04-2024/rescue-operation-of-pakistan-army-continues-in-bahrain-swat) describes rain and landslides blocking the Bahrain–Kalam road; it does not establish a flood footprint and is excluded from the flood inventory.

## Spatial reference candidates

The [UNOSAT cumulative VIIRS water dataset on HDX](https://data.humdata.org/dataset/satellite-detected-water-extents-between-01-and-29-august-2022-over-pakistan) provides a [1.15 MB zipped shapefile](https://data.humdata.org/dataset/f685e623-a539-4af0-92ff-19b737ec95b3/resource/fa89ec39-8dd0-4abe-b97e-0a3d9e9627a5/download/viirs_20220701_20220831_floodextent_pak.zip), stored locally as `exports/flood_evidence/viirs_20220701_20220831_floodextent_pak.zip` (SHA-256 `3d9f6633b550cd003914014b36929fd1e851223620f350a005a8199122f5a6f2`). The archive contains one multipart flood-water feature in EPSG:4326, reprojected to EPSG:32643 for these intersections with the project grid rectangles:

| Grid | Cumulative detected-water intersection, km² |
| --- | ---: |
| Mingora | 18.371 |
| Khwazakhela | 16.154 |
| Madyan | 0 |
| Bahrain | 0 |
| Full UNOSAT grid | 16.587 |

The full grid overlaps Mingora and the northern grids overlap each other; do not sum these areas as independent observations. These numbers are geometric intersections, not flood-affected land verified on 26 August. The dataset description says 1–29 August; the file name says 1 July–31 August, and the single feature's `Sensor_Dat` is 31 August. This discrepancy is unresolved. No analysis-extent layer was present in the downloaded archive, so a zero intersection means no mapped water in this layer, not an observed flood-free area. The cumulative, coarse product is preliminary and field-unvalidated; it cannot establish a 26 August peak or 30 m ground truth.

The [Swat field study](https://nhess.copernicus.org/articles/25/1071/2025/nhess-25-1071-2025.html) provides site descriptions and mapped debris-flow locations; these are not a flood extent layer. No independent, usable dated flood polygon has been verified for the three additional events. Retain unknown pixels as unknown; do not convert locality reports, unobserved areas, or time-mismatched water to flood or non-flood labels.

The existing 20 August 2025 UNOSAT Swat footprint and its coverage/negative conventions are described in [UNOSAT.md](UNOSAT.md).
