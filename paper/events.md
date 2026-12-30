# Additional independent event search windows

The machine-readable inventory is [additional_events.csv](../references/additional_events.csv). These three storms extend the existing 2022, April 2023, June 2025 and August 2025 inventory into different years. All dates use Pakistan local calendar days. Search windows represent reported occurrence, not satellite acquisition dates or observed peak duration.

| Search window | Source | Suggested project grid |
| --- | --- | --- |
| 10–11 September 2016 | [Express Tribune, direct DSP interview](https://tribune.com.pk/story/1180724/raining-death-flashfloods-take-five-lives-swat), corroborated by [INP via Business Recorder](https://www.brecorder.com/news/4435105/five-killed-by-floods-lightening-in-swat-2016091284883) | Madyan and Bahrain |
| 27–28 August 2020 | [Dawn, police/PDMA and local reporting](https://www.dawn.com/news/1576784/at-least-16-killed-as-heavy-rain-triggers-flash-floods-in-parts-of-kp), with onset clarification from [FloodList](https://floodlist.com/asia/pakistan-floods-khyberpakhtunkhwa-azadkashmir-august-2020) | Madyan |
| 2–3 October 2021 | [Dawn, direct police attribution](https://www.dawn.com/news/1649966/flash-floods-damage-shops-houses-in-swat) | Mingora |

The CSV preserves the reported settlements and date derivation. Grid assignment identifies where to begin inspection; it does not establish that every locality falls within the existing raster bounds. Geocode the named settlements and verify intersection before reporting a grid as observed. Spelling variants are retained from reports; Palam/Plum should be reconciled with a gazetteer before point mapping.

For 2016 the online article is dated 11 September while its print attribution says 12 September; the corroborating wire report identifies Sunday, 11 September. The conservative overnight search interval includes the preceding evening. For 2021 the interval is a calendar derivation from Saturday night, rather than an explicitly printed numeric occurrence date. For 2020 use a single storm ID across the interval; nearby early-September reporting must not automatically create a second independent event.

These are credible contemporaneous reports with named official attribution, rather than an official geospatial inventory. No independent dated inundation polygon or paired landslide boundary was verified for these events. They support acquisition searches and locality checks only. Do not train flood pixels from settlement names, assumed river buffers, or rainfall thresholds. Inspect before/after radar and cloud-screened optical scenes, record acquisition offset, and keep unobserved pixels unknown.

The 2016 event is retained to achieve three additional years with specific locality evidence. The search also found July 2024 stream-flood and road-disruption reporting near Kalam, but exact onset and overlap with the four existing grids were insufficiently established; it is excluded. The previously discussed April 2024 road landslides remain insufficient evidence of a dated flood footprint.

Verification: source pages/search-index excerpts checked during this research session. No new spatial ground truth is claimed.
