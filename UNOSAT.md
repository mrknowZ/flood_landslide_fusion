# Swat optical flood reference, 20 August 2025

UNOSAT product 4177 maps water from Sentinel-2 imagery at 08:35 UTC on 20 August 2025, as reported by UNOSAT. The product was published on 22 August as a preliminary, field-unvalidated assessment. The project's 20 August Sentinel-1 scene starts at 13:13:43 UTC, 4 h 38 min 43 s after the reported optical observation. This is a same-day comparison across sensors. Flood extent may have changed between acquisitions. [UNOSAT product page](https://unosat.org/products/4177)

## Reference files

All files are in `exports/swat2025/unosat/`. `mingora.tif` uses the shared 448 × 448 Mingora grid. `full.tif` uses the 768 × 448 grid enclosing the entire UNOSAT analysis footprint. Both are 30 m, EPSG:32643, and use pixel-center rasterization. Class `1` is mapped flood, `0` is inside the analysis footprint with no mapped flood, and `255` is nodata outside the analysis footprint. Zeros mean no flood detected by this product. Use only the covered pixels for comparison and report the source and time offset with any agreement metrics.

| Grid | Analysis area, km² | Flood area, km² | Pixels with no mapped flood | Flood pixels | Outside pixels | Exposed building points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mingora | 98.609 | 3.060 | 106,370 | 3,390 | 90,944 | 3,782 |
| Full | 249.300 | 3.647 | 272,840 | 4,055 | 67,169 | 3,861 |

The full grid overlaps Mingora. Do not pool their results as independent samples. Khwazakhela, Madyan and Bahrain each have zero UNOSAT analysis coverage. The exposure points are part of UNOSAT's building assessment. Across the entire footprint, 2,935 of the 3,861 reported points fall inside the flood polygons. Treat the point count as reported potential exposure. This product supplies no landslide labels.

The [official file geodatabase](https://unosat.org/static/unosat_filesystem/4177/FL20250818PAK_gdb.zip) contains `S2_20250820_FloodExtent_Swat`, `S2_20250820_AnalysisExtent_Swat` and `S2_20250820_ExposedBuilding_Swat`. The [official shapefile archive](https://unosat.org/static/unosat_filesystem/4177/FL20250818PAK_SHP.zip) contains only other areas and has zero spatial overlap with all Swat project windows. The [official GeoPDF](https://unosat.org/static/unosat_filesystem/4177/UNOSAT_A3_Natural_Landscape_FL20250818PAK_SwatDistrict_20August2025.pdf) includes georeferenced map frames and is retained for visual interpretation. Its map header reports approximately 240 km² analyzed, while its written summary and the web page report approximately 340 km². The table uses the area measured from the delivered Swat vectors in EPSG:32643.

Run `python -m src.data.unosat_swat` from the repository root using the project environment to regenerate both rasters and `sources.json`. The JSON records the source URLs, SHA-256 hashes, source layer names, label convention and overlap counts.
