# Swat reference for the June 2025 flood

UNOSAT used a 10 m Sentinel-2 acquisition on 1 July at 05:56 UTC, with 1 June imagery for reference water. Its preliminary assessment, published on 3 July, had no field validation. The existing four town stacks share the Sentinel-1A acquisition of 28 June at 13:05:35 UTC, 64 h 50 min 25 s before the optical observation. Agreement across that interval combines sensor and model differences with possible flood recession or expansion. [UNOSAT product 4143](https://unosat.org/products/4143) · [Official product metadata](https://unosat.org/our_products/4143)

The official geodatabase supplies separate Swat layers for the analysis footprint, flood extent, and water extents on each optical date. We used the delivered flood layer within its analysis boundary. The vectors cover 878.072 km², including 39.489 km² of mapped flood. Clipping removed 0.000256 km² of flood polygons beyond the boundary. The 30 m labels use pixel centers in EPSG:32643. Class 1 denotes mapped flood, class 0 denotes covered land or water with no flood mapped, and 255 denotes excluded locations. [Source geodatabase](https://unosat.org/static/unosat_filesystem/4143/FL20250630PAK_gdb.zip)

| Project grid | Coverage (km²) | Mapped flood (km²) | Covered pixels | Flood pixels |
| --- | ---: | ---: | ---: | ---: |
| Mingora | 155.381 | 6.008 | 172,643 | 6,689 |
| Khwazakhela | 92.480 | 1.721 | 102,754 | 1,920 |
| Madyan | 0 | 0 | 0 | 0 |
| Bahrain | 0 | 0 | 0 | 0 |
| August study grid, called full in the code | 127.655 | 5.153 | 141,840 | 5,708 |

Mingora overlaps the August study grid. Avoid pooling these two rows as independent observations. The August grid captures part of the July product and allows geographically matched temporal evaluation. The June town-stack comparison also covers Khwazakhela.

The source archive and three reference GeoTIFFs are in `exports/june/`. The archive passed its member CRC checks. `sources.json` records its SHA-256 digest, source layers and counts. Run `python -m src.data.june_reference` from the repository root to regenerate these masks from the archive.
