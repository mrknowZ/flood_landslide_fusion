"""Shared 13.44 km square Swat observation windows. Northern windows overlap."""
ORIGINS = {
    "mingora": (251700, 3858540),
    "khwazakhela": (261930, 3875610),
    "madyan": (269160, 3898050),
    "bahrain": (269970, 3905490),
}
GRIDS = {
    town: {"crsCode": "EPSG:32643", "dimensions": {"width": 448, "height": 448},
           "affineTransform": {"scaleX": 30, "scaleY": -30,
                               "translateX": x, "translateY": y}}
    for town, (x, y) in ORIGINS.items()
}

# Covers the entire UNOSAT analysis boundary and overlaps Mingora.
UNOSAT_GRID = {"crsCode": "EPSG:32643", "dimensions": {"width": 768, "height": 448},
               "affineTransform": {"scaleX": 30, "scaleY": -30,
                                   "translateX": 248760, "translateY": 3853200}}
