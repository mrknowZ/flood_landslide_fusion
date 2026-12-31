"""Build the review archive from study files. Exclude credentials and raw imagery."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import rasterio

from src.data.extra_extent import DATES, ROOT

TARGET = Path("exports/Swat-supplement.zip")


def main():
    files = [Path("requirements.txt"), Path("SWAT2025.md"), Path("UNOSAT.md"),
             Path("CONTEXT.md"), Path("DEEP.md"), Path("FLOOD_EVENTS.md")]
    for pattern in ["paper/*.csv", "paper/README.md", "paper/versions.json", "paper/ablation.md",
                    "paper/robust.md", "paper/dropout.md", "paper/reference_audit.md",
                    "paper/reference_audit_numbers.json", "paper/revision_methods.md", "paper/extent_audit.md", "paper/events.md", "paper/june.md",
                    "references/*.json", "references/gfd_*.csv", "references/gfd_cells.geojson",
                    "references/*events.csv", "references/swat_passes.csv", "src/data/*.py",
                    "src/training/*.py", "src/__init__.py", "src/models/*.py", "tests/test_swat*.py"]:
        files.extend(Path(".").glob(pattern))
    grids = {"august": Path("exports/swat2025/unosat/full.tif"), "july": Path("exports/june/full.tif")}
    grids.update({str(k): ROOT / f"{k}_375m.tif" for k in DATES})
    with ZipFile(TARGET, "w", ZIP_DEFLATED) as z:
        for path in sorted(set(files)):
            z.write(path, path.as_posix())
        for name, path in grids.items():
            with rasterio.open(path) as ds:
                valid = (ds.read(1) != 255).astype("uint8")
                profile = dict(driver="GTiff", width=ds.width, height=ds.height, count=1,
                               crs=ds.crs, transform=ds.transform, dtype="uint8")
            with rasterio.MemoryFile() as mem:
                with mem.open(**profile) as dst:
                    dst.write(valid, 1)
                    dst.set_band_description(1, "Coverage only. 1 evaluated, 0 excluded")
                z.writestr(f"coverage/{name}.tif",mem.read())
        z.writestr("START_HERE.txt", "Start with paper/README.md and paper/table_s1.csv. "
                   "Masks describe satellite analysis coverage, not flood classes. "
                   "Fetch input imagery and reference layers from their original providers. "
                   "Check data access terms before redistribution.")
    with ZipFile(TARGET) as z:
        assert z.testzip() is None
        print(len(z.namelist()), TARGET.stat().st_size)


if __name__ == "__main__":
    main()
