"""Acquire paired 2025 Swat observations, verify cached downloads and build stacks."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import ee

from .build_pilot import build_stack
from .fetch_pilot import fetch
from .swat_grid import GRIDS, UNOSAT_GRID

ROOT = Path("exports/swat2025")
DATES = ("2025-08-20", "2025-08-15")


def prepare(job, root=ROOT):
    day, site = job
    grid = UNOSAT_GRID if site == "full" else GRIDS[site]
    folder = root / day / site
    raw, metadata = folder / "raw.tif", folder / "sources.json"
    if raw.exists() and metadata.exists():
        info = json.loads(metadata.read_text())
        if (info["grid"] != grid or info["event_utc"][:10] != day or
                info["sha256"] != hashlib.sha256(raw.read_bytes()).hexdigest()):
            raise ValueError(f"Conflicting cached data at {folder}")
    else:
        fetch(date.fromisoformat(day), folder, grid)
    report = build_stack(raw, folder / "stack.tif")
    if not report["complete_pixels"] or any(report["range_checks"].values()):
        raise ValueError(f"See quality flags in {folder}")
    print(day, site, report["complete_pixels"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(prepare, [(day, site) for day in DATES for site in GRIDS] + [("2025-08-20", "full")]))
