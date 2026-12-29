"""Collect observed Swat storm windows. Dates specify radar passes, not peak times."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import ee

from .swat2025 import prepare
from .swat_grid import GRIDS

ROOT = Path("exports/swat_events")
PASSES = ("2025-06-28", "2024-04-15", "2022-08-31", "2023-04-21")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    jobs = [(day, site) for day in PASSES for site in GRIDS]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(partial(prepare, root=ROOT), jobs))
