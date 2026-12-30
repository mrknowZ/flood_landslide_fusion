"""Download extra event stacks with a single matched Sentinel-1 pair."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import ee

from src.data.swat2025 import prepare

JOBS = [("2025-07-03", "full"), ("2020-08-29", "madyan"), ("2021-10-04", "mingora"),
        ("2025-06-29", "full")]
ROOT = Path("exports/paper_passes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    ee.Initialize(project=parser.parse_args().project)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(partial(prepare, root=ROOT), JOBS))
