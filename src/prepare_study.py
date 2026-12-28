"""Build development and locked evaluation manifests from an audited scene inventory."""
import csv
import json
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PATHS = ("stack_path", "flood_mask_path", "landslide_mask_path")
SPLITS = ("train", "val", "test", "transfer")


def partition(rows, periods, base):
    groups = {key: [] for key in SPLITS}
    events, basins, files = {}, {}, {}
    for i, row in enumerate(rows, 2):
        def field(key):
            value = (row.get(key) or "").strip()
            if not value:
                raise ValueError(f"row {i} missing {key}")
            return value

        split = field("split")
        if split not in groups:
            raise ValueError(f"row {i} invalid split")
        day = date.fromisoformat(field("date"))
        window = "test" if split == "transfer" else split
        if not any(date.fromisoformat(p["start"]) <= day <= date.fromisoformat(p["end"])
                   for p in periods[window + "_periods"]):
            raise ValueError(f"row {i} outside {window} dates")
        event, basin = field("event_id").casefold(), field("basin_id").casefold()
        if events.setdefault(event, window) != window:
            raise ValueError(f"row {i} event leakage")
        transfer = split == "transfer"
        if basins.setdefault(basin, transfer) != transfer:
            raise ValueError(f"row {i} transfer basin leakage")
        record = dict(event_id=event, basin_id=basin, date=day.isoformat())
        for key in PATHS:
            path = (base / field(key)).resolve(strict=True)
            if not path.is_file() or files.setdefault(path, split) != split:
                raise ValueError(f"row {i} invalid or shared file {path}")
            record[key] = str(path)
        groups[split].append(record)
    for split, records in groups.items():
        if not records:
            raise ValueError(f"missing {split} scenes")
    return groups


def main():
    base = ROOT / "data"
    periods = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf8"))["temporal"]
    with (base / "inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        groups = partition(csv.DictReader(stream), periods, base)
    for filename, splits in [("development", SPLITS[:2]), ("heldout", SPLITS[2:])]:
        payload = {s: groups[s] for s in splits}
        (base / f"{filename}.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
    print({s: len(rows) for s, rows in groups.items()})


if __name__ == "__main__":
    main()
