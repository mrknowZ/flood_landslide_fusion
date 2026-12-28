"""Download NASA COOLR data for a bounding rectangle, including adjacent valleys."""
from datetime import datetime, timezone
import json
from pathlib import Path

import requests

BASE = "https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_"
BOX = "72.2,34.64,72.8,35.55"


def main():
    out = Path("exports/swat2025/field")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in ("Reports_Points", "Events_Points", "Events_Polygons"):
        url = BASE + name + "/MapServer/0/query"
        params = dict(f="json", where="1=1", geometry=BOX, geometryType="esriGeometryEnvelope",
                      inSR=4326, outSR=4326, spatialRel="esriSpatialRelIntersects", outFields="*")
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        if "features" not in data or data.get("exceededTransferLimit"):
            raise ValueError(f"Missing or truncated data for {name}")
        (out / f"{name}.json").write_bytes(response.content)
        summary[name] = {"count": len(data["features"]), "url": response.url,
                         "retrieved": datetime.now(timezone.utc).isoformat()}
        print(name, len(data["features"]))
        for feature in data["features"]:
            a = feature["attributes"]
            print(a["event_id"], datetime.fromtimestamp(a["event_date"]/1000, timezone.utc).date()
                  if a.get("event_date") else None, a.get("location_accuracy"),
                  a.get("landslide_trigger"), a.get("latitude"), a.get("longitude"))
    (out / "catalog.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
