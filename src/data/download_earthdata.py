"""Automated NASA Earthdata and ASF Search ingestion for Northern Pakistan.

Queries and downloads NASADEM_HGT, GPM_3IMERGDF, SPL4SMGP, Sentinel-1 RTC
(OPERA_S1 / SENTINEL1), and OPERA DSWx-S1 granules for the configured pilot or
full bounding box using environment-based Earthdata Login credentials.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Sequence

import asf_search as asf
import earthaccess
import yaml


DEFAULT_PILOT_BBOX: tuple[float, float, float, float] = (72.0, 34.5, 73.0, 35.5)


def load_env_file(env_path: str | Path = ".env") -> None:
    """Load key=value pairs from a .env file into os.environ if unset."""
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML pipeline configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def bbox_to_wkt(bbox: Sequence[float]) -> str:
    """Convert [min_lon, min_lat, max_lon, max_lat] to a closed WKT polygon."""
    if len(bbox) != 4:
        raise ValueError(f"Expected bbox of length 4, got {len(bbox)}: {bbox}")
    min_lon, min_lat, max_lon, max_lat = map(float, bbox)
    return (
        f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, "
        f"{max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
    )


def _get_earthdata_credentials() -> tuple[str, str]:
    """Return EARTHDATA_USERNAME and EARTHDATA_PASSWORD from environment."""
    username = os.environ.get("EARTHDATA_USERNAME", "").strip()
    password = os.environ.get("EARTHDATA_PASSWORD", "").strip()
    if not username or not password:
        raise EnvironmentError(
            "Missing EARTHDATA_USERNAME or EARTHDATA_PASSWORD environment variables. "
            "Set them in the environment or copy .env.example to .env."
        )
    return username, password


def setup_earthdata_login() -> earthaccess.Auth:
    """Authenticate with NASA Earthdata Login using environment strategy."""
    _get_earthdata_credentials()
    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        raise RuntimeError(
            "NASA Earthdata authentication failed. Verify EARTHDATA_USERNAME and EARTHDATA_PASSWORD."
        )
    return auth


def setup_asf_session() -> asf.ASFSession:
    """Create an authenticated ASF Search session using Earthdata credentials."""
    username, password = _get_earthdata_credentials()
    session = asf.ASFSession()
    session.auth_with_creds(username, password)
    return session


def _limit_results(results: Sequence[Any], max_granules: int | None) -> list[Any]:
    """Slice search results when max_granules is provided."""
    items = list(results)
    if max_granules is not None and max_granules >= 0:
        return items[:max_granules]
    return items


def download_nasadem(
    bbox: Sequence[float] = DEFAULT_PILOT_BBOX,
    output_dir: str | Path = "./data/raw/nasadem",
    download: bool = True,
    max_granules: int | None = None,
) -> list[Any]:
    """Search and optionally download NASADEM_HGT 30m DEM tiles."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = earthaccess.search_data(
        short_name="NASADEM_HGT",
        bounding_box=tuple(float(x) for x in bbox),
    )
    selected = _limit_results(results, max_granules)
    print(f"[NASADEM_HGT] Found {len(results)} granules (selected {len(selected)}).")
    if not download or not selected:
        return selected
    return earthaccess.download(selected, local_path=out_path)


def download_gpm_imerg(
    bbox: Sequence[float] = DEFAULT_PILOT_BBOX,
    start_date: str = "2022-06-01",
    end_date: str = "2022-09-30",
    output_dir: str | Path = "./data/raw/gpm",
    download: bool = True,
    max_granules: int | None = None,
) -> list[Any]:
    """Search and optionally download GPM_3IMERGDF daily precipitation granules."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = earthaccess.search_data(
        short_name="GPM_3IMERGDF",
        temporal=(start_date, end_date),
        bounding_box=tuple(float(x) for x in bbox),
    )
    selected = _limit_results(results, max_granules)
    print(
        f"[GPM_3IMERGDF] Found {len(results)} granules for {start_date}..{end_date} "
        f"(selected {len(selected)})."
    )
    if not download or not selected:
        return selected
    return earthaccess.download(selected, local_path=out_path)


def download_smap_l4(
    bbox: Sequence[float] = DEFAULT_PILOT_BBOX,
    start_date: str = "2022-06-01",
    end_date: str = "2022-09-30",
    output_dir: str | Path = "./data/raw/smap",
    download: bool = True,
    max_granules: int | None = None,
) -> list[Any]:
    """Search and optionally download SPL4SMGP (SMAP L4 surface/rootzone soil moisture)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = earthaccess.search_data(
        short_name="SPL4SMGP",
        temporal=(start_date, end_date),
        bounding_box=tuple(float(x) for x in bbox),
    )
    selected = _limit_results(results, max_granules)
    print(
        f"[SPL4SMGP] Found {len(results)} granules for {start_date}..{end_date} "
        f"(selected {len(selected)})."
    )
    if not download or not selected:
        return selected
    return earthaccess.download(selected, local_path=out_path)


def download_sentinel1_rtc(
    bbox: Sequence[float] = DEFAULT_PILOT_BBOX,
    start_date: str = "2022-06-01",
    end_date: str = "2022-09-30",
    output_dir: str | Path = "./data/raw/sentinel1_rtc",
    download: bool = True,
    max_granules: int | None = 5,
    dataset: str = asf.DATASET.OPERA_S1,
    session: asf.ASFSession | None = None,
) -> asf.ASFSearchResults:
    """Search and optionally download Sentinel-1 RTC granules via asf_search."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = asf.search(
        dataset=dataset,
        processingLevel=asf.PRODUCT_TYPE.RTC,
        start=start_date,
        end=end_date,
        intersectsWith=bbox_to_wkt(bbox),
    )
    selected = results[:max_granules] if max_granules is not None and max_granules >= 0 else results
    print(
        f"[Sentinel-1 RTC ({dataset})] Found {len(results)} granules for {start_date}..{end_date} "
        f"(selected {len(selected)})."
    )
    if download and len(selected) > 0:
        active_session = session if session is not None else setup_asf_session()
        selected.download(path=str(out_path), session=active_session)
    return selected


def download_opera_dswx_s1(
    bbox: Sequence[float] = DEFAULT_PILOT_BBOX,
    start_date: str = "2023-04-01",
    end_date: str = "2023-08-31",
    output_dir: str | Path = "./data/raw/opera_dswx_s1",
    download: bool = True,
    max_granules: int | None = 5,
    short_name: str = "OPERA_L3_DSWx-S1_V1",
) -> list[Any]:
    """Search and optionally download OPERA DSWx-S1 surface water extent granules."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = earthaccess.search_data(
        short_name=short_name,
        temporal=(start_date, end_date),
        bounding_box=tuple(float(x) for x in bbox),
    )
    selected = _limit_results(results, max_granules)
    print(
        f"[{short_name}] Found {len(results)} granules for {start_date}..{end_date} "
        f"(selected {len(selected)})."
    )
    if not download or not selected:
        return selected
    return earthaccess.download(selected, local_path=out_path)


def run_pilot_ingestion(
    config_path: str | Path = "configs/config.yaml",
    start_date: str | None = None,
    end_date: str | None = None,
    bbox: Sequence[float] | None = None,
    download: bool = True,
    max_granules: int | None = 5,
) -> dict[str, Any]:
    """Run end-to-end Earthdata and ASF search/download over the pilot bounding box."""
    load_env_file()
    cfg = load_config(config_path)
    target_bbox = list(bbox) if bbox is not None else cfg["spatial"].get("pilot_bbox", list(DEFAULT_PILOT_BBOX))
    train_period = cfg["temporal"]["train_periods"][0]
    start_t = start_date or train_period["start"]
    end_t = end_date or train_period["end"]
    raw_root = Path(cfg["output"].get("raw_dir", "./data/raw"))

    setup_earthdata_login()
    asf_session = setup_asf_session() if download else None

    return {
        "nasadem": download_nasadem(
            target_bbox, output_dir=raw_root / "nasadem", download=download, max_granules=max_granules
        ),
        "gpm": download_gpm_imerg(
            target_bbox, start_t, end_t, output_dir=raw_root / "gpm", download=download, max_granules=max_granules
        ),
        "smap": download_smap_l4(
            target_bbox, start_t, end_t, output_dir=raw_root / "smap", download=download, max_granules=max_granules
        ),
        "sentinel1_rtc": download_sentinel1_rtc(
            target_bbox,
            start_t,
            end_t,
            output_dir=raw_root / "sentinel1_rtc",
            download=download,
            max_granules=max_granules,
            session=asf_session,
        ),
        "opera_dswx_s1": download_opera_dswx_s1(
            target_bbox,
            start_t,
            end_t,
            output_dir=raw_root / "opera_dswx_s1",
            download=download,
            max_granules=max_granules,
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NASA Earthdata & ASF ingestion pipeline")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--bbox", nargs=4, type=float, default=None, help="min_lon min_lat max_lon max_lat")
    parser.add_argument("--start", default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--max-granules", type=int, default=5, help="Max granules per product (-1 for all)")
    parser.add_argument("--search-only", action="store_true", help="Query CMR/ASF metadata without downloading")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    max_g = None if args.max_granules < 0 else args.max_granules
    run_pilot_ingestion(
        config_path=args.config,
        start_date=args.start,
        end_date=args.end,
        bbox=args.bbox,
        download=not args.search_only,
        max_granules=max_g,
    )
