"""End-to-end verification tests for data ingestion, alignment, and dataset slicing."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
import torch
from torch.utils.data import DataLoader
import xarray as xr

from src.data.dataset import FloodLandslideDataset, SceneRecord
from src.data.download_earthdata import (
    DEFAULT_PILOT_BBOX,
    bbox_to_wkt,
    download_gpm_imerg,
    download_nasadem,
    download_opera_dswx_s1,
    download_sentinel1_rtc,
    download_smap_l4,
    setup_asf_session,
    setup_earthdata_login,
)
from src.data.preprocess_align import (
    CHANNEL_NAMES,
    align_mask_to_target_grid,
    build_target_grid,
    compute_api,
    lee_filter,
    process_and_stack_tensors,
)


def _write_synthetic_geotiff(
    path: Path,
    arr: np.ndarray,
    crs: str,
    transform: rasterio.Affine,
    dtype: str = "float32",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(arr.astype(dtype), 1)
    return path


class TestDownloadEarthdata(unittest.TestCase):
    """Verify Earthdata and ASF search/download wrappers with mocked network clients."""

    def test_bbox_to_wkt(self) -> None:
        wkt = bbox_to_wkt(DEFAULT_PILOT_BBOX)
        self.assertIn("72.0 34.5", wkt)
        self.assertIn("73.0 35.5", wkt)

    @patch.dict(
        os.environ,
        {"EARTHDATA_USERNAME": "demo_user", "EARTHDATA_PASSWORD": "demo_password"},
        clear=False,
    )
    @patch("src.data.download_earthdata.asf.ASFSession")
    @patch("src.data.download_earthdata.asf.search")
    @patch("src.data.download_earthdata.earthaccess.download")
    @patch("src.data.download_earthdata.earthaccess.search_data")
    @patch("src.data.download_earthdata.earthaccess.login")
    def test_auth_and_search_functions(
        self,
        mock_login: MagicMock,
        mock_search_data: MagicMock,
        mock_download: MagicMock,
        mock_asf_search: MagicMock,
        mock_asf_session_cls: MagicMock,
    ) -> None:
        mock_auth = MagicMock(authenticated=True)
        mock_login.return_value = mock_auth
        mock_search_data.return_value = ["granule_1", "granule_2"]
        mock_download.return_value = ["local_1"]

        mock_asf_results = MagicMock()
        mock_asf_results.__len__.return_value = 2
        mock_asf_results.__getitem__.return_value = mock_asf_results
        mock_asf_search.return_value = mock_asf_results

        mock_session = MagicMock()
        mock_asf_session_cls.return_value = mock_session

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            auth = setup_earthdata_login()
            self.assertTrue(auth.authenticated)
            mock_login.assert_called_once_with(strategy="environment")

            session = setup_asf_session()
            session.auth_with_creds.assert_called_once_with("demo_user", "demo_password")

            nasadem = download_nasadem(DEFAULT_PILOT_BBOX, output_dir=tmp / "dem", max_granules=1)
            gpm = download_gpm_imerg(DEFAULT_PILOT_BBOX, "2022-06-01", "2022-06-07", output_dir=tmp / "gpm", max_granules=1)
            smap = download_smap_l4(DEFAULT_PILOT_BBOX, "2022-06-01", "2022-06-07", output_dir=tmp / "smap", max_granules=1)
            dswx = download_opera_dswx_s1(DEFAULT_PILOT_BBOX, "2023-07-01", "2023-07-10", output_dir=tmp / "dswx", max_granules=1)
            s1 = download_sentinel1_rtc(
                DEFAULT_PILOT_BBOX,
                "2022-08-01",
                "2022-08-15",
                output_dir=tmp / "s1",
                max_granules=1,
                session=session,
            )

            self.assertEqual(nasadem, ["local_1"])
            self.assertEqual(gpm, ["local_1"])
            self.assertEqual(smap, ["local_1"])
            self.assertEqual(dswx, ["local_1"])
            self.assertIs(s1, mock_asf_results)
            mock_asf_results.download.assert_called_once()


class TestPreprocessAndDatasetEndToEnd(unittest.TestCase):
    """Verify multi-CRS alignment, feature computation, and 224x224 patch dataset."""

    def test_lee_filter_and_api(self) -> None:
        rng = np.random.default_rng(42)
        noisy = 0.2 + 0.05 * rng.standard_normal((64, 64)).astype(np.float32)
        filtered = lee_filter(noisy, size=5)
        self.assertEqual(filtered.shape, (64, 64))
        self.assertLess(np.std(filtered), np.std(noisy))

        p_days = [np.full((8, 8), 10.0, dtype=np.float32) for _ in range(7)]
        api_1, api_3, api_7 = compute_api(p_days, decay=0.85)
        self.assertTrue(np.allclose(api_1, 10.0))
        self.assertTrue(np.allclose(api_3, 10.0 * (1 + 0.85 + 0.85**2), rtol=1e-5))
        self.assertTrue(np.allclose(api_7, 10.0 * sum(0.85**k for k in range(7)), rtol=1e-5))

    def test_synthetic_end_to_end_pipeline(self) -> None:
        # Small Swat-area WGS84 sub-bbox yielding >= 350x350 pixels at 30m in EPSG:32643
        sub_bbox = (72.40, 34.90, 72.52, 35.00)
        grid = build_target_grid(sub_bbox, target_crs="EPSG:32643", resolution_m=30.0)
        self.assertEqual(grid.crs, "EPSG:32643")
        self.assertEqual(grid.resolution_m, 30.0)
        self.assertGreaterEqual(grid.height, 224)
        self.assertGreaterEqual(grid.width, 224)

        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Synthetic WGS84 NASADEM (~0.0003 deg)
            lon_dem = np.linspace(72.38, 72.54, 420)
            lat_dem = np.linspace(35.02, 34.88, 380)
            xx, yy = np.meshgrid(lon_dem, lat_dem)
            dem_arr = (
                1200.0
                + 600.0 * np.sin((xx - 72.40) * 40.0)
                + 400.0 * np.cos((yy - 34.90) * 40.0)
            ).astype(np.float32)
            dem_tf = from_origin(lon_dem[0], lat_dem[0], lon_dem[1] - lon_dem[0], lat_dem[0] - lat_dem[1])
            dem_path = _write_synthetic_geotiff(tmp / "nasadem.tif", dem_arr, "EPSG:4326", dem_tf)

            # Synthetic Sentinel-1 RTC linear backscatter in EPSG:32643
            s1_shape = grid.shape
            vv_pre = rng.uniform(0.08, 0.25, size=s1_shape).astype(np.float32)
            vv_post = vv_pre.copy()
            vv_post[40:140, 40:140] *= 0.25  # simulated flood backscatter drop
            vh_pre = rng.uniform(0.02, 0.08, size=s1_shape).astype(np.float32)
            vh_post = vh_pre.copy()
            vh_post[180:260, 180:260] *= 0.35  # simulated landslide backscatter drop

            vv_pre_path = _write_synthetic_geotiff(tmp / "vv_pre.tif", vv_pre, grid.crs, grid.transform)
            vv_post_path = _write_synthetic_geotiff(tmp / "vv_post.tif", vv_post, grid.crs, grid.transform)
            vh_pre_path = _write_synthetic_geotiff(tmp / "vh_pre.tif", vh_pre, grid.crs, grid.transform)
            vh_post_path = _write_synthetic_geotiff(tmp / "vh_post.tif", vh_post, grid.crs, grid.transform)

            # Coarse WGS84 GPM DataArrays with (lon, lat) axis ordering to test axis normalization
            gpm_lon = np.linspace(72.30, 72.60, 6)
            gpm_lat = np.linspace(35.10, 34.80, 6)
            gpm_days = [
                xr.DataArray(
                    rng.uniform(5.0, 60.0, size=(6, 6)).astype(np.float32),
                    dims=("lon", "lat"),
                    coords={"lon": gpm_lon, "lat": gpm_lat},
                )
                for _ in range(7)
            ]

            # Coarse WGS84 SMAP L4 DataArrays
            smap_surf = xr.DataArray(
                rng.uniform(0.15, 0.45, size=(6, 6)).astype(np.float32),
                dims=("y", "x"),
                coords={"y": gpm_lat, "x": gpm_lon},
            )
            smap_root = xr.DataArray(
                rng.uniform(0.20, 0.50, size=(6, 6)).astype(np.float32),
                dims=("y", "x"),
                coords={"y": gpm_lat, "x": gpm_lon},
            )

            stack_path = process_and_stack_tensors(
                dem_source=dem_path,
                vv_pre_source=vv_pre_path,
                vv_post_source=vv_post_path,
                vh_pre_source=vh_pre_path,
                vh_post_source=vh_post_path,
                gpm_daily_sources=gpm_days,
                smap_surface_source=smap_surf,
                smap_rootzone_source=smap_root,
                target_grid=grid,
                output_path=tmp / "aligned_16ch.tif",
            )

            with rasterio.open(stack_path) as src:
                self.assertEqual(src.count, 16)
                self.assertEqual(src.descriptions, CHANNEL_NAMES)
                self.assertEqual(str(src.crs), "EPSG:32643")
                data = src.read()
                self.assertTrue(np.isfinite(data).all())

            # Synthetic masks in EPSG:4326 aligned via align_mask_to_target_grid
            flood_raw = np.zeros_like(dem_arr, dtype=np.uint8)
            flood_raw[30:90, 30:90] = 1
            ls_raw = np.zeros_like(dem_arr, dtype=np.uint8)
            ls_raw[260:320, 260:320] = 1

            flood_raw_path = _write_synthetic_geotiff(
                tmp / "flood_raw.tif", flood_raw, "EPSG:4326", dem_tf, dtype="uint8"
            )
            ls_raw_path = _write_synthetic_geotiff(
                tmp / "ls_raw.tif", ls_raw, "EPSG:4326", dem_tf, dtype="uint8"
            )

            flood_aligned_path = tmp / "flood_aligned.tif"
            ls_aligned_path = tmp / "ls_aligned.tif"
            align_mask_to_target_grid(flood_raw_path, grid, output_path=flood_aligned_path)
            align_mask_to_target_grid(ls_raw_path, grid, output_path=ls_aligned_path)

            dataset = FloodLandslideDataset(
                scenes=[
                    SceneRecord(
                        stack_path=stack_path,
                        flood_mask_path=flood_aligned_path,
                        landslide_mask_path=ls_aligned_path,
                    )
                ],
                patch_size=224,
                stride=112,
                stratified_oversample=True,
                flood_oversample_factor=3,
                landslide_oversample_factor=5,
                augment=True,
            )

            base_counts = dataset.get_stratum_counts(oversampled=False)
            over_counts = dataset.get_stratum_counts(oversampled=True)
            self.assertGreater(len(dataset), len(dataset.base_patches))
            self.assertGreaterEqual(
                over_counts["flood_only"] + over_counts["both"],
                base_counts["flood_only"] + base_counts["both"],
            )
            self.assertGreaterEqual(
                over_counts["landslide_only"] + over_counts["both"],
                base_counts["landslide_only"] + base_counts["both"],
            )

            x_t, x_s, x_h, y_f, y_l = dataset[0]
            self.assertEqual(tuple(x_t.shape), (6, 224, 224))
            self.assertEqual(tuple(x_s.shape), (5, 224, 224))
            self.assertEqual(tuple(x_h.shape), (5, 224, 224))
            self.assertEqual(tuple(y_f.shape), (1, 224, 224))
            self.assertEqual(tuple(y_l.shape), (1, 224, 224))
            self.assertEqual(x_t.dtype, torch.float32)

            sampler = dataset.create_weighted_sampler(num_samples=4)
            loader = DataLoader(dataset, batch_size=2, sampler=sampler)
            bx_t, bx_s, bx_h, by_f, by_l = next(iter(loader))
            self.assertEqual(tuple(bx_t.shape), (2, 6, 224, 224))
            self.assertEqual(tuple(bx_s.shape), (2, 5, 224, 224))
            self.assertEqual(tuple(bx_h.shape), (2, 5, 224, 224))
            self.assertEqual(tuple(by_f.shape), (2, 1, 224, 224))
            self.assertEqual(tuple(by_l.shape), (2, 1, 224, 224))


if __name__ == "__main__":
    unittest.main()
