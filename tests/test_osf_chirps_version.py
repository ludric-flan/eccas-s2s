"""CHIRPS v2.0 or v3.0, chosen per cycle (decision D59)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from eccas_s2s.obs import chirps
from eccas_s2s.operations import download_chirps, obs_chirps
from eccas_s2s.settings import load_cycle

REPO = Path(__file__).resolve().parents[1]
CYCLE = REPO / "config" / "cycle_202611.yaml"


def _cycle(tmp_path, version=None, daily_paths=None):
    """The real cycle file, data redirected into tmp_path, with a CHIRPS version."""
    raw = yaml.safe_load(CYCLE.read_text(encoding="utf-8"))
    for key in ("data_root", "output_root", "archive_root"):
        raw["paths"][key] = str(tmp_path / key)
    raw["includes"] = {k: str(REPO / "config" / v) for k, v in raw["includes"].items()}
    precip = raw["observations"]["precip"]
    if version is None:
        precip.pop("version", None)
    else:
        precip["version"] = version
    if daily_paths is None:
        precip.pop("daily_paths", None)
    else:
        precip["daily_paths"] = daily_paths
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "cycle.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return load_cycle(path)


def _daily_file(path: Path, year: int, lat, lon, days=3):
    time = pd.date_range(f"{year}-01-01", periods=days)
    data = np.random.default_rng(year).gamma(1.0, 3.0, (days, len(lat), len(lon))).astype("float32")
    ds = xr.Dataset({"precip": (("time", "latitude", "longitude"), data)},
                    coords={"time": time, "latitude": lat, "longitude": lon})
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return path


def test_versions_are_checked():
    assert chirps.check_version("3.0") == "3.0"
    assert chirps.check_version(3) == "3.0" and chirps.check_version("v2") == "2.0"
    with pytest.raises(ValueError, match="inconnue"):
        chirps.check_version("2.5")


def test_each_version_has_its_folders(tmp_path):
    root = tmp_path / "DATA"
    assert chirps.raw_dir(root, "2.0") == root / "raw" / "chirps" / "daily_p25"
    assert chirps.raw_dir(root, "3.0") == root / "raw" / "chirps" / "CHIRPSv3.0" / "daily_p25"
    assert chirps.derived_dir(root, "2.0") == root / "derived" / "obs" / "chirps"
    assert chirps.derived_dir(root, "3.0") == root / "derived" / "obs" / "chirps_v3.0"
    assert chirps.local_name("3.0", 2026) == "chirps-v3.0.2026.days_p25_ECCAS.nc"


def test_the_cycle_chooses_the_version(tmp_path):
    assert chirps.chirps_version(_cycle(tmp_path / "a")) == "2.0"          # older cycles
    cfg = _cycle(tmp_path / "b", "3.0")
    assert chirps.chirps_version(cfg) == "3.0"
    assert obs_chirps.derived_paths(cfg)["dir"] == cfg.data_root / "derived" / "obs" / "chirps_v3.0"
    assert "chirps_v3.0" not in str(obs_chirps.derived_paths(_cycle(tmp_path / "c", "2.0"))["dir"])


def test_urls_of_ucsb():
    assert download_chirps.year_url(2026, "p25", "2.0") == (
        "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_daily/netcdf/p25/"
        "chirps-v2.0.2026.days_p25.nc")
    # the source of download_chirps_v3_ceeac.py: 0.05° only, 0.25° computed locally
    assert download_chirps.year_url(2026, "p25", "3.0") == (
        "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/rnl/netcdf/byYear/"
        "chirps-v3.0.rnl.2026.days_p05.nc")
    assert download_chirps.fetched_resolution("p25", "3.0") == "p05"
    assert download_chirps.fetched_resolution("p25", "2.0") == "p25"


def test_v3_cut_and_aggregation_as_the_capc_script(tmp_path):
    """Cut at 0.05°, then mean of 5 × 5 blocks skipping the sea, as download_chirps_v3_ceeac.py."""
    lat = np.round(np.arange(-20.975, 25.0, 0.05), 3)                 # wider than the box
    lon = np.round(np.arange(4.025, 36.0, 0.05), 3)
    src = _daily_file(tmp_path / "global.nc", 2026, lat[::-1], lon, days=2)
    with xr.open_dataset(src) as ds:                                    # some sea cells
        data = ds.load()
    data["precip"][:, :3, :7] = np.nan
    data.to_netcdf(tmp_path / "global_sea.nc")
    dest = download_chirps.subset_to_box(tmp_path / "global_sea.nc", tmp_path / "out.nc",
                                         stamp="Mon, 01 Dec 2026", aggregate=True)
    out = xr.open_dataset(dest)
    assert out.sizes["latitude"] == 180 and out.sizes["longitude"] == 120
    assert out.latitude.values[0] == pytest.approx(-19.875, abs=1e-4)
    assert out.longitude.values[-1] == pytest.approx(34.875, abs=1e-4)
    assert out.attrs["source_last_modified"] == "Mon, 01 Dec 2026"
    # the CAPC-AC script: cut strictly inside the box, sort, write, read, coarsen
    with xr.open_dataset(tmp_path / "global_sea.nc") as ds:
        cut = ds.sel(latitude=ds.latitude[(ds.latitude > -20) & (ds.latitude < 25)],
                     longitude=ds.longitude[(ds.longitude > 5) & (ds.longitude < 35)])
        ref = cut.sortby("latitude").load().coarsen(latitude=5, longitude=5,
                                                      boundary="trim").mean()
    np.testing.assert_array_equal(out.precip.values, ref.precip.values.astype("float32"))


def test_a_cycle_never_mixes_versions(tmp_path):
    lat, lon = np.array([0.125, 0.375]), np.array([10.125, 10.375])
    v2 = _daily_file(tmp_path / "v2" / "chirps-v2.0.1991.days_p25_ECCAS.nc", 1991, lat, lon)
    cfg = _cycle(tmp_path / "a", "3.0", [str(v2)])
    with pytest.raises(ValueError, match="CHIRPS v3.0"):
        obs_chirps.source_files(cfg)
    # without daily_paths: the files of the version in its own folder
    cfg = _cycle(tmp_path / "b", "3.0")
    folder = chirps.raw_dir(cfg.data_root, "3.0")
    _daily_file(folder / "chirps-v3.0.1991.days_p25_ECCAS.nc", 1991, lat, lon)
    _daily_file(folder / "chirps-v3.0.1992.days_p25_ECCAS.nc", 1992, lat, lon)
    assert [f.name for f in obs_chirps.source_files(cfg)] == [
        "chirps-v3.0.1991.days_p25_ECCAS.nc", "chirps-v3.0.1992.days_p25_ECCAS.nc"]


def test_totals_name_their_version():
    lat, lon = np.array([0.125]), np.array([10.125])
    da = xr.DataArray(np.ones((31, 1, 1), dtype="float32"), dims=("time", "latitude", "longitude"),
                      coords={"time": pd.date_range("2000-01-01", periods=31),
                              "latitude": lat, "longitude": lon}, name="precip")
    _, dekads, months = chirps.process_daily(da, source="CHIRPS v3.0")
    assert months.attrs["source"].startswith("CHIRPS v3.0 daily")
    assert float(months.isel(time=0).squeeze()) == 31


def test_a_file_of_several_years_is_left_out(tmp_path):
    """The hand-made chirps-v2.0.1981_2026 file repeated every day of the yearly files (15/12/2026)."""
    lat, lon = np.array([0.125]), np.array([10.125])
    folder = tmp_path / "raw"
    for year in (1991, 1992):
        _daily_file(folder / f"chirps-v2.0.{year}.days_p25_ECCAS.nc", year, lat, lon)
    _daily_file(folder / "chirps-v2.0.1991_1992.days_p25_ECCAS.nc", 1991, lat, lon)
    cfg = _cycle(tmp_path / "a", "2.0", [str(folder / "chirps-v2.0.*.days_p25_ECCAS.nc")])
    skipped = []
    files = obs_chirps.source_files(cfg, skipped)
    assert [f.name for f in files] == ["chirps-v2.0.1991.days_p25_ECCAS.nc",
                                       "chirps-v2.0.1992.days_p25_ECCAS.nc"]
    assert skipped == ["chirps-v2.0.1991_1992.days_p25_ECCAS.nc"]
    # a single multi-year file given on purpose is still read
    cfg = _cycle(tmp_path / "b", "2.0", [str(folder / "chirps-v2.0.1991_1992.days_p25_ECCAS.nc")])
    assert [f.name for f in obs_chirps.source_files(cfg)] == ["chirps-v2.0.1991_1992.days_p25_ECCAS.nc"]


def test_nmme_grid_cache_follows_the_version(tmp_path):
    """The observation cache on the NMME grid is kept apart per version too."""
    from eccas_s2s.operations.skill_raw import _cached_integer_grid_archive
    for version, folder in (("2.0", "chirps"), ("3.0", "chirps_v3.0")):
        cfg = _cycle(tmp_path / version, version)
        cache = cfg.data_root / "derived" / "obs" / folder / "chirps_1p0int_months_precip.nc"
        cache.parent.mkdir(parents=True)
        xr.Dataset({"precip": ("x", [1.0])}, attrs={"version": version}).to_netcdf(cache)
        with _cached_integer_grid_archive(cfg, "precip") as ds:
            assert ds.attrs["version"] == version
