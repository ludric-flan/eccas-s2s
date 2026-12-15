"""
CHIRPS daily precipitation: reading, quality control and calendar totals
(workflow step E1, Draft Framework §3.1.6).

The daily file is large (28 GB for 1991-2025 at 0.05° over the ECCAS box), so
every function here streams it **one month at a time**. The calendar totals
(dekads and months) are computed once and stored as a derived archive shared by
all forecast cycles; a cycle then only *selects* the periods it needs.

Date convention: CHIRPS ``time`` denotes the day the rain fell ("time variable
denotes the first day of the given day"), which matches the OSF lead-day
convention for C3S (see :mod:`eccas_s2s.core.daily`).

**Version (D59).** The chain reads CHIRPS v2.0 or v3.0, chosen per cycle by
``observations.precip.version``. Each version keeps its own raw files and its
own derived archives (totals, normals), so the two never mix:

=========  ======================================  ==========================
version    raw daily files (0.25°)                 derived archives
=========  ======================================  ==========================
2.0        ``raw/chirps/daily_p25/``               ``derived/obs/chirps/``
3.0        ``raw/chirps/CHIRPSv3.0/daily_p25/``    ``derived/obs/chirps_v3.0/``
=========  ======================================  ==========================
"""
from __future__ import annotations

import calendar
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from eccas_s2s.io.netcdf import to_cf as cf_ready

from eccas_s2s.obs.regrid import snap_coords

#: daily totals above this value (mm) are reported as suspicious in the QC.
SUSPICIOUS_DAILY_MM = 300.0

_ENCODING = {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(-9999.0)}

#: CHIRPS versions the chain can read (``observations.precip.version``)
VERSIONS = ("2.0", "3.0")
#: version of the cycles written before the option existed
DEFAULT_VERSION = "2.0"


def check_version(version) -> str:
    """The version as text (``"2.0"`` or ``"3.0"``); anything else is an error."""
    text = str(version).strip().lstrip("vV")
    if text in ("2", "3"):
        text += ".0"
    if text not in VERSIONS:
        raise ValueError(f"version CHIRPS inconnue : {version!r} (possibles : {', '.join(VERSIONS)})")
    return text


def chirps_version(cfg) -> str:
    """Version of CHIRPS the cycle works with (2.0 when the configuration says nothing)."""
    return check_version(cfg.raw["observations"]["precip"].get("version", DEFAULT_VERSION))


def source_label(version) -> str:
    return f"CHIRPS v{check_version(version)}"


def raw_dir(data_root, version, resolution: str = "p25") -> Path:
    """Folder of the daily files of a version cut to the ECCAS box (``p25`` or ``p05``)."""
    base = Path(data_root) / "raw" / "chirps"
    version = check_version(version)
    if version == "2.0":                        # the folder of the first cycles
        return base / f"daily_{resolution}"
    return base / f"CHIRPSv{version}" / f"daily_{resolution}"


def local_name(version, year: int, resolution: str = "p25") -> str:
    """Name of the yearly daily file cut to the ECCAS box."""
    return f"chirps-v{check_version(version)}.{year}.days_{resolution}_ECCAS.nc"


def derived_dir(data_root, version) -> Path:
    """Folder of the derived archives (totals, normals, QC) of a version."""
    version = check_version(version)
    name = "chirps" if version == "2.0" else f"chirps_v{version}"
    return Path(data_root) / "derived" / "obs" / name


def expand_paths(paths) -> list[Path]:
    """Expand a path, a glob pattern or a list of them into sorted existing files."""
    import glob
    items = [paths] if isinstance(paths, (str, Path)) else list(paths)
    files = []
    for item in items:
        hits = sorted(glob.glob(str(item)))
        if not hits:
            raise FileNotFoundError(f"aucun fichier CHIRPS pour {item}")
        files += [Path(h) for h in hits]
    return files


def open_chirps_daily(paths) -> xr.DataArray:
    """
    Open one or several CHIRPS daily files lazily, as ``precip`` (mm/day).

    ``paths`` may be a file, a glob pattern or a list of them (e.g. the 1981–1990
    yearly files plus the 1991–2025 file). The files are concatenated in time;
    duplicated or missing days raise an error. Latitude is sorted ascending and
    coordinates are snapped to their nominal values.
    """
    files = expand_paths(paths)
    parts = []
    for f in files:
        ds = xr.open_dataset(f, chunks={"time": 31})
        name = "precip" if "precip" in ds else list(ds.data_vars)[0]
        rename = {k: v for k, v in (("lat", "latitude"), ("lon", "longitude")) if k in ds.coords}
        da = ds[name].rename(rename) if rename else ds[name]
        parts.append(snap_coords(da.sortby("latitude")))
    da = xr.concat(parts, dim="time", join="exact") if len(parts) > 1 else parts[0]
    da = da.sortby("time")
    t = pd.DatetimeIndex(da["time"].values)
    if t.has_duplicates:
        raise ValueError(f"jours en double dans CHIRPS : {t[t.duplicated()][:3].tolist()}")
    expected = pd.date_range(t[0], t[-1], freq="D")
    if len(expected) != len(t):
        missing = expected.difference(t)
        raise ValueError(f"{len(missing)} jour(s) manquant(s) dans CHIRPS, ex. {missing[:3].tolist()}")
    da.name = "precip"
    da.attrs.setdefault("units", "mm/day")
    da.attrs["source_files"] = ";".join(str(f.resolve()) for f in files)
    return da


def _month_slices(times: pd.DatetimeIndex):
    """Yield (year, month, start, end) for every calendar month in ``times``."""
    months = pd.period_range(times[0], times[-1], freq="M")
    for m in months:
        start = m.start_time.normalize()
        end = m.end_time.normalize()
        yield m.year, m.month, start, end


def _month_qc(block: xr.DataArray, year: int, month: int, land_mask: xr.DataArray) -> dict:
    return {
        "year": year, "month": month,
        "days_expected": calendar.monthrange(year, month)[1],
        "days_present": int(block.sizes["time"]),
        "missing_land_values": int((block.isnull() & land_mask).sum()),
        "negative_values": int((block < 0).sum()),
        "max_daily_mm": float(block.max()),
        "suspicious_values": int((block > SUSPICIOUS_DAILY_MM).sum()),
    }


def process_daily(da: xr.DataArray, land_mask: xr.DataArray | None = None, progress=None,
                  source: str = "CHIRPS v2.0"):
    """
    One streaming pass over a daily precipitation field: QC + calendar totals.

    Returns ``(qc, dekads, months)``:

    * ``qc`` — one row per month: days expected/present, missing land values,
      negative values, maximum daily value, values above 300 mm/day;
    * ``dekads`` — dekadal totals, ``time`` = first day of the dekad (1, 11, 21),
      with a ``dekad`` coordinate (1, 2, 3);
    * ``months`` — monthly totals, ``time`` = first day of the month.

    A total is NaN at a cell if any day of the period is missing there
    (``skipna=False``). ``land_mask`` (True = cell of the domain) defaults to the
    cells valid on the first day. ``progress(year, month)`` is called per month.
    ``source`` names the product in the attributes of the totals.
    """
    times = pd.DatetimeIndex(da["time"].values)
    if land_mask is None:
        land_mask = da.isel(time=0).notnull().load()
    template = xr.full_like(da.isel(time=0, drop=True), np.nan, dtype="float32").load()

    qc_rows, dek_list, dek_time, dek_idx, mon_list, mon_time = [], [], [], [], [], []
    for year, month, start, end in _month_slices(times):
        if progress:
            progress(year, month)
        block = da.sel(time=slice(start, end)).load()
        qc_rows.append(_month_qc(block, year, month, land_mask))
        ndays = calendar.monthrange(year, month)[1]
        for d, (d0, d1) in enumerate(((1, 10), (11, 20), (21, ndays)), start=1):
            seg = block.sel(time=slice(pd.Timestamp(year, month, d0), pd.Timestamp(year, month, d1)))
            tot = seg.sum("time", skipna=False) if seg.sizes["time"] == d1 - d0 + 1 else template
            dek_list.append(tot.astype("float32"))
            dek_time.append(pd.Timestamp(year, month, d0))
            dek_idx.append(d)
        mtot = block.sum("time", skipna=False) if block.sizes["time"] == ndays else template
        mon_list.append(mtot.astype("float32"))
        mon_time.append(pd.Timestamp(year, month, 1))

    dekads = xr.concat(dek_list, dim=pd.DatetimeIndex(dek_time, name="time"))
    dekads = dekads.assign_coords(dekad=("time", dek_idx))
    months = xr.concat(mon_list, dim=pd.DatetimeIndex(mon_time, name="time"))
    for out, label in ((dekads, "dekadal"), (months, "monthly")):
        out.name = "precip"
        out.attrs = {"long_name": f"{label} total precipitation", "units": "mm",
                     "source": f"{source} daily, summed with skipna=False"}
    qc = pd.DataFrame(qc_rows)
    qc["land_cells"] = int(land_mask.sum())
    return qc, dekads, months


def write_totals(da: xr.DataArray, path: str | Path, attrs: dict | None = None) -> Path:
    """Write a totals archive as compressed NetCDF-4 (one time step per chunk)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = da.to_dataset()
    ds.attrs.update(attrs or {})
    enc = {"precip": {**_ENCODING, "chunksizes": (1, da.sizes["latitude"], da.sizes["longitude"])}}
    # CF attributes on the axes, so the file opens as a lon/lat grid in CDO and QGIS
    ds = cf_ready(ds)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding=enc)
    tmp.replace(path)                       # atomic: never leave a half-written archive
    return path
