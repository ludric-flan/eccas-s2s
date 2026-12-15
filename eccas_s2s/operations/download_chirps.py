"""
Download the CHIRPS daily years missing from the local archive (workflow step E1),
**version 2.0 or 3.0** (D59).

The version is the one of the cycle (``observations.precip.version``, 2.0 when
absent); ``--version`` downloads the other one, e.g. to prepare a switch. The
operational choice is made in the cycle file: every later step reads the
version given there.

The chain works at **0.25°** (``p25``), the resolution the calibration of phase
P3 runs on. ``--resolution p05`` fetches the fine product when a study needs it.

* **v2.0** — UCSB publishes a 0.25° daily product, taken as delivered:
  ``https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_daily/netcdf/p25/``.
* **v3.0** — UCSB publishes the daily product at 0.05° only (final, ``rnl``
  disaggregation): ``https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/
  rnl/netcdf/byYear/chirps-v3.0.rnl.<YYYY>.days_p05.nc``, the source of the
  CAPC-AC script ``download_chirps_v3_ceeac.py``. The 0.25° file is computed as
  in that script: cut at 0.05°, then mean of 5 × 5 blocks (``coarsen``, cells
  partly over the sea averaged over their valid sub-cells).

For each requested year the global daily file is either taken from
``--import-dir`` (files already on disk, under their UCSB name) or downloaded
from UCSB, cut to the ECCAS box (5–35°E, 20°S–25°N), aggregated when needed,
written compressed to the folder of the version
(:func:`eccas_s2s.obs.chirps.raw_dir`)::

    v2.0  <data_root>/raw/chirps/daily_<res>/chirps-v2.0.<YYYY>.days_<res>_ECCAS.nc
    v3.0  <data_root>/raw/chirps/CHIRPSv3.0/daily_<res>/chirps-v3.0.<YYYY>.days_<res>_ECCAS.nc

and the global copy is deleted unless it was imported or ``--keep-global`` is set.

**The year in progress is refreshed.** A year whose local file stops before
31 December is incomplete: each new cycle must add the month just elapsed. For
such a year the date of the UCSB file (``Last-Modified``, read by a light HEAD
request) is compared with the one stored in the local file; when UCSB has
published a newer file, the year is downloaded again, cut, and replaces the
local one, and the log says up to which day it now goes. A complete year is
never downloaded again. ``--refresh`` forces the download of the requested
years (incident of 13/11/2026: the 2026 file had to be deleted by hand for
October to come in).

Without ``--years``, the year of the last elapsed month before the
initialisation is the one refreshed (2026 for the November 2026 cycle, 2026
still for the January 2027 cycle).

Examples::

    # début de cycle : compléter l'année en cours avec le mois écoulé, dans la
    # version du cycle (observations.precip.version)
    python scripts/run_download_chirps.py --config config/cycle_202612.yaml

    # l'autre version, sans changer le cycle
    python scripts/run_download_chirps.py --config config/cycle_202612.yaml --version 2.0

    # importer les fichiers 0.25° déjà téléchargés, puis compléter 1981-1992
    python scripts/run_download_chirps.py --config config/cycle_202609.yaml \
        --years 1993 2026 --import-dir /chemin/vers/chirps/global
    python scripts/run_download_chirps.py --config config/cycle_202609.yaml --years 1981 1992
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from eccas_s2s.io._base import http_download
from eccas_s2s.obs.chirps import check_version, chirps_version, local_name, raw_dir, source_label
from eccas_s2s.provenance import RunContext
from eccas_s2s.settings import load_cycle

#: UCSB moved the archive from ``CHIRPS-2.0/`` to ``CHIRPS/v2.0/`` (seen 13/11/2026)
BASE_URL = "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_daily/netcdf"
#: CHIRPS v3.0 daily, final, ``rnl`` disaggregation: the source of the CAPC-AC
#: script ``download_chirps_v3_ceeac.py``; 0.05° only
BASE_URL_V3 = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/rnl/netcdf/byYear"
#: ECCAS box of the local CHIRPS file: cell edges (lon 5..35, lat -20..25).
BOX = {"lon": (5.0, 35.0), "lat": (-20.0, 25.0)}
#: 0.05° cells per 0.25° cell along each axis
AGG_FACTOR = 5


def fetched_resolution(resolution: str, version: str = "2.0") -> str:
    """Resolution of the UCSB file read to make a local file at ``resolution``."""
    return "p05" if check_version(version) == "3.0" else resolution


def year_url(year: int, resolution: str = "p25", version: str = "2.0") -> str:
    """UCSB file holding ``year`` (for v3.0, the 0.05° file the 0.25° one is computed from)."""
    if check_version(version) == "3.0":
        return f"{BASE_URL_V3}/chirps-v3.0.rnl.{year}.days_p05.nc"
    return f"{BASE_URL}/{resolution}/chirps-v2.0.{year}.days_{resolution}.nc"


def last_day(path: Path) -> pd.Timestamp | None:
    """Last day held by a local CHIRPS file (``None`` if unreadable)."""
    try:
        with xr.open_dataset(path) as ds:
            return pd.Timestamp(ds["time"].values[-1]).normalize()
    except Exception:  # noqa: BLE001 — a damaged file is simply re-downloaded
        return None


def remote_stamp(url: str, timeout: int = 60) -> str | None:
    """``Last-Modified`` (or, failing that, size) of the UCSB file, by a HEAD request."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "eccas-s2s/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        stamp = resp.headers.get("Last-Modified") or resp.headers.get("Content-Length")
    return str(stamp) if stamp else None


def local_stamp(path: Path) -> str | None:
    with xr.open_dataset(path) as ds:
        return ds.attrs.get("source_last_modified")


def default_years(cfg) -> tuple[int, int]:
    """The year of the last month elapsed before the initialisation."""
    year = (pd.Timestamp(cfg.init_date) - pd.Timedelta(days=1)).year
    return year, year


def _standard_names(ds: xr.Dataset) -> xr.Dataset:
    """``latitude``, ``longitude`` and ``precip``, whatever the names in the UCSB file."""
    rename = {k: v for k, v in (("lat", "latitude"), ("lon", "longitude")) if k in ds.variables}
    ds = ds.rename(rename) if rename else ds
    if "precip" not in ds.data_vars:
        name = next(v for v in ds.data_vars if ds[v].ndim == 3)
        ds = ds.rename({name: "precip"})
    return ds


def aggregate_blocks(sub: xr.Dataset, factor: int = AGG_FACTOR) -> xr.Dataset:
    """
    0.05° → 0.25°: mean of ``factor`` × ``factor`` blocks, as ``download_chirps_v3_ceeac.py``.

    The ECCAS box holds 900 × 600 cells at 0.05°, an exact multiple of 5. A cell
    partly over the sea gets the mean of its valid sub-cells (``coarsen().mean()``
    skips the missing values), as in the CAPC-AC script.
    """
    out = sub.sortby("latitude").coarsen({"latitude": factor, "longitude": factor},
                                         boundary="trim").mean()
    out["precip"].attrs = dict(sub["precip"].attrs)
    out.attrs = dict(sub.attrs)
    out.attrs["eccas_aggregation"] = (f"moyenne de blocs {factor} x {factor} de la grille 0.05 deg "
                                      "(sous-mailles valides seulement)")
    return out


def subset_to_box(src: Path, dest: Path, stamp: str | None = None,
                  aggregate: bool = False) -> Path:
    """
    Cut a global CHIRPS daily file to the ECCAS box (cell centres strictly inside),
    and average it to 0.25° when ``aggregate`` (CHIRPS v3.0).

    The subset is read fully into memory (~0.8 GB per year at 0.05°) before
    writing: reading with dask while writing NetCDF in the same process can
    deadlock the HDF5 library (observed on 2026-09-19).
    """
    with xr.open_dataset(src) as ds:
        ds = _standard_names(ds)
        lat, lon = ds["latitude"], ds["longitude"]
        sub = ds.sel(latitude=lat[(lat > BOX["lat"][0]) & (lat < BOX["lat"][1])],
                     longitude=lon[(lon > BOX["lon"][0]) & (lon < BOX["lon"][1])])
        sub = sub.sortby("latitude").load()
    if aggregate:
        sub = aggregate_blocks(sub)
    if stamp:
        sub.attrs["source_last_modified"] = stamp
    enc = {"precip": {"zlib": True, "complevel": 4, "dtype": "float32",
                      "_FillValue": np.float32(-9999.0),
                      "chunksizes": (1, sub.sizes["latitude"], sub.sizes["longitude"])}}
    tmp = dest.with_suffix(".tmp.nc")
    sub.to_netcdf(tmp, encoding=enc)
    tmp.replace(dest)
    return dest


def _needs_download(ctx, year: int, dest: Path, url: str, refresh: bool) -> tuple[bool, str | None]:
    """
    Whether the local file of ``year`` must be (re)downloaded, and the UCSB stamp.

    A missing file is downloaded; a complete year (up to 31 December) never
    again; an incomplete year when UCSB holds a newer file than the local one.
    """
    if not dest.exists():
        return True, None
    end = last_day(dest)
    if end is None:
        ctx.warn(f"{dest.name} illisible : retéléchargé")
        return True, None
    if refresh:
        ctx.log.info("%d : retéléchargement demandé (--refresh), local jusqu'au %s",
                     year, end.date())
        return True, None
    if end >= pd.Timestamp(year=year, month=12, day=31):
        ctx.log.info("%d complet (jusqu'au %s) : %s", year, end.date(), dest.name)
        return False, None
    try:
        stamp = remote_stamp(url)
    except Exception as exc:  # noqa: BLE001 — no network: keep what is there
        ctx.warn(f"{year} incomplet (jusqu'au {end.date()}) mais UCSB injoignable ({exc}) : "
                 "fichier local conservé")
        return False, None
    if stamp and stamp == local_stamp(dest):
        ctx.log.info("%d incomplet (jusqu'au %s) et UCSB n'a rien publié de plus "
                     "(fichier du %s) : conservé", year, end.date(), stamp)
        return False, stamp
    ctx.log.info("%d incomplet (jusqu'au %s) ; UCSB publie un fichier plus récent (%s) : "
                 "mise à jour", year, end.date(), stamp or "date inconnue")
    return True, stamp


def run(config: str, first_year: int | None = None, last_year: int | None = None,
        keep_global: bool = False, resolution: str = "p25", import_dir: str | None = None,
        refresh: bool = False, version: str | None = None) -> RunContext:
    cfg = load_cycle(config)
    cycle_version = chirps_version(cfg)
    version = check_version(version) if version else cycle_version
    if first_year is None:
        first_year, last_year = default_years(cfg)
    last_year = first_year if last_year is None else last_year
    out_dir = raw_dir(cfg.data_root, version, resolution)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_dir = Path(import_dir) if import_dir else None
    aggregate = fetched_resolution(resolution, version) != resolution
    with RunContext(cfg, step="download_chirps") as ctx:
        ctx.record_parameter("version", version)
        ctx.record_parameter("years", [first_year, last_year])
        ctx.record_parameter("resolution", resolution)
        ctx.record_parameter("box", BOX)
        ctx.record_parameter("refresh", refresh)
        ctx.log.info("%s, %s, dossier %s%s", source_label(version), resolution, out_dir,
                     f" (0,05° moyennée par blocs {AGG_FACTOR} x {AGG_FACTOR})" if aggregate else "")
        if version != cycle_version:
            ctx.warn(f"téléchargement de {source_label(version)} alors que le cycle utilise "
                     f"{source_label(cycle_version)} (observations.precip.version) : ces fichiers "
                     "ne serviront qu'à un cycle configuré en v" + version)
        if source_dir:
            ctx.record_parameter("import_dir", str(source_dir))
        updated = {}
        for year in range(first_year, last_year + 1):
            dest = out_dir / local_name(version, year, resolution)
            url = year_url(year, resolution, version)
            name = url.rsplit("/", 1)[-1]
            imported = source_dir / name if source_dir else None
            from_disk = bool(imported and imported.is_file())
            before = last_day(dest) if dest.exists() else None
            if from_disk and not dest.exists():
                needed, stamp = True, None
            else:
                needed, stamp = _needs_download(ctx, year, dest, url, refresh)
            if not needed:
                ctx.record_output(dest, role="chirps_daily_eccas", year=year)
                continue
            if from_disk and not refresh:
                glob_path, downloaded = imported, False
                ctx.log.info("%d : fichier global déjà sur disque (%s)", year, imported)
            else:
                glob_path, downloaded = out_dir / name, True
                if stamp is None:
                    try:
                        stamp = remote_stamp(url)
                    except Exception:  # noqa: BLE001 — the stamp is only a convenience
                        stamp = None
                http_download(url, str(glob_path), force_download=True)
            ctx.record_input(glob_path, role="chirps_daily_global", year=year)
            subset_to_box(glob_path, dest, stamp=stamp, aggregate=aggregate)
            ctx.record_output(dest, role="chirps_daily_eccas", year=year)
            if downloaded and not keep_global:
                glob_path.unlink()
            after = last_day(dest)
            updated[year] = [str(before.date()) if before is not None else None,
                             str(after.date()) if after is not None else None]
            if before is not None and after is not None and after <= before:
                ctx.log.info("%d : retéléchargé, mais toujours jusqu'au %s (rien de neuf)",
                             year, after.date())
            else:
                ctx.log.info("%d : découpé sur la CEEAC (%s), jusqu'au %s%s", year, dest.name,
                             after.date() if after is not None else "?",
                             f" (avant : {before.date()})" if before is not None else "")
        ctx.record_parameter("updated_years", updated)
    return ctx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--years", nargs=2, type=int, metavar=("PREMIERE", "DERNIERE"),
                    help="défaut : l'année du dernier mois écoulé avant l'initialisation")
    ap.add_argument("--refresh", action="store_true",
                    help="retélécharger les années demandées même si elles semblent à jour")
    ap.add_argument("--keep-global", action="store_true")
    ap.add_argument("--resolution", default="p25", choices=["p25", "p05"])
    ap.add_argument("--version", choices=["2.0", "3.0"],
                    help="version CHIRPS à télécharger (défaut : observations.precip.version du cycle)")
    ap.add_argument("--import-dir", help="dossier contenant déjà les fichiers globaux CHIRPS "
                                         "(sous leur nom UCSB)")
    args = ap.parse_args(argv)
    first, last = args.years if args.years else (None, None)
    run(args.config, first, last, args.keep_global, args.resolution, args.import_dir,
        refresh=args.refresh, version=args.version)


if __name__ == "__main__":
    main()
