"""
Dry mask of the target periods, read on the observed climate — shared by the
forecast products, the skill maps and the skill medians.

The forecast maps of the multi-model grey out the cells where the period brings
almost no rain (IRI criterion by default, :mod:`eccas_s2s.products.masks`). The
skill maps did not, and they showed exactly there their most flattering colours:
in NDJ 2026-27 the north of Chad, in the middle of its dry season, carried a
calibrated RPSS above 0,5 (30/11/2026). A tercile score is not a skill there —
with a normal of a few millimetres, the hindcast years tie at or near zero and
the categories are decided by rounding — and the domain median read those cells
like any other.

The mask is a property of the **climate of the cell**, not of a forecast: it is
built here once from the observed 1991-2020 normal, with the convention of the
configuration (``thresholds.yaml``, ``precip.dry_mask``), and applied

* to the products of the multi-model (:mod:`eccas_s2s.operations.multimodel`),
* to the skill maps (:mod:`eccas_s2s.operations.plot_skill_raw`), where the dry
  cells are hatched — grey already means a negative score there,
* to **everything that summarises a score over the CEEAC** (decision D53,
  08/12/2026): the summary tables, the raw/calibrated comparison, hence the
  registers and the recommended methods, the skill weights of the multi-model,
  and the pooled reliability and ROC diagrams (:meth:`DryMasks.in_season`). A
  method is chosen on the cells that are in season, and on no other.

The score netCDF files themselves are **not** masked: they keep every cell, so
that the mask can be changed without recomputing hours of LOYO verification —
the tables are rebuilt from them in minutes. The calibration is fitted cell by
cell, so a dry cell never influences its neighbours.
Only rainfall is masked; a temperature score has no dry season.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from eccas_s2s.obs.climatology import AGGREGATION, OBS_VARIABLE, obs_period_totals
from eccas_s2s.operations import obs_chirps, obs_era5
from eccas_s2s.products.masks import dry_mask, dry_mask_settings

#: variables a dry mask applies to
MASKED_VARIABLES = ("precip",)
#: horizon long enough to build every period of a scale; the 6 lead months of
#: the configuration cap it anyway
_ANY_HORIZON_DAYS = 366


def _archives(cfg, variable: str, resolution: str):
    if variable == "precip":
        return obs_chirps.load_archives(cfg, resolution)
    dek_ds, mon_ds = obs_era5.load_archives(cfg, resolution)
    name = OBS_VARIABLE[variable]
    return dek_ds[name], mon_ds[name]


def annual_normal(cfg, variable: str, resolution: str) -> xr.DataArray:
    """
    Mean annual total of each cell over the reference normal, on the chosen grid.

    The seasonality of a cell — what share of its year a period carries — is a
    property of the climate, so it is read on the **observation**, for the raw
    products as for the calibrated ones. It is what the dry mask compares the
    period climatology with, cell by cell.
    """
    y0, y1 = [int(v) for v in cfg.reference_period("obs_normal")]
    _, months = _archives(cfg, variable, resolution)
    months = months.sel(time=slice(f"{y0}-01-01", f"{y1}-12-31"))
    yearly = months.groupby("time.year")
    yearly = yearly.sum("time") if AGGREGATION[variable] == "sum" else yearly.mean("time")
    return yearly.mean("year").load()


def observed_normal(cfg, variable: str, scale: str, periods, resolution: str) -> xr.DataArray:
    """Observed series of the periods over the reference normal, on the chosen grid."""
    y0, y1 = [int(v) for v in cfg.reference_period("obs_normal")]
    dekads, months = _archives(cfg, variable, resolution)
    return obs_period_totals(dekads, months, periods, list(range(y0, y1 + 1)),
                             how=AGGREGATION[variable]).load()


def resolution_of(field: xr.DataArray) -> str:
    """Observation archive whose grid a field lives on: 1° (raw) or 0.25° (calibrated)."""
    step = float(np.median(np.abs(np.diff(field["latitude"].values))))
    return "1p0" if step > 0.5 else "0p25"


def period_dry_masks(cfg, variable: str, scale: str, resolution: str,
                     method: str | None = None) -> xr.DataArray | None:
    """
    Dry mask of every period of a scale, ``(period, latitude, longitude)``, True = dry.

    ``None`` for a variable that has no dry season (temperatures).
    """
    if variable not in MASKED_VARIABLES:
        return None
    periods = cfg.periods_for(_ANY_HORIZON_DAYS, (scale,), full=True)
    if not periods:
        return None
    settings = dry_mask_settings(cfg.thresholds, method=method)
    normal = observed_normal(cfg, variable, scale, periods, resolution)
    annual = annual_normal(cfg, variable, resolution)
    masks = []
    for period in periods:
        clim = normal.sel(period=period.key, drop=True).mean("year")
        # the mask reads the climate only: the climatology stands in for the
        # forecast, whose sole role in dry_mask is to say which cells exist
        one = dry_mask(clim, settings, climatology_mean=clim, scale=scale, annual_mean=annual,
                       period_days=period.n_days(cfg.init_date.year))
        masks.append(one.expand_dims(period=[period.key]))
    out = xr.concat(masks, "period")
    out.attrs = dict(masks[0].attrs)
    out.attrs.pop("period_days", None)
    return out


class DryMasks:
    """
    The dry masks a run needs, computed once per (variable, scale, grid).

    Reading the CHIRPS archive and building thirty years of period totals takes
    a few seconds; a run that draws hundreds of maps asks for the same handful
    of masks again and again.
    """

    def __init__(self, cfg, method: str | None = None):
        self.cfg, self.method = cfg, method
        self._cache: dict = {}
        self._on_grid: dict = {}

    def of(self, field: xr.DataArray, variable: str, scale: str,
           period: str) -> xr.DataArray | None:
        """Dry mask of one period on the grid of ``field`` (None when nothing applies)."""
        if variable not in MASKED_VARIABLES:
            return None
        lat, lon = field["latitude"].values, field["longitude"].values
        grid = (variable, scale, period, len(lat), len(lon), float(lat[0]), float(lon[0]))
        if grid in self._on_grid:          # a table asks for the same mask thousands of times
            return self._on_grid[grid]
        key = (variable, scale, resolution_of(field))
        if key not in self._cache:
            self._cache[key] = period_dry_masks(self.cfg, variable, scale, key[2], self.method)
        masks = self._cache[key]
        if masks is None or period not in set(masks["period"].values):
            return None
        mask = masks.sel(period=period, drop=True)
        mask = mask.reindex(latitude=field["latitude"], longitude=field["longitude"],
                            method="nearest", tolerance=1e-3)
        self._on_grid[grid] = mask.fillna(False).astype(bool)
        return self._on_grid[grid]

    def in_season(self, ceeac: xr.DataArray, variable: str, scale: str,
                  period: str) -> xr.DataArray:
        """
        Cells a score of this period is summarised on: the CEEAC minus its dry cells.

        A rainfall period whose mask cannot be built is refused rather than
        silently summarised over the whole domain.
        """
        if variable not in MASKED_VARIABLES:
            return ceeac
        dry = self.of(ceeac, variable, scale, period)
        if dry is None:
            raise ValueError(f"masque sec introuvable pour {variable} {scale} {period}")
        return ceeac & ~dry

    def convention(self, variable: str = "precip") -> str:
        """Convention in force for a variable (``iri``, ``relative``, ``absolute``, ``none``)."""
        if variable not in MASKED_VARIABLES:
            return "none"
        return dry_mask_settings(self.cfg.thresholds, method=self.method)["method"]


def medians_outside_dry_mask(cfg, kind: str, variable: str = "precip", product: str = "terciles",
                             metrics=("rpss", "groc"), scales=None, systems=("c3s", "mme"),
                             method: str | None = None) -> pd.DataFrame:
    """
    Median of each score over the CEEAC, with and without the dry cells.

    Read from the score netCDF files, which keep every cell. In the calibrated
    tree each model is read with its **recommended** method (register of the
    cycle) and the multi-model with its own level, ``recommended``.

    Columns: ``kind, system, model, method, scale, period, label, metric,
    median_ceeac`` (every cell of the mask, for information),
    ``median`` (outside the dry mask — the figure to quote, and the one of the
    summary tables), ``n_cells``, ``n_dry``.
    """
    from eccas_s2s.io.netcdf import open_cf
    from eccas_s2s.operations.skill_raw import score_paths, skill_dir
    from eccas_s2s.registry import recommended_methods

    root = skill_dir(cfg, kind) / "netcdf"
    reco = recommended_methods(cfg, ("model", "variable", "scale", "product")) \
        if kind == "calibrated" else {}
    dry = DryMasks(cfg, method)
    rows = []
    for folder in sorted(root.glob("*_*")):
        system, model = folder.name.split("_", 1)
        if system not in systems:
            continue
        for scale_dir in sorted(folder.iterdir()):
            scale = scale_dir.name
            if scales and scale not in scales:
                continue
            branch = score_paths(root, system, model, variable, scale, product)
            used = ""
            if kind == "calibrated":
                used = "recommended" if system == "mme" else reco.get(
                    (model, variable, scale, product), "")
                if not used:
                    continue
                branch = branch / used
            for metric in metrics:
                path = branch / f"{metric}.nc"
                if not path.exists():
                    continue
                with open_cf(path) as ds:
                    da = ds[metric].load()
                for key in [str(k) for k in da["period"].values]:
                    field = da.sel(period=key)
                    if "category" in field.dims:      # a per-category score is not summarised
                        continue
                    inside = field.notnull()
                    mask = dry.of(field, variable, scale, key)
                    wet = inside & ~mask if mask is not None else inside
                    rows.append({"kind": kind, "system": system, "model": model, "method": used,
                                 "scale": scale, "period": key,
                                 "label": str(field["label"].values) if "label" in field.coords
                                 else key,
                                 "metric": metric,
                                 "median_ceeac": float(field.where(inside).median()),
                                 "median": float(field.where(wet).median()),
                                 "n_cells": int(inside.sum()),
                                 "n_dry": int((inside & ~wet).sum())})
    return pd.DataFrame(rows)
