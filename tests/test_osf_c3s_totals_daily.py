"""C3S daily totals read one initialisation at a time; leftovers of a run read back."""
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from eccas_s2s.core.daily import aggregate_periods
from eccas_s2s.io.netcdf import save as save_cf
from eccas_s2s.operations import c3s_totals
from eccas_s2s.settings import load_cycle

REPO = Path(__file__).resolve().parents[1]


def test_previous_period_keys_reads_a_cf_totals_file(tmp_path):
    """
    A totals file is CF: on disk the periods are a time axis and their keys a
    global attribute. Reading it with plain xarray found no ``period`` and stopped
    the December 2026 run (KeyError) as soon as a previous run had left a file.
    """
    keys = ["month_m0", "month_m1", "season_m0"]
    da = xr.DataArray(np.zeros((2, 3, 2, 2), "float32"),
                      dims=("year", "period", "latitude", "longitude"),
                      coords={"year": [2025, 2026], "period": keys,
                              "latitude": [0.5, 1.5], "longitude": [10.5, 11.5]},
                      name="precip")
    path = save_cf(da.to_dataset(), tmp_path / "c3s_x_precip_forecast_periods.nc",
                   init_year=2026, init_month=12)
    with xr.open_dataset(path) as raw:
        assert "period" not in raw.variables          # the layout that broke the check
    assert c3s_totals.previous_period_keys(path) == keys


def test_daily_totals_one_initialisation_at_a_time_equal_full_load():
    """Same totals, to the bit, as loading the whole hindcast at once (real BoM file)."""
    from eccas_s2s.io.c3s_read import load_c3s_precip_daily
    cfg = load_cycle(REPO / "config" / "cycle_202612.yaml")
    try:
        src = c3s_totals.raw_file(cfg, "bom", "hindcast")
    except FileNotFoundError:
        pytest.skip("hindcast BoM de décembre 2026 absent du disque")
    m = cfg.c3s_models["bom"]
    periods = [p for p in cfg.periods_for(m.max_lead_days, cfg.scales)
               if p.scale in c3s_totals.streams_for(m, cfg.scales).get("daily", [])]
    raw = load_c3s_precip_daily(src).load()
    old = aggregate_periods(raw, periods, how="sum")
    new, n_negative = c3s_totals.daily_period_totals(src, periods)
    assert new.sizes["year"] == raw.sizes["year"] > 1
    xr.testing.assert_identical(old, new)
    assert n_negative == raw.attrs["n_negative_clipped"]
