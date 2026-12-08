"""Masque sec dans les synthèses (D53), réutilisation des scores (D54), sorties d'écran."""
import json
import logging
import warnings

import numpy as np
import pytest
import xarray as xr

from eccas_s2s.operations import hindcast_scores as hs
from eccas_s2s.operations.dry_season import DryMasks
from eccas_s2s.operations.skill_raw import product_summary_rows
from eccas_s2s.provenance import Progress, RunContext
from eccas_s2s.settings import load_cycle

CYCLE = "config/cycle_202611.yaml"


def _cycle(tmp_path, year=2026, month=11):
    cfg = load_cycle(CYCLE)
    cfg.raw["paths"]["output_root"] = str(tmp_path)
    cfg.raw["cycle"]["init_date"] = f"{year}-{month:02d}-01"
    return cfg


def _field(values):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(values, dims=("latitude", "longitude"),
                        coords={"latitude": np.arange(values.shape[0]) + 0.5,
                                "longitude": np.arange(values.shape[1]) + 10.5})


class _HalfDry(DryMasks):
    """Première ligne sèche, sans lire l'archive CHIRPS."""

    def of(self, field, variable, scale, period):
        if variable != "precip" or period == "inconnue":
            return None
        dry = xr.zeros_like(field, dtype=bool)
        dry[0, :] = True
        return dry


# ------------------------------------------------------------- masque sec (D53)
@pytest.mark.parametrize("variable, median, n_cells, convention",
                         [("precip", 0.1, 2, "iri"), ("t2m", 0.5, 4, "none")])
def test_summary_reads_only_the_cells_in_season(tmp_path, variable, median, n_cells, convention):
    rpss = _field([[0.9, 0.9], [0.1, 0.1]])
    maps = xr.Dataset({"rpss": rpss.expand_dims(period=["season_m0"])},
                      attrs={"deciding": "rpss", "kind": "categorical"})
    maps = maps.assign_coords(label=("period", ["NDJ 2026-27"]))
    row, = product_summary_rows(maps, xr.ones_like(rpss, dtype=bool), "c3s", "ecmwf", variable,
                                "season", "terciles", {"season_m0": 0},
                                dry=_HalfDry(_cycle(tmp_path)))
    assert row["median"] == pytest.approx(median)
    assert (row["n_cells"], row["dry_mask"]) == (n_cells, convention)
    assert row["dry_fraction"] == pytest.approx(1 - n_cells / 4)


def test_a_rainfall_period_without_mask_is_refused(tmp_path):
    ceeac = xr.ones_like(_field(np.ones((2, 2))), dtype=bool)
    with pytest.raises(ValueError, match="masque sec introuvable"):
        _HalfDry(_cycle(tmp_path)).in_season(ceeac, "precip", "season", "inconnue")


# ----------------------------------------------------- réutilisation (D54)
def test_digest_follows_the_values_not_the_member_labels():
    da = xr.DataArray(np.arange(8.0).reshape(2, 2, 2), dims=("year", "number", "latitude"),
                      coords={"year": [1993, 1994], "number": [0, 1], "latitude": [0.5, 1.5]})
    same = da.assign_coords(number=[5, 9]).transpose("latitude", "year", "number")
    assert hs.array_digest(da) == hs.array_digest(same)
    assert hs.array_digest(da) != hs.array_digest(da + xr.where(da == 3, 0.01, 0.0))
    assert hs.array_digest(da) != hs.array_digest(da.assign_coords(year=[1994, 1995]))


def _store(cfg, block, signatures, value=0.25):
    from eccas_s2s.io.netcdf import save

    ds = _field([[value, value]]).expand_dims(period=list(signatures)).to_dataset(name="rpss")
    ds = ds.assign_coords(label=("period", ["ancien"] * len(signatures)),
                          label_fr=("period", ["ancien"] * len(signatures)))
    kind, rest = block.split("/", 1)
    save(ds, cfg.output_root / "skill" / cfg.cycle_id / kind / "netcdf" / rest / "terciles"
         / "rpss.nc", init_year=cfg.init_date.year, init_month=cfg.init_date.month)
    hs.record(cfg, block, signatures, "run_test")


def test_scores_are_reused_for_the_same_month_and_never_for_another(tmp_path):
    from eccas_s2s.io.netcdf import open_cf

    block = hs.block_name("raw", "c3s", "ecmwf", "season", "precip")
    old, signatures = _cycle(tmp_path), {"season_m0": "a", "season_m1": "b"}
    _store(old, block, signatures)

    assert hs.find(_cycle(tmp_path, 2026, 12), block, signatures) is None      # autre mois
    new = _cycle(tmp_path, 2027, 11)
    assert hs.find(new, block, signatures) == "202611"
    assert hs.find(new, block, {"season_m0": "changé"}) is None                 # autres données
    assert hs.find(new, block, {**signatures, "season_m2": "c"}) is None        # période manquante
    assert hs.find(new, block, {}) is None

    with RunContext(new, step="essai") as ctx:
        assert hs.reuse_or_none(new, block, {"season_m0": "a"}, ctx) == "202611"
    with open_cf(tmp_path / "skill/202711/raw/netcdf/c3s_ecmwf/season/precip/terciles/rpss.nc") as ds:
        assert list(ds["period"].values) == ["season_m0"]
        assert str(ds["label"].values[0]) == "NDJ 2027-28"
        assert ds.attrs["scores_computed_in"] == "202611"
        assert float(ds["rpss"].max()) == pytest.approx(0.25)
    assert hs.find(new, block, {"season_m0": "a"}) == "202711"


def test_an_interrupted_block_is_not_reusable(tmp_path):
    cfg, block = _cycle(tmp_path), hs.block_name("raw", "c3s", "ecmwf", "season", "precip")
    _store(cfg, block, {"season_m0": "a"})
    hs.forget(cfg, block)                       # ce que fait un run avant de recalculer
    assert hs.find(cfg, block, {"season_m0": "a"}) is None


def test_the_schemes_of_the_multimodel_form_one_block(tmp_path):
    cfg = _cycle(tmp_path)
    for scheme in ("equal", "skill"):
        _store(cfg, hs.block_name("raw", "mme", scheme, "season", "precip"), {"season_m0": "a"})
    assert len(hs.block_files(cfg, "202611", hs.block_name("raw", "mme", "all", "season",
                                                           "precip"))) == 2


def test_coverage_lists_what_is_left_to_compute(tmp_path):
    cfg = _cycle(tmp_path)
    for model in cfg.c3s_models:
        for scale in ("month", "season"):
            keys = [p.key for p in cfg.periods_for(366, (scale,), full=True)]
            hs.record(cfg, hs.block_name("raw", "c3s", model, scale, "precip"),
                      dict.fromkeys(keys, "x"), "run")
    hs.record(cfg, hs.block_name("raw", "mme", "all", "season", "precip"), {"season_m1": "x"}, "run")
    table = hs.coverage(cfg)
    assert table.at["novembre", "multi-modèle brut"] == "partiel (202611)"
    assert table.at["novembre", "modèles bruts"] == "complet (202611)"
    assert table.at["novembre", "modèles calibrés"] == "à calculer"
    assert table.at["décembre", "modèles bruts"] == "à calculer"


# ---------------------------------------------------------- écran et run.log
def test_screen_shows_progress_and_the_log_keeps_the_rest(tmp_path, capsys):
    cfg = _cycle(tmp_path)
    out = tmp_path / "fichier.txt"
    out.write_text("x")
    with RunContext(cfg, step="essai") as ctx:
        progress = ctx.progress(2, "essai")
        for _ in range(3):
            warnings.warn("All-NaN slice encountered", RuntimeWarning)
        ctx.record_output(out, role="test")
        ctx.warn("données absentes")
        progress.step("un")
        progress.step("deux")
    screen = capsys.readouterr()
    assert "All-NaN" not in screen.out + screen.err and "sortie [test]" not in screen.out
    assert "données absentes" in screen.out and "avancement essai : 2/2 (100 %)" in screen.out
    log = (ctx.run_dir / "run.log").read_text(encoding="utf-8")
    assert log.count("All-NaN") == 1 and "sortie [test]" in log
    manifest = json.loads((ctx.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert sum(manifest["python_warnings"].values()) >= 1


def test_remaining_time_waits_for_the_warmup(caplog):
    log = logging.getLogger("essai.avancement")
    with caplog.at_level(logging.INFO, logger="essai.avancement"):
        progress = Progress(log, 4, "essai", warmup=2, every=0)
        for _ in range(4):
            progress.step()
    assert ["reste" in r.getMessage() for r in caplog.records] == [False, True, True, False]
