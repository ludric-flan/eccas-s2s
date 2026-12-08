"""
Reuse of the hindcast scores, one initialisation month at a time (decision D54).

The skill of a November initialisation is measured on the hindcasts 1993-2016 of
November. It does not depend on the year being forecast: as long as the centres
do not change their system, the scores computed for November 2026 are those of
November 2027. Computing them costs hours (calibration of eight models with ten
methods, verification of the multi-model), so the rule is:

* scores already computed for this initialisation month, from **the same data
  and the same settings**: they are reused;
* initialisation month never verified, or anything changed: they are computed.
  There is no third case — a forecast is never published with the scores of
  another month.

"The same data" is checked on the data, not on a version number. Each target
period of each block (tree, model, scale, variable) carries a **signature**: a
digest of the hindcast values, of the observed values they are scored against,
of the CEEAC shapefile, of the product thresholds and of the metrics. A new C3S
system, a re-downloaded hindcast with one more member or a new threshold changes
the signature, and the block is computed again. The multi-model adds the methods
of the register, the weights and the dry mask.

The dry mask is not part of the signature of a model: it does not touch the
score netCDFs, only their summary, which is always rebuilt with the mask in
force (:mod:`eccas_s2s.operations.dry_season`).

The signatures live in ``<output_root>/skill/<cycle>/hindcast_scores.json``.
:data:`SCORING_VERSION` must be increased whenever a change of the code changes
the scores themselves; every stored score then stops being reusable.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from eccas_s2s.io.netcdf import open_cf, save as save_cf
from eccas_s2s.obs.climatology import AGGREGATION, obs_period_totals
from eccas_s2s.operations import c3s_totals
from eccas_s2s.operations.dry_season import _archives
from eccas_s2s.settings import load_cycle

#: to be increased when the code changes the value of a score (2: references of
#: the SPI, of its classes and of the raw anomaly, D57)
SCORING_VERSION = 2
STATE_FILE = "hindcast_scores.json"
MONTHS_FR = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
             "septembre", "octobre", "novembre", "décembre")


# ----------------------------------------------------------------- signatures
def _digest(*parts) -> str:
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def array_digest(da: xr.DataArray) -> str:
    """Digest of the values of a field (single precision) and of its axes."""
    da = da.transpose(*sorted(str(d) for d in da.dims))
    h = hashlib.sha256()
    for dim in da.dims:
        h.update(f"{dim}:{da.sizes[dim]}".encode())
        # the label of a member says nothing; a year or a latitude does
        if dim != "number" and dim in da.coords:
            h.update(np.round(np.asarray(da[dim].values, dtype="float64"), 4).tobytes())
    h.update(np.ascontiguousarray(da.values, dtype="float32").tobytes())
    return h.hexdigest()[:20]


class Signatures:
    """Signatures of the blocks of one cycle; the data are read once per run."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._hindcast: dict = {}
        self._observed: dict = {}
        shp = Path(cfg.raw["paths"]["shapefile"])
        self._shape = (hashlib.sha256(shp.read_bytes()).hexdigest()[:20] if shp.exists()
                       else str(shp))

    def hindcast(self, model: str, variable: str, stream: str) -> tuple[dict, tuple]:
        """``({period: digest}, years)`` of the hindcast totals of one C3S model."""
        key = (model, variable, stream)
        if key not in self._hindcast:
            da = c3s_totals.load_totals(self.cfg, model, "hindcast", variable, stream).load()
            self._hindcast[key] = (
                {str(k): array_digest(da.sel(period=k, drop=True).reset_coords(drop=True))
                 for k in da["period"].values},
                tuple(int(y) for y in da["year"].values))
        return self._hindcast[key]

    def observed(self, variable: str, period, years: tuple, resolution: str) -> str:
        """Digest of the observed values of one period over the hindcast years."""
        key = (variable, period.key, years, resolution)
        if key not in self._observed:
            dekads, months = _archives(self.cfg, variable, resolution)
            obs = obs_period_totals(dekads, months, [period], list(years),
                                    how=AGGREGATION[variable]).load()
            self._observed[key] = array_digest(
                obs.sel(period=period.key, drop=True).reset_coords(drop=True))
        return self._observed[key]

    def _common(self, kind: str, variable: str, scale: str, metrics) -> dict:
        thresholds = {k: v for k, v in (self.cfg.thresholds.get(variable) or {}).items()
                      if k != "dry_mask"}
        return {"version": SCORING_VERSION, "kind": kind, "variable": variable, "scale": scale,
                "init_month": self.cfg.init_date.month, "shapefile": self._shape,
                "thresholds": thresholds, "cross_validation": self.cfg.cv_scheme,
                "metrics": metrics if isinstance(metrics, str) else sorted(metrics)}

    def model(self, kind: str, model: str, variable: str, scale: str, stream: str, periods,
              metrics="deciding", families=()) -> dict[str, str]:
        """``{period: signature}`` of one C3S model, raw or calibrated."""
        digests, years = self.hindcast(model, variable, stream)
        common = self._common(kind, variable, scale, metrics)
        resolution = "1p0" if kind == "raw" else "0p25"
        return {p.key: _digest(common, sorted(families), digests[p.key],
                               self.observed(variable, p, years, resolution))
                for p in periods if p.scale == scale and p.key in digests}

    def multimodel(self, kind: str, streams: dict, variable: str, scale: str, periods,
                   metrics, schemes, methods: dict, weights: dict,
                   dry_settings: dict) -> dict[str, str]:
        """
        ``{period: signature}`` of the multi-model.

        ``streams`` maps each model to the stream it is read from, ``methods``
        each (model, product) to its recommended method, ``weights`` each period
        to its skill weights.
        """
        common = self._common(kind, variable, scale, metrics)
        resolution = "1p0" if kind == "raw" else "0p25"
        out = {}
        for p in periods:
            data = {m: self.hindcast(m, variable, s) for m, s in streams.items()}
            if not all(p.key in digests for digests, _ in data.values()):
                continue
            years = tuple(sorted(set.intersection(*[set(y) for _, y in data.values()])))
            out[p.key] = _digest(
                common, sorted(schemes), {m: digests[p.key] for m, (digests, _) in data.items()},
                self.observed(variable, p, years, resolution),
                {f"{m}|{name}": method for (m, name), method in methods.items()},
                {m: round(float(w), 5) for m, w in (weights.get(p.key) or {}).items()},
                dry_settings)
        return out


# ---------------------------------------------------------------------- state
def block_name(kind: str, system: str, model: str, scale: str, variable: str) -> str:
    return f"{kind}/{system}_{model}/{scale}/{variable}"


def _skill_root(cfg, cycle: str) -> Path:
    return cfg.output_root / "skill" / cycle


def block_files(cfg, cycle: str, block: str) -> list[Path]:
    """
    Score netCDFs of a block, ``skill/<cycle>/<kind>/netcdf/<system>_<model>/…``.

    The weighting schemes of the multi-model are computed together and form one
    block, ``mme_all``: its files are those of ``mme_equal``, ``mme_skill``…
    """
    kind, branch, rest = block.split("/", 2)
    root = _skill_root(cfg, cycle) / kind / "netcdf"
    return sorted(f for folder in root.glob(f"{branch.replace('mme_all', 'mme_*')}/{rest}")
                  for f in folder.rglob("*.nc"))


def read_state(cfg, cycle: str) -> dict:
    path = _skill_root(cfg, cycle) / STATE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_state(cfg, state: dict) -> None:
    path = _skill_root(cfg, cfg.cycle_id) / STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False, sort_keys=True),
                   encoding="utf-8")
    tmp.replace(path)


def record(cfg, block: str, signatures: dict[str, str], run_id: str,
           computed_in: str | None = None) -> None:
    """Remember that the scores of a block are on disk, complete, with these signatures."""
    state = read_state(cfg, cfg.cycle_id)
    state[block] = {"periods": dict(signatures), "run_id": run_id,
                    "computed_in": computed_in or cfg.cycle_id,
                    "recorded_utc": f"{_dt.datetime.now(_dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}"}
    _write_state(cfg, state)


def forget(cfg, block: str) -> None:
    """Called before a block is computed: an interrupted run must not look complete."""
    state = read_state(cfg, cfg.cycle_id)
    if state.pop(block, None) is not None:
        _write_state(cfg, state)


def same_month_cycles(cfg) -> list[str]:
    """This cycle, then the other cycles of the same initialisation month, newest first."""
    root = cfg.output_root / "skill"
    others = sorted((d.name for d in root.glob(f"[0-9][0-9][0-9][0-9]{cfg.init_date:%m}")
                     if d.is_dir() and d.name != cfg.cycle_id), reverse=True)
    return [cfg.cycle_id, *others]


def find(cfg, block: str, wanted: dict[str, str]) -> str | None:
    """Cycle whose stored scores answer **every** wanted period, or ``None``: compute."""
    if not wanted:
        return None
    for cycle in same_month_cycles(cfg):
        stored = read_state(cfg, cycle).get(block, {}).get("periods", {})
        if all(stored.get(k) == s for k, s in wanted.items()) \
                and block_files(cfg, cycle, block):
            return cycle
    return None


def adopt(cfg, block: str, source: str, wanted: dict[str, str], ctx) -> int:
    """
    Copy the score netCDFs of a block from another cycle of the same month.

    The values are untouched; the labels, the dates and the time axis become
    those of the present cycle ("NDJ 2027-28"), and ``scores_computed_in`` says
    where the numbers come from.
    """
    from eccas_s2s.core.periods import period_from_key

    origin = read_state(cfg, source)[block]
    src, dst = _skill_root(cfg, source), _skill_root(cfg, cfg.cycle_id)
    init = cfg.init_date
    files = block_files(cfg, source, block)
    for f in files:
        with open_cf(f) as ds:
            ds = ds.load()
        keys = [str(k) for k in ds["period"].values if str(k) in wanted]
        periods = [period_from_key(k, init.month) for k in keys]
        ds = ds.sel(period=keys).drop_vars(["time", "time_bnds"], errors="ignore")
        ds = ds.assign_coords(
            label=("period", [p.label(init.year) for p in periods]),
            label_fr=("period", [p.label_fr(init.year, with_dates=True) for p in periods]))
        ds.attrs.update({"init_date": str(init.date()), "cycle_init_date": str(init.date()),
                         "scores_computed_in": origin["computed_in"]})
        path = save_cf(ds, dst / f.relative_to(src), init_year=init.year, init_month=init.month)
        ctx.record_output(path, role="skill_netcdf_reused", source_cycle=source)
    record(cfg, block, wanted, origin["run_id"], origin["computed_in"])
    return len(files)


def reuse_or_none(cfg, block: str, wanted: dict[str, str], ctx, source: str | None = None
                  ) -> str | None:
    """
    Make the scores of a block available in this cycle when they exist somewhere.

    Returns the cycle they come from, or ``None`` when they must be computed —
    and says which of the two on screen.
    """
    source = source or find(cfg, block, wanted)
    if source is None:
        ctx.log.info("%s : pas de scores réutilisables pour l'initialisation de %s, "
                     "calcul obligatoire", block, MONTHS_FR[cfg.init_date.month - 1])
        return None
    if source == cfg.cycle_id:
        ctx.log.info("%s : scores déjà calculés pour ce cycle, conservés", block)
    else:
        n = adopt(cfg, block, source, wanted, ctx)
        ctx.log.info("%s : scores repris du cycle %s (mêmes hindcasts, mêmes réglages), "
                     "%d fichier(s)", block, source, n)
    return source


# ------------------------------------------------------------------- coverage
def coverage(cfg, variable: str = "precip", scales=("month", "season")) -> pd.DataFrame:
    """
    Which of the twelve initialisation months have their hindcast scores.

    A cell reads ``complet (<cycle>)`` when every model (or weighting scheme
    block) has every period of the scales, ``partiel (<cycle>)`` when something
    is missing, ``à calculer`` when nothing was recorded.
    """
    expected = {s: {p.key for p in cfg.periods_for(366, (s,), full=True)} for s in scales}
    families = {"modèles bruts": ("raw", [("c3s", m) for m in cfg.c3s_models]),
                "modèles calibrés": ("calibrated", [("c3s", m) for m in cfg.c3s_models]),
                "multi-modèle brut": ("raw", [("mme", "all")]),
                "multi-modèle calibré": ("calibrated", [("mme", "all")])}
    rows = []
    for month in range(1, 13):
        cycles = sorted((d.name for d in (cfg.output_root / "skill").glob(
            f"[0-9][0-9][0-9][0-9]{month:02d}") if d.is_dir()), reverse=True)
        row = {"initialisation": MONTHS_FR[month - 1]}
        for title, (kind, members) in families.items():
            row[title] = "à calculer"
            for cycle in cycles:
                state = read_state(cfg, cycle)
                got = [(set(state.get(block_name(kind, s, m, scale, variable), {})
                            .get("periods", {})), expected[scale])
                       for s, m in members for scale in scales]
                if all(done >= needed for done, needed in got):
                    row[title] = f"complet ({cycle})"
                    break
                if any(done for done, _ in got) and row[title] == "à calculer":
                    row[title] = f"partiel ({cycle})"
        rows.append(row)
    return pd.DataFrame(rows).set_index("initialisation")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mois d'initialisation dont les scores de hindcast "
                                             "sont déjà calculés, et ceux qui restent à faire.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--variable", default="precip", choices=["precip", "t2m", "tmax", "tmin"])
    args = ap.parse_args(argv)
    print(coverage(load_cycle(args.config), args.variable).to_string())


if __name__ == "__main__":
    main()
