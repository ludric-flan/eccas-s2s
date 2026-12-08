"""Références des scores (D57) : une prévision sans information vaut zéro, biais ou pas."""
import numpy as np
import pytest
import xarray as xr

from eccas_s2s.calibrate.base import EnsembleDistribution, RawEnsemble
from eccas_s2s.products.raw_products import SPI_CLASS_PROBABILITIES
from eccas_s2s.validate.product_scores import ObservationContext, product_maps, score_fields
from eccas_s2s.validate.scores import rps_scores

YEARS = np.arange(1993, 2017)
GRID = {"latitude": np.arange(20) + 0.5, "longitude": np.arange(20) + 10.5}


def _da(values, dims=("year", "latitude", "longitude")):
    coords = {"year": YEARS, "number": np.arange(values.shape[1]) if "number" in dims else [0],
              **GRID}
    return xr.DataArray(values, dims=dims, coords={d: coords[d] for d in dims})


@pytest.fixture(scope="module")
def world():
    """Pluies gamma, un signal commun et des membres qui en voient une partie."""
    rng = np.random.default_rng(3)
    signal = rng.normal(size=(24, 20, 20))
    rain = lambda z: 300 + 60 * z
    obs = _da(rain(0.5 * signal + 0.87 * rng.normal(size=signal.shape)))
    members = _da(rain(0.5 * signal[:, None] + 0.87 * rng.normal(size=(24, 25, 20, 20))),
                  ("year", "number", "latitude", "longitude"))
    ctx = ObservationContext(obs, "precip", "season", {"exceedance_mm": {"season": [330]}})
    return obs, members, ctx


def _median(maps, product, metric):
    return float(maps[product][metric].median())


def test_climatology_is_worth_zero_for_every_product(world):
    obs, _, ctx = world
    classes = xr.concat([xr.full_like(obs, p) for p in SPI_CLASS_PROBABILITIES],
                        dim=xr.DataArray(["BN", "NN", "AN"], dims="category", name="category"))
    event = (obs > 330).astype(float)
    maps = score_fields({"spi_classes": classes, "spi": xr.zeros_like(obs),
                         "cumul": ctx.climatology, "depassement_330mm": event.mean("year")
                         .broadcast_like(event)}, ctx)
    assert _median(maps, "spi_classes", "rpss") == pytest.approx(0, abs=1e-6)
    assert _median(maps, "spi", "msess") == pytest.approx(0, abs=1e-6)
    assert _median(maps, "cumul", "msess") == pytest.approx(0, abs=1e-6)
    assert _median(maps, "depassement_330mm", "bss") == pytest.approx(0, abs=1e-6)
    # contre 1/3 par classe, la même prévision vide gagnerait 0,17
    assert float(rps_scores(classes, ctx.spi_classes)["rpss"].median()) > 0.12


def test_a_constant_bias_does_not_change_a_raw_anomaly(world):
    _, members, ctx = world
    kinds = dict(products=["anomalie", "cumul"])
    fair = product_maps(RawEnsemble(members), ctx, **kinds)
    biased = product_maps(RawEnsemble(members + 400), ctx, **kinds)
    for product in ("anomalie", "cumul"):
        assert _median(biased, product, "acc") == pytest.approx(_median(fair, product, "acc"),
                                                                abs=1e-6)
    assert _median(fair, "anomalie", "acc") > 0.3
    assert _median(biased, "cumul", "msess") < -10                # la valeur, elle, reste fausse


def test_calibrated_spi_is_read_in_the_observed_gamma(world):
    obs, members, ctx = world
    assert float(abs(ctx.spi_of(obs) - ctx.spi).max()) == pytest.approx(0, abs=1e-9)
    # même ensemble sans biais, lu comme brut puis comme calibré : valeurs proches (le
    # second connaît ici la vraie moyenne, d'où un léger avantage)
    raw = product_maps(RawEnsemble(members), ctx, products=["spi"])
    calibrated = product_maps(EnsembleDistribution(members), ctx, products=["spi"])
    assert _median(raw, "spi", "msess") > 0.05
    assert _median(calibrated, "spi", "msess") == pytest.approx(_median(raw, "spi", "msess"),
                                                                abs=0.06)


def test_normals_are_read_back_with_their_names(tmp_path, monkeypatch):
    """Les normales sont écrites en CF (coordonnées codées en entiers) : relues avec leurs noms."""
    from eccas_s2s.io.netcdf import save
    from eccas_s2s.operations import obs_chirps, obs_era5

    ds = xr.Dataset({"mean": (("variable", "calendar_key", "latitude", "longitude"),
                              np.arange(3 * 2 * 400.).reshape(3, 2, 20, 20))},
                    coords={"variable": ["tmean", "tmax", "tmin"],
                            "calendar_key": ["month_01", "season_11"], **GRID})
    path = save(ds, tmp_path / "normals.nc")
    for module in (obs_chirps, obs_era5):
        monkeypatch.setattr(module, "derived_paths", lambda cfg: {"normals_0p25": path})
    tmax = obs_era5.load_normals(None, "tmax")["mean"].sel(calendar_key="season_11")
    np.testing.assert_allclose(tmax, ds["mean"].isel(variable=1, calendar_key=1))
    assert list(obs_chirps.load_normals(None, "0p25")["calendar_key"].values) == ["month_01", "season_11"]
