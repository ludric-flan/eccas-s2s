"""Classes SPI : classe dominante rapportée à sa climatologie (D56)."""
import numpy as np
import pytest
import xarray as xr

from eccas_s2s.viz.ceeac_maps import (RCC_BINS, SPI_CLASS_BINS, SPI_CLASS_CLIMATOLOGY,
                                      SPI_CLASS_COLORS, dominant_category)

CATS = ("BN", "NN", "AN")
CLIM = [SPI_CLASS_CLIMATOLOGY[c] for c in CATS]
FLOORS = [SPI_CLASS_BINS[c][0] for c in CATS]


@pytest.mark.parametrize("probabilities, shown, category", [
    ((16, 68, 16), False, None),      # la climatologie ne dit rien : blanc
    ((32, 60, 8), True, 0),           # risque sec doublé, « normal » pourtant le plus probable
    ((8, 60, 32), True, 2),
    ((10, 80, 10), True, 1),          # une saison normale se prévoit aussi
    ((14, 72, 14), False, None),
    ((21, 58, 21.5), True, 2),
    ((55, 40, 5), True, 0),
])
def test_spi_class_shown_on_the_map(probabilities, shown, category):
    values = np.array(probabilities, dtype=float)[:, None]
    index, visible = dominant_category(values, CLIM, FLOORS)
    assert bool(visible[0]) is shown
    if shown:
        assert int(index[0]) == category


def test_equal_categories_keep_the_highest_probability():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([2, 2, 2], size=4000).T * 100
    index, visible = dominant_category(p)
    assert (visible == (p.max(axis=0) >= RCC_BINS[0] - 1e-9)).all()
    assert (index[visible] == p.argmax(axis=0)[visible]).all()


def test_floors_are_the_tercile_floor_in_odds():
    odds = lambda p: p / (100 - p)
    gain = odds(40) / odds(100 / 3)
    for cat, clim in SPI_CLASS_CLIMATOLOGY.items():
        exact = 100 * gain * odds(clim) / (1 + gain * odds(clim))
        assert abs(SPI_CLASS_BINS[cat][0] - exact) < 1
        assert len(SPI_CLASS_COLORS[cat]) == len(SPI_CLASS_BINS[cat]) - 1


def test_a_cell_without_gamma_has_no_spi_class():
    from eccas_s2s.calibrate.base import RawEnsemble
    from eccas_s2s.products.forecast import _spi_classes

    rng = np.random.default_rng(1)
    hind = xr.DataArray(rng.gamma(4, 50, (24, 10, 1, 2)),
                        dims=("year", "number", "latitude", "longitude"))
    hind[..., 1] = 0.0                                   # maille de désert
    prob = _spi_classes(RawEnsemble(hind.isel(year=0)), None, "number", True, hind)
    assert bool(prob.isel(longitude=1).isnull().all())
    assert float(prob.isel(longitude=0).sum()) == pytest.approx(1.0)
