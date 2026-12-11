"""Sorties GeoManager (D58) : codage des couches, catégories dominantes, fichier lisible par GDAL."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eccas_s2s.operations import geomanager_export as gx

GRID = {"latitude": [0.125, 0.375], "longitude": [10.125, 10.375, 10.625]}


def _categories(values):
    """(category, latitude, longitude) en fractions, comme les produits multi-modèles."""
    values = np.asarray(values, dtype=float) / 100.0
    coords = {"category": [0, 1, 2], "latitude": GRID["latitude"][:values.shape[1]],
              "longitude": GRID["longitude"][:values.shape[2]]}
    return xr.DataArray(values, dims=("category", "latitude", "longitude"), coords=coords)


def _dry(values):
    values = np.asarray(values, dtype=bool)
    return xr.DataArray(values, dims=("latitude", "longitude"),
                        coords={"latitude": GRID["latitude"][:values.shape[0]],
                                "longitude": GRID["longitude"][:values.shape[1]]})


NO_DRY = _dry([[0, 0, 0], [0, 0, 0]])


def test_tercile_layers_follow_the_script():
    # BN, NN, AN par maille : AN fort, BN fort, NN fort, rien, 39 % AN, AN et BN à 40 %
    prob = _categories([[[20, 50, 15], [30, 26, 40]],
                        [[30, 20, 70], [40, 35, 20]],
                        [[50, 30, 15], [30, 39, 40]]])
    layers = {layer.suffix: layer for layer in gx.layers_of("terciles")}
    an = gx.encode(layers["AN"], prob, NO_DRY).values
    assert np.isnan(an[0, 1]) and an[0, 0] == pytest.approx(50)     # 30 % < 40 % : vide
    dom = gx.encode(layers["dominante"], prob, NO_DRY).values
    assert dom[0, 0] == pytest.approx(250)        # AN 50 %
    assert dom[0, 1] == pytest.approx(50)         # BN 50 %
    assert dom[0, 2] == pytest.approx(170)        # NN 70 %
    assert dom[1, 0] == pytest.approx(140)        # NN 40 %, AN et BN à 30 %
    assert dom[1, 1] == pytest.approx(239)        # AN 39 % passe le seuil 38 du script
    # AN et BN à 40 % : aucun n'a l'autre sous 33 %, NN 20 % ⇒ pas de dominante
    assert dom[1, 2] == gx.NO_DOMINANT


def test_tercile_rule_on_one_cell():
    prob = _categories([[[40]], [[30]], [[30]]])
    # BN 40 > 38 et (AN 30 < 33) ⇒ BN à 40
    assert float(gx.tercile_dominant(prob * 100).values[0, 0]) == pytest.approx(40)


def test_dry_season_and_floor_codes():
    prob = _categories([[[10, 50, 15], [30, 26, 40]],
                        [[30, 20, 70], [40, 35, 20]],
                        [[60, 30, 15], [30, 39, 40]]])
    dry = _dry([[1, 0, 0], [0, 0, 0]])
    for layer in gx.layers_of("terciles"):
        assert gx.encode(layer, prob, dry).values[0, 0] == gx.DRY_CODE
    single = _categories([[[10, 50, 15], [30, 26, 40]]] * 3).isel(category=0, drop=True)
    median = gx.layers_of("depassement_median")[0]
    values = gx.encode(median, single, dry).values
    assert values[0, 0] == gx.DRY_CODE and np.isnan(values[0, 2])   # 15 % < 35 %
    exceed = gx.layers_of("depassement_300mm")[0]
    values = gx.encode(exceed, single, dry).values
    assert values[0, 0] == gx.EXCEEDANCE_DRY_CODE == -10 and values[0, 2] == pytest.approx(15)
    anomaly = gx.layers_of("anomalie")[0]
    field = xr.DataArray([[-5.0, 1.0, 20.0], [0.0, 3.0, -40.0]], dims=("latitude", "longitude"),
                         coords=GRID)
    values = gx.encode(anomaly, field, dry).values
    assert values[0, 0] == gx.ANOMALY_DRY_CODE == -300 and values[0, 1] == 1.0
    total = gx.layers_of("cumul")[0]
    assert gx.encode(total, field, dry).values[0, 0] == gx.TOTAL_DRY_CODE == -10


def test_spi_dominant_compares_with_16_68_16():
    # sec 30 % (presque le double de 16 %) l'emporte sur normal 60 % ; normal 80 % passe 75 %
    prob = _categories([[[30, 10, 16]], [[60, 80, 68]], [[10, 10, 16]]])
    layers = {layer.suffix: layer for layer in gx.layers_of("spi_classes")}
    dom = gx.encode(layers["dominante"], prob, _dry([[0, 0, 0]])).values[0]
    assert dom[0] == pytest.approx(30)
    assert dom[1] == pytest.approx(180)
    assert dom[2] == gx.NO_DOMINANT                # climatologie pure
    normal = gx.encode(layers["normal"], prob, _dry([[0, 0, 0]])).values[0]
    assert np.isnan(normal[0]) and normal[1] == pytest.approx(80)


def test_style_classes_match_the_user_style():
    terciles = gx.layers_of("terciles")
    rows = gx.style_classes(terciles[0], "season")
    assert rows[0] == (2.0, gx.DRY_COLOR, "Saison sèche")
    assert [r[0] for r in rows[1:]] == [50, 60, 70, 80, 90, 100]
    assert rows[1][1] == "#FFB52E"
    dominant = gx.style_classes(terciles[3], "season")
    assert dominant[1][0] == 12 and dominant[2][2] == "BN 38–50 %"
    assert [r[0] for r in dominant[-6:]] == [250, 260, 270, 280, 290, 300]
    anomaly = gx.style_classes(gx.layers_of("anomalie")[0], "season")
    assert anomaly[0][0] == gx.ANOMALY_DRY_CODE + 1 and anomaly[-1][0] is None
    assert "reste" in gx.style_text(anomaly)


def test_written_layer_reads_like_geomanager(tmp_path):
    times = pd.Index(pd.to_datetime(["2026-11-01", "2026-12-01"]), name="time")
    stack = xr.concat([xr.DataArray(np.full((2, 3), v), dims=("latitude", "longitude"),
                                    coords=GRID) for v in (45.0, 60.0)], dim=times)
    da = gx._finalise(stack, "prob_AN")
    path = gx.write_layer(da, tmp_path / "terciles_AN.nc", {"title": "test"})
    gx.check_structure(path, "prob_AN")
    with xr.open_dataset(path) as ds:
        assert ds.lat.values[0] > ds.lat.values[-1]
        assert list(ds.time.dt.strftime("%Y-%m-%d").values) == ["2026-11-01", "2026-12-01"]
        assert ds["prob_AN"].encoding["_FillValue"] == gx.NODATA
    with xr.open_dataset(path, decode_times=False) as raw:
        # whole days and no fill value, as GeoManager's country crop needs (HTTP 500 otherwise)
        assert raw.time.dtype == np.int64 and "_FillValue" not in raw.time.encoding
        assert list(raw.time.values) == [20758, 20788]
    if gx.gdal_reads_netcdf():
        gx.check_like_geomanager(path, "prob_AN")
        import rasterio

        with rasterio.open(path) as raster:
            assert raster.count == 2 and raster.crs.to_epsg() == 4326


def test_period_files_in_lead_order(tmp_path):
    for name in ("month_m10", "month_m2", "month_m0", "notes"):
        (tmp_path / f"{name}.nc").write_text("")
    assert [p.stem for p in gx.period_files(tmp_path)] == ["month_m0", "month_m2", "month_m10"]


def test_score_classes_fixed_and_adaptive():
    rows = gx.score_classes("rpss", "precip", np.array([0.1, -0.2]), gain=False)
    assert rows[0][0] == gx.SCORE_DRY_CODE + 1
    assert [r[0] for r in rows[1:]][-1] == 1            # dernière classe du RPSS
    adaptive = gx.score_classes("bias", "precip", np.linspace(-80, 60, 50), gain=False)
    assert adaptive[-1][0] is None and len(adaptive) > 5  # échelle tirée du champ
    gains = gx.score_classes("gain_rpss", "precip", np.array([0.01]), gain=True)
    assert len(gains) > 3


def test_layers_go_under_one_cycle_folder(tmp_path):
    class Cfg:
        output_root = tmp_path
        cycle_id = "202611"
    cfg = Cfg()
    root = tmp_path / "geomanager" / "202611"
    assert gx.geomanager_root(cfg) == root
    assert gx.geomanager_dir(cfg) == root / "forecast"
    assert gx.share_root(cfg) == root / "seasonal_share"
    assert gx.skill_root(cfg) == root / "skill"


def _class_midpoints(rows, vmin):
    """Une valeur au milieu de chaque classe colorée (ligne sèche exclue)."""
    bounds = [r[0] for r in rows[1:]]
    out, low = [], None
    for i, (bound, colour, _) in enumerate(rows[1:]):
        if bound is None:                  # classe « > borne » : une demi-classe au-dessus
            prev = [b for b in bounds if b is not None]
            out.append((low + (prev[-1] - prev[-2]) / 2, colour))
            continue
        if low is None:                    # classe « < borne » : une demi-classe en dessous
            nxt = next((b for b in bounds[i + 1:] if b is not None), bound + 1)
            lo = max(vmin, bound - (nxt - bound))
        else:
            lo = low
        if i == 0 and bound <= vmin:
            low = bound
            continue
        out.append(((lo + bound) / 2, colour))
        low = bound
    return out


CASES = [(p, s) for p in ["spi", "anomalie", "cumul", "depassement_300mm", "terciles",
                          "spi_classes", "categorie_AN"] for s in ["month", "season"]]


@pytest.mark.parametrize("product,scale", CASES)
def test_every_class_keeps_its_colour_in_geomanager(product, scale):
    """GeoManager spreads 256 colours between the integer min and max of its style."""
    for layer in gx.layers_of(product):
        rows, (lo, hi) = gx.product_scale(layer, scale)
        vmin, vmax, rows = gx.geomanager_range(rows, layer.dry_value, lo, hi, layer.style_min)
        assert isinstance(vmin, int) and isinstance(vmax, int)
        assert gx.geomanager_colour([layer.dry_value], rows, vmin, vmax) == [gx.DRY_COLOR]
        for value, colour in _class_midpoints(rows, vmin):
            if layer.dominant and value < gx.NO_DOMINANT + 2:
                continue
            assert gx.geomanager_colour([value], rows, vmin, vmax) == [colour], (layer, value)


def test_spi_dry_code_close_to_its_scale():
    """With −999 the whole SPI fell into GeoManager's last colour (seen on 11/12/2026)."""
    spi = gx.layers_of("spi")[0]
    assert spi.dry_value == gx.SPI_DRY_CODE == -10
    rows, (lo, hi) = gx.product_scale(spi, "season")
    vmin, vmax, rows = gx.geomanager_range(rows, spi.dry_value, lo, hi, spi.style_min)
    assert (vmin, vmax) == (-4, 3)
    assert gx.geomanager_colour([-10], rows, vmin, vmax) == [gx.DRY_COLOR]   # −10 ramené au gris
    sample = np.linspace(-2.99, 2.99, 2000)
    expected = [next(c for b, c, _ in rows[1:] if b is None or v <= b) for v in sample]

    def share_right(vmin):
        return np.mean(np.array(gx.geomanager_colour(sample, rows, vmin, 3)) ==
                       np.array(expected))
    assert share_right(-4) > 0.95 > 0.90 > share_right(-10)
    # the old setting: min −999, every SPI value in the last colour
    assert len(set(gx.geomanager_colour([-1.5, 0.0, 1.0], rows, -999, 3))) == 1


def test_score_scale_keeps_the_classes():
    rows, (lo, hi) = gx.score_scale("rpss", "precip", np.array([0.1, -0.2]), gain=False)
    vmin, vmax, rows = gx.geomanager_range(rows, gx.SCORE_DRY_CODE, lo, hi)
    assert (vmin, vmax) == (-1, 1)
    assert gx.geomanager_colour([gx.SCORE_DRY_CODE], rows, vmin, vmax) == [gx.DRY_COLOR]
    for value, colour in _class_midpoints(rows, vmin):
        assert gx.geomanager_colour([value], rows, vmin, vmax) == [colour]


def test_continuous_dry_codes_close_to_their_scale():
    """With −999, a −45 mm anomaly showed as −40 to −30 mm and 2.5 % as 5–10 % (11/12/2026)."""
    cases = [("anomalie", "month", (-300, 125), [-120.0, -45.0, -25.0, 0.0, 35.0, 90.0]),
             ("anomalie", "season", (-300, 175), [-140.0, -60.0, -24.0, 20.0, 45.0, 120.0]),
             ("cumul", "month", (-10, 600), [5.0, 22.0, 48.0, 140.0, 240.0, 450.0]),
             ("cumul", "season", (-10, 1300), [20.0, 45.0, 95.0, 280.0, 480.0, 850.0]),
             ("depassement_300mm", "month", (-10, 100), [2.5, 12.5, 47.5, 97.5]),
             ("depassement_600mm", "season", (-10, 100), [2.5, 52.5])]
    for product, scale, bounds, values in cases:
        layer = gx.layers_of(product)[0]
        rows, (lo, hi) = gx.product_scale(layer, scale)
        vmin, vmax, rows = gx.geomanager_range(rows, layer.dry_value, lo, hi)
        assert (vmin, vmax) == bounds
        old_min = int(gx.DRY_CODE_CONTINUOUS)
        old_rows = [(old_min + 1, gx.DRY_COLOR, "Saison sèche")] + rows[1:]
        new = gx.geomanager_colour(values, rows, vmin, vmax)
        old = gx.geomanager_colour(values, old_rows, old_min, vmax)
        expected = []
        for v in values:                       # classe de la valeur, sans palette
            expected.append(next(c for b, c, _ in rows[1:] if b is None or v <= b))
        assert new == expected
        assert old != expected                 # l'ancien codage décalait des classes


def test_dry_colour_limit_flags_values_painted_grey():
    """The warning counts the real values GeoManager would paint like the dry season."""
    anomaly = gx.layers_of("anomalie")[0]
    rows, (lo, hi) = gx.product_scale(anomaly, "season")
    vmin, vmax, rows = gx.geomanager_range(rows, anomaly.dry_value, lo, hi)
    limit = gx.dry_colour_limit(rows, vmin, vmax)
    assert -300 < limit < -298                               # one palette step above −300
    assert gx.geomanager_colour([limit - 0.01], rows, vmin, vmax) == [gx.DRY_COLOR]
    assert gx.geomanager_colour([limit + 0.01], rows, vmin, vmax) != [gx.DRY_COLOR]
    spi = gx.layers_of("spi")[0]
    rows, (lo, hi) = gx.product_scale(spi, "month")
    vmin, vmax, rows = gx.geomanager_range(rows, spi.dry_value, lo, hi, spi.style_min)
    assert gx.dry_colour_limit(rows, vmin, vmax) == pytest.approx(-4 + 7 / 256)
