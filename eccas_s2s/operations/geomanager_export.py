"""
Sorties GeoManager : produits multi-modèles, part du total annuel et cartes de skill (E8).

Les produits de l'étape ``multimodel`` sont écrits un fichier par période :
``mme/<cycle>/<kind>/<variable>/<échelle>/<schéma>/<produit>/season_m1.nc``. Un
GeoManager lit, lui, **une couche par fichier, toutes les échéances sur l'axe
du temps** : un seul import propose alors les quatre saisons (ou les six mois)
d'un coup. Ce module réécrit chaque produit sous cette forme, sur le modèle du
script ``preparer_terciles_capc.py`` du CAPC-AC :

* une seule variable par fichier (le pilote netCDF de GDAL ouvrirait sinon des
  sous-jeux de données), sur ``(time, lat, lon)``, latitudes décroissantes,
  ``float32``, ``_FillValue`` −9999 et CRS EPSG:4326 écrit par rioxarray ;
* ``time`` = premier jour de la période (1ᵉʳ jour du premier mois d'une saison) ;
* la **saison sèche est écrite dans la couche**, avec un code que le style
  GeoManager peint en gris : 1 pour les probabilités montrées à partir d'un
  seuil (terciles, classes SPI, catégories, quintiles, médiane) et pour les
  cartes de catégorie dominante ; pour les champs continus, où 1 serait une
  valeur possible, un code près de l'échelle de la carte, car GeoManager
  répartit 256 couleurs entre le minimum et le maximum entiers de son style :
  −10 pour le SPI (style −4 à 3), le cumul et les dépassements d'un seuil en
  mm, −300 pour l'anomalie ; −999 pour les scores (style −1 à 1) ;
* ce que la carte PNG laisse en blanc faute de signal est laissé vide
  (transparent) ; ce qu'elle colore est gardé tel quel ;
* les attributs globaux reprennent ceux des netCDF du run ``multimodel``
  (modèles, poids, méthodes de calibration, masque sec, provenance), y
  ajoutent les dates des périodes, le codage de la couche et les classes de
  couleur de la carte PNG, prêtes à recopier dans un style GeoManager.

Les cartes de catégorie dominante suivent les règles de leurs cartes :

* **terciles** : celles de ``preparer_terciles_capc.py`` (``plot_tercile_summary``
  de la chaîne de référence) — AN si pA > 38 et (pB < 33 ou pN > 33), BN de
  même, NN si pN > 38 et pA, pB < 33 ; code p, 100 + p, 200 + p ;
* **classes SPI** : la règle D56 des cartes — la classe dont les chances
  montent le plus par rapport à 16 / 68 / 16 %, montrée à partir de 20 % (sec,
  humide) ou de 75 % (normal) ; même codage.

La part du total annuel et **toutes les cartes de skill** (modèles bruts et
calibrés, gains, multi-modèle) ont aussi leur couche : les scores sont déjà un
fichier par métrique avec toutes les périodes ; la couche y ajoute la saison
sèche hachurée sur la carte (code −999), un fichier par catégorie s'il y en a,
et les classes de couleur de la carte.

Tout va sous ``OUTPUTS_OSF/geomanager/<cycle>/`` :

* ``forecast/<kind>/<variable>/<échelle>/<schéma>/<couche>_<échelle>_<kind>_<schéma>_<cycle>.nc`` ;
* ``seasonal_share/<variable>/<échelle>/seasonal_share_<échelle>_<cycle>.nc`` ;
* ``skill/<raw|calibrated|gain>/<système>_<modèle>/<variable>/<échelle>/<métrique>[_<cat>]_<produit>_<échelle>_<système>_<modèle>_<kind>[_<méthode>]_<cycle>.nc``.

Les cartes de skill écrivent leur couche en même temps que leur PNG
(``plot_skill_raw.run(geomanager=True)``), la part du total annuel aussi ;
``run(families=...)`` les écrit pour un cycle déjà tracé, sans redessiner.
"""
from __future__ import annotations

import argparse
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from eccas_s2s import __version__
from eccas_s2s.core.periods import period_from_key
from eccas_s2s.io.netcdf import open_cf
from eccas_s2s.operations.multimodel import SCHEMES, multimodel_dir
from eccas_s2s.provenance import RunContext
from eccas_s2s.settings import load_cycle
from eccas_s2s.viz import ceeac_maps as maps

NODATA = -9999.0
#: saison sèche dans une couche de probabilité montrée à partir d'un seuil, et
#: dans une carte de catégorie dominante (convention de preparer_terciles_capc.py)
DRY_CODE = 1.0
#: saison sèche d'un score (−1 à 1), et code par défaut d'un champ continu
DRY_CODE_CONTINUOUS = -999.0
#: Saison sèche des champs continus, où 1 serait une valeur possible : un code
#: près de l'échelle de la carte. GeoManager répartit 256 couleurs entre le
#: minimum et le maximum de son style : avec −999, tout le SPI tombait dans la
#: dernière couleur, et 6 à 35 % des mailles des autres champs dans une classe
#: voisine (11/12/2026).
#: SPI déterministe (classes de 0,25 sur −3 à 3)
SPI_DRY_CODE = -10.0
#: minimum du style du SPI : GeoManager (254 pas) et large_image (256) ne
#: découpent pas la palette au même pas, et l'écart grandit avec la distance au
#: minimum ; à −4, 2 % des mailles changent de classe (10 % à −10). Le −10,
#: en dessous, prend la première couleur, celle de la saison sèche
SPI_STYLE_MIN = -4.0
#: dépassements d'un seuil en mm (classes de 5 % sur 0–100)
EXCEEDANCE_DRY_CODE = -10.0
#: cumul (classes à partir de 10 mm par mois, 25 mm par saison ; jamais < 0)
TOTAL_DRY_CODE = -10.0
#: anomalie (classes de 10 mm par mois, 25 mm par saison) : −300 reste sous les
#: anomalies prévues (−190 mm par mois, −240 mm par saison au plus en 202609 et
#: 202611) ; un avertissement signale toute valeur peinte comme la saison sèche
ANOMALY_DRY_CODE = -300.0
#: aucune catégorie dominante
NO_DOMINANT = 10.0
DRY_COLOR = "#BEBEBE"
NO_DOMINANT_COLOR = "#FFFFFF"
#: règles de la carte sommaire des terciles (preparer_terciles_capc.py)
TERCILE_DOMINANT_HIGH = 38.0
TERCILE_DOMINANT_LOW = 33.0
#: décalage du code de chaque catégorie dans une carte de catégorie dominante
CODE_OFFSET = (0.0, 100.0, 200.0)

PERIOD_KEY = re.compile(r"^(decade|month|season)_m\d+(_d\d)?$")
KIND_FR = {"raw": "brute", "calibrated": "calibrée"}
SCHEME_FR = {"equal": "poids égaux", "sqrt_members": "poids √(membres)",
             "skill": "poids proportionnels au skill"}
SCALE_FR = {"decade": "décade", "month": "mois", "season": "saison (3 mois)"}


@dataclass(frozen=True)
class Layer:
    """Une couche GeoManager tirée d'un produit."""

    product: str
    suffix: str                     # "" pour un produit à une seule couche
    variable: str                   # nom de la variable dans le fichier
    description: str
    units: str
    category: int | None = None     # indice de catégorie, pour terciles et classes SPI
    floor: float | None = None      # % sous lequel la maille reste vide (blanc de la carte)
    dry_value: float = DRY_CODE_CONTINUOUS
    dominant: bool = False
    percent: bool = False           # le produit est stocké en fraction 0-1
    style_min: float | None = None  # minimum du style GeoManager, s'il n'est pas le code sec

    @property
    def name(self) -> str:
        return f"{self.product}_{self.suffix}" if self.suffix else self.product


TERCILE_CODES = ("BN", "NN", "AN")
TERCILE_TEXT = {"BN": "Probabilité en dessous de la normale (tercile inférieur)",
                "NN": "Probabilité proche de la normale (tercile central)",
                "AN": "Probabilité au-dessus de la normale (tercile supérieur)"}
SPI_CODES = ("sec", "normal", "humide")
SPI_TEXT = {"sec": "Probabilité de la classe sèche, SPI < −1 (climatologie 16 %)",
            "normal": "Probabilité de la classe normale, −1 ≤ SPI ≤ +1 (climatologie 68 %)",
            "humide": "Probabilité de la classe humide, SPI > +1 (climatologie 16 %)"}
SINGLE_TEXT = {"categorie_AN": "Probabilité de la catégorie au-dessus de la normale (> q67 observé)",
               "categorie_BN": "Probabilité de la catégorie en dessous de la normale (< q33 observé)",
               "categorie_NN": "Probabilité de la catégorie proche de la normale",
               "quintile_bas": "Probabilité du quintile inférieur (20 % les plus secs)",
               "quintile_haut": "Probabilité du quintile supérieur (20 % les plus humides)",
               "depassement_median": "Probabilité de dépasser la médiane observée"}


def layers_of(product: str) -> list[Layer]:
    """Les couches qu'un produit donne, avec leur codage."""
    if product == "terciles":
        floor = float(maps.RCC_BINS[0])
        return [Layer(product, c, f"prob_{c}", TERCILE_TEXT[c], "%", i, floor, DRY_CODE,
                      percent=True) for i, c in enumerate(TERCILE_CODES)] + [
            Layer(product, "dominante", "dominante", "Catégorie dominante des terciles", "code",
                  dry_value=DRY_CODE, dominant=True, percent=True)]
    if product == "spi_classes":
        return [Layer(product, c, f"prob_{c}", SPI_TEXT[c], "%", i,
                      float(maps.SPI_CLASS_BINS[t][0]), DRY_CODE, percent=True)
                for i, (c, t) in enumerate(zip(SPI_CODES, TERCILE_CODES))] + [
            Layer(product, "dominante", "dominante",
                  "Classe SPI dominante (chances rapportées à 16 / 68 / 16 %)", "code",
                  dry_value=DRY_CODE, dominant=True, percent=True)]
    if product in maps.PRODUCT_CMAP:
        return [Layer(product, "", product, SINGLE_TEXT.get(product, product), "%",
                      floor=float(maps.PROBABILITY_LEVELS[0]), dry_value=DRY_CODE,
                      percent=True)]
    if product.startswith("depassement_"):
        threshold = product.replace("depassement_", "")
        return [Layer(product, "", product, f"Probabilité que le cumul dépasse {threshold}",
                      "%", dry_value=EXCEEDANCE_DRY_CODE, percent=True)]
    if product == "cumul":
        return [Layer(product, "", product, "Cumul de pluie prévu (moyenne pondérée)", "mm",
                      dry_value=TOTAL_DRY_CODE)]
    if product == "anomalie":
        return [Layer(product, "", product,
                      "Anomalie du cumul prévu par rapport à la normale CHIRPS 1991–2020", "mm",
                      dry_value=ANOMALY_DRY_CODE)]
    if product == "spi":
        return [Layer(product, "", product, "SPI prévu (cumul lu dans la loi gamma observée)",
                      "1", dry_value=SPI_DRY_CODE, style_min=SPI_STYLE_MIN)]
    return [Layer(product, "", product, product, "")]


# --------------------------------------------------------------- encodage
def encode(layer: Layer, field: xr.DataArray, dry: xr.DataArray) -> xr.DataArray:
    """Valeurs d'une couche pour une période, saison sèche et vides compris."""
    values = field * 100.0 if layer.percent else field
    if layer.dominant:
        code = (tercile_dominant(values) if layer.product == "terciles"
                else spi_dominant(values))
        return xr.where(dry, layer.dry_value, code).astype("float32")
    if layer.category is not None:
        values = values.isel(category=layer.category, drop=True)
    if layer.floor is not None:
        values = values.where(values >= layer.floor)
    return xr.where(dry, layer.dry_value, values).astype("float32")


def tercile_dominant(prob: xr.DataArray, high: float = TERCILE_DOMINANT_HIGH,
                     low: float = TERCILE_DOMINANT_LOW) -> xr.DataArray:
    """Catégorie dominante des terciles (en %), règles de ``preparer_terciles_capc.py``."""
    p_b, p_n, p_a = (prob.isel(category=i, drop=True) for i in range(3))
    mask_a = (p_a > high) & ((p_b < low) | (p_n > low))
    mask_b = (p_b > high) & ((p_a < low) | (p_n > low))
    mask_n = (p_n > high) & (p_a < low) & (p_b < low)
    valid = prob.notnull().all("category")
    code = xr.where(valid, NO_DOMINANT, np.nan)
    code = xr.where(valid & mask_b, p_b, code)
    code = xr.where(valid & mask_n, CODE_OFFSET[1] + p_n, code)
    return xr.where(valid & mask_a, CODE_OFFSET[2] + p_a, code)


def spi_dominant(prob: xr.DataArray) -> xr.DataArray:
    """Classe SPI dominante (en %), règle D56 des cartes."""
    clim = [maps.SPI_CLASS_CLIMATOLOGY[c] for c in TERCILE_CODES]
    floors = [maps.SPI_CLASS_BINS[c][0] for c in TERCILE_CODES]
    values = prob.transpose("category", ...).values
    index, shown = maps.dominant_category(values, clim, floors)
    picked = np.take_along_axis(values, index[None], axis=0)[0]
    code = np.where(shown, np.asarray(CODE_OFFSET)[index] + picked, NO_DOMINANT)
    code = np.where(np.isfinite(values).all(axis=0), code, np.nan)
    template = prob.isel(category=0, drop=True)
    return template.copy(data=code)


# ----------------------------------------------------------- classes de style
def _hex(colour) -> str:
    from matplotlib.colors import to_hex

    return to_hex(colour)


def _g(x: float) -> str:
    return f"{x:g}"


def style_classes(layer: Layer, scale: str, variable: str = "precip") -> list[tuple]:
    """
    Classes de la carte PNG : ``(borne supérieure, couleur, libellé)``.

    Une borne ``None`` est la couleur « du reste des valeurs » du style. La
    première ligne est la saison sèche, au code de la couche.
    """
    return product_scale(layer, scale, variable)[0]


def product_scale(layer: Layer, scale: str, variable: str = "precip"):
    """Classes de la carte PNG et bornes ``(bas, haut)`` de son échelle."""
    dry = (layer.dry_value + 1, DRY_COLOR, "Saison sèche")
    if layer.product in ("terciles", "spi_classes"):
        spi = layer.product == "spi_classes"
        palette = maps.SPI_CLASS_COLORS if spi else maps.RCC_TERCILE_COLORS["precip"]
        bins = maps.SPI_CLASS_BINS if spi else {c: maps.RCC_BINS for c in TERCILE_CODES}
        names = SPI_CODES if spi else TERCILE_CODES

        def bands(code, offset=0.0, prefix="", first=None):
            edges = bins[code]
            out = []
            for i, colour in enumerate(palette[code]):
                lo = first if (i == 0 and first is not None) else edges[i]
                out.append((offset + edges[i + 1], colour,
                            f"{prefix}{_g(lo)}–{_g(edges[i + 1])} %"))
            return out

        if not layer.dominant:
            return [dry] + bands(TERCILE_CODES[layer.category]), (0.0, 100.0)
        rows = [dry, (NO_DOMINANT + 2, NO_DOMINANT_COLOR, "Pas de catégorie dominante")]
        for i, (code, name) in enumerate(zip(TERCILE_CODES, names)):
            first = TERCILE_DOMINANT_HIGH if not spi else None
            rows += bands(code, CODE_OFFSET[i], f"{code if not spi else name} ", first)
        return rows, (0.0, CODE_OFFSET[-1] + 100.0)

    style = maps.product_style(layer.product, scale, variable)
    cmap, norm = maps._product_norm(style)
    levels = list(style.get("levels") or [])
    if layer.product.startswith("depassement_") and layer.product != "depassement_median":
        edges = list(range(0, 101, 5))
        return [dry] + [(hi, _hex(cmap(norm(lo + 2.5))), f"{lo}–{hi} %")
                        for lo, hi in zip(edges[:-1], edges[1:])], (0.0, 100.0)
    if not levels:
        return [dry], (None, None)
    rows = [dry]
    if layer.floor is None and style.get("extend") in ("both", "min"):
        rows.append((levels[0], _hex(cmap.get_under()), f"< {_g(levels[0])}"))
    unit = " %" if layer.units == "%" else (f" {layer.units}" if layer.units not in ("1", "") else "")
    for lo, hi in zip(levels[:-1], levels[1:]):
        rows.append((hi, _hex(cmap(norm(0.5 * (lo + hi)))), f"{_g(lo)}–{_g(hi)}{unit}"))
    if style.get("extend") in ("both", "max"):
        rows.append((None, _hex(cmap.get_over()), f"> {_g(levels[-1])}{unit}"))
    if layer.percent:
        return rows, (0.0, 100.0)
    return rows, (float(levels[0]), float(levels[-1]))


#: pas des seuils dans la palette de GeoManager (RasterStyle.scale_value = 254 / (max − min)) ;
#: large_image, lui, lit la palette en 256 couleurs
GM_STEPS = 254


def geomanager_range(rows, dry_value, lo, hi, style_min=None):
    """
    Bornes entières du style GeoManager, et classes à y saisir.

    GeoManager répartit sa palette entre le minimum et le maximum du style et
    ramène les valeurs au-delà à la première ou à la dernière couleur. Le code
    sec −999 reste dans l'échelle tant que chaque classe garde au moins une
    couleur ; sinon (SPI de −3 à 3, scores de −1 à 1) le minimum est le bas de
    l'échelle de la carte : le code sec, en dessous, prend la première couleur,
    celle de la saison sèche, et la classe « < bas » disparaît. Le maximum
    dépasse le haut de l'échelle d'une classe quand la classe « > haut » a sa
    propre couleur.
    """
    if lo is None or hi is None:
        return None, None, rows
    if not any(r[0] is None for r in rows):
        # GeoManager paints what lies above the last class with its « rest » colour
        # (red by default): the PNG gives it the colour of the last class
        last = next(r for r in reversed(rows) if r[0] is not None)
        rows = list(rows) + [(None, last[1], f"> {_g(last[0])}")]
    head = 1 if dry_value is not None else 0       # ligne de la saison sèche
    bounds = [r[0] for r in rows[head:] if r[0] is not None]
    edges = sorted({float(lo), *[float(b) for b in bounds if lo <= b <= hi]})
    widths = [b - a for a, b in zip(edges[:-1], edges[1:])] or [hi - lo]
    # values above the maximum take the colour of the last class: the « > haut »
    # class (colour of the rest) keeps its colour only if the maximum lies above
    rest = next((r for r in rows if r[0] is None), None)
    last = next((r for r in reversed(rows) if r[0] is not None), None)
    top = int(np.ceil(hi))
    if rest is not None and last is not None and rest[1].lower() != last[1].lower():
        top = int(np.ceil(hi + widths[-1]))
    if dry_value is None or dry_value >= lo:      # code sec dans l'échelle (1 sur 0–100)
        return int(np.floor(min(lo, dry_value if dry_value is not None else lo))), top, rows
    bottom = int(np.floor(dry_value))
    if style_min is not None and dry_value <= style_min < lo:
        return int(np.floor(style_min)), top, rows
    if min(widths) * GM_STEPS / (top - bottom) >= 1:
        return bottom, top, rows
    bottom = int(np.floor(lo))
    kept = rows[:head] + [r for r in rows[head:] if r[0] is None or r[0] > bottom]
    return bottom, top, kept


def geomanager_palette(rows, vmin: int, vmax: int) -> list[str]:
    """
    Les 256 couleurs que GeoManager envoie à large_image pour un style à couleurs
    personnalisées (``RasterStyle.get_custom_palette`` / ``get_color_for_index``).
    """
    thresholds = [r[0] for r in rows if r[0] is not None]
    colours = [r[1] for r in rows if r[0] is not None]
    rest = next((r[1] for r in rows if r[0] is None), "#ff0000")
    top = vmax + 0.1 if vmax == vmin else vmax
    scale, offset, clip = GM_STEPS / (top - vmin), -vmin, top - vmin

    def at(value):
        return scale * max(min(value + offset, clip), 0)

    palette = []
    for index in range(256):
        colour = rest
        for i, t in enumerate(thresholds):
            if i == 0 and index <= at(t):
                colour = colours[0]
                break
            if i > 0 and at(thresholds[i - 1]) < index <= at(t):
                colour = colours[i]
                break
        palette.append(colour)
    return palette


def dry_colour_limit(rows, vmin: int, vmax: int) -> float:
    """
    Valeur sous laquelle GeoManager peint une valeur de la couleur de la saison
    sèche (première ligne du style) : les indices de palette que cette ligne
    prend, lus par large_image (``floor((v − min)/(max − min) × 256)``).
    """
    palette = geomanager_palette(rows, vmin, vmax)
    dry = rows[0][1].lower()
    first = next((i for i, c in enumerate(palette) if c.lower() != dry), 256)
    return vmin + first * (vmax - vmin) / 256


def geomanager_colour(values, rows, vmin: int, vmax: int) -> list[str]:
    """
    Couleur que GeoManager affiche pour des valeurs : la palette de 256 couleurs
    du style, lue par large_image en ``scheme: discrete`` —
    ``palette[floor((v − min) / (max − min) × 256)]``, bornée à 0–255. Sert aux
    contrôles : chaque classe de la carte doit garder sa couleur.
    """
    palette = geomanager_palette(rows, vmin, vmax)
    delta = (vmax - vmin) or 1
    out = []
    for v in np.atleast_1d(np.asarray(values, dtype=float)):
        index = int(np.clip(np.floor((v - vmin) / delta * len(palette)), 0, len(palette) - 1))
        out.append(palette[index])
    return out


def style_text(rows) -> str:
    """Les classes en une ligne : ``borne | couleur | libellé ; …``."""
    return " ; ".join(f"{'reste' if b is None else _g(b)} | {c} | {t}"
                      for b, c, t in rows)


# --------------------------------------------------------------- lecture
def period_files(folder: Path) -> list[Path]:
    """Les netCDF de période d'un dossier de produit, dans l'ordre des échéances."""
    def order(path):
        numbers = [int(n) for n in re.findall(r"\d+", path.stem)]
        return numbers + [0] * (2 - len(numbers))
    return sorted((f for f in folder.glob("*.nc") if PERIOD_KEY.match(f.stem)), key=order)


def _merged(values: list[str], labels: list[str]) -> str:
    """Une valeur si elle est la même pour toutes les périodes, sinon ``label : valeur ; …``."""
    unique = list(dict.fromkeys(values))
    if len(unique) <= 1:
        return unique[0] if unique else ""
    return " ; ".join(f"{label} : {value}" for label, value in zip(labels, values))


def read_product(folder: Path, product: str, init_date: pd.Timestamp):
    """Champs, masques secs, attributs et périodes d'un produit, période par période."""
    fields, dries, attrs, var_attrs, dry_attrs, periods = [], [], [], {}, {}, []
    for path in period_files(folder):
        with open_cf(path) as ds:
            if product not in ds:
                continue
            fields.append(ds[product].load())
            dry = ds["dry_mask"].load() if "dry_mask" in ds else xr.zeros_like(
                ds[product].isel(category=0, drop=True) if "category" in ds[product].dims
                else ds[product])
            dries.append(dry.fillna(0) != 0)
            attrs.append({**ds.attrs, "_file": path.name})
            var_attrs = var_attrs or dict(ds[product].attrs)
            if "dry_mask" in ds and not dry_attrs:
                dry_attrs = dict(ds["dry_mask"].attrs)
        periods.append(period_from_key(attrs[-1].get("period", path.stem), init_date.month))
    return fields, dries, attrs, var_attrs, dry_attrs, periods


# --------------------------------------------------------------- écriture
def _finalise(da: xr.DataArray, name: str) -> xr.DataArray:
    import rioxarray  # noqa: F401  (accesseur .rio)

    da = da.rename({"latitude": "lat", "longitude": "lon"})
    da = da.transpose("time", "lat", "lon").sortby("lat", ascending=False)
    da.name = name
    da.lon.attrs = {"standard_name": "longitude", "long_name": "longitude",
                    "units": "degrees_east", "axis": "X"}
    da.lat.attrs = {"standard_name": "latitude", "long_name": "latitude",
                    "units": "degrees_north", "axis": "Y"}
    da.time.attrs = {"standard_name": "time", "axis": "T",
                     "long_name": "premier jour de la période prévue"}
    return da.rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.write_crs("EPSG:4326")


def write_layer(da: xr.DataArray, path: Path, attrs: dict) -> Path:
    """Un fichier, une variable, toutes les périodes — écrit à côté puis renommé."""
    ds = da.to_dataset()
    ds.attrs = attrs
    if "spatial_ref" in ds.coords:
        # GDAL then reads EPSG:4326 from the file itself, instead of leaving the
        # reader to assume it
        ds[da.name].attrs["grid_mapping"] = "spatial_ref"
    encoding = {da.name: {"_FillValue": NODATA, "dtype": "float32", "zlib": True,
                          "complevel": 4},
                # whole days, no fill value: GeoManager's country crop rewrites the
                # file and cannot turn a NaN fill value into an integer (HTTP 500)
                "time": {"units": "days since 1970-01-01", "calendar": "standard",
                         "dtype": "int64", "_FillValue": None},
                "lat": {"_FillValue": None}, "lon": {"_FillValue": None}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding=encoding)
    tmp.replace(path)
    return path


def gdal_reads_netcdf() -> bool:
    """Le GDAL de cet environnement a-t-il le pilote netCDF que GeoManager utilise ?"""
    try:
        import rasterio

        with rasterio.Env() as env:
            return "netCDF" in env.drivers()
    except Exception:          # rasterio absent ou inutilisable
        return False


def check_structure(path: Path, variable: str) -> None:
    """Ce que GeoManager suppose du fichier, vérifiable sans GDAL."""
    with xr.open_dataset(path) as ds:
        data = [v for v in ds.data_vars if v != "spatial_ref"]
        if data != [variable]:
            raise ValueError(f"{path.name} : variables {data}, une seule attendue ({variable})")
        if ds[variable].dims != ("time", "lat", "lon"):
            raise ValueError(f"{path.name} : dimensions {ds[variable].dims}")
        if not (ds.lat.values[0] > ds.lat.values[-1]):
            raise ValueError(f"{path.name} : latitudes croissantes")
        wkt = str(ds["spatial_ref"].attrs.get("crs_wkt", "")) if "spatial_ref" in ds else ""
        if "4326" not in wkt:
            raise ValueError(f"{path.name} : CRS EPSG:4326 absent")


def check_like_geomanager(path: Path, variable: str) -> None:
    """
    Les étapes de GeoManager (wmo-raf/geomanager, ``utils/raster_utils.py``) :
    ``read_raster_info`` (GDAL puis xarray, métadonnées en JSON), la découpe au
    pays ``clip_netcdf`` (relecture rioxarray et réécriture du netCDF), puis
    ``convert_upload_to_geotiff`` : un GeoTIFF COG par date, sur le fichier
    d'origine et sur le fichier découpé.
    """
    import json
    import rasterio
    from shapely.geometry import box

    check_structure(path, variable)
    with rasterio.open(path) as raster:
        if raster.driver != "netCDF":
            raise ValueError(f"{path.name} : pilote {raster.driver}, GeoManager attend netCDF")
        info = {"crs": raster.crs.to_dict() if raster.crs else None,
                "bounds": tuple(raster.bounds), "bands": raster.count}
    with xr.open_dataset(path, decode_times=True) as ds:
        info["timestamps"] = [pd.to_datetime(t).isoformat() for t in ds["time"].data]
    json.dumps(info)                      # GeoManager garde ces métadonnées en JSON

    def to_cog(nc: str) -> None:
        data = xr.open_dataset(nc, engine="rasterio")
        try:
            for i in range(len(info["timestamps"])):
                layer = data[variable].isel(time=i)
                if not layer.rio.crs:
                    layer = layer.rio.write_crs("epsg:4326")
                layer.attrs.pop("grid_mapping", None)
                for key in [k for k in layer.attrs if k.startswith("NETCDF_")]:
                    layer.attrs.pop(key)
                with tempfile.NamedTemporaryFile(suffix=".tif") as tif:
                    layer.rio.to_raster(tif.name, driver="COG", compress="DEFLATE")
        finally:
            data.close()

    to_cog(str(path))
    west, south, east, north = info["bounds"]
    dx, dy = (east - west) / 10, (north - south) / 10     # pays plus petit que la couche
    inside = box(west + dx, south + dy, east - dx, north - dy)
    with tempfile.NamedTemporaryFile(suffix=".nc") as clipped:
        data = xr.open_dataset(path, engine="rasterio")
        try:
            data.rio.write_crs("epsg:4326", inplace=True)
            data.rio.clip([inside], "epsg:4326", drop=True).to_netcdf(clipped.name)
        except Exception as exc:
            raise ValueError(f"{path.name} : la découpe au pays de GeoManager échoue "
                             f"({type(exc).__name__}: {exc})") from exc
        finally:
            data.close()
        to_cog(clipped.name)


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def common_attrs(cfg, ctx, src: list[dict], periods, lat, lon) -> dict:
    """Provenance, périodes et emprise : ce que toute couche GeoManager porte."""
    year = cfg.init_date.year
    starts = [p.dates(year)[0] for p in periods]
    ends = [p.dates(year)[1] for p in periods]
    labels = [p.label(year) for p in periods]
    lat, lon = np.asarray(lat), np.asarray(lon)
    return {
        "institution": src[0].get("institution", "CAPC-AC"),
        "creator_name": "CAPC-AC",
        "project": "Chaîne OSF CAPC-AC (Objective Seasonal Forecast), eccas-s2s",
        "source": src[0].get("source", ""),
        "Conventions": "CF-1.8, ACDD-1.3",
        "references": ("RCC Draft Framework Structure (OSF) ; masque de saison sèche IRI "
                       "(Wilks & Godfrey 2002) ; palette RCC Climate Forecast Colormap"),
        "product_version": f"eccas-s2s {__version__}",
        "date_created": _now(),
        "history": (f"{_now()} couche GeoManager écrite par eccas-s2s run {ctx.run_id} ; "
                    "source : " + _merged([a.get("history", "") for a in src], labels)),
        "export_run_id": ctx.run_id,
        "export_code_commit": ctx.netcdf_attrs().get("code_commit", ""),
        "cycle": cfg.cycle_id,
        "cycle_init_date": src[0].get("cycle_init_date", str(cfg.init_date.date())),
        "init_date": src[0].get("init_date", str(cfg.init_date.date())),
        "config_file": src[0].get("config_file", ""),
        "source_run_id": _merged([a.get("run_id", "") for a in src], labels),
        "source_code_commit": _merged([a.get("code_commit", "") for a in src], labels),
        "periods": " ; ".join(p.key for p in periods),
        "period_labels": " ; ".join(labels),
        "period_start_dates": " ; ".join(f"{d:%Y-%m-%d}" for d in starts),
        "period_end_dates": " ; ".join(f"{d:%Y-%m-%d}" for d in ends),
        "time_coordinate": "date = premier jour de la période (1er jour du premier mois)",
        "time_coverage_start": f"{starts[0]:%Y-%m-%d}",
        "time_coverage_end": f"{ends[-1]:%Y-%m-%d}",
        "n_periods": len(periods),
        "geospatial_lat_min": float(lat.min()), "geospatial_lat_max": float(lat.max()),
        "geospatial_lon_min": float(lon.min()), "geospatial_lon_max": float(lon.max()),
        "geospatial_lat_resolution": float(abs(np.diff(lat)).mean()) if lat.size > 1 else 0.0,
        "geospatial_lon_resolution": float(abs(np.diff(lon)).mean()) if lon.size > 1 else 0.0,
        "domain": "CEEAC (mailles hors CEEAC vides)",
        "nodata_value": NODATA,
    }


def time_index(cfg, periods) -> pd.Index:
    starts = [p.dates(cfg.init_date.year)[0] for p in periods]
    return pd.Index(np.array(starts, dtype="datetime64[ns]"), name="time")


SCALE_NOTE = ("geomanager_minimum et geomanager_maximum : bornes entières à saisir dans le "
              "style GeoManager (échelle de la carte PNG), qui répartit sa palette de 256 "
              "couleurs entre elles et ramène les valeurs au-delà à la première ou à la "
              "dernière couleur ; data_min et data_max : valeurs de la couche, codes exclus")


def value_attrs(values: np.ndarray, coded: np.ndarray, vmin=None, vmax=None) -> dict:
    """Bornes du style GeoManager et valeurs réelles de la couche, codes exclus."""
    data = values[np.isfinite(values) & ~coded]
    if vmin is None or vmax is None:              # pas d'échelle fixe : celle des données
        vmin = int(np.floor(data.min())) if data.size else 0
        vmax = int(np.ceil(data.max())) if data.size else 1
    out = {"geomanager_minimum": int(vmin), "geomanager_maximum": int(max(vmax, vmin + 1)),
           "geomanager_scale_note": SCALE_NOTE, "n_valid_values": int(data.size)}
    if data.size:
        below = int((data < vmin).sum())
        out.update(data_min=float(data.min()), data_max=float(data.max()),
                   n_values_below_scale=below)
    return out


def resolve_check(ctx, check):
    """``"gdal"`` si GDAL lit le netCDF ici, sinon un contrôle de structure (``True``)."""
    if check and gdal_reads_netcdf():
        return "gdal"
    if check:
        ctx.log.info("GDAL sans pilote netCDF dans cet environnement : contrôle de la "
                     "structure seulement (une variable, time/lat/lon, latitudes "
                     "décroissantes, CRS)")
    return check


def save_layer(ctx, da: xr.DataArray, path: Path, attrs: dict, check, **meta) -> Path:
    """Écrit, relit comme GeoManager, enregistre dans le manifeste."""
    attrs = {k: v for k, v in attrs.items() if v is not None}
    write_layer(da, path, attrs)
    if check == "gdal":
        check_like_geomanager(path, da.name)
    elif check:
        check_structure(path, da.name)
    ctx.record_output(path, role="geomanager_layer", **meta)
    return path


STYLE_FORMAT = ("borne supérieure de classe | couleur | libellé ; « reste » = couleur du "
                "reste des valeurs")


# ------------------------------------------------------- produits de prévision
def observed_source(cfg, variable: str) -> str:
    """Observation de référence d'une variable : la version CHIRPS du cycle, ou ERA5."""
    if variable == "precip":
        from eccas_s2s.obs.chirps import chirps_version, source_label
        return source_label(chirps_version(cfg))
    return "ERA5"


def export_product(cfg, ctx, kind: str, variable: str, scale: str, scheme: str,
                   product: str, folder: Path, out_dir: Path, check=True) -> list[Path]:
    """Toutes les couches d'un produit, chacune avec toutes ses périodes."""
    fields, dries, src, var_attrs, dry_attrs, periods = read_product(folder, product,
                                                                     cfg.init_date)
    if not fields:
        return []
    labels = [p.label(cfg.init_date.year) for p in periods]
    index = time_index(cfg, periods)
    if len({a.get("run_id", "") for a in src}) > 1:
        ctx.warn(f"{kind} {scale} {scheme} {product} : périodes issues de "
                 f"{len({a.get('run_id', '') for a in src})} runs différents")

    common = {
        "title": (f"CAPC-AC — prévision multi-modèle C3S {KIND_FR.get(kind, kind)}, "
                  f"{product}, {SCALE_FR.get(scale, scale)}, init. {cfg.init_date:%Y-%m-%d}"),
        "summary": ("Produit de la prévision saisonnière multi-modèle de la chaîne OSF du "
                    "CAPC-AC (eccas-s2s) : moyenne pondérée des produits des modèles C3S, "
                    "chacun calculé dans sa propre climatologie de hindcast (brut) ou avec "
                    "la méthode de calibration que le registre du cycle lui recommande pour "
                    "ce produit (calibré), sur la grille d'observation CHIRPS ; une couche, "
                    "toutes les échéances sur l'axe du temps, pour import dans GeoManager."),
        "keywords": "prévision saisonnière, précipitations, CEEAC, C3S, multi-modèle, "
                    + product,
        **common_attrs(cfg, ctx, src, periods, fields[0]["latitude"].values,
                       fields[0]["longitude"].values),
        "source_files": " ; ".join(f"{folder.relative_to(cfg.output_root)}/{a['_file']}"
                                   for a in src),
        "variable": variable,
        "scale": scale,
        "kind": kind,
        "kind_description": ("prévision brute : produits de chaque modèle dans sa propre "
                             "climatologie de hindcast" if kind == "raw" else
                             "prévision calibrée : méthode du registre du cycle par modèle "
                             "et par produit, réglée en validation croisée LOYO 1993–2016"),
        "scheme": scheme,
        "scheme_description": SCHEME_FR.get(scheme, scheme),
        "weight_source": _merged([a.get("weight_source", "") for a in src], labels),
        "models": _merged([a.get("models", "") for a in src], labels),
        "n_models": len([m for m in src[0].get("models", "").split(", ") if m]),
        "weights": _merged([a.get("weights", "") for a in src], labels),
        "calibration_methods": _merged([a.get("methods", "") for a in src], labels),
        "grid": src[0].get("grid", ""),
        "product": product,
        "product_label": var_attrs.get("label", product),
        "product_kind": var_attrs.get("kind", ""),
        "product_event": var_attrs.get("event", ""),
        "own_climatology": int(var_attrs.get("own_climatology", 0)),
        "observed_reference": f"{observed_source(cfg, variable)}, normales 1991–2020",
        "hindcast_period": "1993–2016",
        **{f"dry_mask_{k}": (v if isinstance(v, (int, float, str)) else str(v))
           for k, v in dry_attrs.items() if k != "long_name"},
        "dry_mask_cells": " ; ".join(f"{label} : {int(d.sum())}"
                                     for label, d in zip(labels, dries)),
    }

    dry_stack = xr.concat(dries, dim=index).transpose("time", "latitude", "longitude")
    written = []
    for layer in layers_of(product):
        stack = xr.concat([encode(layer, f, d) for f, d in zip(fields, dries)], dim=index)
        coded = dry_stack.values.copy()
        if layer.dominant:
            coded |= stack.values == NO_DOMINANT
        rows, (lo, hi) = product_scale(layer, scale, variable)
        vmin, vmax, rows = geomanager_range(rows, layer.dry_value, lo, hi, layer.style_min)
        if lo is not None and layer.dry_value < lo:
            limit = dry_colour_limit(rows, vmin, vmax)
            clash = int(((stack.values < limit) & ~coded).sum())
            if clash:
                ctx.warn(f"{kind} {scale} {scheme} {layer.name} : {clash} valeur(s) < "
                         f"{limit:.2f}, peintes par GeoManager comme la saison sèche")
        stats = value_attrs(stack.values, coded, vmin, vmax)
        da = _finalise(stack, layer.variable)
        da.attrs = {"long_name": layer.description, "units": layer.units}
        encoding_text = (f"{_g(layer.dry_value)} = saison sèche ; vide (-9999) = hors CEEAC"
                         + (" ou sans loi gamma" if product.startswith("spi") else ""))
        if layer.dominant:
            names = SPI_CODES if product == "spi_classes" else TERCILE_CODES
            encoding_text += (f" ; {_g(NO_DOMINANT)} = pas de catégorie dominante ; "
                              f"p = {names[0]} domine avec p % ; 100 + p = {names[1]} ; "
                              f"200 + p = {names[2]}")
        elif layer.floor is not None:
            encoding_text += f" ; vide = probabilité < {_g(layer.floor)} % (blanc de la carte)"
        attrs = {**common,
                 "layer": layer.name,
                 "layer_variable": layer.variable,
                 "layer_description": layer.description,
                 "units": layer.units,
                 "encoding": encoding_text,
                 "dry_season_value": layer.dry_value,
                 "display_floor_pct": layer.floor if layer.floor is not None else "aucun",
                 **stats,
                 "geomanager_style": style_text(rows),
                 "geomanager_style_format": STYLE_FORMAT}
        if layer.dominant and product == "terciles":
            attrs["dominance_rule"] = (
                f"AN si pA > {_g(TERCILE_DOMINANT_HIGH)} et (pB < {_g(TERCILE_DOMINANT_LOW)} "
                f"ou pN > {_g(TERCILE_DOMINANT_LOW)}) ; BN si pB > {_g(TERCILE_DOMINANT_HIGH)} "
                f"et (pA < {_g(TERCILE_DOMINANT_LOW)} ou pN > {_g(TERCILE_DOMINANT_LOW)}) ; "
                f"NN si pN > {_g(TERCILE_DOMINANT_HIGH)} et pA, pB < "
                f"{_g(TERCILE_DOMINANT_LOW)} (plot_tercile_summary, preparer_terciles_capc.py)")
        elif layer.dominant:
            attrs["dominance_rule"] = (
                "classe dont les chances montent le plus par rapport à 16 / 68 / 16 %, "
                "montrée à partir de 20 % (sec, humide) ou 75 % (normal), décision D56")
        path = out_dir / f"{layer.name}_{scale}_{kind}_{scheme}_{cfg.cycle_id}.nc"
        written.append(save_layer(ctx, da, path, attrs, check, family="forecast", kind=kind,
                                  scheme=scheme, product=product, layer=layer.name,
                                  scale=scale))
    return written


# --------------------------------------------------- part du total annuel
def export_share(cfg, ctx, variable: str, scale: str, folder: Path, check=True) -> list[Path]:
    """La part du total annuel normal d'une échelle, toutes ses périodes."""
    fields, src, periods = [], [], []
    for path in period_files(folder):
        with open_cf(path) as ds:
            if "seasonal_share" not in ds:
                continue
            fields.append(ds["seasonal_share"].load())
            src.append({**ds.attrs, "_file": path.name})
        periods.append(period_from_key(src[-1].get("period", path.stem), cfg.init_date.month))
    if not fields:
        return []
    index = time_index(cfg, periods)
    stack = xr.concat(fields, dim=index).astype("float32")
    da = _finalise(stack, "seasonal_share")
    da.attrs = {"long_name": "Part du total annuel normal apportée par la période", "units": "%"}
    style = maps.product_style("seasonal_share", scale, variable)
    cmap, norm = maps._product_norm(style)
    levels = style["levels"]
    rows = [(levels[0], _hex(cmap.get_under()), f"< {_g(levels[0])} %")]
    rows += [(hi, _hex(cmap(norm(0.5 * (lo + hi)))), f"{_g(lo)}–{_g(hi)} %")
             for lo, hi in zip(levels[:-1], levels[1:])]
    rows.append((None, _hex(cmap.get_over()), f"> {_g(levels[-1])} %"))
    vmin, vmax, rows = geomanager_range(rows, None, float(levels[0]), float(levels[-1]))
    stats = value_attrs(stack.values, np.zeros(stack.shape, dtype=bool), min(vmin, 0), vmax)
    attrs = {
        "title": (f"CAPC-AC — part du total annuel normal, {SCALE_FR.get(scale, scale)}, "
                  f"cycle {cfg.cycle_id}"),
        "summary": (f"Part du total annuel normal ({observed_source(cfg, variable)} 1991–2020) "
                    "apportée par chaque période "
                    "prévue : situe la période dans le cycle saisonnier de chaque maille. "
                    "Produit informatif, sans masque sec."),
        "keywords": "climatologie, saisonnalité, précipitations, CEEAC, CHIRPS",
        **common_attrs(cfg, ctx, src, periods, fields[0]["latitude"].values,
                       fields[0]["longitude"].values),
        "source_files": " ; ".join(f"{folder.relative_to(cfg.output_root)}/{a['_file']}"
                                   for a in src),
        "variable": variable, "scale": scale, "product": "seasonal_share",
        "normal": src[0].get("normal", ""),
        "observed_reference": src[0].get("source", ""),
        "grid": src[0].get("grid", ""),
        "period_days": " ; ".join(str(a.get("period_days", "")) for a in src),
        "prorata_share_percent": " ; ".join(str(a.get("prorata_share_percent", ""))
                                            for a in src),
        "layer": "seasonal_share", "layer_variable": "seasonal_share",
        "layer_description": da.attrs["long_name"], "units": "%",
        "encoding": "vide (-9999) = hors CEEAC ; pas de saison sèche codée (produit "
                    "climatologique)",
        **stats,
        "geomanager_style": style_text(rows), "geomanager_style_format": STYLE_FORMAT,
    }
    path = (share_root(cfg) / variable / scale /
            f"seasonal_share_{scale}_{cfg.cycle_id}.nc")
    return [save_layer(ctx, da, path, attrs, check, family="seasonal_share",
                       variable=variable, scale=scale)]


# ---------------------------------------------------------------- scores
SCORE_DRY_CODE = DRY_CODE_CONTINUOUS
SKILL_KIND_FR = {"raw": "brut", "calibrated": "calibré", "gain": "gain calibré − brut"}
_CEEAC: dict = {}


def ceeac_cells(cfg, field: xr.DataArray) -> np.ndarray:
    """Mailles CEEAC d'une grille (cache par grille) : le code sec ne sort pas du domaine."""
    from eccas_s2s.core.geo import mask_like

    lat, lon = field["latitude"].values, field["longitude"].values
    key = (lat.size, lon.size, float(lat[0]), float(lon[0]))
    if key not in _CEEAC:
        template = field.isel({d: 0 for d in field.dims
                               if d not in ("latitude", "longitude")}, drop=True)
        mask = mask_like(cfg.raw["paths"]["shapefile"], template)
        _CEEAC[key] = mask.transpose("latitude", "longitude").values.astype(bool)
    return _CEEAC[key]
CATEGORY_FR = {"BN": "en dessous de la normale", "NN": "proche de la normale",
               "AN": "au-dessus de la normale"}


def score_classes(metric: str, variable: str, values: np.ndarray, gain: bool) -> list[tuple]:
    """Classes de couleur d'une carte de score, comme ``map_score`` les dessine."""
    return score_scale(metric, variable, values, gain)[0]


def score_scale(metric: str, variable: str, values: np.ndarray, gain: bool):
    """Classes d'une carte de score et bornes ``(bas, haut)`` de son échelle."""
    style = maps.gain_style(metric) if gain else maps.style_of(metric, variable)
    dry = (SCORE_DRY_CODE + 1, DRY_COLOR, "Saison sèche (hachurée sur la carte)")
    if style.get("colors") and style.get("levels"):
        levels, colours = style["levels"], style["colors"]
        return ([dry] + [(hi, _hex(c), f"{_g(lo)} à {_g(hi)}")
                         for lo, hi, c in zip(levels[:-1], levels[1:], colours)],
                (float(levels[0]), float(levels[-1])))
    field = xr.DataArray(values)
    cmap, norm, _ = maps._discrete(style, field)
    if norm is None:
        return [dry], (None, None)
    if hasattr(norm, "boundaries"):
        edges = list(norm.boundaries)
    else:                                   # échelle symétrique autour de zéro
        edges = list(np.linspace(norm.vmin, norm.vmax, 11))
    rows = [dry, (edges[0], _hex(cmap.get_under() if hasattr(norm, "boundaries")
                                 else cmap(0.0)), f"< {edges[0]:.3g}")]
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows.append((hi, _hex(cmap(norm(0.5 * (lo + hi)))), f"{lo:.3g} à {hi:.3g}"))
    rows.append((None, _hex(cmap.get_over() if hasattr(norm, "boundaries") else cmap(1.0)),
                 f"> {edges[-1]:.3g}"))
    return rows, (float(edges[0]), float(edges[-1]))


def export_score(cfg, ctx, path: Path, out_dir: Path, *, system: str, model: str,
                 variable: str, scale: str, product: str, metric: str, kind: str,
                 method: str = "", model_label: str = "", product_label: str = "",
                 dry_masks=None, check=True) -> list[Path]:
    """
    Une carte de score : un fichier par catégorie s'il y en a, toutes les périodes.

    La saison sèche (hachurée sur la carte, D53) prend le code −999 ; ``kind``
    vaut ``raw``, ``calibrated`` ou ``gain`` (calibré − brut).
    """
    with open_cf(path) as ds:
        da = ds[metric].load()
        src = dict(ds.attrs)
        var_attrs = dict(da.attrs)
        extra = {k: [str(v) for v in np.atleast_1d(ds[k].values)]
                 for k in ("label", "label_fr") if k in ds.coords or k in ds}
    keys = [str(k) for k in da["period"].values]
    periods = [period_from_key(k, cfg.init_date.month) for k in keys]
    index = time_index(cfg, periods)
    cats = [str(c) for c in da["category"].values] if "category" in da.dims else [None]
    gain = kind == "gain"
    inside = ceeac_cells(cfg, da)
    style = maps.gain_style(metric) if gain else maps.style_of(metric.replace("gain_", ""),
                                                                 variable)
    written = []
    for cat in cats:
        field = da.sel(category=cat) if cat is not None else da
        layers, dries = [], []
        for key in keys:
            values = field.sel(period=key, drop=True)
            dry = dry_masks.of(values, variable, scale, key) if dry_masks is not None else None
            if dry is None:
                dry = xr.zeros_like(values, dtype=bool)
            # the map hatches the dry cells up to the border; the layer keeps the
            # code inside the CEEAC, where the score lives
            dry = dry.transpose("latitude", "longitude") & inside
            values = values.transpose("latitude", "longitude")
            dries.append(dry.values)
            layers.append(xr.where(dry, SCORE_DRY_CODE, values))
        stack = xr.concat(layers, dim=index).astype("float32")
        coded = np.stack(dries)
        clash = int(((stack.values <= SCORE_DRY_CODE + 1) & ~coded).sum())
        if clash:
            ctx.warn(f"{path} : {clash} valeur(s) ≤ {SCORE_DRY_CODE + 1:g}, confondues avec le "
                     "code de la saison sèche")
        name = f"{metric}_{cat}" if cat is not None else metric
        title = maps.metric_title(metric.replace("gain_", ""))
        da_out = _finalise(stack, name)
        da_out.attrs = {"long_name": (("gain calibré − brut, " if gain else "") + title
                                      + (f", catégorie {cat}" if cat else "")),
                        "units": var_attrs.get("units", "1")}
        rows, (lo, hi) = score_scale(metric if gain else metric.replace("gain_", ""), variable,
                                     stack.values[np.isfinite(stack.values) & ~coded], gain)
        vmin, vmax, rows = geomanager_range(rows, SCORE_DRY_CODE, lo, hi)
        stats = value_attrs(stack.values, coded, vmin, vmax)
        attrs = {
            "title": (f"CAPC-AC — skill {SKILL_KIND_FR.get(kind, kind)}"
                      f" de {model_label or model}, {product_label or product}, {title}, "
                      f"{SCALE_FR.get(scale, scale)}, init. {cfg.init_date:%Y-%m-%d}"),
            "summary": ("Score de vérification des hindcasts 1993–2016 (validation croisée "
                        f"LOYO) contre {observed_source(cfg, variable)}, par point de grille, pour le mois "
                        "d'initialisation du cycle ; une couche, toutes les échéances sur "
                        "l'axe du temps, pour import dans GeoManager."),
            "keywords": f"vérification, skill, hindcast, {metric}, {product}, CEEAC",
            **{k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in src.items()
               if k not in ("history", "label", "label_fr", "scale", "period_key",
                            "text_axes", "Conventions", "source", "kind")},
            "product_kind": src.get("kind", ""),
            **common_attrs(cfg, ctx, [src] * len(periods), periods,
                           da["latitude"].values, da["longitude"].values),
            "source_files": f"{path.relative_to(cfg.output_root)}",
            "system": system, "model": model, "model_label": model_label or model,
            "variable": variable, "scale": scale, "product": product,
            "product_label": product_label or product,
            "metric": metric, "metric_title": title,
            "metric_long_name": var_attrs.get("long_name", ""),
            "category": cat or "",
            "category_description": CATEGORY_FR.get(cat, "") if cat else "",
            "kind": kind,
            "calibration_method": method,
            "skill_reading": str(style.get("caption", "")).replace("\n", " "),
            "no_skill_value": style.get("no_skill") if style.get("no_skill") is not None
            else "",
            "layer": name, "layer_variable": name,
            "layer_description": da_out.attrs["long_name"],
            "units": da_out.attrs["units"],
            "encoding": (f"{_g(SCORE_DRY_CODE)} = saison sèche (masque IRI de la période, "
                         "hachuré sur la carte, D53) ; vide (-9999) = hors CEEAC ou score "
                         "non défini"),
            "dry_season_value": SCORE_DRY_CODE,
            "dry_mask_cells": " ; ".join(f"{p.label(cfg.init_date.year)} : {int(d.sum())}"
                                         for p, d in zip(periods, dries)),
            **stats,
            "geomanager_style": style_text(rows), "geomanager_style_format": STYLE_FORMAT,
        }
        if "label_fr" in extra:
            attrs["period_labels_fr"] = " ; ".join(extra["label_fr"])
        tag = "_".join(x for x in (system, model, kind if kind != "gain" else "calibrated",
                                   method) if x)
        out = out_dir / f"{name}_{product}_{scale}_{tag}_{cfg.cycle_id}.nc"
        written.append(save_layer(ctx, da_out, out, attrs, check, family="skill", kind=kind,
                                  system=system, model=model, product=product, metric=metric,
                                  category=cat or "", scale=scale))
    return written


# ---------------------------------------------------------------- dossiers
def geomanager_root(cfg) -> Path:
    """Toutes les couches GeoManager d'un cycle, en un seul endroit."""
    return cfg.output_root / "geomanager" / cfg.cycle_id


def geomanager_dir(cfg) -> Path:
    """Couches des produits de prévision."""
    return geomanager_root(cfg) / "forecast"


def share_root(cfg) -> Path:
    return geomanager_root(cfg) / "seasonal_share"


def skill_root(cfg) -> Path:
    return geomanager_root(cfg) / "skill"


#: les cartes de skill que dessinent OP-07, OP-08 et OP-10 (mêmes sélections)
SKILL_MAPS = (
    {"kind": "raw", "systems": ("c3s", "nmme")},
    {"kind": "calibrated", "systems": ("c3s", "nmme")},
    {"kind": "gain", "systems": ("c3s", "nmme"), "products": ["terciles"]},
    {"kind": "raw", "systems": ("mme",)},
    {"kind": "calibrated", "systems": ("mme",), "methods": ["recommended"]},
)


def run(config: str, variables=("precip",), scales=None, kinds=("calibrated",),
        schemes=SCHEMES, products=None, check: bool = True,
        families=("forecast",)) -> RunContext:
    """
    Couches GeoManager d'un cycle déjà produit.

    ``families`` : ``forecast`` (produits multi-modèles de ``kinds``),
    ``seasonal_share`` (part du total annuel) et ``skill`` (toutes les cartes de
    score que tracent les notebooks, sans les redessiner).
    """
    cfg = load_cycle(config)
    with RunContext(cfg, step="geomanager_export") as ctx:
        for key, value in (("families", list(families)), ("kinds", list(kinds)),
                           ("schemes", list(schemes)), ("variables", list(variables)),
                           ("scales", scales), ("products", products), ("check", check)):
            ctx.record_parameter(key, value)
        check = resolve_check(ctx, check)
        ctx.record_parameter("check_mode", check or "aucun")

        if "forecast" in families:
            jobs = []
            for kind in kinds:
                root = multimodel_dir(cfg, kind)
                for variable in variables:
                    for scale_dir in sorted((root / variable).glob("*")):
                        scale = scale_dir.name
                        if not scale_dir.is_dir() or (scales and scale not in scales):
                            continue
                        for scheme in schemes:
                            for folder in sorted((scale_dir / scheme).glob("*")):
                                if not folder.is_dir() or not period_files(folder):
                                    continue
                                if products and folder.name not in products:
                                    continue
                                jobs.append((kind, variable, scale, scheme, folder))
            if not jobs:
                ctx.warn("aucun produit multi-modèle à exporter")
            progress = ctx.progress(len(jobs), "couches GeoManager des produits")
            for kind, variable, scale, scheme, folder in jobs:
                out_dir = geomanager_dir(cfg) / kind / variable / scale / scheme
                export_product(cfg, ctx, kind, variable, scale, scheme, folder.name, folder,
                               out_dir, check=check)
                progress.step(f"{kind} {scale} {scheme} {folder.name}")

        if "seasonal_share" in families:
            from eccas_s2s.operations.season_share import share_dir

            for variable in variables:
                for folder in sorted((share_dir(cfg) / variable).glob("*")):
                    if folder.is_dir() and (not scales or folder.name in scales):
                        export_share(cfg, ctx, variable, folder.name, folder, check=check)

        if "skill" in families:
            from eccas_s2s.operations import plot_skill_raw

            for spec in SKILL_MAPS:
                plot_skill_raw.export_layers(cfg, ctx, kind=spec["kind"],
                                             systems=spec["systems"],
                                             methods=spec.get("methods"),
                                             products=spec.get("products") or products,
                                             variables=variables, scales=scales, check=check)
        ctx.log.info("%d couche(s) GeoManager écrite(s) dans %s", len(ctx.outputs),
                     geomanager_root(cfg))
    return ctx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--families", nargs="+", default=["forecast"],
                    choices=["forecast", "seasonal_share", "skill"],
                    help="produits de prévision, part du total annuel, cartes de skill")
    ap.add_argument("--variables", nargs="+", default=["precip"])
    ap.add_argument("--scales", nargs="+", choices=["decade", "month", "season"])
    ap.add_argument("--kinds", nargs="+", default=["calibrated"], choices=["raw", "calibrated"],
                    help="prévision : brute, calibrée ou les deux")
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    ap.add_argument("--products", nargs="+")
    ap.add_argument("--no-check", action="store_true",
                    help="ne pas relire chaque fichier comme GeoManager le lit")
    args = ap.parse_args(argv)
    ctx = run(args.config, variables=args.variables, scales=args.scales, kinds=args.kinds,
              schemes=args.schemes, products=args.products, check=not args.no_check,
              families=args.families)
    print(f"{ctx.status} — {len(ctx.outputs)} couche(s) — {geomanager_root(load_cycle(args.config))}")


if __name__ == "__main__":
    main()
