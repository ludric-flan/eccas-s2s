"""
Skill maps of the raw hindcasts (workflow step E4, figures).

Reads the score files written by :mod:`eccas_s2s.operations.skill_raw`
(``netcdf/<system>_<model>/<scale>/<variable>/<product>/<metric>.nc``) and draws
them in the CAPC-AC house style with :mod:`eccas_s2s.viz.ceeac_maps`.

**One product, one metric, one period per figure.** By default only the metric
that **decides** for each product is drawn — the map a forecaster reads to know
whether that product can be trusted. The companions kept in the netCDF (the
debiased score, the discrimination) are drawn on request, so nothing is lost and
the default run stays readable.

**One map per period**: a panel of six seasons is convenient for a developer but
useless in a bulletin, where one period is discussed at a time. Each figure
carries one metric and one period, an explicit French date (``Novembre 2026``,
``OND 2026``, ``1ʳᵉ décade de Novembre 2026``), a vertical colour bar on the
right, and under the map the sentence that tells the reader what counts as good
skill for that metric.

Only the cells of the CEEAC mask are drawn — exactly the cells on which the
score was computed. For rainfall, the cells of the **dry mask** of the period
(the one of the forecast maps, IRI criterion on the observed normal) are
hatched and their score is not drawn: a tercile score means nothing where the
season brings almost no rain (:mod:`eccas_s2s.operations.dry_season`). The
netCDF files keep every cell; ``--no-dry-mask`` draws them all.

Output::

    figures/<system>_<model>/<scale>/<variable>/<product>/<metric>/<period>.png
    figures/<system>_<model>/<scale>/<variable>/<product>/<metric>/<period>_<category>.png

Example::

    python scripts/run_plot_skill_raw.py --config config/cycle_202609.yaml
    python scripts/run_plot_skill_raw.py --config config/cycle_202609.yaml --metrics all
"""
from __future__ import annotations

import argparse

import xarray as xr

from eccas_s2s.io.netcdf import open_cf
from eccas_s2s.operations.dry_season import DryMasks
from eccas_s2s.operations.skill_raw import score_paths, skill_dir
from eccas_s2s.provenance import RunContext
from eccas_s2s.settings import load_cycle
from eccas_s2s.viz.ceeac_maps import gain_style, map_score, metric_title

VARIABLE_LABEL = {"precip": "Rainfall", "t2m": "Température moyenne",
                  "tmax": "Température maximale", "tmin": "Température minimale"}
#: category names in the wording of the regional bulletins (RCC).
CATEGORY_LABEL = {"BN": "Below Normal", "NN": "Near Normal", "AN": "Above Normal"}
#: the scores of this step are those of the *raw* hindcast; the prefix says so on
#: every figure, so a map cannot be confused with its calibrated counterpart (P3).
KIND = "Raw"
#: word printed before the metric name, per tree
KIND_LABEL = {"raw": "Raw", "calibrated": "Calibrated", "gain": "Gain"}


def _product_label(cfg, variable: str, scale: str, product: str) -> str:
    """Human label of a product, read from the catalogue of the cycle."""
    from eccas_s2s.products.catalogue import catalogue

    for item in catalogue(variable, scale, cfg.thresholds.get(variable, {})):
        if item.name == product:
            return item.label or product
    return product


def _recommended_methods(cfg) -> dict:
    """``(system, model, variable, scale, product) -> recommended method``, from the register."""
    from eccas_s2s.registry import recommended_methods

    return recommended_methods(cfg, ("system", "model", "variable", "scale", "product"))


#: how a weighting scheme is named in the title of a multi-model skill map
MME_LABEL = {"equal": "Multi-modèle — poids égaux",
             "sqrt_members": "Multi-modèle — poids ∝ √(membres)",
             "skill": "Multi-modèle — poids ∝ skill"}


def _model_label(cfg, system: str, model: str) -> str:
    if system == "mme":
        return MME_LABEL.get(model, f"Multi-modèle — {model}")
    if system == "c3s" and model in cfg.c3s_models:
        return cfg.c3s_models[model].label
    return cfg.raw["systems"]["nmme"]["models"].get(model, {}).get("label", model)


#: diagnostics kept beside the scores in the netCDF, never drawn as a skill map
NOT_A_SCORE = ("n_years", "base_rate")
#: metrics drawn beside the deciding one, product by product. The terciles are
#: the flagship product of a seasonal forecast, and the two maps answer two
#: different questions: the RPSS says whether the probabilities can be used as
#: they are, the GROC whether the forecast separates the years it should —
#: signal that a calibration can recover even when the RPSS is negative.
ALSO_DRAWN = {"terciles": ("groc",)}


def _metrics_of(folder, deciding: str, wanted, kind: str = "raw",
                product: str = "") -> list[str]:
    """Which metric files of a product folder to draw."""
    available = [f.stem for f in sorted(folder.glob("*.nc")) if f.stem not in NOT_A_SCORE]
    if kind == "gain":
        gains = [m for m in available if m.startswith("gain_")]
        if wanted in (None, "deciding"):
            return [m for m in gains if m == f"gain_{deciding}"]
        return gains if wanted == "all" else [m for m in gains
                                              if m.replace("gain_", "") in set(wanted)]
    available = [m for m in available if not m.startswith("gain_")]
    if wanted in (None, "deciding"):
        keep = {deciding, *ALSO_DRAWN.get(product, ())}
        return [m for m in available if m in keep]
    if wanted == "all":
        return available
    return [m for m in available if m in set(wanted)]


def selected_files(cfg, kind: str = "raw", metrics="deciding", scales=None, variables=None,
                   models=None, systems=("c3s", "nmme", "mme"), products=None, methods=None):
    """
    The metric files the maps of one tree are drawn from.

    One selection for the PNG maps and for their GeoManager layers, so that
    every map has its layer and no layer exists without its map. The
    calibrated tree carries one more level — the method — and, by default,
    only the **recommended** method of each product is kept, read from the
    register of the cycle.
    """
    # the gains live in the calibrated tree, beside the scores they compare
    tree = "calibrated" if kind == "gain" else kind
    root = skill_dir(cfg, tree)
    recommended = _recommended_methods(cfg) if tree == "calibrated" else {}
    pattern = "*/*/*/*/*" if tree == "calibrated" else "*/*/*/*"
    folders = sorted((root / "netcdf").glob(pattern))
    if not folders:
        raise FileNotFoundError(f"aucun score dans {root / 'netcdf'} "
                                "(lancer d'abord run_skill_raw.py)")
    items = []
    for folder in folders:
        method = ""
        if tree == "calibrated":
            method, folder_product = folder.name, folder.parent
        else:
            folder_product = folder
        system, model = folder_product.parent.parent.parent.name.split("_", 1)
        scale, variable = folder_product.parent.parent.name, folder_product.parent.name
        product = folder_product.name
        if method:
            wanted = (methods if methods else
                      [recommended.get((system, model, variable, scale, product), "")])
            if method not in set(wanted):
                continue
        if system not in systems or (models and model not in models):
            continue
        if (scales and scale not in scales) or (variables and variable not in variables):
            continue
        if products and product not in products:
            continue
        files = sorted(folder.glob("*.nc"))
        if not files:
            continue
        with open_cf(files[0]) as probe:
            deciding = probe.attrs.get("deciding", "")
        for metric in _metrics_of(folder, deciding, metrics, kind, product):
            path = folder / f"{metric}.nc"
            if path.exists():
                items.append({"path": path, "root": root, "system": system, "model": model,
                              "scale": scale, "variable": variable, "product": product,
                              "method": method, "metric": metric})
    return items


def export_layers(cfg, ctx, kind: str = "raw", metrics="deciding", scales=None, variables=None,
                  models=None, systems=("c3s", "nmme", "mme"), products=None, methods=None,
                  dry_mask: bool = True, check=True) -> int:
    """GeoManager layers of the maps of a tree, without drawing them again."""
    from eccas_s2s.operations import geomanager_export as gx

    try:
        items = selected_files(cfg, kind, metrics, scales, variables, models, systems,
                               products, methods)
    except FileNotFoundError as exc:
        ctx.warn(f"couches GeoManager {kind} : {exc}")
        return 0
    dry = DryMasks(cfg) if dry_mask else None
    labels: dict = {}
    progress = ctx.progress(len(items), f"couches GeoManager des scores {kind} "
                                        f"({', '.join(systems)})")
    n = 0
    for item in items:
        progress.step()
        n += len(_export_item(cfg, ctx, item, kind, dry, labels, check))
    return n


def _export_item(cfg, ctx, item, kind, dry, labels, check):
    from eccas_s2s.operations import geomanager_export as gx

    key = (item["variable"], item["scale"], item["product"])
    if key not in labels:
        labels[key] = _product_label(cfg, *key)
    out_dir = (gx.skill_root(cfg) / kind / f"{item['system']}_{item['model']}"
               / item["variable"] / item["scale"])
    return gx.export_score(cfg, ctx, item["path"], out_dir, system=item["system"],
                           model=item["model"], variable=item["variable"],
                           scale=item["scale"], product=item["product"],
                           metric=item["metric"], kind=kind, method=item["method"],
                           model_label=_model_label(cfg, item["system"], item["model"]),
                           product_label=labels[key], dry_masks=dry, check=check)


def run(config: str, metrics="deciding", scales=None, variables=None, models=None,
        systems=("c3s", "nmme", "mme"), products=None, kind: str = "raw",
        methods=None, dry_mask: bool = True, draw: bool = True,
        geomanager: bool = True) -> RunContext:
    """
    Draw the skill maps of one tree, and write their GeoManager layers.

    ``kind`` selects the tree: ``raw`` (phase P2), ``calibrated`` (phase P3) or
    ``gain`` (calibrated − raw). In the calibrated tree only the
    **recommended** method of each product is drawn, read from
    ``registry/calibration_methods.csv``: that is the map a forecaster needs,
    the others being available on request through ``methods``.

    ``dry_mask`` hatches the dry cells of each rainfall period (see the module
    docstring); ``False`` draws the score everywhere. ``geomanager`` writes,
    beside the maps, one layer per metric file with every period on its time
    axis (:mod:`eccas_s2s.operations.geomanager_export`); ``draw=False`` writes
    the layers only.
    """
    from eccas_s2s.operations import geomanager_export as gx

    cfg = load_cycle(config)
    tree = "calibrated" if kind == "gain" else kind
    root = skill_dir(cfg, tree)
    word = KIND_LABEL.get(kind, KIND)
    shapefile = cfg.raw["paths"]["shapefile"]
    logo = cfg.raw["paths"].get("logo")
    extent = tuple(cfg.domains["domain"]["map_extent"])
    init = cfg.init_date.date()
    dry = DryMasks(cfg) if dry_mask else None

    with RunContext(cfg, step=f"plot_skill_{kind}") as ctx:
        ctx.record_parameter("kind", kind)
        ctx.record_parameter("dry_mask", (cfg.thresholds.get("precip", {}).get("dry_mask", {})
                                          .get("method", "iri")) if dry_mask else "none")
        ctx.record_parameter("metrics", metrics if isinstance(metrics, str) else list(metrics))
        ctx.record_parameter("draw", draw)
        ctx.record_parameter("geomanager", geomanager)
        check = gx.resolve_check(ctx, True) if geomanager else False
        items = selected_files(cfg, kind, metrics, scales, variables, models, systems,
                               products, methods)
        progress = ctx.progress(len(items), f"cartes de skill {kind}"
                                + (" et couches GeoManager" if geomanager else ""))
        labels: dict = {}
        n_maps = 0
        for item in items:
            progress.step()
            if geomanager:
                _export_item(cfg, ctx, item, kind, dry, labels, check)
            if not draw:
                continue
            system, model, method = item["system"], item["model"], item["method"]
            variable, scale, product, metric = (item["variable"], item["scale"],
                                                item["product"], item["metric"])
            label = _model_label(cfg, system, model)
            key3 = (variable, scale, product)
            if key3 not in labels:
                labels[key3] = _product_label(cfg, *key3)
            product_label = labels[key3]
            f = item["path"]
            with open_cf(f) as ds:
                da = ds[metric].load()
                attrs = dict(ds.attrs)
            style = gain_style(metric) if kind == "gain" else None
            ctx.record_input(f, role="skill_netcdf")
            branch = product if not method else f"{product}/{method}"
            out_dir = (score_paths(root / "figures", system, model, variable, scale, branch)
                       / metric)
            cats = list(da["category"].values) if "category" in da.dims else [None]
            hind = attrs.get("hindcast_period", "")
            for key in [str(k) for k in da["period"].values]:
                fr = str(da["label_fr"].sel(period=key).values).split(" (")[0]
                period_dry = (dry.of(da.sel(period=key), variable, scale, key)
                              if dry is not None else None)
                for cat in cats:
                    field, name, extra = da.sel(period=key), key, ""
                    if cat is not None:
                        field = field.sel(category=cat)
                        name = f"{key}_{cat}"
                        extra = f" — {CATEGORY_LABEL.get(str(cat), cat)}"
                    out = out_dir / f"{name}.png"
                    map_score(
                        field, metric=metric, variable=variable, shapefile=shapefile,
                        style=style,
                        logo=logo, extent=extent,
                        title=(f"{label} — {VARIABLE_LABEL.get(variable, variable)} — "
                               f"{product_label}{extra}"
                               f"\n{word} {metric_title(metric.replace('gain_', ''))}"
                               f"{' · ' + method if method else ''} — {fr}"),
                        subtitle=f"Init : {init}   |   Hindcast Period : {hind}",
                        dry=period_dry, output_path=out)
                    n_maps += 1
                    ctx.record_output(out, role="skill_map", system=system, model=model,
                                      variable=variable, scale=scale, product=product,
                                      metric=metric, period=key)
            ctx.log.info("%s %s %s %s %s/%s : %d carte(s)", system, model, variable, scale,
                         product, metric, da.sizes["period"] * len(cats),
                         extra={"detail": "file"})
        ctx.log.info("%d figure(s) écrite(s) dans %s, %d couche(s) GeoManager dans %s",
                     n_maps, root / "figures",
                     sum(o["role"] == "geomanager_layer" for o in ctx.outputs),
                     gx.skill_root(cfg))
    return ctx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--metrics", nargs="+", default=["deciding"],
                    help="deciding (défaut : la métrique qui décide pour chaque produit), "
                         "all, ou une liste explicite (rpss groc roc_area)")
    ap.add_argument("--products", nargs="+", help="ne tracer que ces produits du catalogue")
    ap.add_argument("--kind", default="raw", choices=["raw", "calibrated", "gain"],
                    help="arbre à tracer : brut (P2), calibré (P3) ou gain (calibré − brut)")
    ap.add_argument("--methods", nargs="+",
                    help="arbre calibré : méthodes à tracer (défaut : la méthode recommandée)")
    ap.add_argument("--scales", nargs="+", choices=["decade", "month", "season"])
    ap.add_argument("--variables", nargs="+", choices=["precip", "t2m", "tmax", "tmin"])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--systems", nargs="+", default=["c3s", "nmme", "mme"],
                    choices=["c3s", "nmme", "mme"])
    ap.add_argument("--no-dry-mask", action="store_true",
                    help="pluie : tracer le score aussi dans les mailles du masque sec")
    ap.add_argument("--no-geomanager", action="store_true",
                    help="ne pas écrire les couches GeoManager des cartes")
    ap.add_argument("--geomanager-only", action="store_true",
                    help="écrire les couches GeoManager sans redessiner les cartes")
    args = ap.parse_args(argv)
    metrics = args.metrics[0] if len(args.metrics) == 1 else tuple(args.metrics)
    run(args.config, metrics, args.scales, args.variables, args.models, args.systems,
        args.products, kind=args.kind, methods=args.methods, dry_mask=not args.no_dry_mask,
        draw=not args.geomanager_only, geomanager=not args.no_geomanager)


if __name__ == "__main__":
    main()
