# Chaîne OSF CAPC-AC dans eccas-s2s — guide d'utilisation

Workflow de référence : `WORKFLOW_OSF_CAPC-AC_v0.4` (page web et `.md` dans `Previsions_S2S/`).
La chaîne tourne **chaque mois** avec l'initialisation du mois (1 cycle = 1 fichier `config/cycle_YYYYMM.yaml`).

## Environnement

```bash
conda env create -f environment.yml    # inclut R, r-verification et r-boot
conda activate eccas-s2s
pip install -e .                       # une fois
pytest -q                              # tous les tests doivent passer
```

**Scores de vérification en R.** Les scores de zone (RPS/RPSS, Brier et sa décomposition, ROC et sa p-value, CRPS, Heidke/Peirce/Gerrity, diagrammes de fiabilité) sont calculés avec le paquet R `verification`, comme dans la chaîne de référence du CAPC-AC. L'environnement conda l'installe ; si R est déjà présent sur la machine :

```bash
Rscript -e 'install.packages(c("verification","boot"), repos="https://cloud.r-project.org")'
python -c "from eccas_s2s.validate.r_bridge import check_packages; print(check_packages())"
```

Les cartes de scores par point de grille sont calculées en Python (`eccas_s2s.validate.scores`) ; un test compare les deux implémentations.

## Démarrer un nouveau cycle mensuel

1. Copier `config/cycle_YYYYMM.yaml` du mois précédent en `config/cycle_<nouveau>.yaml`.
2. Modifier `cycle.init_date`, vérifier les numéros de système C3S (`systems.c3s.models`) et
   leur horizon quotidien `max_lead_days` (de décembre à mai il faut 182 jours), et choisir la
   version de CHIRPS (`observations.precip.version` : `"2.0"` ou `"3.0"`, avec les
   `daily_paths` de cette version, D59).
3. Lancer les étapes dans l'ordre (les scripts s'ajoutent phase après phase) :

| Étape | Commande | Phase |
|---|---|---|
| E2 · téléchargement C3S | `python scripts/run_download_c3s.py --config config/cycle_202611.yaml --variables precip tmoy` | P0 |
| | *une ou plusieurs variables (`precip`, `t2m` ou `tmoy`, `tmax`, `tmin`), téléchargées l'une après l'autre, un manifeste chacune. Chaque modèle reçoit les flux déclarés par sa clé `precip_from` : journalier, mensuel, ou les deux. `--stream daily\|monthly` force un flux.* | |
| E2 · contrôle qualité C3S | `python scripts/run_qc_c3s.py --config config/cycle_202611.yaml --variables precip tmax tmin` | P0 |
| | *les deux flux, reconnus au nom du fichier : journalier (horizon en jours, comparé à `max_lead_days`) et mensuel (ensembles décalés regroupés comme à la lecture, membres comptés année par année, horizon en mois comparé à `horizon.max_lead_months`). Un flux attendu par la configuration (`precip_from`, T2m mensuelle) et absent est signalé.* | |
| E1 · mise à jour de CHIRPS (année en cours, à chaque cycle) | `python scripts/run_download_chirps.py --config config/cycle_202612.yaml` | P1 |
| | *sans `--years` : l'année du dernier mois écoulé. Une année incomplète est retéléchargée si UCSB a publié un fichier plus récent (date `Last-Modified`) ; une année complète, jamais. `--refresh` force. La version est celle du cycle ; `--version 2.0\|3.0` télécharge l'autre sans changer le cycle (D59).* | |
| E1 · référence CHIRPS (archive + normales, seulement si CHIRPS a changé) | `python scripts/run_obs_chirps.py --config config/cycle_202609.yaml` | P1 |
| E2 · cumuls C3S par période | `python scripts/run_c3s_totals.py --config config/cycle_202609.yaml` | P1 |
| | *`--streams monthly` ne recalcule qu'un flux (sans réécrire l'autre fichier) ; `--periods` choisit les périodes (voir ci-dessous).* | |
| E2 · températures C3S par période | `python scripts/run_c3s_temperature.py --config config/cycle_202609.yaml` | P1 |
| E1 · CHIRPS 1981–1990 (une fois) | `python scripts/run_download_chirps.py --config ... --years 1981 1990` | P1 |
| E1 · température observée ERA5 (horaire → journalier) | `python scripts/run_download_era5_hourly.py --config ... --years 1981 2026 --workers 4` | P1 |
| E1 · référence ERA5 (archive + normales) | `python scripts/run_obs_era5.py --config config/cycle_202609.yaml` | P1 |
| E2 · NMME (désactivé depuis le 23/09/2026 — voir plus bas) | `run_download_nmme.py`, `run_nmme_totals.py` | — |
| E4 · skill brut, produit par produit (netCDF) | `python scripts/run_skill_raw.py --config config/cycle_202609.yaml --systems c3s --variables precip` | P2 |
| | *`--metrics deciding` (défaut) \| `reported` \| `all` \| liste explicite* | |
| E4 · cartes de skill (une carte par produit, métrique et période) | `python scripts/run_plot_skill_raw.py --config config/cycle_202609.yaml` | P2 |
| | *`--metrics all` trace aussi les compagnons ; `--products` restreint le catalogue* | |
| E4 · diagrammes de fiabilité et ROC (R) | `python scripts/run_skill_diagrams.py --config config/cycle_202609.yaml --scales month season` | P2 |
| E4 · reconstruire le tableau de synthèse depuis les netCDF | `python scripts/run_skill_raw.py --config config/cycle_202609.yaml --from-maps` | P2 |
| E4–E6 · mois d'initialisation déjà vérifiés, et ceux qui restent à calculer | `python scripts/run_hindcast_scores.py --config config/cycle_202611.yaml` | P6 |
| E5 · calibration, scores, comparaison, registre | voir « Calibration et comparaison (phase P3) » | P3 |
| E6 · produits multi-modèles (brut et calibré, trois schémas) | `python scripts/run_multimodel.py --config config/cycle_202609.yaml --periods all-seasons` | P6 |
| E6 · cartes de prévision multi-modèles | `python scripts/run_plot_multimodel.py --config config/cycle_202609.yaml` | P6 |
| E6 · vérification du multi-modèle (scores, cartes, diagrammes) | `python scripts/run_skill_multimodel.py --config config/cycle_202609.yaml --periods all-seasons` | P6 |
| E8 · produit informatif « part du total annuel » | `python scripts/run_season_share.py --config config/cycle_202609.yaml --scales season` | P6 |
| E8 · sorties GeoManager (une couche par fichier, toutes les échéances sur `time`) | `python scripts/run_geomanager_export.py --config config/cycle_202611.yaml --families forecast seasonal_share skill` | P6 |
| | *prévision calibrée par défaut (`--kinds raw calibrated` pour les deux), part du total annuel, cartes de skill sans les redessiner. Les cartes de skill (`run_plot_skill_raw.py`) et la part annuelle écrivent déjà leurs couches en même temps que leurs PNG (`--no-geomanager` pour s'en passer, `--geomanager-only` pour les couches seules). Chaque fichier est relu comme GeoManager le lit : GDAL netCDF, puis un GeoTIFF COG par date.* | |

Chaque étape existe aussi en notebook opérationnel (voir plus bas). Scripts et notebooks appellent la même fonction `run(...)` de `eccas_s2s/operations/`.

Tester une requête sans télécharger : ajouter `--dry-run`.

## Où sont les fichiers

| Contenu | Emplacement (défini dans le YAML) |
|---|---|
| Données brutes immuables | `DATA_OSF/raw/<système>/<YYYYMM>/` |
| CHIRPS quotidien découpé sur la CEEAC (0,25°) | v2.0 : `DATA_OSF/raw/chirps/daily_p25/chirps-v2.0.<YYYY>.days_p25_ECCAS.nc` ; v3.0 : `DATA_OSF/raw/chirps/CHIRPSv3.0/daily_p25/chirps-v3.0.<YYYY>.days_p25_ECCAS.nc` |
| Référence CHIRPS dérivée (partagée par les cycles d'une même version) | v2.0 : `DATA_OSF/derived/obs/chirps/` ; v3.0 : `DATA_OSF/derived/obs/chirps_v3.0/` |
| Référence température ERA5 dérivée | `DATA_OSF/derived/obs/era5/` |
| Valeurs NMME par période | `DATA_OSF/derived/nmme/<YYYYMM>/` |
| Cumuls C3S par période | `DATA_OSF/derived/c3s/<YYYYMM>/c3s_<centre>_<variable>_<kind>_periods.nc` (flux journalier) et `…_periods_monthly.nc` (flux mensuel) |
| Journaux et manifestes d'exécution | `OUTPUTS_OSF/runs/<run_id>/{run.log, manifest.json}` |
| Scores de skill (netCDF, un fichier par métrique) | `OUTPUTS_OSF/skill/<YYYYMM>/raw/netcdf/<système>_<modèle>/<échelle>/<variable>/<produit>/<métrique>.nc` |
| Cartes de skill (une par période) | `…/raw/figures/<système>_<modèle>/<échelle>/<variable>/<produit>/<métrique>/<période>.png` |
| Diagrammes fiabilité et ROC (par famille) | `…/raw/diagrams/<système>_<modèle>/<échelle>/<variable>/<famille>/{reliability,roc}/<période>.png` |
| Synthèses | `OUTPUTS_OSF/skill/<YYYYMM>/raw/skill_raw_summary.csv`, `…/calibrated/{skill_calibrated_summary,comparison_raw_calibrated}.csv` |
| Registres **du cycle** | `OUTPUTS_OSF/registry/<YYYYMM>/{products_eligibility,models_eligibility,calibration_methods}.csv` |
| Produits multi-modèles (netCDF et cartes) | `OUTPUTS_OSF/mme/<YYYYMM>/{raw,calibrated}/<variable>/<échelle>/<schéma>/…` et `…/figures/<variable>/<échelle>/<schéma>/<produit>/<produit>_<raw\|calibrated>_<schéma>_forecast_<période>.png` |
| Part du total annuel | `OUTPUTS_OSF/climatology/<YYYYMM>/seasonal_share/` |
| Sorties GeoManager (tout le cycle) | `OUTPUTS_OSF/geomanager/<YYYYMM>/forecast/<raw\|calibrated>/<variable>/<échelle>/<schéma>/<produit>[_<couche>]_<échelle>_<kind>_<schéma>_<YYYYMM>.nc`, `…/seasonal_share/<variable>/<échelle>/seasonal_share_<échelle>_<YYYYMM>.nc`, `…/skill/<raw\|calibrated\|gain>/<système>_<modèle>/<variable>/<échelle>/<métrique>[_<cat>]_<produit>_<échelle>_<système>_<modèle>_<kind>[_<méthode>]_<YYYYMM>.nc` |
| Prévisions émises (archive) | `ARCHIVE_OSF/<YYYY>/<MM>/<run_id>/` |

## Modules OSF (phase P0)

| Module | Rôle |
|---|---|
| `eccas_s2s.settings` | lecture et validation de la configuration du cycle |
| `eccas_s2s.provenance` | `RunContext` (journal + manifeste), `archive_run` |
| `eccas_s2s.core.periods` | décades / mois / saisons relatives à l'initialisation, années bissextiles |
| `eccas_s2s.core.daily` | pluie journalière depuis le cumul C3S (**jour 0 = jour d'initialisation**), agrégation par période |
| `eccas_s2s.io.c3s_read` | lecture GRIB → structure `(year, number, lead_day, latitude, longitude)` |
| `eccas_s2s.agro.calendars` | paramètres Liebmann (v10) et faisabilité par initialisation |
| `eccas_s2s.io.c3s_qc` | contrôle qualité des fichiers bruts : membres, années, horizon reçu, échéances manquantes |
| `eccas_s2s.obs.chirps` | lecture CHIRPS, contrôle qualité et cumuls décadaires/mensuels en une passe mois par mois |
| `eccas_s2s.obs.climatology` | cumuls observés des périodes d'un cycle, normales 1991–2020 par maille et par période calendaire |
| `eccas_s2s.obs.regrid` | moyenne par blocs exacte 0,05° → 1° (grilles emboîtées) ; remaillage conservatif 0,25° → 1° (grilles non emboîtées) |
| `eccas_s2s.obs.era5` | lecture ERA5 journalier, contrôle qualité, moyennes décadaires et mensuelles |
| `eccas_s2s.io.nmme_cpc` | fichiers NMME du serveur NOAA/CPC (moyenne d'ensemble) |
| `eccas_s2s.core.monthly` | agrégation mois et saisons depuis des données mensuelles |
| `eccas_s2s.products.masks` | masque de saison sèche (méthodes `iri` par défaut, `relative`, `absolute`) |
| `eccas_s2s.products.forecast` | produits d'une prévision (cumul, anomalie, probabilités, seuils, SPI) et combinaison multi-modèle |
| `eccas_s2s.registry` | registres d'un cycle (`registry/<YYYYMM>/`), lecture, écriture et fusion des tables |
| `eccas_s2s.operations.hindcast_scores` | signatures et réutilisation des scores de hindcast, par mois d'initialisation |
| `eccas_s2s.operations.dry_season` | masque sec des périodes, commun aux produits, aux cartes de scores, aux synthèses et aux diagrammes |
| `eccas_s2s.viz.maps` | panneaux de cartes CEEAC |
| `eccas_s2s.validate.cv` | validation croisée LOYO (moyenne et quantiles laissant l'année dehors) |
| `eccas_s2s.validate.pairs` | couples prévision/observation, catégories observées et probabilités des terciles |
| `eccas_s2s.validate.scores` | scores par maille (déterministes, RPS/RPSS, Brier, aire ROC) |
| `eccas_s2s.core.geo` | masque CEEAC (point de grille dans le shapefile), fraction de surface au-dessus d'un seuil |
| `eccas_s2s.validate.pooled` | couples de tous les points de grille d'une zone, pour les diagrammes |
| `eccas_s2s.validate.r_bridge` + `zone_diagrams.R` | diagrammes de fiabilité et ROC avec le paquet R `verification` (`zone_scores.R` ne sert plus qu'au contrôle croisé Python ↔ R des tests) |
| `eccas_s2s.viz.ceeac_maps` | cartes à la charte CAPC-AC (shapefile CEEAC, logo, barre de couleur commune) |
| `eccas_s2s.operations.*` | étapes opérationnelles (`run(...)` + `main(argv)`) : `download_c3s`, `qc_c3s`, `obs_chirps`, `c3s_totals`, `c3s_temperature`, `skill_raw`, `skill_diagrams`, `plot_skill_raw`, `calibrate_hindcast`, `multimodel`, `plot_multimodel`, `skill_multimodel`, `season_share`, `download_chirps`, `housekeeping` |

Les modules historiques (`eccas_s2s.config`, `core.processing`, `pipeline`) sont conservés tels quels.

## Vérification par produit (phase P2)

La chaîne ne livre pas « une prévision » mais un **catalogue de produits**, et chacun est une
question opérationnelle différente : un cumul se juge sur son erreur, une carte de terciles sur
son score de probabilité ordonnée, une carte « plus de 200 mm » sur son score de Brier. La
vérification suit donc le catalogue (`eccas_s2s/products/catalogue.py`), 13 produits par échelle
pour la pluie.

| Nature | Produits | Décide | Compagnons calculés avec |
|---|---|---|---|
| valeur | `cumul`, `anomalie`, `spi` | MSESS, ACC (anomalie) | corrélation (discrimination) |
| 3 catégories | `terciles`, `spi_classes` | RPSS | RPSS débiaisé, GROC |
| événement | `categorie_BN/AN`, `quintile_bas/haut`, `depassement_median`, `depassement_<mm>` | BSS | BSS débiaisé, ROC − 0,5 |

- **Deux conventions de lecture.** Un produit défini par une **position dans la distribution**
  (terciles, P20, médiane, P80, classes SPI, SPI) ou par un **écart** (anomalie, D57) est lu dans
  la climatologie **du modèle lui-même** en LOYO, comme `run_forecast_v2` ; un produit défini en **valeur absolue** (cumul,
  seuil en mm) est lu contre le seuil **observé**. Le premier survit au biais, le
  second le subit — et c'est ce que la phase P2 doit établir. Côté observation, tous les seuils
  viennent de l'observation en LOYO. Le basculement est porté par l'attribut
  `uses_own_climatology` de la distribution : la loi calibrée de P3, qui vit déjà sur l'échelle
  de l'observation, utilise partout les seuils observés.
- **Scores débiaisés.** Une probabilité comptée sur *m* membres porte une erreur
  d'échantillonnage qui gonfle le RPS et le score de Brier ; nos hindcasts vont de 20 à 31
  membres, donc le score brut classe en partie par taille d'ensemble. `rpss_fair` et `bss_fair`
  (Ferro 2007) retirent cette pénalité et servent à comparer les modèles entre eux ; les
  versions classiques restent publiées, car ce sont elles que l'utilisateur subit.
- **Valeur sans skill par métrique.** Un score de skill vaut 0 sans skill, mais une **aire ROC
  et un GROC valent 0,5** : la fraction de surface utile est comptée au-dessus de
  `NO_SKILL_VALUE`, sans quoi le critère compterait tout le domaine.
- **Admission d'un modèle (§3.3).** Le registre répond à « ce modèle est-il exploitable ? », pas
  à « est-il bon brut ». Le critère est la **discrimination** sur ≥ 5 % du masque : un modèle qui
  ne discrimine nulle part est écarté (aucune calibration ne crée de l'information), un modèle
  qui discrimine mais reste biaisé est conservé — c'est le travail de P3. D'où trois états par
  produit : *exploitable — utilisable brut*, *exploitable — à calibrer*, *non exploitable*.
- **Diagrammes par famille.** Une fiabilité et un ROC par famille, toutes les classes sur le même
  repère : `terciles` (BN/NN/AN), `classes_spi`, `seuils_percentiles` (P20, médiane, P80),
  `seuils_cumul` (les seuils en mm de l'échelle). Pour les seuils en millimètres **seulement**,
  les mailles où l'événement ne se produit jamais ou toujours sont écartées du poolage : 300 mm
  en saison est banal à l'équateur et impossible au Sahel, et les mélanger ferait parler la
  courbe du gradient climatique. Cartes et diagrammes lisent les **mêmes** probabilités
  (`product_probabilities`).

## Calibration et comparaison (phase P3)

La calibration reprend **exactement** la vérification de P2 : mêmes produits, mêmes métriques
décisives, même contexte d'observation, mêmes périodes, même masque. Seule la distribution
change — l'ensemble brut en P2, la loi calibrée en P3 — donc l'écart mesuré ne peut venir que de
la calibration.

- **Une méthode n'est essayée que sur les produits auxquels elle peut répondre**
  (`eccas_s2s/calibrate/products.py`, table déclarative). La régression logistique par catégorie
  ne rend que les trois catégories des terciles : elle ne sert ni un cumul ni un seuil en mm.
  L'ELR décrit la distribution par ses seuils : elle sert les produits probabilistes, pas une
  valeur. Les corrections de biais, EQM, QDM et NGR/EMOS servent tout.
- **La référence du gain est la prévision interpolée sur la grille d'observation** (méthode
  `raw`), et non les cartes de P2 : celles-ci sont calculées à 1°, et les comparer à des scores
  calculés à 0,25° mélangerait l'effet de la calibration et celui du changement de grille.
- **Le gain est calculé maille par maille** (`eccas_s2s/validate/comparison.py`) et conservé en
  netCDF (`gain_<métrique>.nc`). Le résumé porte quatre nombres, pondérés par le cosinus de la
  latitude : `median_gain`, `fraction_improved`, `fraction_repaired` (le brut était sous sa
  valeur sans skill, le calibré est au-dessus) et `fraction_broken` (l'inverse). Les deux
  dernières existent parce qu'une médiane ment : une méthode qui répare l'équateur et casse le
  Sahel a le même gain médian qu'une méthode qui ne fait rien.
- **Méthode recommandée** : elle doit améliorer la maille typique **et** au moins la moitié du
  masque ; la retenue est celle du plus fort gain médian, départagée par la surface réparée. Si
  aucune ne qualifie, la recommandation est `raw` et le registre écrit pourquoi. Un gain
  inférieur à 1e-6 est une **égalité** et ne compte jamais comme amélioration : là où une
  méthode laisse le score inchangé, la différence n'est que du bruit d'arrondi. Registre :
  `registry/<YYYYMM>/calibration_methods.csv` — la méthode qui convient dépend du mois
  d'initialisation, chaque cycle a donc le sien.
- **Runs partiels et reprises.** La synthèse et la comparaison sont **fusionnées** d'un run à
  l'autre : relancer un modèle remplace ses lignes et garde celles des autres, et le registre est
  recalculé sur toute la comparaison du cycle. Après un run interrompu, `--rebuild-tables`
  reconstruit synthèse, comparaison et registre depuis les netCDF de scores déjà écrits, sans
  réajuster aucune méthode ; on relance ensuite les seuls modèles manquants (`--models`).
- **Sorties**, en miroir de l'arbre brut, avec un niveau `<méthode>` de plus :
  `skill/<cycle>/calibrated/netcdf/<système>_<modèle>/<échelle>/<variable>/<produit>/<méthode>/<métrique>.nc`.
  Les cartes (`--kind calibrated`) et les diagrammes (`--kind calibrated`) ne tracent par défaut
  que la **méthode recommandée**, avec la mention **Calibrated** dans le titre. Pour les
  diagrammes, la famille prend la méthode recommandée pour la majorité de ses produits : les
  trois courbes d'un même repère doivent venir de la même distribution.

| Étape | Commande |
|---|---|
| E5 · calibration + scores + comparaison | `python scripts/run_calibrate_hindcast.py --config config/cycle_202609.yaml --variables precip --scales month season` |
| E5 · cartes calibrées | `python scripts/run_plot_skill_raw.py --config ... --kind calibrated` |
| E5 · diagrammes calibrés | `python scripts/run_skill_diagrams.py --config ... --kind calibrated` |
| E5 · cartes de gain (calibré − brut) | `python scripts/run_plot_skill_raw.py --config ... --kind gain --products terciles` |
| E5 · reprise : tables et registre depuis les netCDF, sans recalcul | `python scripts/run_calibrate_hindcast.py --config ... --rebuild-tables` |
| E5 · compléter un modèle manquant | `python scripts/run_calibrate_hindcast.py --config ... --models ncep --periods all-months all-seasons` |

## Multi-modèle (phase P6)

- **On combine les produits, pas les distributions.** Chaque modèle produit son cumul, son
  anomalie, ses probabilités, ses dépassements et son SPI ; le multi-modèle en est la moyenne
  pondérée. En **calibré**, chaque modèle entre avec la méthode que le registre du cycle lui
  recommande **pour ce produit**.
- **Trois schémas de poids** : `equal` (référence, comme `run_forecast_v2`), `sqrt_members`
  (∝ √ du nombre de membres) et `skill` (∝ skill hindcast LOYO du produit : RPSS médian, ou la
  discrimination si moins de trois modèles ont un RPSS positif ; poids égaux sinon).
- **Décades** : combinées sur les sept modèles qui ont un flux journalier (pas NCEP).
- **Vérification** : le multi-modèle est noté par la chaîne qui note les modèles (mêmes
  produits, métriques, cartes et diagrammes), pour chaque schéma, en brut et en calibré, sous le
  système `mme`. Ses lignes entrent dans les synthèses, jamais dans les registres. Les poids du
  schéma `skill` sont ceux de tout le hindcast : sa vérification est légèrement optimiste.
- **Cartes de prévision** : règles d'affichage de `run_forecast_v2`, produit par produit ;
  probabilités en tranches de 5 % plafonnées à 90 %, blanches sous 35 % (« No dominant
  Class ») ; cumuls et anomalies en `contourf`, probabilités en `pcolormesh` gouraud (lissage
  d'affichage, aucune valeur interpolée) ; masque sec « dry mask » ; noms courts des modèles en
  pied, avec la méthode de calibration et, pour le schéma `skill`, le poids de chacun.

## Format des netCDF (CF-1.8)

Tous les fichiers de la chaîne passent par `eccas_s2s/io/netcdf.py` (`save`, `open_cf`), pour
qu'ils s'ouvrent ailleurs que dans xarray — CDO, ncview, GrADS, QGIS.

| Règle | Pourquoi |
|---|---|
| Une période devient un **axe `time` daté** (1ᵉʳ jour) avec `time_bnds` (début, fin exclue) | une dimension de type chaîne fait échouer CDO (« Unsupported file structure ») et ncview (« unknown data type (12) ») |
| Tout autre axe textuel (catégories, clés calendaires) devient un **entier** avec `flag_values` / `flag_meanings` | convention CF §3.5, lisible par tous |
| **Aucune variable texte** : libellés, clés et noms de catégories en **attributs globaux**, listes séparées par `\|`, dans l'ordre de l'axe | un tableau de caractères porté par l'axe du temps est lu comme « coordonnée caractère » par CDO, qui échoue dessus |
| `units`, `standard_name`, `axis` sur latitude et longitude ; pas de `_FillValue` sur une coordonnée | sans cela CDO annonce une grille « generic » au lieu de `lonlat` |
| Écriture atomique (`.tmp.nc` puis renommage), flottants en simple précision compressés | un lecteur ne voit jamais un fichier à moitié écrit |

`open_cf()` restaure la vue interne : `sel(period="season_m1")` et `sel(category="AN")`
fonctionnent comme avant, la conversion étant invisible pour le reste du code.

**Les sources restent en GRIB, et c'est délibéré.** Une prévision d'ensemble porte cinq axes
(année d'initialisation, membre, échéance, latitude, longitude) : le GRIB les porte
nativement — `number`, `step`, `time` — et `cfgrib` les lit directement, là où la conversion en
netCDF les rend pénibles et où le modèle de données de CDO, qui s'arrête à quatre axes, ne
suffit plus. La chaîne télécharge donc les hindcasts et prévisions C3S en GRIB et les ouvre avec
`cfgrib` (`eccas_s2s/io/c3s_read.py`), comme le fait `run_forecast_v2`.

Les netCDF de la chaîne sont des **produits dérivés** : cumuls par période, scores, gains,
normales. Ceux qui gardent les cinq axes (les cumuls de hindcast, intermédiaires internes)
s'ouvrent dans xarray et ncview ; pour un usage CDO, on part de la source GRIB ou d'une tranche
(une année, un membre). Tous les autres — scores, cartes de gain, archives d'observation — sont
à trois ou quatre axes et s'ouvrent partout.

Les fichiers écrits avant cette convention se réécrivent sans recalcul :

```bash
python scripts/run_housekeeping.py --config config/cycle_202609.yaml --to-cf
```

## Conventions à retenir

- **Masque de saison sèche** (`precip.dry_mask` dans `thresholds.yaml`, `--dry-mask` à
  l'exécution) : par défaut le critère de l'**IRI** (12/11/2026, commun avec l'étude
  ENSO–CEEAC) — une maille est sèche pour la période quand sa normale 1991–2020 est inférieure
  à 15 % de son total annuel normal **ou** à 30 mm, seuils donnés pour trois mois et mis à
  l'échelle de la période (un tiers pour un mois, jours/91,3 pour une décade). Le masque se lit
  dans la **climatologie** de la maille, pas dans la prévision.
- **Masque sec sur les scores (03/12/2026).** Le même masque, calculé une seule fois par
  `eccas_s2s/operations/dry_season.py` (qui fournit aussi les normales du multi-modèle), est
  appliqué aux **cartes de scores** de pluie — modèles seuls et multi-modèle, brut, calibré et
  gain : les mailles sèches y sont **hachurées** (sable pâle, hachures grises, légende « dry
  mask ») et leur score n'est pas tracé. Hachures et non gris, parce que le gris veut déjà dire
  « score négatif » sur ces cartes. Raison : en NDJ 2026-27 le nord du Tchad, en saison sèche,
  affichait un RPSS calibré supérieur à 0,5, valeur sans signification quand les années du
  hindcast sont presque toutes à zéro. Les **netCDF des scores gardent toutes les mailles** :
  `--no-dry-mask` (`run_plot_skill_raw.py`) trace tout. Pour 202611, le masque couvre 30 à 46 %
  de la CEEAC selon la saison.
- **Décisions sur les mailles en saison seulement (D53, 08/12/2026).** Tout ce qui résume un
  score de pluie sur la CEEAC écarte les mailles sèches **de la période** : médianes et surfaces
  des synthèses, comparaison brut ↔ calibré, donc registres et méthodes recommandées, poids
  `skill` du multi-modèle, couples des diagrammes de fiabilité et ROC. Les colonnes `dry_mask`,
  `n_cells` et `dry_fraction` des synthèses le disent ligne par ligne. La calibration elle-même
  est ajustée maille par maille : une maille sèche n'influence pas ses voisines. Après un
  changement de convention du masque, `run_skill_raw.py --from-maps` puis
  `run_calibrate_hindcast.py --rebuild-tables` refont tables et registres en une dizaine de
  minutes. Effet sur 202611 : 77 décisions de calibration sur 208 changent.
- **Cartes du SPI (D56, 08/12/2026).** Les classes SPI n'ont pas la même fréquence normale
  (16 % sec, 68 % normal, 16 % humide) : la plus probable est presque toujours « normal ». Une
  classe **domine** donc quand sa chance, rapportée à sa fréquence normale, augmente le plus
  (rapport des cotes), et n'est tracée qu'à partir du seuil équivalent aux 40 % des terciles :
  **20 %** pour sec et humide, **75 %** pour normal ; blanc sinon (`dominant_category`,
  `SPI_CLASS_BINS`). SPI déterministe : premier palier à ±0,25, parce qu'une moyenne de membres
  et de modèles varie trois fois moins qu'un SPI observé. Seuil de pluie nulle : 0,1 mm.
- **Références des scores (D57, 08/12/2026).** Une prévision sans information ne doit pas gagner
  de skill. Référence : moyenne des autres années (cumul), 0 (anomalie et SPI, déjà LOYO), 1/3
  par tercile, **16 / 68 / 16 %** (classes SPI), fréquence de l'échantillon (événements et seuils
  en mm ; la fréquence des autres années a été essayée et écartée : une climatologie lissée, sans
  prévision, y gagnait +0,025). Les valeurs notées sont celles qui sont publiées : l'anomalie
  brute est prise sur la climatologie du modèle lui-même (son biais ne pénalise plus l'ACC), et
  le SPI calibré est la moyenne calibrée lue dans la gamma **observée**. Avant, une prévision
  vide gagnait +0,17 de RPSS sur les classes SPI et le SPI calibré était noté sur une autre
  valeur que celle de la carte. Tests : `tests/test_osf_references.py`. Les scores du cycle
  202609 gardent l'ancienne notation ; ils ne sont pas réutilisables.
- **Sorties GeoManager (D58, 11/12/2026).** Chaque produit multi-modèle est aussi écrit comme
  une couche par fichier, toutes les échéances de l'échelle sur l'axe `time` (date = 1ᵉʳ jour de
  la période), sur le modèle de `preparer_terciles_capc.py` : une seule variable, `(time, lat,
  lon)`, latitudes décroissantes, `float32`, `_FillValue` −9999, CRS EPSG:4326 (`grid_mapping`),
  temps en jours entiers (`int64`, **sans** `_FillValue`) : quand GeoManager découpe la couche au
  pays, il la relit et la réécrit, et un `_FillValue` NaN sur le temps ne se convertit pas en
  entier (erreur 500 à l'import, corrigée le 11/12/2026). Le contrôle de l'export rejoue les
  étapes de GeoManager (`read_raster_info`, découpe au pays `clip_netcdf`, un COG par date).
  La saison sèche est **dans la couche** : 1 pour les probabilités montrées à partir d'un seuil
  et les cartes de catégorie dominante, un code près de l'échelle de la carte pour les champs
  continus (voir plus bas). Ce que la carte PNG laisse en blanc est laissé vide : terciles
  sous 40 %, catégories, quintiles et médiane sous 35 %, classes SPI sous 20 % (sec, humide) et
  75 % (normal). Terciles : BN, NN, AN et catégorie dominante (règles de
  `plot_tercile_summary`, codes p, 100 + p, 200 + p, 10 = aucune) ; classes SPI : sec, normal,
  humide et classe dominante (règle D56, même codage). Les attributs globaux reprennent ceux du
  run `multimodel` (modèles, poids, méthodes par modèle, masque sec, provenance) et ajoutent les
  dates des périodes, le codage, les valeurs réelles (`data_min`, `data_max`) et les classes de
  couleur de la carte PNG (`geomanager_style`). `geomanager_minimum` et `geomanager_maximum` sont
  les bornes **entières** à saisir dans le style. GeoManager colore ses tuiles avec large_image :
  `palette[floor((v − min)/(max − min) × 256)]`, la palette de 256 couleurs étant construite par
  `RasterStyle.get_custom_palette` sur un pas de 254 ; les valeurs au-delà des bornes prennent la
  première ou la dernière couleur. Un code sec loin de l'échelle écrase donc les classes : avec
  −999, tout le SPI tombait dans la dernière couleur (la carte n'affichait que le masque sec et
  « > 3 », 11/12/2026), et 6 à 35 % des valeurs des autres champs continus passaient dans une
  classe voisine. Codes secs retenus, près de l'échelle de chaque carte (11/12/2026) :

  | Couche | Saison sèche | Style GeoManager (min / max) |
  |---|---|---|
  | probabilités (terciles, classes SPI, catégories, quintiles, médiane) | 1 | 0 / 100 |
  | catégorie dominante (terciles, classes SPI) | 1 | 0 / 300 |
  | dépassement d'un seuil en mm | −10 | −10 / 100 |
  | cumul | −10 | −10 / 600 (mois), −10 / 1300 (saison) |
  | anomalie | −300 | −300 / 125 (mois), −300 / 175 (saison) |
  | SPI | −10 | −4 / 3 |
  | scores | −999 | −1 / 1 (0 / 1 pour la GROC) |

  Le code sec sous le minimum (SPI, scores) prend la première couleur, grise. −300 reste sous les
  anomalies prévues (−190 mm par mois, −240 mm par saison au plus en 202609 et 202611) ; l'export
  avertit de toute valeur que GeoManager peindrait comme la saison sèche (`dry_colour_limit`). Le
  maximum dépasse le haut de l'échelle d'une classe quand la classe « > haut » a sa propre
  couleur. Les tests simulent la palette exacte (`geomanager_palette`, `geomanager_colour`) : sur
  les couches de prévision 202611, 2,6 % des valeurs (saison sèche exclue) tombent dans une
  classe voisine, près d'une borne (palette de 256 couleurs, pas de (max − min)/256, et écart
  entre les pas 254 et 256) : 0,9–2,0 % pour le cumul, 1,7–2,4 % pour le SPI, 2,8–3,2 % pour les
  dépassements, 5,2–6,8 % pour l'anomalie (classes de 10 et 25 mm, pas de 1,7 et 1,9 mm). Des seuils décalés pour compenser les deux pas
  (254 et 256) n'y gagnent pas partout : écartés.
  Les terciles saisonniers 202611 sont identiques, valeur pour valeur,
  aux fichiers du script. **Toutes les cartes ont leur couche** : la part du total annuel (sans
  masque sec, produit climatologique) et chaque carte de skill — modèles bruts et calibrés
  (méthode recommandée), gains, multi-modèle —, un fichier par métrique (par catégorie s'il y
  en a), toutes les périodes, la saison sèche hachurée sur la carte codée −999 dans la CEEAC.
  Même sélection de fichiers pour les PNG et les couches (`plot_skill_raw.selected_files`).
  Tout va sous `OUTPUTS_OSF/geomanager/<cycle>/` ; module `operations/geomanager_export.py`,
  section 2 d'OP-09, et les étapes de cartes d'OP-07, OP-08 et OP-10. GDAL lit le netCDF grâce
  aux greffons `libgdal-netcdf` et `libgdal-hdf5` de l'environnement.
- **Version de CHIRPS (D59, 15/12/2026).** Chaque cycle choisit CHIRPS v2.0 ou v3.0
  (`observations.precip.version`, 2.0 si absent : les cycles 202609–202611 restent en v2.0).
  Toute la chaîne suit ce choix : téléchargement, cumuls et normales 1991–2020, calibration,
  scores, masque sec, SPI, produits et leurs attributs (`observed_reference`, titres de la part
  annuelle). Les deux versions ne se mélangent jamais : fichiers bruts et archives dérivées
  dans des dossiers distincts (tableau « Où sont les fichiers »), et un cycle refuse un fichier
  quotidien qui n'est pas de sa version. Les scores de hindcast d'un cycle en v3.0 ne réutilisent
  pas ceux d'un cycle en v2.0 : la signature D54 porte sur les valeurs observées. **Source v3.0**
  (celle du script CAPC-AC `download_chirps_v3_ceeac.py`) : quotidien final, désagrégation `rnl`,
  publié à 0,05° seulement,
  `https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/rnl/netcdf/byYear/chirps-v3.0.rnl.<YYYY>.days_p05.nc` ;
  l'année est découpée sur la CEEAC à 0,05° (900 × 600 mailles) puis moyennée par blocs de
  5 × 5 vers 0,25° (une maille en partie sur la mer prend la moyenne de ses sous-mailles
  valides), exactement comme le script. La v2.0 reste prise dans le produit 0,25° de UCSB.
- **Réutilisation des scores de hindcast (D54, 08/12/2026).** Le skill d'un mois
  d'initialisation ne dépend pas de l'année prévue. `run_skill_raw`, `run_calibrate_hindcast` et
  `run_skill_multimodel` reprennent les scores existants du même mois quand les données
  (hindcast, observation) et les réglages sont identiques, et les **calculent obligatoirement**
  sinon. Les signatures sont dans `skill/<cycle>/hindcast_scores.json` ; `--recompute`
  (`RECALCULER = True` dans les notebooks) force le calcul. Toute modification du code qui
  change la valeur d'un score doit augmenter `SCORING_VERSION` (`hindcast_scores.py`).
- **Écran et journal (08/12/2026).** Le notebook montre les étapes, les avertissements
  opérationnels et des lignes d'avancement (compte, pourcentage, temps écoulé et restant). La
  liste des fichiers et les avertissements techniques de Python vont dans `run.log`.
- **Dates des cumuls C3S :** le champ de l'échéance +24 h (daté du 2 à 00 UTC) contient la pluie du **1er**. L'ancienne chaîne décalait toutes les périodes d'un jour ; la chaîne OSF les aligne sur le calendrier des observations. Voir le notebook 00, section 4.
- **Périodes complètes uniquement :** une période qui dépasse l'horizon du modèle n'est pas produite.
- **Indicateurs de saison :** produits seulement si toute leur fenêtre de référence est dans la prévision ; une fenêtre déjà commencée n'est pas complétée avec des observations.
- **Production :** lancer la chaîne depuis un code commité (`dirty: false` dans le manifeste).

- **Deux flux de pluie C3S (décision du 23/09/2026) :** l'archive journalière ne contient, pour les systèmes à démarrages décalés, que les membres du 1er du mois ; l'archive mensuelle les contient tous. D'où, pour l'init. de septembre 2026 : UKMO 7 membres en hindcast contre **28**, BoM 3 contre **27**, NCEP aucun hindcast journalier contre **24**. **UKMO, BoM et NCEP** prennent donc leurs **mois et saisons** du flux mensuel, et leurs **décades** du flux journalier (UKMO et BoM seulement : NCEP n'a pas de décades). Le routage est déclaré modèle par modèle dans `systems.c3s.models.<centre>.precip_from`, jamais codé en dur ; `hindcast_streams()` (`operations/skill_raw.py`) l'applique à la vérification et à la calibration. Les deux flux sont écrits dans **deux fichiers distincts** parce qu'ils ne portent pas le même ensemble.
- **Conversion des cumuls mensuels :** l'archive mensuelle fournit `tprate`, un **débit moyen** en m/s sur le mois cible ; la conversion en millimètres utilise la **vraie longueur du mois** (`mm = tprate × 1000 × 86400 × n_jours`). Multiplier par 30 jours, comme le font certaines chaînes, sous-compterait un mois de 31 jours de 3 % et surcompterait février de 7 à 10 %. Vérifié sur ECMWF, qui porte les **mêmes 25 membres** des deux côtés : écart absolu moyen **0,005 mm** (0,014 % d'un mois à 60 mm), maximum 0,31 mm. Tolérance inscrite en test permanent : maximum < 0,5 mm, moyenne < 0,05 mm.
- **Normales observées :** 1991–2020, par maille et par période calendaire (`dekad_MM_D`, `month_MM`, `season_MM`), percentiles estimés par la position de Weibull ; communes à tous les modèles (D12).
- **Grilles :** CHIRPS 0,05° et C3S 1° sont emboîtées (20 × 20) : passage à 1° par moyenne par blocs exacte. Coordonnées CHIRPS recalées (stockées en simple précision).
- **Température :** observation = T2m horaire ERA5 (0,25°) agrégée en moyenne, maximum et minimum journaliers UTC ; modèles = Tmax/Tmin quotidiens C3S et T2m des **statistiques mensuelles** C3S (mois et saisons seulement).
- **NMME (désactivé le 23/09/2026) :** le dépôt disponible ne livre que la **moyenne d'ensemble**, donc aucune probabilité brute. Le système est mis à `enabled: false` dans la configuration plutôt que supprimé du code : le réactiver sera une ligne le jour où une source avec membres sera trouvée. Ce qui suit reste vrai de ce système — moyenne d'ensemble seulement (pas de membres) et fichiers **mensuels** ; donc mois et saisons uniquement (jamais de décades), et **aucune probabilité brute** : pas de RPSS, de score de Brier ni d'aire ROC. Ces modèles sont notés sur les scores déterministes, et leur éligibilité (§3.3) ne retient que le critère déterministe ; leurs probabilités ne pourront venir que de la calibration (P3). Les échelles autorisées par système sont dans `SYSTEM_SCALES` (`eccas_s2s/operations/skill_raw.py`).
- **Score de Brier :** `verification::brier` est appelé deux fois — seuils fins pour le score et le BSS (le classement par défaut en dix classes déplace la valeur), classement par défaut pour la décomposition fiabilité / résolution / incertitude (avec des seuils fins chaque classe ne contient qu'une prévision : la fiabilité se confond avec le score et la résolution avec l'incertitude). Les deux cas sont couverts par un test.
- **Couples archivés :** `zones/<modèle>/<zone>/pairs.csv` conserve les couples ; `--from-pairs` rejoue les scores R en quelques minutes après une correction du script, sans relire les hindcasts.
- **Masque CEEAC :** tout ce qui est vérifié, cartographié et publié est restreint aux mailles dont le centre tombe dans le shapefile CEEAC (`eccas_s2s.core.geo`, même définition que `create_geographic_mask` de la chaîne de référence). Il n'y a plus de traitement par zones : les scores sont calculés point de grille par point de grille, ce qui est plus détaillé qu'une moyenne de zone.
- **Organisation des sorties :** trois arbres (`netcdf/`, `figures/`, `diagrams/`) partageant les mêmes branches `<système>_<modèle>/<échelle>/<variable>/<métrique>/`. Un netCDF par métrique, une carte par période (dates explicites : « Novembre 2026 », « OND 2026 », « 1ʳᵉ décade de Novembre 2026 »).
- **Cartes lissées.** Les cartes sont tracées avec un **ombrage de Gouraud** — la couleur est
  interpolée entre les centres de maille — puis **découpées sur le contour CEEAC**. Un score varie
  continûment dans l'espace, et une carte en damier se lit comme si chaque maille était une mesure
  indépendante. Le lissage a un effet de bord : une maille manquante efface les quatre quadrilatères
  qui l'entourent, ce qui rongerait la frontière du masque ; les trous sont donc comblés par le plus
  proche voisin **avant** le tracé, et la découpe remet le bord exactement où le masque le met — rien
  de ce qui a été comblé n'est jamais visible.
- **Cartes de gain** (`--kind gain`) : palette divergente centrée sur zéro, brun pour une
  dégradation, vert pour une amélioration, blanc pour |gain| < 0,02. Produites pour les
  **terciles**, produit phare de la prévision saisonnière ; les autres produits sont disponibles
  par `--products`.
- **Lecture des cartes de skill :** même grille de lecture pour toutes les métriques — **gris sous la valeur sans skill, vert au-dessus** — et une phrase sous chaque carte rappelant la condition de bon skill (AUC > 0,5, RPSS > 0, …).
- **Diagrammes de fiabilité et ROC :** tracés en R, à partir des couples de **tous les points de grille du masque** (24 années seules ne remplissent pas dix classes de probabilité). Les intervalles de confiance rééchantillonnent des **années entières** (les points de grille voyagent avec leur année), et une classe alimentée par trop peu d'années est marquée d'une croix grise hors de la courbe. Une figure de fiabilité et une figure ROC par période, les trois catégories sur le même repère.
- **Hindcasts C3S :** demandés avec un jour d'échéance de plus, pour couvrir le 29 février des années bissextiles.
- **Horizon :** `max_lead_days` = horizon **reçu** (DWD 181 j, Météo-France 212 j pour l'init. 09 ; DWD 182 j pour l'init. 12, lu sur le CDS) ; le contrôle qualité signale tout écart avec la configuration.
- **Horizon commun 6 mois d'échéance** (`horizon.max_lead_months` dans le cycle) : le CDS refuse `leadtime_month 7` pour UKMO, BoM et NCEP, qui n'auraient donc au-delà ni mois ni saison. Une période est retenue si `month_offset + n_months <= 6` — pour une init. de septembre, jusqu'à **février 2027** et **DJF 2026-27**.
- **Choix des périodes (`--periods`)** : toute étape accepte le même sélecteur, et c'est lui qui décide dès qu'il est donné — une commande d'exploitation ne dépend donc jamais de ce que contient le bloc `development`.

  | Sélecteur | Effet |
  |---|---|
  | *(aucun)* | sous-ensemble de développement (`development.periods_per_scale`, 2 périodes par échelle) |
  | `--all-periods` ou `--periods all` | tout l'horizon |
  | `--periods all-months` / `all-seasons` / `all-decades` | une échelle entière |
  | `--periods season_m1` | une période par sa clé |
  | `--periods "OND 2026"` | une période par le libellé imprimé sur les cartes (français accepté : `"1ʳᵉ décade de Novembre 2026"`) |
  | `--periods all-seasons 2026-10` | plusieurs sélecteurs à la fois (la virgule marche aussi) |

  Rien n'est propre à une initialisation : les sélecteurs sont **relatifs au mois du cycle** (avec une init. de septembre `season_m0` vaut SON, avec une init. de mars il vaut MAM) et les libellés sont engendrés à partir de la date d'initialisation du cycle. Ils se tapent sans accent ni exposant (`1re decade de decembre 2026`) et sans casse.

  Un nom inconnu **arrête** l'étape (`SelectionError`) en listant les valeurs admises : une faute de frappe ne doit pas ressembler à un modèle sans données. Le sélecteur retenu est journalisé et écrit dans le manifeste ; sans lui, le sous-ensemble de développement est signalé en **avertissement**.
- **Sous-ensemble de développement** (`development.periods_per_scale`) : les deux premières décades, les deux premiers mois et les deux premières saisons, pour la mise au point seulement. En exploitation, on passe `--periods`, ou on retire le bloc de la configuration.
- **Un seul point de passage pour les périodes :** `cfg.periods_for(horizon_days, scales, selection=...)` (`eccas_s2s/settings.py`). Horizon, sélecteur et sous-ensemble y sont appliqués une fois pour toutes ; aucune opération ne rappelle `build_periods` directement.
- **Écriture partielle :** un run sur une sélection réécrit le fichier de cumuls en entier ; si le fichier existant contenait des périodes absentes de la sélection, l'étape l'**écrit en avertissement** avant de les remplacer.

## Notebooks

Deux familles :

- `notebooks/pedagogiques/` — expliquent la méthode, avec figures ; **commités avec leurs sorties**.
- `notebooks/operationnels/` — exécutent l'outil : une cellule *Paramètres*, puis « Exécuter tout » ; **commités sans sorties** (elles dépendent du cycle).

| Notebook | Type | Contenu |
|---|---|---|
| `pedagogiques/00_P0_fondations.ipynb` | pédagogique | configuration, provenance, périodes, dates des cumuls, faisabilité agro |
| `pedagogiques/01_observations_chirps.ipynb` | pédagogique | QC CHIRPS, cumuls calendaires, normales et percentiles par maille, masque sec, passage à 1°, sensibilité à la période de référence |
| `pedagogiques/02_cumuls_c3s.ipynb` | pédagogique | cumuls C3S par période, biais de moyenne et de variabilité des modèles bruts |
| `operationnels/OP_01_telechargement_qc_c3s.ipynb` | opérationnel | téléchargement C3S + contrôle qualité + horizon commun |
| `operationnels/OP_02_reference_chirps.ipynb` | opérationnel | mise à jour de l'année CHIRPS en cours, puis archive + normales (idempotent) |
| `pedagogiques/03_temperature_nmme.ipynb` | pédagogique | référence ERA5, percentiles extrêmes par maille, biais de température des modèles ; pourquoi NMME est suspendu |
| `operationnels/OP_03_cumuls_c3s.ipynb` | opérationnel | cumuls C3S par période |
| `operationnels/OP_04_reference_temperature_era5.ipynb` | opérationnel | téléchargement ERA5 horaire → journalier, archive et normales |
| `operationnels/OP_05_temperatures_c3s.ipynb` | opérationnel | téléchargement et périodes de T2m, Tmax, Tmin |
| `operationnels/OP_06_nmme.ipynb` | opérationnel | téléchargement NMME et valeurs par mois et saison — **suspendu** (NMME désactivé) |
| `operationnels/OP_07_skill_brut.ipynb` | opérationnel | scores bruts, cartes et diagrammes (P2) |
| `pedagogiques/04_skill_brut.ipynb` | pédagogique | lecture des scores bruts, cartes et diagrammes ; masque sec et références (cycle 202611) |
| `pedagogiques/05_calibration.ipynb` | pédagogique | pourquoi une méthode par produit, lire un gain sans se tromper, ce que la calibration peut et ne peut pas apporter à l'anomalie et au SPI (cycle 202611) |
| `pedagogiques/06_multimodele_spi.ipynb` | pédagogique | multi-modèle et poids, calcul du SPI, lecture des classes SPI, réutilisation des scores (cycle 202611) |
| `operationnels/OP_08_calibration.ipynb` | opérationnel | calibration, scores calibrés, comparaison, registre du cycle, cartes de gain et diagrammes ; `RECONSTRUIRE = True` pour reprendre après une interruption |
| `operationnels/OP_09_multimodele.ipynb` | opérationnel | produits multi-modèles brut et calibré (3 schémas de poids), cartes de prévision, part du total annuel |
| `operationnels/OP_10_verification_multimodele.ipynb` | opérationnel | vérification du multi-modèle (scores, cartes, diagrammes) et comparaison aux modèles seuls ; ≈ 10 h la première fois qu'un mois d'initialisation est traité, quelques minutes ensuite |

## Git

Commits au fil des phases, poussés vers `github.com/ludric-flan/eccas-s2s` (auteur `ludric-flan <armandludricngongang@gmail.com>`). Une prévision émise doit être produite depuis un commit propre (`dirty: false` dans le manifeste).
