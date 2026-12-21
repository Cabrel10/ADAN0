# ADAN — Catalogue de stratégies et patterns graphiques

Dossier précis de référence : `strategies/` (racine du dépôt ADAN0).
Ce catalogue est la base de recherche qui sera intégrée à ADAN par étapes
(voir `INTEGRATION_ADAN.md`). **Un catalogue n’est pas une performance** :
chaque entrée est une règle candidate causale, pas un résultat validé.

## Contenu

| Fichier | Contenu |
|---|---|
| `catalog_strategies.json` / `.csv` | **242 stratégies** en 12 familles : géométrie S/R-Fibonacci (28), systèmes de tendance (28), figures chartistes (32), price-action/SMC (24), oscillateurs/divergences (22), volume/profile (20), bandes de volatilité (18), déclencheurs candlesticks aux niveaux (18), multi-timeframes/sessions (16), mean-reversion statistique (12), microstructure dérivés (12), écoles classiques Wyckoff/Dow/VSA/Gann (12) |
| `catalog_patterns.json` / `.csv` | **150 patterns nommés réels** (candlesticks 1/2/3+ barres, figures chartistes, harmoniques, primitives de structure) déclinés en **2 958 templates causaux** (pattern × timeframe × confirmation × lookback). Un template = une spécification de détecteur instanciable, pas un pattern classique distinct |
| `structural_chart_signals.py` | Primitives causales implémentées : ATR, pivots fractals **confirmés avec lag k**, clusters S/R, distances au S/R en unités ATR, niveaux de Fibonacci, Alligator **non-shifté** (le shift classique serait du lookahead en feature), Bollinger/Keltner/TTM squeeze, flags pin-bar/engulfing/inside-bar. Test d’invariance au préfixe : exact (0 divergence) |
| `schema_annotation.json` | Schéma par bougie des `chart_features` que l’extracteur consommera (15 features × temporalité) |
| `classification_timeframes.json` / `strategies_by_timeframe.csv` / `INDEX_BY_TIMEFRAME.md` | Classement par observation : `OBS_5M`, `OBS_1H`, `OBS_4H`, `OBS_1D`, `GENERAL` (mono-TF portable), `INTER` (≥2 temporalités simultanées) + templates patterns inter-TF (niveau HTF × déclencheur LTF) |
| `VALIDATION_PROTOCOL.md` | Protocole sans fuite : splits purgés, frais officiels, paliers/crédits inchangés, métriques par stratégie |
| `INTEGRATION_ADAN.md` | Cartographie exacte vers les modules ADAN (`btc_inputs`, `StateBuilder`, extracteur, System One, `PortfolioManager`, `btc_checks`) |
| `generate_catalog.py` | Générateur déterministe des catalogues JSON/CSV (régénérable, auditable) |

## Contrat de causalité (non négociable)

1. Bougies **closes uniquement** à l’instant de décision.
2. Pivots fractals connus seulement `k` barres après le pivot (confirmation).
3. Lignes Williams **sans décalage forward** en features.
4. Aucune normalisation ni sélection sur VAL/TEST ; statistiques estimées sur TRAIN uniquement.
5. Les stratégies **proposent**, ADAN dispose : ordres uniquement via `PortfolioManager` (paliers, 3 crédits/48 h, frais, fee gate, barrières). Aucun signal direct → ordre.

## Statuts honnêtes

- Stratégies/patterns : `catalogued_not_yet_detected` / `template_spec_not_yet_detected`
  (détecteurs par stratégie = étape suivante, champ `features_to_compute` du catalogue).
- Famille `DERIVATIVES_MICRO` (12) : requiert funding/OI/liquidations/taker-flow —
  **absents du dataset spot actuel**, marqués `required_data`, exclus tant que le flux n’existe pas.
- `SMT` et rotation cross-actifs : requièrent un second actif, marqués dans `required_data`.
