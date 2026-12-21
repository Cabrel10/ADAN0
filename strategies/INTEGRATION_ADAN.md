# Intégration des stratégies dans ADAN — cartographie exacte

Principe : les stratégies ne deviennent jamais des ordres directs. Elles
deviennent (1) des **features géométriques causales** dans l’observation,
(2) des **plans candidats** pour System One, puis (3) des priors que le PPO
apprend à arbitrer. `PortfolioManager` (paliers, crédits 48 h, frais,
fee gate, stop 4 %/barrières) reste l’unique voie d’exécution.

## Étape 1 — Features `chart_features` dans l’observation (prochaine étape code)

- Calcul : `strategies/structural_chart_signals.compute_chart_features(df, k=2)`
  par temporalité (`5m/1h/4h/1d`) sur les bougies closes.
- Branchement officiel strict : `src/adan_trading_bot/training/btc_inputs.py::closed_observation`
  → clés d’observation par bloc (`chart_features_5m`, `_1h`, `_4h`, `_1d` optionnel :
  15 dims chacun, même primitive causale par TF), plus blocs `general` et `inter`
  calculés par `compute_inter_timeframe_features` au timestamp de décision
  (chaque TF sur sa dernière bougie **close** — schéma v2 dans `schema_annotation.json`,
  classement complet dans `INDEX_BY_TIMEFRAME.md`). Live : même calcul via
  `data_processing/state_builder.py`.
- Extracteur : dans `ContextualTemporalFusionExtractor` (mode strict), ajouter
  `chart_proj` (Linear+LayerNorm+SiLU, miroir de `s1_proj`) concaténé dans `fusion_in`.
- Garde-fous obligatoires avant entraînement : tests `influence`/perturbation et
  gradients par groupe dans `training/btc_checks.py` (pattern déjà utilisé pour
  `s1_plan_scores` : perturbation > 0 **et** gradients > 0 exigés), `check_env` natif.

## Étape 2 — Tri des stratégies (offline, causal)

Chaque stratégie du catalogue est instanciée comme détecteur
(trigger + invalidation + objectif des champs du catalogue) et testée en
simulation continue sur TRAIN uniquement (`VALIDATION_PROTOCOL.md`).
Sortie : tableau par stratégie (trades, EV nette frais compris, drawdown,
exposition, détention moyenne). Aucune sélection sur VAL/TEST.

## Étape 3 — Plans candidats System One

Les stratégies survivantes deviennent des générateurs de plans candidats
pour le dataset System One (même protocole que l’S1 officiel 72 h :
états datés causalement, labels à barrières asymétriques, scores OOF).
`LiveSystemOne` (`btc_inputs.py`) est le point de branchement runtime.

## Étape 4 — Le PPO arbitre

Le PPO reçoit `chart_features` + `s1_plan_scores` et choisit
WAIT/ENTER/HOLD/EXIT ; il apprend quand la géométrie justifie patience ou
action. Les questions « où sommes-nous dans la structure ? quel niveau est
défendu ? qu’est-ce qui invalide ? » deviennent des **features**, pas des ordres.

## Données requises par famille

| Famille | Donnée | Disponible dans le dataset BTC officiel ? |
|---|---|---|
| GEOMETRY_SR_FIB → VOLUME_FLOW, TREND, VOLATILITY, CHART, CANDLE, OSC, SMC, MTF, MEAN_REV, CLASSIC | OHLCV 5m/1h/4h/1d | Oui |
| DERIVATIVES_MICRO (12) | funding, open interest, liquidations, taker flow | **Non** — flux à créer, stratégies exclues avant cela |
| SMT / rotation cross-actifs (2) | second actif (ETH…) | Non dans le run BTC unique |
| Volume Profile / CVD précis | volume par prix / taker delta | Partiel (approximation par bougies ; delta exact = flux) |
