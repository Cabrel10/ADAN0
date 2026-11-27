# ADAN0 — mémoire technique maître

**Référence permanente pour les reprises de session.** État consolidé le
2026-11-27 12:48 CET, à partir du code, des artefacts locaux et des rapports cités.
Les affirmations sont qualifiées comme vérifiées, historiques ou encore à
valider; les anciens résultats ne valent pas autorisation de trading.

## État opérationnel courant

- Le checkpoint PPO BTC 1h/72h v2 est conservé dans
  `models/ppo_1h_72h_v2_featurefix_500k/`. Il n'est pas promu: le backtest perd
  fortement en 2022 et ne clôture qu'un trade en 2023.
- L'ancien artefact
  `models/plan_system_one_final_s2718/best_calibrated.pt` demeure une cible
  distincte (`v3_mae_trade_h576_tp15_20`) et n'est pas remplacé.
- Nouveaux modèles 72h entraînés et scellés :
  `models/system_one_72h_final/btc/` et `/doge/`; OOF TRAIN et inférence VAL
  2022-2023 : `data/s1_72h_scores/{btc,doge}/`. Les fiches, hashes et AUC M0/M2
  sont dans `FICHE_S1.md` et `manifest.json` de chaque actif.
- `Clock1h72hEnv` consomme maintenant quatre scores S1 de façon opt-in; les
  observations sans S1 conservent leur schéma précédent. Deux smoke PPO 10k
  passent, avec EV critic positive et au moins une entrée sur chaque année VAL.
- Run final 500k en cours, BTC puis DOGE, seed 1729, checkpoints et évaluation
  VAL indépendants à chaque 25k. Au dernier palier BTC terminé (375k), 2023
  compte une clôture par scénario de frais; seuil d'activité du checkpoint
  courant non satisfait et alerte inscrite.
- Au contrôle du 2026-11-27 11:17 UTC, le PID 310649 exécutait
  `scripts/monitoring/paper_live_72h.py --db reports/paper_live/paper_72h.db`.
  Le processus est un paper BTC uniquement, pas le PPO v2: le script génère un
  signal à chaque heure complète après l'échauffement ATR. SQLite indiquait
  153 bougies, 14 événements (12 `atr_warmup`, `feed_connected`,
  `process_started`) et 0 trade. `orders_enabled=false`; aucun ordre n'est
  envoyé. Ne pas interrompre ce processus sans mandat explicite.
- TEST 2024+ n'a pas été consulté. Le paper live n'a pas été modifié.
- Au 2026-11-27 12:48 CET, le processus détaché tourne sous le PID 1013337
  (shell superviseur 1013334); logs
  `reports/final_run/ppo_final_72h_{btc,doge}_20261127_1145.log`, journal
  `reports/final_run/progress_eval.jsonl` et `.md`. Ne pas interrompre; vérifier
  le statut final vers 19h.

### Résumé des modèles S1 scellés

| Actif | Lignes 72h TRAIN | OOF disponible | SHA-256 du modèle | AUC M2−M0 sur folds TRAIN |
|---|---:|---|---|---|
| BTC | 34 412 | 2018-07 à 2021-12; 4 226 lignes précoces non scorées | `71a2877cae1eeabe99b7733fb48ee9c5f05ffd5db82a7ad3157fab9c4c751f1a` | Variable, de −0,0833 à +0,0457; pas de gain stable |
| DOGE | 21 583 | 2020-01 à 2021-12; aucune prédiction causale antérieure | `81ffe1ff791b515a3e3c984d24ea009af8895cd2c6871565cd05d2772a07ce4b` | Variable, de −0,0700 à +0,0342; pas de gain stable |

Les modèles utilisent HistGradientBoosting à quatre cibles (issue barrière,
EV net, MAE trade-censurée), pondération d'unicité et calibration isotone sur
le bloc temporel TRAIN final. Les OOF sont forward-only et purgés/embargo 72h.
Les périodes initiales non prédictibles restent manquantes et l'environnement
ne tire des épisodes que parmi les décisions effectivement scorées.

### État du run PPO 500k au palier 375k

Critic EV `−0.5489`. À 0,5 % RT, PPO fait −40.36 % en VAL 2022 (83 trades)
et +1.08 % en 2023 (un trade); à 0,2 % RT, −40.66 % en 2022 (112 trades) et
+1.35 % en 2023 (un trade). La baseline asymétrique fait −41.37 %/−41.03 %
à 0,5 % et −40.66 %/−13.34 % à 0,2 %. HOLD reste à 0 %.

Actions PPO en 2023 à chaque frais: WAIT 8 753, ENTER 1, HOLD 3, EXIT 1 sur
8 758 décisions; unique clôture EXIT_PPO. Échantillon insuffisant; seuil
15 trades/an FAIL. Le meilleur checkpoint satisfaisant ce gate demeure
`checkpoint_200000.zip`, mais ses rendements sont négatifs; aucune promotion.

La surveillance enregistre les métriques et actions agrégées toutes les 25k.
Le callback du run n'a pas persisté les probabilités/actions brutes de chaque
transition d'entraînement: une trace « chaque seconde / chaque action » ne peut
pas être reconstruite rétroactivement. le processus reste actif, sans ordre réel
et sans accès TEST. À partir de la cadence observée (médiane 2.67 min/25k,
moyenne récente 2.52 min/25k), estimation au palier 375k: BTC vers 13:38 CET
et les deux runs terminés vers 14:29 CET, sous réserve de la durée des évaluations.

## Contrats et conventions à ne pas confondre

### Marché, signaux et risque

- Mode autorisé: **SPOT long-only**, sans position short et sans ordre réel
  dans le paper. TEST (données à partir de 2024) reste fermé pour la sélection,
  l'entraînement et les évaluations décrits ici.
- Le mandat asymétrique 72h est distinct de l'ancien objectif
  **TP +1,5 % / horizon 48h**. Ne pas fusionner leurs labels, résultats,
  checkpoints ou conclusions.
- Paramètres du mandat 72h: décisions sur bougies 1h clôturées, exécution/
  barrières observées sur 5m, horizon maximal 864 bougies 5m (72h),
  `SL = clip(1.5 × ATR_1h / prix, 1.7 %, 2.5 %)`, `TP = 2 × SL`,
  break-even déclenché à +1R. L'environnement définit un stop BE à +0,6 %
  depuis l'entrée.
- Sizing de l'environnement: `notional = min(risk_budget / sl_fraction,
  max_position_size_pct × equity, equity)`, soumis au minimum d'ordre de
  configuration. Ne pas remplacer ces paliers ou le sizing par une règle
  indépendante dans le run 72h.
- Frais: 0,5 % aller-retour est la valeur par défaut (`fee_rt=0.005`); 0,2 %
  est un scénario de référence/sensibilité, pas le défaut. Slippage de
  l'environnement: 2 bps **par fill** (`slippage_per_fill=0.0002`), distinct
  des frais. Les résultats doivent donner les deux scénarios de frais et
  conserver le slippage.

### Causalité et splits

- Une observation prise à la décision `t` ne peut consommer que des données
  dont `available_at <= decision_time`. Les agrégations HTF doivent être
  complètes; une valeur propagée doit rester la dernière valeur clôturée et son
  âge doit être mesuré, surtout pendant les trous de données.
- `Clock1h72hEnv` lit uniquement les divisions `train` et `val`; ses bornes
  sont contrôlées dans le code. L'entraînement doit rester limité à TRAIN
  (jusqu'au 2021-12-31) et les évaluations à VAL 2022 et VAL 2023, séparément.
  Ne jamais ouvrir ni échantillonner TEST pour choisir un modèle.
- Les labels sont ex-post; les features d'entrée, normalisations, seuils et
  groupes doivent être ajustés sur TRAIN uniquement. Pour l'OOF TRAIN, appliquer
  un purge/embargo d'au moins 72h aux frontières. La validation VAL ne remplace
  pas l'OOF pour produire des entrées PPO TRAIN.

## Résultats et diagnostic du PPO v2

Source détaillée: `reports/adan_event_research/ppo_1h_72h_v2_postmortem.md`
et `.json`. Checkpoint conservé:
`models/ppo_1h_72h_v2_featurefix_500k/ppo_1h_72h_final.zip`
(SHA-256 `e427ab486c642e4607d7160bb31aa836ef4d999cda9d422fd62809a2ccf26049`).

- H4 est causal dans l'audit du checkpoint: zéro disponibilité future,
  erreur de reconstruction maximale inférieure à `8e-9` TRAIN et `4e-9` VAL.
  La valeur H4 peut cependant être ancienne pendant un trou (maximum observé
  23h TRAIN, 11h VAL).
- 2022 à 0,5 % RT: 59 trades, win rate 44,07 %, EV/trade −0,947 %, rendement
  −40,622 %, kill-switch. Sorties: 33 STOP, 10 EXIT_PPO, 10 BREAK_EVEN,
  6 TARGET.
- 2023 à 0,5 % RT: un trade clôturé (EXIT_PPO), résultat +0,209 %. Ce seul
  trade ne prouve ni rentabilité ni sélection conditionnelle.
- À 0,2 % RT, les simulations fermées divergent: 184 trades et −40,971 % en
  2022; un trade et +0,746 % en 2023. Sur les **mêmes 59 trades 2022**, avec
  prix/notionnels inchangés, repricer les frais améliore le PnL de −8,3276 à
  −5,7358 USDT. L'inversion du résultat global vient du changement de
  trajectoire/décisions, non d'une erreur de comptabilité des frais par trade.
- Le v2 a 19 composantes d'observation brutes (marché 9, position 7, compte 3).
  L'audit donne 8 734 décisions `WAIT` sur 8 757 décisions partagées en 2023;
  la probabilité `ENTER` moyenne sur états plats est d'environ 0,000228 et sa
  médiane d'environ `1.6e-6`.
- **Cause exacte du blocage 2023: non identifiée.** Des perturbations
  synthétiques de RSI H1, distance EMA50, ATR et variables de compte changent
  certaines probabilités, mais ne permettent pas d'isoler une cause causale;
  perturber tout le marché simultanément réduit encore `P(ENTER)`. Ne pas
  modifier une feature ou son échelle sur cette seule base. Conclusion étayée:
  policy fortement saturée vers WAIT et sensible à des interactions; l'audit
  ne démontre pas qu'elle choisit une poche rentable stable.
- L'explained variance du critic est une mesure de prédiction de valeur, pas
  une métrique d'espérance économique. Les métriques économiques, fréquence des
  trades et comportement hors échantillon restent les critères de promotion.

## Historique des bugs et limites de réutilisation

| Sujet | Connaissance à préserver | Statut / référence |
|---|---|---|
| MAE non censurée | L'excursion MAE pleine fenêtre mesure le marché, pas le risque d'un trade qui s'est déjà fermé. Les cibles de risque doivent être censurées à la sortie effective, sortie-bar incluse. | Le helper `compute_plan_outcomes` de `src/adan_trading_bot/offline/labeler_mfe_mae.py` documente et produit `MAE_TRADE`; le `compute_labels` historique conserve des champs MAE différents. Auditer le producteur avant réutilisation. |
| Fuite / disponibilité HTF | Respecter `available_at` et n'utiliser que les barres closes; vérifier les features futures par mutation et les timestamps. | `tests/test_clock_1h_72h_env.py`; postmortem H4 du checkpoint v2. Le résultat ne certifie pas tous les anciens producteurs. |
| Désalignement temporel / années futures | Les années de validation ou données futures ne doivent pas apparaître dans les états d'entraînement. | Le builder courant 1h/72h refuse les splits hors `train`/`val`; audits historiques plus larges doivent être vérifiés avant de réaffirmer le correctif global. |
| Fusible / arrêt anticipé | Les fusibles de l'ancien environnement ne sont pas un substitut à une simulation 72h causale et contrôlée. | Référence historique signalée dans les passations; le défaut précis «50 pas» n'est pas prouvé ici comme supprimé dans tous les environnements. |
| `closure_bonus` | Un bonus de clôture peut déformer l'objectif économique. | Il existe encore dans `multi_asset_chunked_env.py`; `tests/test_v20_action_pipeline.py` vérifie zéro dans son chemin testé. Ne pas conclure à sa suppression globale. `Clock1h72hEnv` rend l'écart exact d'équité réalisé. |
| Unicité / fuite `-tp_r` | Les fenêtres qui se chevauchent exigent une pondération de récence/uniqueness et les features ne doivent pas inclure un label dérivé du futur. | Exigences de la nouvelle S1; le dataset v3 existant ne vaut pas preuve que la cible 72h/BE et son OOF sont implémentés. |
| PPO horloge 5m | Les runs 5m historiques ont montré des problèmes de critic / HOLD-lock / churn; ne pas les confondre avec l'environnement horaire. | Constat historique des rapports de run; vérifier le rapport de chaque run cité. |

Cette table sépare explicitement faits de code, résultats d'audit et éléments
historiques rapportés. Une ligne marquée historique n'est pas une garantie que
tous les anciens chemins sont corrigés.

## Architectures et artefacts réutilisables

- Environnement 72h: `src/adan_trading_bot/environment/clock_1h_72h_env.py`.
  Horloge de décision horaire, données 5m, ATR/SL/TP/BE, horizon de 72h,
  masques d'actions, reward égal au delta exact d'équité réalisée et
  `ADAN_REWARD_PURE=1` dans le runner.
- Tests ciblés: `tests/test_clock_1h_72h_env.py`,
  `tests/test_72h_asym_baseline.py`, `tests/test_paper_live_72h.py`.
- PPO expérimental: `scripts/training/run_ppo_1h_72h.py`; évaluation:
  `scripts/evaluation/eval_ppo_1h_72h.py`; baseline:
  `scripts/validation/check_72h_asym_baseline.py`. Le runner entraîne
  actuellement un actif (BTC ou DOGE) et ne réalise pas seul les évaluations
  périodiques demandées sur VAL.
- Paper live: `scripts/monitoring/paper_live_72h.py`. Bougies publiques BTC
  5m, ATR 1h, ledger SQLite, frais/slippage et kill-switch; il s'agit d'une
  règle paper déterministe, non du checkpoint PPO, et il ne prend pas DOGE.
- System One historique: `models/plan_system_one_final_s2718/`. Fiche:
  `models/plan_system_one_final_s2718/FICHE_S1.md`; rapport:
  `report_3000.json`. Checkpoint SHA-256
  `926e05fecac54bed11a80513172225d3424f6c9b8357c982e3ddefcb5394f10e`.
  Il prédit les résultats du dataset plan `v3_mae_trade_h576_tp15_20`
  (45 426 plans TRAIN, 23 444 VAL; 3 000 updates sur CPU). Sa meilleure AUC TP
  indiquée est 0,5718; EV du top 10 % observée négative (−0,1042 R brut).
  Il n'est pas la cible demandée SL clip 1,5 ATR / TP 2R / BE / 72h.

## Portes obligatoires avant nouveau PPO ou promotion paper

1. Créer une cible et un dataset S1 spécifiquement 72h, avec barrière
   asymétrique exacte, BE, coûts et ambiguïtés intrabar conservatrices;
   vérifier causalité, timestamps, horizon et intégrité des labels.
2. Construire les features stationnaires sans fuite `-tp_r`; comparer M0
   (SL seul) et M2; effectuer validation temporelle purgée/embargo 72h,
   pondération unicité, calibrage sans fuite et scores OOF TRAIN plus inférence
   VAL 2022/2023.
3. Sceller le modèle (manifestes, hashes, fiche métriques) puis intégrer ses
   quatre sorties `p_tp_72h`, `p_sl_72h`, `ev_net_pred_72h`,
   `mae_pred_72h` à l'observation et au logger. Vérifier la disponibilité au
   timestamp de décision et la normalisation entraînée sur TRAIN uniquement.
4. Smoke-test de l'environnement intégré: `check_env`, conservation
   `reward == Δequity`, reload en processus neuf, sorties/actions valides, zéro
   fuite et activité non nulle sur VAL 2022 **et** 2023. Si moins de 10 trades
   sur une année, arrêter: ne pas lancer 500k.
5. Seulement après PASS, lancer un run PPO neuf, sauvegarder et évaluer tous
   les 25k sur VAL 2022 et 2023 séparément; enregistrer trades/actions,
   sorties, coûts, EV et DD à 0,5 % et 0,2 % RT. Ne pas utiliser TEST.
6. Ne promouvoir le paper que si les critères pré-définis passent sur les deux
   années. Sinon conserver les artefacts et publier le bilan sans prétendre à
   la rentabilité. Tout paper demeure sans ordre réel.

## Ressources et prudence de reprise

Au dernier contrôle, le disque racine était à 98 % avec environ 4 Go libres.
Avant de générer de nouveaux datasets ou checkpoints, vérifier l'espace disque,
les processus actifs et l'absence de conflit d'écriture. Ne pas supprimer ni
remplacer les artefacts ou modifications préexistants pour libérer de l'espace.
Ne pas télécharger de nouvelles données.
