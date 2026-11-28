# ADAN0 — mémoire technique maître

**Référence permanente pour les reprises de session.** État consolidé le
2026-11-28 13:40 CET, à partir du code, des artefacts locaux et des rapports cités.
Les affirmations sont qualifiées comme vérifiées, historiques ou encore à
valider; les anciens résultats ne valent pas autorisation de trading.

## État opérationnel courant

- Audit architecture réelle vérifié le 2026-11-28: les runs 500k du 27 novembre
  ont utilisé PPO MLP avec `Clock1h72hEnv`, pas la chaîne CNN/LSTM/cross-attention/
  FiLM/System One réelle. Cette constatation n'autorise aucun transfert des
  résultats économiques vers l'architecture cible.
- Reconnaissance réelle commencée sans nouvelle branche ni nouveau téléchargement:
  `ContextualTemporalFusionExtractor` accepte maintenant `use_temporal_lstm`,
  projette `s1_plan_scores` et fuse ses sorties dans `fusion_in`;
  `HourlyDecisionWrapper` impose une décision PPO par 12 barres 5m;
  le worktree `32975a` porte les mêmes corrections opt-in 72h.
- Le smoke réel est bloqué avant entraînement: `data/s1_scores/s1_train_s2718.npz`
  contient six dimensions, mais son modèle associé cible 48h/576 barres.
  Il ne peut pas être renommé ou substitué à une cible 72h/864 barres.
- Tests locaux: `tests/test_real_architecture_integration.py` passe 3/3
  (wrapper 12×5m, conservation de reward, perturbation S1 + gradient).
  Aucun 500k réel n'a été lancé.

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
- Runs finaux 500k séquentiels, seed 1729, terminés pour BTC et DOGE.
  Chacun a 20 évaluations VAL (25k–500k), rechargement/prédiction réussi;
  la porte d'activité finale passe, mais la porte économique échoue. Aucun
  modèle n'est promu au paper.
- Au contrôle du 2026-11-27 11:17 UTC, le PID 310649 exécutait
  `scripts/monitoring/paper_live_72h.py --db reports/paper_live/paper_72h.db`.
  Le processus est un paper BTC uniquement, pas le PPO v2: le script génère un
  signal à chaque heure complète après l'échauffement ATR. SQLite indiquait
  153 bougies, 14 événements (12 `atr_warmup`, `feed_connected`,
  `process_started`) et 0 trade. `orders_enabled=false`; aucun ordre n'est
  envoyé. Ne pas interrompre ce processus sans mandat explicite.
- TEST 2024+ n'a pas été consulté. Le paper live n'a pas été modifié.
- Au 2026-11-27 17:21 CET, les processus d'entraînement sont terminés. Logs
  `reports/final_run/ppo_final_72h_{btc,doge}_20261127_1145.log`, journal
  `reports/final_run/progress_eval.jsonl` et `.md`. Les journaux confirment
  `training_complete=true` et `checkpoint_reload_and_predict=true`.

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

### Résultat vérifié des runs PPO 500k (2026-11-27)

Les runs terminés ont chacun 20 évaluations (25k à 500k). L'activité finale
atteint au moins 15 trades/an à chaque scénario de frais. Cela ne signifie pas
rentabilité. Les deux actifs déclenchent un kill-switch en VAL 2022 et
présentent des pertes proches de −40 %; la politique n'est pas promue.

| Actif | Critic EV à 500k | Checkpoint retenu | Score de sélection | 2022 / 2023 à 0,5 % RT (trades) | 2022 / 2023 à 0,2 % RT (trades) |
|---|---:|---|---:|---|---|
| BTC | 0.8166 | 400k | −19.3896 | −41.49 % (133, kill) / −1.82 % (32) | −40.05 % (196, kill) / +6.12 % (15) |
| DOGE | −0.3432 | 125k | −12.3556 | −40.09 % (101, kill) / +1.52 % (16) | −40.92 % (172, kill) / +2.70 % (20) |

Les rapports détaillés des checkpoints sélectionnés (`best_val_report.json`)
indiquent:

- BTC 400k: 2022 −40.26 % à 0,5 % et −15.86 % à 0,2 %; 2023 −9.77 % et
  +1.26 %. SHA-256 modèle `069c5fbc2a77402741183ce8ec8ecedab26a12c38dcfee58767b817ebd7a7ee8`;
  VecNormalize `788b4d2fa92c7bf730e115fd13f153bf8928424df781a121343cdb271a692837`.
- DOGE 125k: 2022 −40.35 % à 0,5 % et −40.52 % à 0,2 %; 2023 +7.90 % et
  +23.57 %. SHA-256 modèle `ae7b8df20c57545ec3be08d987c3b3dbc3c685bf88924827b981edafa3899723`;
  VecNormalize `f7c6341c89c173297f8e2420b471f585fa0506a7785e4d02341f849940b26f77`.

La sensibilité aux frais et les drawdowns/kill-switch en 2022 interdisent
d'interpréter les résultats positifs isolés en 2023 comme preuve d'un edge
robuste. Le critère de promotion paper échoue pour BTC et DOGE. TEST reste
fermé; aucun ordre réel n'a été activé.

La surveillance enregistre les métriques et actions agrégées toutes les 25k.
Le callback du run n'a pas persisté les probabilités/actions brutes de chaque
transition d'entraînement: une trace « chaque seconde / chaque action » ne peut
pas être reconstruite rétroactivement. Les logs agrégés permettent de vérifier
les paliers, distributions d'actions et sorties au pas de 25k, mais pas de
reconstituer les intentions exactes à chaque transition.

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
