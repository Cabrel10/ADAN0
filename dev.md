# ADAN0 — Development & Operational Guide

> **Mémoire permanente :** lire d'abord [`docs/ADAN0_MASTER_KNOWLEDGE.md`](docs/ADAN0_MASTER_KNOWLEDGE.md)
> pour les contrats, résultats vérifiés, limites et portes avant entraînement.
> État courant du 2026-11-28 13:40 CET : les runs MLP 72h BTC/DOGE du
> 27 novembre sont des expériences simplifiées terminées à 500k; aucun modèle
> n'est promu. La reconnection réelle du pipeline a commencé: CNN, LSTM opt-in,
> projection S1 et wrapper horaire sont implémentés localement. Le smoke réel
> reste **bloqué** car l'unique table S1 six dimensions disponible,
> `s1_train_s2718.npz`, décrit une cible 48h/576 barres et non 72h/864 barres.
> Aucun run 500k réel n'a été lancé. Le checkpoint
> PPO v2 historique n'est pas promu. Le paper BTC du PID 310649 reste un
> processus distinct, sans ordre réel. Les notes de sessions ci-dessous sont
> historiques sauf mention explicite de leur statut courant.

## Reprise 2026-11-27 — mémoire et portes de la Phase finale

**Réalisé**

- Lu le postmortem `reports/adan_event_research/ppo_1h_72h_v2_postmortem.md`
  et `.json`, la fiche/rapport de S1 s2718, `Clock1h72hEnv`, son runner et les
  tests dédiés.
- Consigné les résultats du PPO v2, les contrats et limites de réutilisation
  dans `docs/ADAN0_MASTER_KNOWLEDGE.md`; ajouté ce renvoi au présent fichier.
- Créé `scripts/training/train_system_one_72h.py`, son labeler causal
  72h/BE, les scores forward-only OOF et l'inférence VAL pour BTC et DOGE.
  Fiches/hashes : `models/system_one_72h_final/{btc,doge}/FICHE_S1.md`.
- Branché les quatre sorties S1 dans l'observation horaire et l'évaluation VAL
  fraîche-processus. Tests ciblés : 16/16 PASS.
- Smoke PPO 10k BTC: check/reload PASS, critic EV `0.6555`, entrées VAL
  2022/2023 `34/4`. DOGE: check/reload PASS, critic EV `0.2245`, entrées
  `37/5`. Ces faibles nombres 2023 sont signalés, pas une preuve d'edge.
- Vérifié que la perturbation isolée des observations ne prouve aucune
  variable exacte responsable du sous-trading 2023. Conclusion: policy presque
  entièrement `WAIT`, interactions possibles, cause non isolée.
- Vérifié sans modification que le PID 310649 est un paper BTC autonome sans
  ordres réels; SQLite contenait 153 candles et zéro trade au contrôle.

**Run final terminé — bilan**

- Runs détachés BTC puis DOGE terminés; aucun processus d'entraînement actif.
  Logs :
  `reports/final_run/ppo_final_72h_{btc,doge}_20261127_1145.log`.
  Progression/evals : `reports/final_run/progress_eval.{jsonl,md}`.
- BTC: 500k, critic EV `0.8166`, rechargement/prédiction PASS, activité
  15 trades/an PASS. Au checkpoint final: à 0,5 % RT, 2022 `−41.49 %`
  (133 trades, kill-switch), 2023 `−1.82 %` (32 trades); à 0,2 %, 2022
  `−40.05 %` (196 trades, kill-switch), 2023 `+6.12 %` (15 trades).
  Checkpoint retenu par le sélecteur: 400k, score `−19.3896`; son rapport
  détaillé `best_val_report.json` affiche 2022 `−40.26 %` / `−15.86 %`
  et 2023 `−9.77 %` / `+1.26 %` aux frais 0,5 % / 0,2 %.
- DOGE: 500k, critic EV `−0.3432`, rechargement/prédiction PASS, activité
  15 trades/an PASS. Au checkpoint final: à 0,5 % RT, 2022 `−40.09 %`
  (101 trades, kill-switch), 2023 `+1.52 %` (16 trades); à 0,2 %, 2022
  `−40.92 %` (172 trades, kill-switch), 2023 `+2.70 %` (20 trades).
  Checkpoint retenu par le sélecteur: 125k, score `−12.3556`; son rapport
  détaillé affiche 2022 `−40.35 %` / `−40.52 %` et 2023 `+7.90 %` /
  `+23.57 %` aux frais 0,5 % / 0,2 %.
- **Verdict : activité PASS aux checkpoints finaux, économie FAIL pour les deux
  actifs.** Les pertes 2022 avec kill-switch et la sensibilité aux frais
  excluent toute promotion paper. TEST est resté fermé; aucun ordre réel.
- Les fichiers `progress_eval.jsonl` montrent 20 évaluations distinctes
  (25k à 500k) par actif. Chaque run confirme `checkpoint_reload_and_predict`;
  hashes et métriques des checkpoints retenus sont consignés dans le document
  maître. Les actions/probabilités brutes de chaque transition d'entraînement
  n'ont pas été persistées; aucune trace par-step rétroactive n'est possible.
- Instrumentation: chaque évaluation VAL 25k journalise actions et sorties
  agrégées. Le callback du run ne persiste pas les probabilités/actions brutes
  de chaque transition d'entraînement; cette trace par-step n'est pas
  reconstructible après coup sans relancer un run instrumenté.
- **Suite** : conserver les checkpoints et rapports comme expérience non promue.
  Aucun entraînement ou bascule paper additionnels sans nouveau mandat; garder
  TEST fermé.

---

## Session 2026-11-10 (~16:04 UTC / 17:04 Douala) — mandat PPO 500k + branchement System One

**Échéance 06:00 Douala DÉPASSÉE (consignée). Aucun service paper en marche.**
L'exécution suit le mandat le plus récent : PPO 500 000 transitions
TRAIN-only relié à System One, sans smoke présenté comme entraînement.

### Fait (vérifié)

- **Preflight PPO C1–C4 PASS** (rapport `/tmp/adan_ppo_preflight_20261109.json`,
  9 nov 20:50 UTC) : reload C2=true, 4 actions émises, entropie moyenne
  1.33358. Débit ENV réel mesuré : **17.7 pas/s** (300 pas, env réelle
  BTCUSDT discrete4, échantillon d'actions) ; construction env ≈ 54 s.
- **Évaluateur D3 créé** : `scripts/evaluation/eval_s1_checkpoint_metrics.py`
  — auc_tp_first + contrainte auc_mae_gt_2pct + EV top-10 % (0.005/0.00875),
  sélection au critère conjoint de l'instruction n°2, gate
  ADAN_REGISTRY_SHA256_ALLOWED + voie post-hoc frais
  (ADAN_FEE_EVIDENCE_PATH / ADAN_FEE_EVIDENCE_MAX_AGE_S).
- **Script de branchement System One créé** :
  `scripts/training/precompute_s1_scores.py` (npz ts_ns×6 dims
  [p_tp_first, p_sl_first, p_timeout, p_win, net_return_pred, mae_r_pred],
  plan argmax p_tp_first par état, sha consignés).
- Runner d'entraînement 500k créé : `scripts/training/run_ppo_train.py`
  — multiples exacts du rollout (n_steps=500), checkpoints tous les 50 000,
  métriques JSONL par éval (récompense/épisode, entropie, % 4 actions,
  explained variance, trades, drawdown), preuve obs S1 (non-constante),
  reload final en processus NEUF, alerte WAIT>99 %.
- Env worktree : injection opt-in `s1_plan_scores`
  (`worker_config["s1_scores_path"]`) ajoutée dans `_setup_spaces` /
  `_build_observation` — SANS la clé, l'espace d'observation reste celui des
  tests ; re-run S-tests lancé pour le prouver.

### En cours

- **PPO 500k TRAIN-only en cours d'exécution** (pid varié, log
  `/tmp/ppo500k.log` tronqué toutes les 30 min) : `models/ppo500k_s1729/`,
  n_steps=500/batch=125, seed 1729, checkpoints tous les 50 000, éval
  toutes les 5 000 dans `metrics_eval.jsonl`, preuve de branchement System
  One consignée dans le rapport final (obs `s1_plan_scores` présente +
  série non constante, shape 6). Débit réel : **~11.5 pas/s**
  (mesures comparées 2 vs 4 threads : 2 threads plus rapide) → ETA ~12 h.
- **S1 scellé** : `models/plan_system_one_final_s2718/best_calibrated.pt`
  — sha256 `926e05fecac54bed11a80513172225d3424f6c9b8357c982e3ddefcb5394f10e`,
  critère conjoint instr. n°2 (voir FICHE_S1.md du dossier) ; EV top-10 %
  NÉGATIVE déclarée (−0.1042 R brut, −0.1130 R @0.875 % fees) ; SCORE
  branché, PAS une garantie de rentabilité.
- **Table de scores précalculée** :
  `data/s1_scores/s1_train_s2718.npz` (5 565 états × 6 dims, TRAIN
  v3_mae_trade 2017-09-20→2021-12-30, sha256
  `96a33cfb38b361befa1da91dda3edd18682b5fb51216da0d6254aff1f04241e9`).

### Suivant (portes dans l'ordre)

1. **Fin des 500 000 transitions** → rapport `report_500000.json`, reload
   processus neuf + preuve des 4 décisions (exigence mandat).
2. Pendant le run : rien qui touche à l'env quasi-concurrent en CPU ;
   consigner les éval dans le journal de session.
3. Après les 500k : éval VAL 2022/2023 (BTC/DOGE séparés, vs
   HOLD/aléatoire/top-k System One, 0.005/0.00875) + règle d'allumage.
4. Harnais paper réel (bougies clôturées, kill-switch, idempotence) —
   jamais lancé avant la preuve n°4.
5. Audit causal des 16 indicateurs (filière v4_final).

---

## Instruction N°2 — horloge et exécution paper-first (2026-11-09)

**Horloge VPS vérifiée : 2026-11-09 20:52 CET (Douala, UTC+01:00) /
19:52 UTC ; échéance 2026-11-10 06:00 CET / 05:00 UTC ; 9 h 07 restantes.**
Aucun service paper n'est lancé.

**Gates de paper constatées, avant toute tentative :**

- `models/` ne contient aucun checkpoint PPO `.zip`. Le moniteur
  `scripts/monitoring/paper_trading_monitor.py` charge SB3 PPO (`PPO.load`)
  et son `--model` est un `.zip` de policy à actions continues ; les
  checkpoints supervisés System One sont des `.pt` incompatibles.
- `main.py --mode paper` reste un stub. `PlanModel` peut charger un System One
  `.pt`, mais ses sorties sont déclarées `execution_authorized: false` et
  l'inférence exige un état nommé et des plans candidats. Aucun adaptateur
  live/paper de cette chaîne n'est établi.
- Le monitor actuel ne garantit pas les bougies clôturées (il garde la dernière
  bougie OHLCV renvoyée), ne calcule pas le contrat d'indicateurs System One,
  ne possède qu'un arrêt `KeyboardInterrupt`, n'a pas de rotation de logs ni
  de redémarrage idempotent établi. Il ne satisfait donc pas le rehearsal Phase E.
- L'évaluateur refuse actuellement les checkpoints après validation stricte :
  d'abord, le contrat de frais courant (`a0411782…`) diffère de celui scellé dans
  les checkpoints (`d50d4cb1…`) car la preuve de frais du 2026-11-04 est expirée
  (130 h). Une tentative métrique post-hoc avec cette preuve périmée a passé
  cette étape, mais a ensuite échoué sur le hash de registre : checkpoint
  `a5c2a514…`, registre courant `6dac1c39…`. La preuve périmée n'est pas valide
  pour une décision d'exécution et n'a pas été renouvelée.
- Les rapports v4/v6A n'ont pas `AUC_TP` ; certains n'ont pas les AUC MAE.
  Leur classement au critère conjoint n'est donc pas calculable à partir des
  rapports seuls. Aucun vainqueur n'est sélectionné, aucun `FICHE_PAPER.md`
  n'est créé et le comparatif VAL dédié a échoué avant de produire un rapport.

**Décision de sécurité :** ne pas forcer un `.pt` dans le chargeur PPO et ne pas
démarrer un service qui pourrait prendre des décisions à partir de bougies
incomplètes ou d'observations incompatibles. Le lancement demandé est bloqué
par le harnais/checkpoint manquant ; aucune clé d'ordre ni aucun ordre réel ne
seront utilisés. Le préflight PPO TRAIN de 1 280 transitions s'est terminé
avec **C1–C4 PASS** ; cela ne prouve ni l'intégration System One, ni 500K, ni
la chaîne paper. Rapport : `/tmp/adan_ppo_preflight_20261109.json`.

**Checklist Phase E — état vérifié (pas de lancement) :**

| Contrôle | État | Motif |
|---|---|---|
| Bougies clôturées uniquement | ☐ Échec | le fetch du monitor garde la dernière bougie renvoyée, sans retrait fiable de la bougie 5m en formation |
| Kill-switch testé, arrêt propre < 1 cycle | ☐ Non testé | le monitor n'a que l'interruption clavier ; aucune répétition n'a été exécutée |
| Aucun ordre réel / aucune clé de trading | ☑ Source examinée | le moniteur montré utilise un portefeuille virtuel et le connecteur seulement pour les candles ; service non lancé |
| Redémarrage idempotent / pas de doublons | ☐ Non établi | état du portefeuille et identifiants de plans non persistés |
| Logs datés, rotation et UTC + Douala | ☐ Non établi | FileHandler fixe, pas de rotation ni double horodatage démontrés |
| Environnement `trading_env` | ☑ | Python dédié présent et utilisé pour le préflight |
| Espace disque | ⚠ À surveiller | 18 Go libres, volume à 91% d'occupation |
| Rehearsal complet (bougies → features → scores → journal, zéro ordre) | ☐ Non exécuté | pipeline live System One absent/incompatible |

## Mise à jour de session — 2026-11-09 19:23 CET

Cette mise à jour prévaut sur les plans et statuts plus anciens de ce guide. Elle
consigne l'état observé dans cette session ; elle ne vaut ni validation économique
ni autorisation de déploiement.

### Déjà réalisé / établi

- **Gymnasium et chantier B** : dans le worktree séparé
  `/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core`,
  le faux `spec` a été remplacé par un `EnvSpec` Gymnasium réel. `check_env()`
  a passé et les tests ciblés ont donné **27 passed, 1 skipped** lors de la
  validation antérieure. Le worktree est modifié ; ces résultats n'ont pas été
  revalidés dans cette mise à jour documentaire.
- **Runner PPO** : `scripts/training/run_ppo_smoke.py` utilise maintenant
  `MultiInputPolicy` pour l'observation Dict et un espace `discrete4`
  (`WAIT/ENTER/HOLD/EXIT`). Le préflight TRAIN de 1 280 pas a terminé sans
  crash, a observé les quatre intentions et une entropie moyenne de 1.3336
  sur les 100 dernières mesures. Le replay/rechargement dans un nouveau
  processus **n'a pas passé** (`C2=false`), donc ce n'est pas un smoke réussi
  dans ce rapport ni une autorisation du PPO à 30 000 pas. L'investigation a
  trouvé trois défauts du replay runner (chemin d'import, nombre d'actions
  non transmis, répertoire courant différent des scalers). Ils sont corrigés ;
  sur le checkpoint temporaire existant, un test indépendant a rejoué 100
  actions identiques dans un processus neuf. Il reste à rerun le préflight
  complet pour faire passer son C2 automatisé. Le rapport initial est
  `/tmp/adan_ppo_preflight_fixed.json`; le checkpoint temporaire et son
  journal causal sont sous `/tmp/adan_ppo_preflight_fixed/`.
- **System One déjà entraîné** : les rapports 3 000 updates des seeds
  1729/2718/31415 existent dans `models/plan_system_one_final_s*/`. Leur
  `val_auc_mae_gt_2pct` est respectivement 0.6545/0.6498/0.6454 (seuil
  0.60 atteint). Ces rapports ne donnent pas `auc_tp_first` : le critère
  conjoint de sélection demandé n'est donc pas évalué et aucun modèle n'est
  sélectionné ou figé sur cette base.
- **Lancement paper** : `src/adan_trading_bot/main.py --mode paper` est un
  stub qui indique que le module reste à implémenter. Le point d'entrée
  existant est `scripts/monitoring/paper_trading_monitor.py` (simulation à
  portefeuille virtuel, source de prix offline ou Testnet lecture seule) ;
  il n'a pas été validé avec le checkpoint et le schéma courants et n'a pas
  été lancé.

### À réaliser — ordre des portes

1. Rerun la prévalidation courte avec le replay runner corrigé et consigner
   `C2=true` dans son rapport. Le replay indépendant de 100 actions est
   maintenant identique ; cela ne remplace pas le critère automatisé du smoke.
   Ne lancer les 30 000 pas PPO qu'après ce PASS et les gates du chantier B.
2. Auditer chacun des 16 indicateurs par timeframe selon
   `available_at <= decision_open_ts`. Les colonnes d'indicateurs et les
   dictionnaires `ind_5m/ind_1h/ind_4h` existent dans le pipeline, mais leur
   causalité bout-en-bout et leur consommation par le modèle restent à prouver.
3. Construire et valider `train_v4_final`, `val_v4_final`,
   `val_doge_v4_final`, puis entraîner le run final demandé. Comparer les
   candidats avec le critère conjoint `max AUC_TP` sous
   `AUC_MAE_TRADE_GT_2PCT >= 0.60`; produire SHA256 et fiche uniquement
   après sélection démontrée.
4. Terminer les GAPs du chantier B dans le worktree, rerun les 16 tests
   prescrits et `check_env()`, puis raccorder System One à l'observation PPO.
5. Préparer le rehearsal, kill-switch et bougies clôturées du paper. N'utiliser
   le moniteur qu'après vérification du modèle, du schéma d'observation et du
   chemin d'exécution ; ne jamais confondre simulation/Testnet lecture seule
   avec validation de rentabilité ou avec ordres réels.

**État global :** PPO préflight initial partiel (C2=false), replay isolé corrigé
et 100 actions concordantes ; revalidation du rapport complet attendue.
Indicateurs et datasets
v4_final non audités/générés ; sélection et scellement System One non faits ;
paper non démarré. Aucun résultat de performance n'est présenté comme preuve
indépendante.

## Mise à jour opérationnelle — 2026-11-09 20:52 CET

- Préflight PPO de **1 280 transitions TRAIN** terminé dans `trading_env` :
  C1 sans crash, C2 reload/replay neuf identique, C3 quatre actions réellement
  émises, C4 entropie moyenne 1.33358. Counts policy : WAIT 278, ENTER 254,
  HOLD 437, EXIT 311. Durée 694.2 s. Rapport
  `/tmp/adan_ppo_preflight_20261109.json`, checkpoint temporaire SHA256
  `de00d1b8ef7285c4ac4c6f03c44b87da5a716299377decf596901f700c1209c3`.
  Ce préflight n'est pas l'entraînement 500K et ne charge pas System One.
- Comparatif checkpoint interrompu par contrôles d'intégrité. SHA du registre
  actuel `6dac1c39cb43c70253f9ef932d8c230608ee12163306fe19fcebac371302506a`;
  hash enregistré dans les checkpoints concernés `a5c2a5148c7d846c890bdb7f34d7549f77efb72fe3e264f257f13d791637ca8c`.
  La preuve de frais du 4 novembre, âgée d'environ 130 h, ne passe plus le délai
  24 h et n'est pas réutilisable pour une décision paper. Le mode post-hoc a
  seulement été tenté pour évaluation et a ensuite échoué au contrôle du registre.
  `AUC_TP` reste indisponible : pas de sélection ni de fiche.
- Toujours **aucun `.zip` PPO** dans `models/`, aucun checkpoint System One
  admissible chargé dans le monitor, aucune répétition Phase E et aucun service.
- Échéance au relevé : 9 h 07. Suite : résoudre les hashes via une voie
  autorisée (sans modifier les fichiers scellés ni réutiliser les frais périmés),
  produire le comparatif valide, puis concevoir/tester un vrai harnais System One
  virtuel et seulement alors considérer un lancement.

# 🧠 ADAN-SYSTEM-ONE — NOUVEAU PARADIGME (2026-09-25)

> **Décision stratégique** : pivot d'ADAN0 (PPO) vers ADAN-System-One
> (machine locale de jugement probabiliste). Le workflow complet est figé
> ci-dessous — toute implémentation le suit à la lettre.

## Autorité SPOT stricte — 2026-10-09 : 500K BLOQUÉ / NO-GO diagnostique

**Marché = spot pur ; actions = BUY / SELL-sortie / HOLD** (`SELL_EXIT` interne).
LONG est la direction d'une entrée BUY ; SELL clôture uniquement un inventaire LONG
possédé. Aucun SHORT, emprunt, marge ni levier >1. Un flag futures ne suffit pas :
aucun chemin margin/short validé n'existe, il est refusé par le contrat central.

Cette section prévaut sur les anciens prototypes et verdicts exploratoires ci-dessous.
L'ancien GATE 4 reste une preuve arithmétique historique, PAS une autorisation de
production SPOT. Les anciens TRAIN/VAL avec SHORT sont isolés dans
`data/plan_dataset/{train,val}_v1_INVALID_SHORT_spot` ; ne pas les recycler par filtrage.
Les anciens checkpoints entraînés dessus ne constituent pas des checkpoints SPOT validés.

### Contrat transversal et tests

`policy/market_contract.py` est partagé par candidate factory, outcomes, dataset,
encodeur/perception, plan_judgment_core, trainer, risk engine, gate et exécution.
Le trainer vérifie TOUS les plans avant de former les entrées ; SHORT, coût incohérent,
NaN/inf, hash de contrat/registre invalide, doublon et outcome dans STATE sont refusés.
Le réseau reçoit seulement des groupes STATE(t), PLAN(t) et PORTFOLIO(t).
Le test de contamination injecte un SHORT en fin de dataset SPOT et exige une erreur.
La vigie applique SL_FIRST pour la même barre TP/SL et le pire open en cas de gap.
L'exécution ouvre seulement BUY, et SELL ne peut dépasser l'inventaire possédé.

Suite finale : spot 10/10, dataset 4/4, plan labels 9/9, ATR 10/10, perception 8/8,
micro-risk 3/3 ; suites policy et lifecycle PASS. Aucun entraînement nouveau lancé.
Les 9 colonnes restent distinctes : Y_TP_FIRST, Y_SL_FIRST, TIMEOUT, Y_WIN,
NET_RETURN, MFE, MAE, TIME_TO_TP, TIME_TO_SL. Y_WIN = (NET_RETURN > 0), jamais TP_FIRST.
L'API géométrie nomme P(TP_FIRST) explicitement ; sa formule binaire reste un proxy
legacy, pas l'EV réelle des timeouts/gaps. L'audit ci-dessous utilise NET_RETURN des plans.

### Frais : blocage réel, sans substitution

Lecture signée READ-ONLY de `/api/v3/account/commission` implémentée pour Binance
BTCUSDT SPOT ; commissions taker entrée/sortie + buyer/seller + tax/special, sans
réduction BNB supposée. Snapshot frais daté, SHA256, limite de fraîcheur 24h.
Tentative réelle du lecteur : **NO-GO, clés API indisponibles dans ce runtime**.
Aucun snapshot authentifié fabriqué, aucune clé affichée, aucun ordre envoyé.

Les coûts CONFIGURÉS sont donc seulement DIAGNOSTIQUES : commission 0.20% par côté,
slippage 0.05% par côté ; `fees_rt` (coût total modélisé) = 0.50% aller-retour.
FEES_R_MAX reste 0.30R, sans relâchement ; SL_MIN effectif =
max(1.2%, ATR_1h, fees_rt/0.30), SL_MAX = min(3%, 2.5×ATR_1h).
Avec cette config, le plancher frais est 1.6667% ; un intervalle vide impose HOLD.
La génération de production `train_v1`/`val_v1` est refusée sans frais compte vérifiés,
même si `--diagnostic-unverified-fees` est passé. Les diagnostics sont ailleurs.

### Cardinalité exacte et diagnostics TRAIN puis VAL

Comptage exhaustif avec les mêmes gates, stride=12, horizons 48/144/288,
TP baseline 3.5R, LONG uniquement, frais CONFIGURÉS :
**36 755 décisions examinées, 26 987 états admis, 330 975 plans admis**.
9 768 décisions refusées pour intervalle SL vide ; aucun veto intégrité/ATR/risk.
Ce comptage ne calcule pas les outcomes ; ce n'est PAS un dataset de production.
Les ~849 864 plans de l'ancien TRAIN avec SHORT ne représentent pas 500K SPOT.
La cardinalité devra être recomptée après frais réels et correction de couverture.
Ne pas fabriquer/dupliquer des exemples pour atteindre le quota.

Échantillons sauvegardés, 500 décisions sélectionnées uniformément sur chaque split :

| Mesure | TRAIN | VAL |
|---|---:|---:|
| États admis | 364 | 253 |
| Plans LONG | 4 431 | 3 000 |
| TP_FIRST | 4.1074% | 3.1667% |
| SL_FIRST | 36.4703% | 26.8000% |
| TIMEOUT | 59.4223% | 70.0333% |
| Y_WIN | 35.9061% | 35.5000% |
| EV nette moyenne (R) | **−0.179229** | **−0.162727** |
| Timeouts rentables (plans) | 1 409 | 970 |

Oracle scalaire indépendant sur les fichiers sauvegardés : **0 divergence sur les
9 outcomes, 0 sur les 18 contrôles**, TRAIN et VAL. Auto-test : une corruption par
champ, chacune détectée exactement une fois. Noms UNKNOWN rejetés ; pas de zéro
injecté ; pas de déduplication silencieuse ; frontières/gaps/clock vérifiés.
Les taux restent descriptifs : plans alternatifs chevauchants, pas trades exécutés.
Les anciens ~4–5% TP_FIRST et ~40% Y_WIN sont conservés comme observations sous
l'ancien action-space/coût ; leur écart n'est ni caché ni utilisé pour autoriser SPOT.

### TP_MAX et couverture : pas de verrouillage

Même grille prédéfinie 3.5/4/4.5/5/5.5/6R et mêmes buckets SL sur TRAIN et VAL,
avec reachability MFE, TP_FIRST, SL_FIRST, TIMEOUT, Y_WIN, NET_RETURN par cellule.
La tranche 1.2–1.5% est vide avec les coûts configurés. Les 6 cellules non vides
à TP=3.5R ont toutes une EV négative sur les deux échantillons. Le seuil TRAIN
MIN_SUPPORT=200 n'est pas atteint pour une proposition sur ces petits échantillons.
L'ancien audit TRAIN reste une proposition historique ; **TP_MAX non modifié**.

Défaut mesuré : stride=12 verrouille les phases horaires par segment ; VAL n'a
que la phase 1 (253 états). Les phases 11/12 de la thèse sweep ne sont pas représentées.
Ces échantillons ne valident donc PAS la Phase 0b spécifique au signal ni la couverture
complète. Contrôle avec un stride copremier à 12 proposé, **pas lancé dans cette passe**.
Le script Phase 0b révisé rapporte une EV de plans LONG et aucun verdict d'alpha sur TEST.

### Arrêt et reprise ordonnée

**Si EV LONG-only nette ≤0 après frais compte vérifiés sur TRAIN OU VAL : NO-GO,
aucun 500K.** Ici : NO-GO diagnostique aux frais configurés et frais compte manquants.
Le script écrit son rapport puis renvoie 2 en cas de NO-GO. Le trainer bloque également
les runs atteignant 500K présentations ou >10K updates tant que les gates sont ouverts.

1. Fournir au runtime un accès READ-ONLY au compte via variables d'environnement ;
   ne jamais coller les secrets dans dev.md/PR/logs. Lire le palier réel, revalider coûts,
   FEES_R_MAX et intervalle SL, et mesurer couverture de toutes les phases/cellules.
2. Recompter puis reconstruire les vrais `data/plan_dataset/train_v1` et `val_v1`
   avec manifest, code/registry/action-space/source/table SHA256, ressources/PID et code propre.
3. Oracle sauvegardé TRAIN temporel multi-plans puis VAL ; audit économie LONG-only et
   comparaison TP_MAX TRAIN/VAL, sans TEST et sans choix opportuniste de cellule VAL.
4. Si économie et datasets valides : smoke trainer réel, forward/backward, loss finie,
   checkpoint/resume déterministe, normalisation TRAIN-only, calibration VAL et TOUTES
   les baselines obligatoires (le seul prior TRAIN déjà implémenté ne suffit pas).
5. GPU 1K → 5K → 10K ensuite seulement ; aucune autorisation actuelle.
6. Le futur **500K = 500 000 exemples State×Plan distincts admissibles**, pas timestamps,
   pas 500 000 optimizer updates. `--steps` actuel compte des updates et n'est pas ce quota.
   Conserver seed, sélection exacte/IDs, manifests/hashes/code, hyperparamètres,
   checkpoints, métriques TRAIN et VAL ; tous ces gates restent bloqués.

Preuves locales : `data/plan_dataset/spot_diagnostics/`.
Passation versionnée : `docs/passation/spot_2026_10_09/` ; PR #11.

## Autorité actuelle — gates 1 à 9 (2026-10-02)

Les prototypes ci-dessous ne valent pas autorisation d'entraînement. Ordre :
labeler production/référence → audit du registre EXISTANT → graph sparse →
audit labels → labels conditionnés au plan → géométrie conditionnelle →
SystemOne(state,plan,portfolio) → GPU 1K/5K/10K → backtest walk-forward.
Aucun 500K avant validation des mini-runs. Aucun choix sur TEST.
Sizing cible : capital ~20 $, allocation Micro 70–90 %, min ordre ~11 $,
une position maximum, risque/trade 4 %. Les anciens plafonds 20 %/40 % et
minimum 15 $ restent des prototypes NON alignés à réconcilier avec la config.

### GATE 4 — PASS : labels diagnostiqués, vérité plan-conditionnée validée, dataset causal purgé validé (2026-10-08)

Commits `d081dc5` → `7db037c` (PR #11). TRAIN uniquement ; VAL/TEST non touchés.
Données : BTCUSDT_5m_featured.parquet, SHA256 3c4fd111…5935 ; Python 3.12.13,
NumPy 2.2.6, pandas 3.0.5. Aucun entraînement.

**1. Audit des labels actuels (logs/gate4_label_audit.json)** : 458 489 barres TRAIN,
33 segments continus, warmup 288 et queue 288 purgés par segment → 440 954 labels.
Artefact legacy réellement présent `data/labeled/train.parquet` (458 392 lignes,
SHA256 28377d03…b29b) — mesuré tel quel, pas supposé être la version d'origine.

| Label | legacy (fichier réel) | actuel | majorité | entropie (bits) |
|---|---:|---:|---:|---:|
| y_tp_first = y_win (3.5R/1.2%) | 14.36 % | 14.33 % | 0.857 | 0.593 |
| y_sl_first | 64.12 % | 63.93 % | 0.639 | 0.943 |
| y_expansion_imminente | 19.16 % | **8.76 %** | 0.912 | 0.428 |
| y_sweep_confirme | 1.22 % | 1.21 % | 0.988 | 0.094 |
| y_reintegration_valide | 5.93 % | 5.93 % | 0.941 | 0.325 |
| y_anomalie_donnees | 0 % | 0 % | 1.000 | 0 (constante, inutile) |
| y_regime (BULL/BEAR/RANGE/TRAP) | 17.8/14.0/58.9/9.3 % | 17.7/14.0/59.0/9.3 % | 0.590 | 1.607 |
| y_direction (L/S/AUCUNE) | 4.0/3.8/92.2 % | 4.0/3.8/92.2 % | 0.922 | 0.474 |

Le fichier legacy réel ne contient donc PAS 97 % expansion / 94 % TRAP : ces chiffres
venaient d'une génération antérieure. Ils sont **reproduits** par la reconstruction de
l'ancienne formule sur le même flux causal : expansion(range futur 12 barres > 1.5×ATR
5m) = **96.74 %** ; TRAP(range 4h / ATR 5m > 1.8) = **94.43 %** (médiane du ratio 4.79,
p10 2.29). Cause : erreur d'échelle (dénominateur ATR d'UNE barre 5m contre une étendue
de 12 ou 48 barres), pas un signal. Corrigé : expansion vs ATR 1h canonique = 8.76 %,
TRAP structurel = 9.29 %.

Invariants actuels : 0 double premier événement, 0 excursion négative, 0 temps
incohérent ; 95 890 timeouts à net_return=0 ; 406 483 lignes AUCUNE évaluées LONG.
Conditionnements : sweep non nul seulement aux phases 11–12 (7.25/7.28 %) par
construction ; TP_first par année 26.2 % (2017) → 11.9–15.5 % (2018–21) ; ni régime
ni sweep ne séparent nettement TP/SL (sweep : 13.4 % vs 14.3 %) — associations
descriptives, pas d'edge. Baselines tests indépendants (tests/test_label_audit_metrics.py 3/3).

**Défauts confirmés des labels legacy/actuels (ne PAS entraîner dessus)** : Y_WIN≡TP_FIRST ;
timeout=0 sans coûts ; MFE/MAE censurés à la sortie ; AUCUNE évaluée LONG ; qualité/conviction
contiennent des labels futurs ; y_anomalie constante. Ils restent des diagnostics.

**2. Vérité conditionnée au plan (STATE(t)+PLAN(t) → résultat futur)** —
`labeler_mfe_mae.compute_plan_outcomes` : direction/SL/TP/horizon explicites ; entrée
hypothétique à open[t+1] ; MFE/MAE sur TOUT l'horizon ; touches 1-based, 0=non touché ;
même barre TP+SL ⇒ SL ; stop gap rempli au pire de (stop, open) ; TP au prix cible ;
timeout au close de l'horizon ; frais RT explicites (0.08 %) ; NET_RETURN en R ;
**Y_WIN = NET_RETURN > 0 ≠ Y_TP_FIRST**. Probabilité de fill maker et slippage NON
inférés de l'OHLC (hors contrat, à modéliser avant backtest).
- tests/test_plan_conditioned_labels.py 8/8 (barre d'entrée, ambiguïté, symétrie,
  timeout gagnant, coûts, gaps LONG/SHORT, entrées invalides rejetées).
- Oracle scalaire indépendant sur 1 000 entrées TRAIN uniques (12 fenêtres 2017-08-17
  → 2021-12-31, seed 1729) : **0 divergence** sur 9 champs, erreur max 1.8e-14
  (logs/plan_conditioned_train_validation.json). 379 lignes où Y_WIN≠TP_FIRST,
  9 pertes de gap < −1R : la distinction est réelle.

**3. Dataset relationnel State×Plan (`offline/build_plan_dataset.py`)** : segments
continus, état nommé admis par le contrat (283 noms, aucune colonne de label), plans
générés par le candidate factory à partir du seul snapshot t, scénario micro-capital
explicite (20.5 $, allocation 80 %, risque ≤4 %, 1 position, min 11 $), outcomes
futurs, `label_available_ts = outcome_end + 5 min` strictement < frontière de split,
fenêtres ne traversant aucun gap, TEST refusé, rien de fabriqué si vide.
- tests/test_plan_dataset_contract.py 4/4 (jointure, mutation future, purge
  frontière/gaps, refus TEST/données inexploitables).
- Cardinalité mesurée avant génération : stride 12 → 36 755 décisions TRAIN
  (~840 K plans) ; stride 48 → 9 200 (~210 K).
- **Oracle dataset-level indépendant** (`offline/validate_plan_dataset.py` : boucle
  scalaire sur tableaux bruts, ATR indépendant `validate_labeler.reference_atr`,
  bornes SL recalculées, horloges/gaps/frontière recalculés) :
  - auto-test : 1 corruption injectée par champ → détectée exactement 1 fois (9/9) ;
  - 100 états : 88 admis, 2 286 plans, 0 divergence, 0 violation ;
  - **2 000 états répartis sur tout TRAIN (2017-08-18 → 2021-12-30, 33 segments) :
    1 734 admis (abstention 13.3 %, uniquement intervalle SL vide), 46 374 plans
    (12–36 par état), 0 divergence sur les 9 champs (max 1.9e-14), 0 sur les 12
    contrôles de contrat** (logs/gate4_dataset_oracle_2000.json).
- Taux descriptifs TRAIN (plans alternatifs chevauchants, pas des trades) :
  TP_first 4.6 %, SL_first 37.8 %, timeout 57.7 %, Y_WIN 41.2 %. NET_RETURN moyen
  LONG +0.05R à 288 barres, SHORT −0.06 à −0.08R : aucune conclusion d'edge.

**4. Verrous traités pendant ce gate**
- Minimum d'ordre : config réelle `trading_rules.min_order_value_usdt = 5 $` (pas 15 $) ;
  consigne utilisateur ≈11 $ ⇒ **décision : 11 $ effectif = max(config, 11)**, plus
  conservateur, consigné dans `MicroCapitalRegime.min_notional_policy`.
  Micro tier réel : exposure 70–90 %, risque 4 %, 1 position, levier 1, capital 20.5 $
  (tests/test_micro_capital_risk.py 3/3). L'ancien quart-Kelly 20 %/40 %/15 $ reste legacy.
- TP_MAX : audit MFE conditionnel TRAIN (logs/tp_mfe_train_audit.json, 3 000 états) —
  à 48 barres P(MFE≥3.5R) ≈ 0.4–1.5 %, à 288 barres 6–15 %. Proposition TRAIN
  (support ≥200) : 5.5R pour SL 1.2–1.5 %/288, 4.5R pour 1.5–2 %/288, 3.5R ou rien
  ailleurs. **PROPOSITION seulement**, à confirmer sur VAL avec économie premier-toucher.
- ATR 4h : reste UNKNOWN, hors modèle.

**Encore ouverts avant tout entraînement** : modèle de fill maker/slippage pour le
backtest ; confirmation VAL du TP_MAX ; dataset TRAIN+VAL complet généré et manifesté.

### GATE 5 — perception relationnelle par groupes : IMPLÉMENTÉE ET TESTÉE (2026-10-08)

`models/grouped_perception.py` (commit 5c6252a) remplace tout tenseur plat du registre :
- `build_layout` re-vérifie CHAQUE nom contre le contrat de disponibilité (un préfixe
  `c4h.` ne suffit pas : `c4h.atr_4h` est refusé) et partitionne exactement les 283 noms :
  bar_5m 8 · seq_5m 35 lags × 7 canaux · c1h 16 · c4h 14.
- Normalisation causale par état : prix → log(x/close_t), spreads/ATR → /close_t,
  volumes → log1p(x/running_vol_1h). Valeur manquante, en trop ou non finie ⇒ erreur,
  jamais zéro. Invariance d'échelle testée (prix ×37, volume ×5).
- Encodeurs par groupe avec message passing sur les SEULES arêtes vérifiées internes
  au groupe ; CNN temporel causal (sortie antérieure inchangée si la dernière barre
  change) ; attention inter-groupes ; FiLM par plan (6) + portefeuille (4) ; Z=128.
- `encode_plan` refuse toute colonne de résultat et tout SL hors bornes ATR de l'état.
- tests/test_grouped_perception.py 8/8 (partition exacte, refus config/label/UNKNOWN,
  absence de zéro, invariance, causalité temporelle, forward/backward finis, Z dépend du plan).
L'ancien `RelationalPerception` tout-registre et le MLP plat restent bloqués.

### GATE ATR — PASS pour le bridge 1h, géométrie finale NON verrouillée (2026-10-05)

Commits intermédiaires `d03a8df` → `ca67619` ; PR #11. Périmètre testé :
source canonique 1h → snapshot → contrat → géométrie → candidat borné.
Aucune autorisation GPU/500K ; prochains gates : audit labels puis targets
conditionnées au plan. Les statuts/résultats plus anciens ci-dessous sont historiques.

**Source et runtime uniques** : `data/canonical_atr.py` contient l'unique formule
SMA14(TR des heures complètes)/lag1. Le labeler importe EXACTEMENT la même
fonction `compute_true_atr_1h` (identité d'objet testée) ; le builder appelle le
même runtime partagé `canonical_atr_1h`, pas une réimplémentation. La complétude
exige 12 barres uniques sur grille 5m, OHLCV finis/cohérents/positifs ; les heures
partielles, manquantes ou invalides remettent l'amorçage à NaN. Pas de bfill,
pas de zéro de remplacement. Convention GATE1 conservée : le premier TR sans
prev_close disponible vaut H-L et porte bootstrap=True, uniquement en tête de
la fenêtre valide. Ce bootstrap n'est pas caché en donnée future ni en zéro.

`LivingStateSnapshot.atr_1h` porte valeur quote_price, fraction ATR/close_t,
available, available_at, les 14 ATRHour (début, H/L/C, prev_close, TR, bootstrap),
lag_containers=1, definition=systemone-1h-sma14-tr-lag1-v1 et motif d'indisponibilité.
Le contenant courant reste exclu même à xx:55. Disponibilité à l'ouverture du
contenant suivant les 14 heures sources. ATR NaN reste NaN avec available=False.

Deux tests DISTINCTS passent : (1) toutes les barres après t mutées ; (2) les
barres DÉJÀ écoulées du contenant courant jusqu'à t incluse mutées. L'ATR absolu
et les heures sources restent inchangés. Si close_t est muté, la fraction
ATR/close_t change normalement : le dénominateur est causal, pas constant.
Test d'unités explicite : ATR=2 à close=100 donne 0.02, PAS 2.0.

**Preuves de valeur, pas simple exit=0** :
- 1 200 snapshots synthétiques comparés point par point à la sortie du labeler,
  NaN inclus : égalité exacte ; test gap/warmup/lag et TR via prev_close.
- 458 489 timestamps TRAIN : tableaux runtime et labeler identiques, 0 divergence.
- 500 décisions TRAIN seed1729 : admission réelle du candidate factory comparée
  à la disponibilité ATR + intégrité + intervalle SL ; chaque candidat respecte
  réellement SL_MIN ≤ SL ≤ SL_MAX et porte la provenance du snapshot.
- Nouvelle comparaison directe compute_labels/référence indépendante : 3 000
  entrées TRAIN + 77 décisions synthétiques, 0 divergence après extraction ATR
  (logs/gate1_after_atr_bridge.json).
- Suites demandées toutes PASS : canonical_atr_bridge 10/10,
  feature_availability_contract 12/12, relation_graph 12/12, policy 21/21,
  nested_state 7/7, lifecycle 9/9. Les anciens tests policy ont réellement échoué
  avec leurs scalaires sans provenance ; corrigés par fixtures OHLCV historiques
  appelant le vrai snapshot/contrat, PAS par suppression du nouveau veto ATR.

**Contract → Geometry → PlanCandidate** : les deux noms 1h sont admis uniquement
après mutation runtime et source-hash partagé. Warmup/gap/provenance/horloge/
SMA/unités invalides lèvent FeatureAvailabilityError, jamais un NaN vers le modèle.
Geometry s'abstient si indisponible ou SL_MIN>SL_MAX ; un scalaire contradictoire
ne remplace jamais l'ATR du snapshot. Pas de range/phase. Le selector refuse les
candidats sans provenance, hors intervalle ou avec des bornes d'un autre état.

SL_MIN=max(0.012,1×fraction), SL_MAX=min(0.030,2.5×fraction). Grille bornée avec
extrémités réelles. TP=3.5R est uniquement la baseline ; suppression du TP_MAX
inventé à partir de phase/régime du draft. TP conditionnel reste à déterminer.
Risk micro-capital et fills ne sont pas validés par ce verrou.

**Registre préservé** : 1 026 noms conservés. SEULEMENT c1h.atr_1h et
c1h.atr_1h_pct passent après preuve de UNKNOWN à VERIFIED : 283 VERIFIED,
743 UNKNOWN, 0 UNSAFE confirmé. Les 745 initialement non résolues restent toutes
dans le registre ; seules ces deux ont désormais leur contrat résolu. ATR 4h
reste UNKNOWN/UNRESOLVED, aucune promotion par analogie de formule.

#### Abstention ATR/SL — TRAIN uniquement, bornes non retunées

Dataset data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet,
458 489 décisions, 2017-08-17 04:00 → 2021-12-31 23:55 ; SHA256
3c4fd11116a3c5982248a0adb83b9157fb34569542d4c88f3dfc295294ea5935.
Python 3.12.13 / NumPy 2.2.6 / pandas 3.0.5. Rapport exact, quantiles,
numérateurs/dénominateurs et empreintes : logs/atr_train_abstention.json.

| Année | Décisions | ATR indisponible | ATR<0.48% | ATR>3% | Abstention ATR/SL totale |
|---|---:|---:|---:|---:|---:|
| 2017 | 39 311 | 528 | 0 | 6 242 | 17.2216% |
| 2018 | 104 328 | 1 614 | 11 375 | 4 981 | 17.2245% |
| 2019 | 104 768 | 1 025 | 17 284 | 816 | 18.2546% |
| 2020 | 105 159 | 1 368 | 16 213 | 1 439 | 18.0869% |
| 2021 | 104 923 | 1 029 | 19 | 3 498 | 4.3327% |

Global **14.7072%** avant EV/modèle/fills/portefeuille ; la contrainte écarte
une part mesurable des situations calmes et volatiles. Ce n'est pas une mesure
de trades effectifs/jour, ni une raison de corriger les bornes sur TEST.
Aucune sélection finale de géométrie effectuée. Commande reproductible :
`PYTHONPATH=src /home/ubuntu/webapp/MORNINGSTAR/miniconda3/envs/trading_env/bin/python3 -m adan_trading_bot.offline.audit_atr_bridge --report logs/atr_train_abstention.json`.

**Prochain expériment** : GATE4 distributions/majority baselines, diagnostic
legacy expansion/TRAP, MFE/MAE censurés, TP/SL-first, Y_WIN et timeouts ; produire
ensuite des vrais targets state×plan, sans entraînement sur le draft actuel.

### GATE 1 — comparaison directe validée (2026-10-02, historique)

Code : commits `6503f70` → `1870cc0` (production finale `138e741`, version
`gate1-baseline-v2`). PR : https://github.com/Cabrel10/ADAN0/pull/11.

- Ancien « zéro divergence » rejeté : comparait deux copies locales à i+2,
  ignorait --n et ne testait pas compute_labels.
- Référence scalaire indépendante : OHLC bruts, direction/sweep et ATR calculés
  sans les tableaux de production ; entrée open[i+1], scan i+1..i+288.
- MFE/MAE : fractions non négatives jusqu'à la sortie, barre de sortie entière
  incluse (excursion intra-barre non ordonnée). Touches simultanées : SL gagne.
- Y_WIN baseline = TP_FIRST, pas encore un PnL portefeuille complet ; AUCUNE
  direction est encore évaluée LONG par défaut. Ce biais sera traité au GATE 5.
- Avant : 122 différences/champs absents sur 70 décisions synthétiques.
  Puis le comparateur strict a démasqué l'arrondi float32 de net_return
  (égalité NumPy pouvait arrondir la référence). Correction float64.
- Correctifs : dernière fenêtre complète réadmise ; plan_valid explicite ;
  ATR14 d'heures complètes consécutives, sans bfill ni double définition ;
  warmup NaN ; fenêtre d'expansion incomplète exclue (wraparound détecté par
  fixture adversariale) ; réintégration finale sans bouclage ; rejet explicite
  NaN/gaps/doublons/OHLC incohérent/prix nul/volume négatif. Pas de drop silencieux.
- Après : 3 000 timestamps d'entrée uniques, seed 1729, répartis dans 12 fenêtres
  continues de 5 000 barres sur TRAIN ; 77 décisions synthétiques ; 14 champs
  comparés valeur par valeur, **0 divergence, erreur max 0.0**, atol=1e-12,
  rtol=0. Six familles d'entrées malformées rejetées. 14/14 mutations des sorties
  de production détectées par le comparateur. Les régressions state/policy/
  lifecycle passent ; cela ne valide pas leurs contrats économiques futurs.
- Données : data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet ;
  source TRAIN 458 489 barres, 2017-08-17 04:00 → 2021-12-31 23:55.
  SHA256 : 3c4fd11116a3c5982248a0adb83b9157fb34569542d4c88f3dfc295294ea5935.
  Python 3.12.13, NumPy 2.2.6, pandas 3.0.5 ; aucune dépendance GPU utilisée.
- Rapport reproductible : logs/gate1_final.json (hash production et entrées,
  dates de chaque fenêtre, erreurs par champ). Commande :
  `PYTHONPATH=src /home/ubuntu/webapp/MORNINGSTAR/miniconda3/envs/trading_env/bin/python3 -m adan_trading_bot.offline.validate_labeler --n 3000 --check-malformed --report logs/gate1_final.json`.
- Limites/échec conservé : TRAIN contient 32 trous réels (timestamps convertis
  explicitement en ns ; .asi8 était en microsecondes). La CLI de labellisation
  refuse donc actuellement le fichier complet : segmentation continue et purge
  des frontières requises avant nouveau dataset. Les anciens parquets et le
  smoke checkpoint sont expérimentaux/périmés, NON autorisés pour entraînement.
  Timeout net_return=0 reste une convention provisoire, aucun fill maker simulé.
  Tous les NOUL/régimes ne sont pas encore audités. Prochaine étape : GATE 2.

### GATE 2 — PARTIAL / AUDIT IN PROGRESS (mise à jour 2026-10-05)

**Statut autoritaire actuel** : GATE 1 = PASS ; GATE 2 = PARTIAL, aucune
validation pour entraînement ; GATE 3 = travail structurel autorisé, qualification
limitée ; GATE 4 = label audit pending ; GPU = BLOCKED ; 500K = BLOCKED.
Les contrôles de métadonnées décrits ci-dessous passent, sans transformer
l'inventaire en 1 026 features ni valider le pipeline économique complet.

#### Classification exclusive et contrat d'entrée (2026-10-05)

Code/proofs : `d4224bb` → `446049b` (classification, contrat, ATR et graphe).
Les commits seront regroupés pour la PR, les mesures intermédiaires restent
traçables dans les rapports. Aucune déclaration supprimée ou renommée : test
comparant les 1 026 noms/ordre et les anciens champs à `a990609` ; anciens
`causal_t` conservés uniquement comme declared_disponibilite_t, jamais comme preuve.

| Catégorie exclusive | Nombre |
|---|---:|
| MARKET_FEATURE | 5 |
| CONTEXT_FEATURE | 4 |
| DERIVED_FEATURE | 272 |
| LABEL_ONLY | 8 |
| CONFIG_ONLY | 577 |
| UNRESOLVED | 160 |
| PORTFOLIO_FEATURE / PLAN_FEATURE / RISK_FEATURE | 0 / 0 / 0 |

La catégorie et le statut de résolution sont différents : 577 CONFIG_ONLY +
8 LABEL_ONLY + 160 de catégorie UNRESOLVED = **745 status=UNRESOLVED**, tous
conservés avec reason, missing_source, missing_runtime_mapping, lineage et
future_safe. Les rôles portfolio/plan/risk sont déclarés, pas encore prouvés au
runtime ; on ne les promeut donc pas artificiellement en features disponibles.

**Future-safe : VERIFIED=281 ; UNKNOWN=745 ; UNSAFE=0 confirmé.** Zéro UNSAFE
confirmé ne signifie pas zéro risque : les 8 sources labeler sont interdites
comme STATE par classification conservatrice ; leurs mappings individuels ne
sont pas inventés. Un résultat ex-post contenant next_close/future H/L ou
TP_FIRST/SL_FIRST/MFE/MAE/times/NET_RETURN n'est jamais un input causal.

- Mutation future : première fenêtre TRAIN continue de 600 barres, t=index 300,
  toutes les OHLC après t ×3 et tous les volumes après t ×5 ; les 281 valeurs
  t restent égales. Preuve par entrée, empreintes du producer et de l'adapter,
  timestamp et transformations stockés dans le JSON existant. Un test indépendant
  synthétique répète l'invariance avec facteurs ×7/×4. Seed non applicable.
- `features/feature_availability_contract.py` : admission par NOM, sans remplir
  les inconnues de zéro ; rejet labels/config/unresolved, preuves périmées,
  mappings manquants et intégrité invalide. La sortie est un dictionnaire nommé
  qui préserve la structure, pas 281→MLP. Le classifieur ne crée pas un registre
  parallèle. Les anciennes déclarations restent intégralement consultables.
- `train_calibrated_judgments.py` reste un draft historique NON valide ; son
  entrée est bloquée avant tout chargement de données/optimiseur/checkpoint,
  y compris --steps 1. Le MlpEncoder et l'ancienne RelationalPerception tout-
  registre sont bloqués. Aucun pas d'entraînement, aucun TEST utilisé.
- Tests persistants : `tests/test_feature_availability_contract.py` **12/12** ;
  inclut tentative de falsifier une source labeler, de réutiliser une preuve
  périmée, d'injecter une inconnue/zero et de contourner le verrou training.

#### Réconciliation ATR explicite — définitions, pas résolution fictive

12 entrées liées à ATR documentées dans leur atr_definition, sans changer les
noms, incluant les réglages/multiplicateurs qui ne sont PAS des mesures ATR.
`atr_14` / `atr_5m_pct` conservent la sémantique legacy 5m Wilder/RMA14 (backend,
amorçage et mapping non vérifiés). Le helper 5m du labeler emploie SMA14 : ce ne
sont pas silencieusement les mêmes variables.

`c1h.atr_1h` : décision explicite **SMA14 de True Range de 14 heures complètes
consécutives, lag d'un contenant, jamais le contenant en formation**. Fraction
`c1h.atr_1h_pct` = ATR / close_5m(t), pas points de pourcentage. Définition
`systemone-1h-sma14-tr-lag1-v1`, producteur du GATE 1 déjà validé.
Même définition proposée en 4h, producteur 4h encore UNRESOLVED.
Lineage corrigé explicite vers prev_high/low/close et offsets historiques ; les
anciens running H/L restent des déclarations historiques, pas des contraintes
vérifiées. Les ratios running_range/ATR sont distincts de l'ATR lui-même.

**Non résolu** : LivingStateSnapshot n'expose pas encore un ATR canonique et
les scalaires de geometry ne prouvent pas leur provenance. Le helper trompeur
`_atr_pct_from_snapshot` REFUSE maintenant tout appel au lieu de substituer
range/phase ou zéro. Les ATR du registre restent UNKNOWN/UNRESOLVED et sont
interdits dans STATE tant que leurs mappings/proofs ne sont pas établis.
Cohérence/lacunes labeler/geometry/snapshot, formula, source, timeframe,
availability et causal contract détaillés dans logs/atr_reconciliation.json.
Les assertions ATR (warmup NaN, lag, mutation future et refus proxy) passent.

#### Graphe sparse qualifié — aucune preuve de causalité économique

`features/relation_graph.py` conserve 1 026 nœuds déclarés : **540 arêtes**
(sparsité 99.9487 %), dont 273 derived_from, 8 aggregates, 245 temporal,
2 same_container, 5 portfolio_constraint, 7 plan_dependency.
Les 10 liens supplémentaires explicitent les sources des contenants précédents.
Les offsets historiques sont conservés ; pas de parent current_close présenté
comme producteur d'un lag, pas d'ATR attribué à running H/L au même instant.

Qualification indépendante sur OHLCV TRAIN, 600 barres, décisions
[192,203,239,288,347,503], références brutes :

| Statut d'arête | Nombre |
|---|---:|
| VERIFIED_DETERMINISTIC | 28 |
| VERIFIED_TEMPORAL | 255 |
| VERIFIED_PORTFOLIO | 0 |
| VERIFIED_PLAN | 0 |
| PREDICTIVE_TRAIN_ONLY | 0 |
| UNVERIFIED | 257 |

Seules **283 arêtes** vérifiées entre variables admises par le contrat peuvent
être des contraintes ; par défaut les 540 arêtes sont UNVERIFIED jusqu'à cette
qualification. Temporal/membership certifie l'ordre/structure, pas une équation
de prix ni une causalité. Aucun edge empirique appris ; admission d'un edge
empirical exige TRAIN 2017–2021, méthode, effectif et freeze_id. Même avec
provenance, une relation prédictive ne devient PAS une contrainte déterministe.
Relations plan/portfolio/result restent à vérifier aux gates suivants ; les
sorties ex-post ne reviennent jamais dans STATE. Graphe déclaré ≠ graphe utilisable.

`tests/test_relation_graph.py` **12/12** : COO/scatter vs boucle indépendante,
gradients finis (seed 1729), endpoints/duplications, refus provenance VAL/TEST,
statuts falsifiés, exclusion contraintes non vérifiées, lineage ATR et blocage
prototype neural. Régression policy 21/21 maintenue (contrats économiques récents
non validés par ces anciens fixtures).

Rapports versionnés : logs/registry_classification.json,
logs/registry_audit_classified.json, logs/atr_reconciliation.json,
logs/relation_graph_qualified.json ; hashes source/dataset/registry, dates,
échantillons et versions inclus. Dataset et empreinte restent ceux du GATE 1.
Aucun tuning/sélection sur VAL/TEST. Python 3.12.13, NumPy 2.2.6, pandas 3.0.5.

Prochain travail : résoudre les mappings ATR canoniques/snapshot/geometry avec
preuves dédiées, puis l'audit des labels et leurs anciens déséquilibres ; ne pas
prétendre que les labels/régimes/targets/geometry sont déjà verrouillés.
Les 745 non résolues restent à résoudre progressivement, aucune réduction
artificielle du registre. Les ajouts de géométrie préexistants restent préservés
et non validés au GATE 6.

### Audit initial du registre (2026-10-02, historique)

Commit code `9dd3347`. Aucun registre parallèle, aucun remplacement/suppression
ou édition du JSON d'origine (empreinte vérifiée avant/après). Rapport détaillé
pour CHAQUE déclaration : logs/registry_audit.json ; ce rapport est un inventaire
de preuves, pas une nouvelle source de variables.

- 1 026 déclarées ; 281 valeurs de marché/snapshot effectivement résolues
  (8 bar courante + 245 lags + 28 champs de contenants). Disponibles à t et
  invariantes à une mutation future sur la fenêtre continue TRAIN testée.
  Ce sont des bornes inférieures vérifiées, pas une preuve universelle.
- 577 chemins de configuration déclarés : 433 existent dans la config actuelle,
  144 manquent. Ce ne sont PAS 577 observations de marché calculées. Aucun
  archivage de config point-in-time historique vérifié ; valeurs/secrets non exportés.
- 385 entrées déclarent des dépendances (toutes les références existent).
  1 026 manquent sous-famille/lineage/future_safe explicites ; une assertion
  causal_t dans le JSON ne suffit pas. 745 restent sans preuve future-safe.
- 0 dépendance future formellement confirmée au nom exact de la déclaration,
  mais 8 sources labeler doivent être tracées : le label de réintégration de
  production lit next_close. Zéro confirmé ne signifie PAS zéro risque.
- Les ATR déclarés à partir de running_high/low ne décrivent pas l'ATR14
  d'heures complètes du GATE 1. Les champs risk 20 %/40 %/15 $ sont obsolètes
  pour le micro-capital. Les réglages reward PPO/credentials/paths ne sont pas
  des features numériques de perception ; aucune variable supprimée.
- Test : première fenêtre TRAIN continue de 600 barres, décision index 300,
  future high×5 et volume×3, égalité des 281 valeurs ; seed non applicable.
  Versions Python/NumPy/pandas/PyYAML, dates/empreintes JSON/config dans le rapport.
  Commande : `PYTHONPATH=src /home/ubuntu/webapp/MORNINGSTAR/miniconda3/envs/trading_env/bin/python3 -m adan_trading_bot.features.feature_registry --report logs/registry_audit.json`.
- Prochain : graph sparse typé sur les déclarations, sans certifier comme
  exploitable toute variable non auditée. Résolution runtime des 745 restantes
  et métadonnées manquantes nécessaires avant GATE 7/GPU.

## Principe cardinal

**La clôture 5m est l'horloge maîtresse unique.** Les échelles 1h et 4h ne sont
JAMAIS injectées comme des bougies figées (poison du MTF statique), mais comme
des **contenants partiellement formés**, reconstruits depuis la séquence 5m à
la seconde exacte de clôture → zéro fuite de données futures possible.

**Le droit de s'abstenir** : 0 à 5 trades/jour MAXIMUM (et non 2-5 obligatoires).
Aucun gradient de punition pour le silence. C'est ce qui manquait à PPO
(effondrement des actions μ=-7.2, fuite SELL documentée dans RAPPORT_*.md).

## Les 12 étapes du workflow (résumé opérationnel)

| # | Étape | Rôle | Module cible |
|---|-------|------|--------------|
| 0 | Flux continu | ticks → OHLCV 5m ; décision uniquement au close 5m | data_loader.py (conservé) |
| 1 | État temporel | 5m fermée + contenant 1h (k/12) + contenant 4h (m/48) RUNNING | **data/nested_state_builder.py** (CRÉER) |
| 2 | Contrôle d'intégrité | NaN/trous/OHLC incohérent → ABSTENTION | data_validator.py (conservé/étendu) |
| 3 | Perception | CNN 5m + états 1h/4h running + attention hiérarchique + FiLM → Z | models/feature_extractors.py (REFACTORER) |
| 4 | Moteur de jugement | Questions NOUL/CHOICE/SCORE sur le même Z, calibrées | **models/system_one_core.py** (CRÉER) |
| 5 | Abstention | anomalie/incertitude/régime/edge/EV≤0/cooldown/quota → HOLD | **policy/deterministic_gate.py** (CRÉER) |
| 6 | Action SPOT | BUY / SELL-sortie / HOLD ; entrée LONG uniquement | market_contract.py + deterministic_gate.py |
| 7 | Géométrie | SL=invalidation structurelle, TP=expansion 1h/4h, EV nette − frais | **policy/geometry_engine.py** (CRÉER) |
| 8 | Risk engine | Kelly fractionnaire + plafonds, sizing déterministe | **policy/risk_engine.py** (CRÉER) |
| 9 | Exécution | ordre + SL + TP + rationale | trading/execution_engine.py (conservé) |
| 10 | Position active | réévaluation à CHAQUE close 5m ; SL = invalidation de thèse | **position/lifecycle_manager.py** (CRÉER) |
| 11 | Post-trade | dataset d'expérience (état, réponses, MFE/MAE, résultat) | logging existant (étendre) |
| 12 | Apprentissage hors-ligne | labellisation MFE/MAE ex-post, Brier/LogLoss, calibration VAL, test OOS | **offline/labeler_mfe_mae.py + train_calibrated_judgments.py** (CRÉER) |

## Ce qui disparaît définitivement (et pourquoi)

| Supprimé | Remplacé par | Pourquoi |
|----------|--------------|----------|
| agent/ppo_agent.py (centre) | jugements calibrés + policy déterministe | PPO apprenait par PnL bruité, forçait l'action → fuite SELL |
| environment/reward_calculator.py | scoring rules propres (Brier/NLL) hors-ligne | reward RL = surconfiance + divergence Val/Test |
| MTF statique (1h/4h figées) | contenants vivants reconstruits depuis 5m | latence temporelle déguisée en confluence |
| SL/TP géométrie fixe (k_sl=0.5, k_tp=3.38) | invalidation structurelle + expansion contenant | géométrie arbitraire coupait les gagnants (sep=-0.10) |

## Journal de progression System One

| Date | Tâche | Résultat |
|------|-------|----------|
| 2026-09-25 | Workflow final intégré à dev.md | ✅ figé |
| 2026-09-25 | Phase 0 — test brut sweep 1h (scripts/phase0_nested_container_edge.py) | ⚠️ séparation +1.30R (sweep −2.78R vs baseline −4.08R sur test) mais EV nette négative → piège du dénominateur R identifié (frais 0.40% / SL micro-mèche ~0.15% ≈ 2.67R de frais/trade) |
| 2026-09-25 | Phase 0b — audit 4 niveaux (scripts/phase0b_edge_audit.py) | ✅ **POSITIF** — détails ci-dessous |

### Phase 0b — Résultats HISTORIQUES exploratoires NON admissibles en SPOT (946 633 bougies 5m BTCUSDT, 2017→2026)

Correction scientifique (2026-10-02) : la géométrie a été comparée et choisie
sur TEST. Ce TEST n'est donc plus une confirmation indépendante intacte pour
cette exploration. Les événements se chevauchent ; les frais maker 0.08 %
présupposent un fill sans modèle de remplissage/slippage/impact. Pas de preuve
d'alpha déployable, ni de géométrie définitivement optimale. Les chiffres
historiques restent conservés ci-dessous comme observations exploratoires.

**Méthode** : cadre en 4 niveaux (décision du 2026-09-25) — on ne juge plus une
géométrie arbitraire, on mesure la physique du signal PUIS on cherche la cage
qui la monétise. Splits temporels stricts : train <2022 · val 2022-23 · test ≥2024.

**Niveau 1-2 — Structure & Excursion (fenêtre 24h, sans géométrie)** :

| Split | P(MFE>2×ATR) signal | baseline | Δ | MFE/MAE signal | baseline |
|-------|--------------------|----------|---|----------------|----------|
| train | 86.1% | 83.4% | +2.8 pts | 0.97 | 0.93 |
| val   | 86.8% | 86.1% | +0.6 pts | 1.07 | 1.06 |
| **test** | **88.2%** | **85.9%** | **+2.3 pts** | **1.15** | **1.01** |

→ Le sweep en fin de contenant 1h (k∈{11,12}) détecte une anomalie réelle :
excursion favorable plus fréquente ET asymétrie MFE/MAE supérieure. Le signal
présente une association exploratoire ; ce n'est pas une preuve causale
ni une confirmation sur un test jamais consulté.

**Niveau 3 — Géométrie (EV BRUTE en R, split test)** : positive sur TOUTE la
grille SL{0.4, 0.8, 1.2%} × TP{1.5, 2.5, 3.5}R, de +0.065R à **+0.147R**
(croissante avec la largeur du SL → confirme que le stop micro-mèche était
l'erreur, pas le signal).

**Niveau 4 — Économie (EV nette = EV brute − frais/SL, split test)** :

| Frais | SL 0.4% | SL 0.8% | SL 1.2% |
|-------|---------|---------|---------|
| Taker 0.40% RT (stress) | −0.90R | −0.40R | −0.19R (TP 3.5R) |
| **Maker 0.08% RT (limit post-only)** | −0.10R | **+0.03R** | **+0.080R** ✅ |

**Verdict révisé** : résultat exploratoire positif sous hypothèses — meilleure
cellule observée **SL=1.2% × TP=3.5R, frais maker → +0.080R/trade net** sur TEST.
Ce choix sur TEST, le chevauchement et l'absence de modèle de fills interdisent
de conclure à un edge exploitable ou à un problème de frais résolu.

**Conséquences pour les modules System One** (gravées dans l'implémentation) :
- `geometry_engine.py` : SL MINIMUM structurel ~1.2% (ou ATR 1h), jamais la
  micro-mèche 5m seule ; TP sur l'expansion du contenant (≈3.5R)
- `deterministic_gate.py` : refus géométrique si frais_R > 0.3R
- Exécution cible : ordres limit post-only (maker), pas de taker

### Étape 1 — nested_state_builder.py : LIVRÉE ET PROUVÉE (2026-09-25)

**Fichier** : `src/adan_trading_bot/data/nested_state_builder.py` (+ `data/__init__.py`)

**Ce qui a été fait** : `NestedStateBuilder` construit le `LivingStateSnapshot` S_t
à chaque clôture 5m — barre 5m scellée + contenants 1h (k/12) et 4h (m/48)
**vivants** (OHLCV running reconstruits depuis la timeline 5m, jamais chargés
depuis des parquets 1h/4h figés), niveaux des contenants fermés précédents,
sweeps avec réintégration, phases, positions intra-contenant, portefeuille,
et flag d'intégrité (étape 2 → abstention).

**Pourquoi** : élimine la latence temporelle du MTF statique (l'erreur
fondatrice d'ADAN0) — à k=6/12, le contenant 1h n'est qu'à moitié formé, son
état reflète exactement cette réalité. Zéro fuite possible par construction.

**Corrections clés** :
- pandas 3.0.5 a supprimé `ts.view('int64')` → `ts.to_numpy('datetime64[ns]').astype(int64)`
- `.gitignore` : la règle `data/` (données racine) masquait aussi le package
  `src/adan_trading_bot/data/` → ancrée en `/data/` + exception explicite.

**Preuves (tests/test_nested_state_builder.py — 7/7)** :
- T1 : mutation des barres > i (high×5, close×3) → snapshot i **inchangé**
- T2 : à k=6/12, running_1h == OHLCV des 6 premières 5m exactement
- T3 : prev_1h == bougie 1h civile fermée précédente (recalcul indépendant)
- T4 : phases frontières exactes (00:00 → 1/12 & 1/48 ; 03:55 → 12/12 & 48/48)
- T5 : historique court / NaN / OHLC incohérent → integrity_ok=False (abstention)
- T6 : sweeps conformes à la référence Phase 0 (dépassement + réintégration)
- T7 : cohérence sur 10 000 barres réelles BTCUSDT (running_1h à k=12 == 1h recalculée)

#### Extension 9 caractéristiques & Validation causale (commit `7053d77` — 2026-10-20)

- **Contrat tolérant (commit `7053d77`)** : `integrity_ok` exige obligatoirement : ATR canonique 1h (`atr_1h`) + 2 pentes (`slope_1h_8` sur 8 closes, `slope_4h_6` sur 6 closes) + accord de signe (`slope_sign_agreement`) + `range_ctx_4h` + 4 formes de contenants (`shape_1h_forming`, `shape_1h_prev`, `shape_4h_forming`, `shape_4h_prev`). `candle_shapes_5m` omet les lags dégénérés (dojis parfaits O=H=L=C) sans invalider l'état ni substituer silencieusement par zéro.
- **Test de mutation du futur (causalité)** : PASS 5/5 indices (400, 1000, 5000, 10000, 20000). Les 9 champs sont strictement identiques pré/post mutation sur `df.iloc[i+1:]` (OHLC ×1.5 et volume ×2.0).
- **Horloge validée aux frontières 1h/4h** : `k_1h=12→1` (07:55 phase 1.000 → 08:00 phase 0.083), `m_4h=48→1` (phase 1.000 → 0.021), transition `id_1h` et `id_4h` causale exacte, `running_1h` réinitialisé à l'open de la première barre du contenant.
- **Taux d'acceptation TRAIN BTC (2017–2021)** : **97.82 % d'acceptation** (refus global 2.18 % — dojis 5m 1.81 %, contenants 4h incomplets 0.91 %, ATR indisponible 0.85 %, intégrité de base 0.33 %, doji 1h 0.09 %).
- **Référence** : commit `7053d77`.

### Étape 4 — system_one_core.py : LE « JEV PERSONNEL » LIVRÉ (2026-09-25)

**Fichier** : `src/adan_trading_bot/models/system_one_core.py`

**Ce qui a été fait** : le moteur de jugement (étape 4 du workflow). Z n'est
jamais transformé directement en ordre — il est **interrogé** par des
Query-Slots (embeddings de questions appris) :

- **NOUL** (6 questions : mfe_atteint_tp, risque_adverse_faible,
  expansion_imminente, anomalie_donnees, sweep_confirme, reintegration_valide)
  → P(vérité) ∈ [0,1]
- **CHOICE** (regime ∈ {BULL, BEAR, RANGE, TRAP} ; direction ∈ {LONG, SHORT,
  AUCUNE}) → distribution catégorielle
- **SCORE** (qualite_setup, conviction) → distribution **ordinale monotone**
  sur 0..10 : P(>k) structurellement décroissante (cumsum de softplus),
  distribution reconstruite par bornes, E[score] + incertitude. Corrige la
  somme naïve de sigmoïdes du prototype (aucune monotonie garantie).

**Architecture** : moteur GÉNÉRAL de jugement — notion partagée (décodeur par
type) + adaptateur spécifique par question, au lieu de 10 têtes indépendantes.
Le système apprend que « la même notion probabiliste s'applique à plusieurs
affirmations, chacune avec sa sémantique ».

**Calibration** : `calibrate()` fixe les températures (buffers, apprises sur
VALIDATION à l'étape 12) ; `predict_calibrated()` ne sert que des probabilités
dont P=0.70 signifie 70 % réel. Les logits bruts ne sortent que pour
l'entraînement (Brier/NLL).

**Bogues trouvés par le smoke test et corrigés** :
1. KeyError : dict de logits indexé par entier au lieu du nom de question
2. Distribution ordinale tronquée (10 vs 11 niveaux) → bornes P(>-1)=1 et
   P(>10)=0 explicitement concaténées

**Preuves (smoke test 6/6)** : forward batch, monotonie ordinale, probabilités
sommant à 1, espérance ∈ [0,10], calibration activable, round-trip complet
LivingStateSnapshot → features (88 dims) → Judgment sur données réelles BTCUSDT.

### Étapes 5-8 — BLOC POLICY LIVRÉ (2026-09-25)

**Fichiers** : `src/adan_trading_bot/policy/` — `geometry_engine.py`,
`deterministic_gate.py`, `risk_engine.py` (+ `__init__.py`)

**Ce qui a été fait** : la chaîne déterministe qui transforme l'état S_t en
ordre sain ou en abstention — grave dans le code les invariants économiques
prouvés en Phase 0b.

**geometry_engine.py (étape 7)** — invariants non négociables :
- Plancher SL = max(1.2 %, 1.0 × ATR_1h) — interdiction du micro-SL
- TP = 3.5 R (expansion du contenant 4h)
- Refus géométrique si frais_R = frais_RT / SL > 0.30 R
- EV nette = P(win)·3.5 − (1−P(win)) − frais_R > 0 exigée

**deterministic_gate.py (étapes 5-6)** — le gardien de l'abstention (0-5 trades/j
MAX, jamais de punition du silence). Chaîne de veto dans l'ordre : intégrité →
quota (5/j) → cooldown → anomalie JEV → régime TRAP → géométrie → direction
(SPOT : sweep_high→HOLD si flat ; sweep_low→BUY LONG ; SELL-sortie seulement si inventaire possédé).

**risk_engine.py (étape 8)** — sizing déterministe : Kelly fractionnaire
(quart) plafonné à 20 %/trade, exposition totale ≤ 40 %, circuit breaker
pertes jour > 5 %, minimum 15 USDT (Binance). Kelly ≤ 0 → aucun capital.

**Preuves (tests/test_policy_suite.py — 21/21)** :
- Géométrie : plancher SL, ATR, refus frais>0.30R (0.333R taker), EV nette
  maker exacte (+1.647R), TP=3.5R, refus EV brute négative (p=0.15)
- Gate : abstention sur intégrité/quota(6e trade)/cooldown/anomalie/TRAP,
  direction par sweep, confirmation JEV, chemin complet GO (7 filtres)
- Risk : Kelly ≤0, plafond 20 %, min 15$, circuit breaker, exposition 40 %

**Bogues de fixtures corrigés** : G3 (invalidation 0.10%→planchée 1.2%,
frais 0.333R) et G6 (p=0.15→EV brute −0.325R) — les valeurs initiales de test
ne déclenchaient pas le refus attendu (le code métier était correct).

### Étape 10 — lifecycle_manager.py : LA VIGIE ACTIVE LIVRÉE (2026-09-25)

**Fichier** : `src/adan_trading_bot/position/lifecycle_manager.py` (+ `__init__.py`)

**Ce qui a été fait** : contrairement à ADAN0 (trade abandonné à un SL/TP
aveugles), le cerveau reste allumé tant que la position est ouverte. À chaque
clôture 5m, dans l'ordre de priorité : TP → SL → anomalie critique (JEV) →
invalidation de thèse → break-even → trailing → time-stop → HOLD.

**Règles gravées** : break-even dès +1.5R (SL → entry ± frais, trade garanti
sans perte) ; trailing ATR_1h dès +2.0R ; invalidation anticipée après ≥6
barres si clôture au-delà de l'extrême des 3 barres PRÉCÉDENTES contre la
position (transforme −1R en ≈−0.5R) ; anomalie critique P>0.70 → sortie
marché immédiate ; time-stop 288 barres (24h).

**Bugs trouvés par les tests et corrigés** (les tests avant tout) :
1. **Fenêtre d'invalidation** incluait la barre courante — or `close ≤ high`
   de sa propre barre, donc l'invalidation ne pouvait JAMAIS se déclencher.
   Fix : la barre courante n'entre dans la fenêtre qu'APRÈS l'évaluation
   (factorisé via `_push_recent`, appelé avant chaque décision).
2. **Frontière float** : `(100−98.20)/1.2 = 1.4999…` < 1.5 bloquait le
   break-even à pile +1.5R → epsilon 1e-9 sur les seuils BE/trailing.

**Preuves (tests/test_lifecycle_manager.py — 9/9)** : TP SHORT/LONG, SL
touché (−1R), break-even (SL=entry−frais, garanti sans perte), trailing suit
le prix à 1×ATR, invalidation anticipée à −0.50R au lieu de −1R, anomalie
critique → marché, time-stop, HOLD nominal, suivi MFE/MAE exact.

### PROCESS_STATE (diagnostic 2026-09-30, avant pipeline offline)

| Ressource | État |
|-----------|------|
| PROCESS | Aucun entraînement fantôme (services externes uniquement : litellm, MAPNET, aura-loc, supervisord) |
| CPU | sandbox multi-cœurs, torch 2.13.0+cu130 (CPU-only) |
| RAM | 11.9 GB total, 6.3 GB disponibles |
| DISK | 54 GB libres / 193 GB (73%) |
| GPU | AUCUN local → colab-cli OBLIGATOIRE pour 500K |
| ORPHAN_PROCESSES | aucun |

Règle actée : aucune métrique n'est acceptée sans test ; aucune sélection sur
TEST ; labels/variables/hyperparams choisis sur TRAIN/VAL uniquement ; résultats
négatifs conservés ; aucune entraînement CPU > 10K pas (GPU via colab-cli).

### Prochaines briques (ordre décidé 2026-09-25)

1. ~~`models/system_one_core.py`~~ ✅ LIVRÉ (voir ci-dessous)
2. `policy/` — geometry_engine (SL≥1.2%/ATR1h, TP 3.5R, rejet frais_R>0.30),
   deterministic_gate (intégrité, quota ≤5 trades/j, cooldown, direction),
   risk_engine (Kelly quart, plafond exposition 20%, min 15$ Binance)
3. `position/lifecycle_manager.py` — vigie active à chaque 5m (étape 10)
4. `offline/` — labeler MFE/MAE + entraînement supervisé calibré (Brier,
   calibration VAL, test OOS) — cible : 500 000 exemples State×Plan distincts, NON 500K pas
5. Grand backtest walk-forward 2017→2026 — seuils : PF ≥ 1.6, max DD < 15%,
   0-5 trades/j, stabilité par cycle (Bull 2017/2021, Bear 2018/2022, Chop 2024-26)


**Last updated:** 2026-09-20  
**Status:** SPOT STRICT — 500K BLOCKED (account fees / coverage / net EV / trainer gates)

---

## ⚡ QUICK START: Launch 500k

```bash
cd /home/ubuntu/webapp/MORNINGSTAR/ADAN0
python scripts/train_parallel_agents.py --config config/config.yaml --steps 500000 --num-cpus 8 --mode heavy
```

**See:** `LAUNCH_500K.md` for detailed checklist + auto-stop thresholds.

---

## ✓ What's Ready

- ✅ Gamma precedence bug fixed (8/8 tests pass)
- ✅ Config consolidated to `config/config.yaml`
- ✅ WorldModelPPO + SB3 2.9.0 verified at runtime
- ✅ Hard pre-flight checks PASSED
- ✅ Auto-stop guards in place (6 thresholds)

**No more changes to code, reward, hyperparams, or architecture before launch.**

---

## 📋 Pre-Flight Checklist (Before Launch)

```bash
# 1. Verify tests pass
python3 scripts/tests/test_gamma_precedence.py

# 2. Verify runtime config
/home/ubuntu/webapp/MORNINGSTAR/miniconda3/envs/trading_env/bin/python3 - << 'CHECK'
import sys; sys.path.insert(0, "src")
from adan_trading_bot.agent.feature_extractors import WorldModelPPO
import yaml
cfg = yaml.safe_load(open("config/config.yaml"))
assert cfg.get("production", {}).get("simple_ppo", {}).get("gamma") == 0.99
assert cfg.get("agent", {}).get("gamma") is None
print("✓ READY TO LAUNCH")
CHECK
```

If both show ✓ → **Launch immediately**

---

## 1. Installation des outils DIAGNOSTIC (Kiro internal)

### Installé (2026-09-20)

```bash
# Environnement
conda activate trading_env

# Outils installés (SANS modification du code ADAN0) :
pip install py-spy memory-profiler mlflow
pytest  # Already present (9.1.1)
```

### Pourquoi ces outils

| Outil | Usage | Pour qui | Pas pour l'UI |
|---|---|---|---|
| **pytest** | Valider les correctifs critiques | Kiro diagnostic | ✅ Tests internes |
| **py-spy** | Profiling CPU (où le temps va) | Kiro diagnostic | ✅ Flamegraph local |
| **memory-profiler** | Détection fuites mémoire | Kiro diagnostic | ✅ Local analysis |
| **mlflow** | Registry des runs (local self-hosted) | Kiro diagnostic | ✅ Pas UI web |

### Installation optionnelle (si tu veux)

```bash
pip install wandb  # Cloud dashboards (SKIP — tu as déjà une UI)
pip install structlog  # JSON logging (SKIP — pas obligatoire pour diagnostic)
```

---

## 1.5 GAMMA PRECEDENCE BUG FIX (2026-09-20) — CRITICAL

### What Was Fixed

✅ **Gamma bug resolved** : Checkpoint v30 had `gamma=0.9523` (wrong). Now all runs will use `gamma=0.99` (correct).

**Problem:** Two conflicting gamma values in config files with broken loading precedence.
- **Stale (deleted):** `agent.gamma: 0.9523222699352663` (line 215)
- **Correct (kept):** `production.simple_ppo.gamma: 0.99` (line 1186)

### What Changed

1. **Config files:** Deleted stale root gamma from all 5 config files (config.yaml, v36a/b/c.yaml)
2. **Loading logic (train_parallel_agents.py, line ~1155):** Now reads `production.simple_ppo.gamma` instead of root gamma
3. **Resume override (line ~2681):** When resuming checkpoint, gamma is explicitly corrected to 0.99

### Validation: Run These Tests

```bash
cd /home/ubuntu/webapp/MORNINGSTAR/ADAN0

# Test 1: Gamma precedence (must pass 18/18)
python3 scripts/tests/test_gamma_precedence.py

# Test 2: Smoke test (must pass 5/5)
python3 scripts/tests/test_gamma_smoke_100steps.py

# Expected output:
# ✓ ALL TESTS PASSED
```

### ⚠️ BEFORE LAUNCHING 30k or 500k RUN

1. Run the two test suites above (2-3 seconds total)
2. Confirm both show "✓ ALL TESTS PASSED"
3. If resuming from v30 checkpoint, look for this log:
   ```
   [SANDBOX] Updated PPO.gamma: 0.9523222699352663 → 0.99 (from config)
   ```

**Full details:** See `GAMMA_FIX_REPORT.md`

---

## 2. Tests à exécuter (valider les fixes)

### 2.1 Test asymétrie entry/exit (FIX-D)

```bash
cd /home/ubuntu/webapp/MORNINGSTAR/ADAN0

# Crée le test
cat > tests/test_action_routing_fix.py << 'EOF'
"""Test FIX-D: asymmetric entry/exit thresholds"""
from adan_trading_bot.environment.action_routing import route_action_by_state

def test_entry_exit_asymmetry():
    """Entry requires conviction, exit is protection"""
    # FLAT state: entry threshold 0.10 (conviction)
    assert route_action_by_state(a0=0.11, in_position=False, threshold=0.10) == 1  # BUY
    assert route_action_by_state(a0=-0.11, in_position=False, threshold=0.10) == 0  # NOT SELL (HOLD)
    
    # LONG state: exit threshold 0.05 (easier to exit)
    assert route_action_by_state(a0=-0.06, in_position=True, threshold=0.10, sell_threshold=0.05) == 2  # SELL
    assert route_action_by_state(a0=+0.15, in_position=True, threshold=0.10, sell_threshold=0.05) == 0  # NOT BUY (HOLD)

if __name__ == "__main__":
    test_entry_exit_asymmetry()
    print("✅ FIX-D test PASSED")
EOF

# Exécute
pytest tests/test_action_routing_fix.py -v
```

**Résultat attendu** : ✅ PASSED

### 2.2 Test HMM readonly consumer (ADAN0_HMM_READONLY_CONSUMERS)

```bash
cat > tests/test_hmm_readonly_fix.py << 'EOF'
"""Test ADAN0_HMM_READONLY_CONSUMERS: consumers don't poison buffer"""
import numpy as np
from adan_trading_bot.environment.dynamic_behavior_engine import DynamicBehaviorEngine

def test_hmm_readonly_no_contamination():
    """Verify readonly consumers don't mutate HMM buffer or posteriors"""
    dbe = DynamicBehaviorEngine()
    
    # Producer call (valid observation)
    p1 = dbe.get_regime_probabilities(
        log_return=0.005, 
        atr_pct=0.02, 
        rsi_norm=0.5, 
        volume_ratio=1.1,
        observation_id="step_1000"
    )
    
    # Consumer call (no observation_id, should NOT ingest)
    p2 = dbe.get_regime_probabilities(
        log_return=0.0, 
        atr_pct=0.0, 
        rsi_norm=0.0, 
        volume_ratio=0.0,
        observation_id=None  # READ-ONLY
    )
    
    # Posteriors should be identical (consumer didn't mutate)
    assert np.allclose(p1, p2, atol=1e-6), f"p1={p1}, p2={p2}"
    
    # Read-only count should increment
    assert dbe._hmm_readonly_calls >= 1

if __name__ == "__main__":
    test_hmm_readonly_no_contamination()
    print("✅ HMM readonly test PASSED")
EOF

pytest tests/test_hmm_readonly_fix.py -v
```

**Résultat attendu** : ✅ PASSED

---

## 3. Profiling & Diagnostics

### 3.1 CPU Profiling (où le temps va)

```bash
# Genère flamegraph du premier 1000 steps
py-spy record -o /tmp/adan_profile.html \
  --function \
  -- python scripts/launch_asset_run.py --asset BTCUSDT_BINANCE --steps 1000

# Ouvre le flamegraph
open /tmp/adan_profile.html  # ou Firefox /tmp/adan_profile.html
```

**Interprétation** :
- Cherche les blocs larges : HMM fit ? Feature extraction ? Reward calc ?
- Si HMM fit prend >20% du temps → Candidate for optimization
- Si normalizer prend >10% → Maybe vectorize

### 3.2 Memory Profiling (fuites mémoire)

```bash
# Lance 100 steps avec tracking mémoire ligne-par-ligne
python -m memory_profiler scripts/launch_asset_run.py --asset BTCUSDT_BINANCE --steps 100

# Attention aux lignes affichant des allocations croissantes
```

---

## 4. MLflow : Local run registry (diagnostic seulement)

### 4.1 Lancer le serveur

```bash
# Terminal 1: start MLflow UI
mlflow ui --host 0.0.0.0 --port 5000

# Accès: http://localhost:5000
```

### 4.2 Logger les runs (si tu veux voir côté Kiro)

```python
# Optionnel: ajoute dans scripts/launch_asset_run.py après logging setup:

import mlflow

mlflow.start_run(run_name=f"adan0_{asset}_{steps}steps")
mlflow.log_param("asset", asset)
mlflow.log_param("frais_rt", 0.004)

# Dans la boucle de training (main loop):
# mlflow.log_metric("equity", portfolio_value, step=step_count)
# mlflow.log_metric("hold_pct", hold_count/step_count, step=step_count)

mlflow.end_run()
```

**Pas obligatoire** : MLflow est juste pour que j'accède à l'historique des runs en tant que diagnostic interne.

---

## 5. Validation des correctifs (obligatoire avant tout nouveau run)

### Checklist d'audit avant 500k run

```bash
# 1. Vérifier les tests
pytest tests/test_action_routing_fix.py tests/test_hmm_readonly_fix.py -v

# 2. Profiler le baseline (100 steps)
py-spy record -o /tmp/baseline.html \
  -- python scripts/launch_asset_run.py --asset BTCUSDT_BINANCE --steps 100
# → Chercher fuites ou bottlenecks

# 3. Lancer petit run diagnostic
python scripts/launch_asset_run.py --asset BTCUSDT_BINANCE --steps 500
# → Vérifier pas de crash, pas d'exception

# 4. Si OK: aller 500k
```

---

## 6. Code Modification Policy (STRICT)

### ❌ NE PAS MODIFIER sauf urgence critique

Le code ADAN0 est **stable post-audit**. Aucune modification n'est requise.

### ✅ SI modification obligatoire

1. **Documente** dans ce fichier (dev.md)
2. **Ajoute marker** `ADAN0_<CATEGORY>_<ISSUE>` avec commit message
3. **Mesure avant/après** (dans ETAT_DU_CODE.md style)
4. **Test unitaire** : crée `tests/test_<issue>.py`
5. **Annonce breaking change** : mets à jour `AUDIT_COMPLET_KIRO_*.md`

### Exemple (si jamais)

```python
# Avant
frais = 0.004

# Après avec marker
frais = 0.004  # ADAN0_FEES_RECALIBRATION: measured 0.40% A/R (2026-09-20)
```

---

## 7. Architecture code — pas de refactor maintenant

✅ Les 5 bugs critiques sont fixés  
❌ Refactor `multi_asset_chunked_env.py` (11k lignes) → hors scope diagnostic

Refactor seulement si nouveau run doit aller en prod.

---

## 8. Decision tree pour le prochain run

```
Est-ce que tu veux lancer un nouveau run 500k?
│
├─ NON → Fin. Utilise les rapports existants pour stratégie.
│
└─ OUI → Est-ce que tu as changé QUELQUE CHOSE?
   │
   ├─ Frais < 0.10% A/R? → GO
   ├─ Timeframe = 4h? → GO
   ├─ Univers = microstructure? → GO
   │
   └─ Non → Reste identique à V30 500K →  HOLD collapse 99% attendu. NO-GO.
```

---

## 9. Support Kiro — diagnostics que je peux faire

✅ **Je peux** :
- Lire les logs réels
- Analyser les rapports diagnostiques existants
- Vérifier les correctifs avec tests
- Profiler le code avec py-spy
- Proposer optimisations basées sur traces réelles

❌ **Je ne peux pas** :
- Exécuter les runs interactivement (pas d'interpréteur runtime)
- Modifier ton UI web (she's separate)
- Relancer les anciennes sondes (données non accessibles)

---

## 10. Fichiers clés pour toi

| Fichier | Purpose |
|---------|---------|
| `AUDIT_COMPLET_KIRO_2026_09_20.md` | **Lire en priorité** — résultat complet |
| `ETAT_DU_CODE.md` | Source de vérité technique (correctifs, bugs) |
| `INSTALLATION_STACK_DIAGNOSTIC.md` | Outils optionnels (pour future audit) |
| `dev.md` | **Ce fichier** — guide pour developper |

---

## 11. Questions rapides

**Q: Faut-il changer la config?**  
A: Non. `config/config.yaml` est gelée. Les leviers sont économiques (frais, TF, univers), pas configs.

**Q: Le code marche?**  
A: Oui. Collapse HOLD = feature, pas bug. Voir diagnostic.

**Q: Quand relancer 500k?**  
A: Quand une condition mesurable change (frais ↓, TF ↑, ou stratégie re-cadrée). Pas avant.

**Q: Comment collaborer avec Kiro?**  
A: Files → tests → profiling → diagnostics. Kiro fait diagnostic, tu fais décisions.

---

**Prêt pour diagnostic avancé ?** Appelle-moi avec un chemin spécifique ou un run à analyser.

---

# 12. Instruction n°3 (10 nov 2026) — STOP run mort, sizing capital_tiers, relance

## Post-mortem run ppo500k_s1729 (STOP à step 260 000, archived `runs/ppo500k_s1729_ABORTED_holdlock_20261110T212220Z/`)

- Chronologie : phase A (0–~5 100) 20,5→14,31 $ (−30,2 %), puis HOLD-lock : argmax HOLD 100 % (1 500/1 500 probe ckpt 200k), equity figée 14,31 $ depuis step ~10 000, 0 ENTER après phase A, jamais 25 $ (crête 20,375 $).
- Causes racines vérifiées dans le code :
  1. `multi_asset_chunked_env._execute_trades` : `risk_per_trade_pct` extrait du palier (anc. l.7662) mais JAMAIS utilisé — notional = `max(11$, capital × exposition linéaire HMM)` (par EXPOSITION, pas par RISQUE). SL intraday 4–6 % × ~80 % d'exposition = 3–5 % de perte/trade réels.
  2. `available_cash_for_sizing` initialisé seulement si signal BUY, utilisé sans condition → NameError avalé par le `except` du bloc LINEAR_EXPO → fallback au midpoint du palier (sizing « 70–80 % invariable »).
  3. Borne basse d'exposition FORCÉE : `portfolio_manager.update_risk_parameters` re-clampe dans exposure_range ("range applied") + clamp post-try `notional = max(11$, …)`.
  4. `dynamic_behavior_engine.compute_dynamic_modulation` : exposition fractionnaire sans formule R/d ; chemin d'exception renvoyait `position_size_pct: 0.1` silencieux.
  5. Runner : pas d'`ent_coef` (SB3 défaut = 0) ; sonde WAIT>99 % aveugle au HOLD-argmax ; aucune porte d'arrêt anticipé.

## Correctifs appliqués (dans les fichiers existants — aucun nouveau fichier source)

| # | Fichier | Correctif |
|---|---------|-----------|
| 1 | `worktree/…/environment/multi_asset_chunked_env.py` | Sizing contractuel opt-in : après décodage du SL du trade, `N = min(R/d, plafond×equity)` avec R = risk_per_trade_pct(palier)×equity COURANTE, d = sl_pct du trade ; risque réel = N×d ≤ R toujours ; borne basse indicative JAMAIS forcée ; sizer probabiliste C14 inactif (zéro RNG) ; equity < plancher barème → ENTER refusé + journalisé (`[RISK_SIZING_REJECT] cause=capital_below_floor/invalid_sl/min_notional`) ; log `[RISK_SIZING]` (equity, R, d, N, plafond, risque réel) |
| 2 | idem | FIX NameError latent : `available_cash_for_sizing` initialisé inconditionnellement |
| 3 | idem (step) | Propagation `sizing_mode` DBE → risk_params |
| 4 | `worktree/…/portfolio/portfolio_manager.py` | `update_risk_parameters` : quand sizing_mode risk_based → borne basse du palier non forcée (borne basse indicative), cap maintenu |
| 5 | `worktree/…/environment/dynamic_behavior_engine.py` | `compute_dynamic_modulation` : opt-in `worker_config["capital_tiers"]` → position_size_pct = min(risk_pct/d, cap) sur equity courante, `sizing_mode` retourné, fail-safe 0.0 (au lieu de 0.1 silencieux) sur exception |
| 6 | `scripts/training/run_ppo_train.py` | `--ent-coef 0.01` (défaut) ; `--capital-tiers-sizing` (opt-in, OFF par défaut → S1–S16 bit-exact) ; sonde ARGMAX toutes les 50 pas (alerte = même intention > 10 000 pas consécutifs → STOP explicite `ARGMAX_LOCK`) ; PORTE 20k (ENTER exécutés > 0, argmax < 99,5 %, equity mobile, dd < 30 % → sinon STOP + diagnostic) ; métriques `argmax_pct` par éval ; hyperparamètres consignés dans report |

Le barème des 5 paliers (`config.yaml capital_tiers`) est INCHANGÉ : Micro 11–30 $/90 %/1 pos/4 % … Enterprise 1000+/$20 %/5/3 %.

## Suivant
- [ ] Smoke 5k portes (en cours) → si vert, relance 500k répertoire NOUVEAU.
- [ ] Tests S17–S19 dédiés sizing contractuel (dans fichiers de tests existants) avant relance.

## 13. Instruction n°3 (suite, 11 nov 00:06 UTC) — PORTE 20k : STOP automatique + diagnostic

### Fait
- Relance 500k v2 (`models/ppo500k_s1729_v2`, commit sonde 6843632 + unwrap 9df4569) :
  à 5k → 520 ENTER routés, 311 trades réels, 0 SIZING_REJECTED, sonde argmax 0 erreur.
- **PORTE 20k a STOPPÉ le run à step 20 000** (RuntimeError explicite) — elle a
  fonctionné exactement comme prescrit : plus de 12 h de CPU brûlées sur un run
  mort, désormais impossible.
- Artefacts archivés : `models/ppo500k_v2_GATE20K_STOP_20261110T224739Z/`
  (metrics_eval.jsonl 4 évals, monitor.csv, log, report_failed.json).

### Données du stop (4 évals)
| step | ENTER% | argmax (WAIT/ENTER/HOLD/EXIT) | ENTER routés |
|------|--------|-------------------------------|--------------|
| 5k   | 19.10  | 80/9/11/0                     | 520          |
| 10k  | 13.88  | 60/0/40/0                     | 821          |
| 15k  | 8.32   | 20/0/80/0                     | 1070         |
| 20k  | 3.36   | 70/0/30/0                     | 1205         |

- La porte violée : **drawdown structurel 42.4 % > 30 %** (pv_min_all=11.77 $ /
  baseline 20.43 $). Aucune autre porte violée : ENTER exécutés > 0 (1205 routés,
  311+ fills), argmax HOLD 30 % ≪ 99.5 %, equity mobile.
- Dérive ENTER 19 % → 3.36 % en 20k pas : mur de frais confirmé (frais RT 0.4 % +
  SL 2.5 % ≈ 0.2 R vs EV brute ~+0.05 R — plan 5 déjà documenté).

### CONTRADICTION DE CONTRAT à trancher (patron)
- La config (gelée, validée) tue les épisodes à **−40 %** (DRAWDOWN_KILL Micro)
  puis ECONOMIC_RESET restaure 20.50 $ (« nouvelle vie ») : la perte par épisode
  est CONTENUE par design à ~40 %.
- La porte « drawdown < 30 % » mesurée en cumulé tous épisodes / baseline échouera
  TOUJOURS dès qu'un épisode d'exploration touche −30 %, même si le mécanisme de
  reset fait son travail. Les deux règles sont mathématiquement incompatibles :
  un env avec kill à −40 % + reset produira un min cumulé < 70 % de la baseline
  quasiment à coup sûr sur 20k pas d'exploration.
- Options : (a) réaligner la porte sur la config — dd intra-épisode plafonné par
  le kill 40 %, portes ENTER>0 + argmax HOLD < 99.5 % + equity mobile maintenues ;
  (b) autre cadrage décidé par le patron (ex. dd mesuré sur equity réalisée
  post-reset, ou seuil 45 %).

## 14. Instruction n°5 (12 nov) — LA THÈSE FAIT LOI : spot, long-only, acheter bas → vendre haut, fenêtre ≥ 48 h

### 0. STOP du 500k en cours
Aucun run en cours au moment de l'instruction (le v2 était déjà stoppé à la porte
20k, archivé). Rien à faire — consigné.

### 1. TABLEAU DE VERDICT env-vs-thèse (audit mesuré, artefacts cités)

| # | Ligne d'audit | Mesure (artefact) | Verdict |
|---|---------------|-------------------|---------|
| a | Durée de pas | 5 m (obs 5m/1h/4h, dataset bar_5m) ; 48 h = **576 pas** | ✓ conforme |
| b | Durées de holding (run v2 stoppé, 272 trades appariés du log) | **médiane 13 pas = 1,1 h ; p90 2,2 h ; max 3,2 h ; 0 % ≥ 24 h ; 0 % ≥ 48 h** | ✗ **NON CONFORME** — churn |
| c | Sorties par raison (742 closes du log v2) | AGENT_CLOSE (EXIT politique) **631 (85 %)**, MAX_DURATION (kill profil) 94, stop_loss 13, DRAWDOWN_KILL 3, EPISODE_END 1 | ✗ churn : EXIT précoce + kill profil |
| d | Plans TRAIN (`train_v3_mae_trade_h576_tp15_20/plans.parquet`, 45 426 plans) | horizon **576 = 48 h pour 100 %** ; SL p50 2 % (1,67–3 %) ; TP p50 1,75 % (1,5–2 %, tp_r p50 0,83) ; MAE_R p50 0,804 ; entry FILLED_AT_NEXT_OPEN ; Y_TP_FIRST 54,1 % > Y_SL_FIRST 43,9 % | ✓ conforme |
| e | Cadence plans TRAIN | 5 565 états / 1 594 j = **3,49 plans/j** (écart médian 4,7 h) | ✓ confirmé |
| f | ENTER coïncidant avec plan actif | Couverture plans actifs (fusion fenêtres 48 h) : **86,4 %** du span TRAIN ; **MAIS le plan_book de l'env était un STUB** (`deque(["SYSTEM_BASE_V1"])`, plan_id_valid toujours True) → ENTER jamais plan-gated | ✗ gating absent → corrigé (§2a) |
| g | Long-only | AUCUN chemin de short dans l'env ("SHORT" = label d'affichage seulement, size≥0 toujours) ; garde ajoutée (assert notional ≥ 0) | ✓ conforme |
| h | Prix d'entrée | env: open[t+1] (TRADE_AUDIT_OPEN exec_src=open[t+1]) ; dataset: FILLED_AT_NEXT_OPEN | ✓ cohérent |
| i | Mur de frais SOUS THÈSE | churn mesuré: 818 opens/20k pas = 1 trade/2,0 h ≈ **12 trades/j → drag frais 4,8 %/j** ; sous thèse: ≤ 3,5 trades/j (cadence plans) → drag ≤ 1,4 %/j ; frais/trade en R inchangés (0,4 % RT / SL 2 % = 0,2 R) mais la TRAÎNE est divisée par ~3,5 | **RECALÉ** : la conclusion « HOLD optimal » valait pour le jeu de scalping — correction consignée, pas effacée |

### 2. Correctifs de conformité (fichiers existants, opt-in)
- `multi_asset_chunked_env.py` : `_enter_plan_active()` — ENTER valide ssi un
  état S1 est actif (decision_open_ts ≤ ts < +576 barres) ; refus journalisé
  `[PLAN_GATE] cause=no_active_plan` ; fenêtre de trade = horizon plan
  576 pas (opt-in `plan_window_thesis`) au lieu du kill profil scalper 20 pas ;
  registre global des clôtures `_register_close_receipt` (durée marché,
  raison, PnL, tier) ; garde long-only `[THESIS_VIOLATION]` ; compteurs
  `_opens_total`/`_trade_tier_counts`/`_kill_count`/`_ep_pv_crests`.
- `run_ppo_train.py` : portes continues G1–G6 à CHAQUE éval (§3) ;
  `--thesis-48h` (survit au reload via `ADAN_THESIS_48H`) ; critères de
  succès pré-enregistrés dans report.
- Barème, kill −40 %, ECONOMIC_RESET, frais 1×, reward MTM : INCHANGÉS.

### 3. Portes requalifiées (continues, à chaque éval 5k)
- **G1** ENTER>0 sur fenêtre 10k CONTENANT des plans actifs (sinon N/A) ;
  tirée → STOP avec raison HOLD_LOCK / FEE_WALL_CONVERGED / NO_ENTER, pas de
  relance automatique.
- **G2** argmax d'UNE intention < 99,5 % sur fenêtre 10k (ne tire que si
  plans actifs ou positions — marché mort → WAIT dominant = sain).
- **G3** equity mobile (fenêtre).
- **G4** intégrité mécanisme : min equity ≥ **10,25 $** = 50 % × 20,50 $
  (ancre = `sandbox.initial_capital` config gelée — PAS l'éval observée
  20,43 $). Calibrage : kill −40 % → plancher épisode ≈ 12,30 $ ; BANKRUPT
  11,50 $ = 56,1 % du capital ; min légitime observé 11,77 $ (overshoot
  intra-step 0,53 $) ; 10,25 $ inatteignable si kill ET bankrupt
  fonctionnent. **RÉTRO-VALIDATION** : v2 stoppé (min 11,77 $) → **PASS**
  (l'ancienne porte 30 % : FAIL sur dd 42,4 % — preuve de calibrage).
- **G4-bis** kills == resets (ECONOMIC_RESET défaillant sinon).
- **G5** disque libre ≥ 2 Go.
- **G6** (thèse) : médiane holding ≥ 24 h ET fraction trades ≥ 48 h > 0
  (dès 20 trades fermés) — violation = churn revenu → STOP.

### 4. Critères de succès PRÉ-ENREGISTRÉS
Consignés dans `report["success_criteria"]` AVANT lancement : 500 000
transitions exactes + exit 0 ; toutes portes vertes ; reload processus neuf
(4 décisions) ; éval VAL ; aucun effondrement argmax ; trajectoire ENTER
documentée. Réussite ≠ rentabilité / equity > 25 $ (mur de frais sous thèse :
la dérive HOLD reste attendue — la valeur du run = l'artefact politique + les
données, désormais sur le JEU DE LA THÈSE).

### 5. Suivant
- [ ] Smoke 5k portes thèse (en cours) → si vert : relance 500k répertoire NOUVEAU.
- [ ] Paper (instruction n°4 §5) dès la première éval 5k verte.

## 15. DÉCOUVERTE CRITIQUE — désalignement ts env vs table S1 (12 nov, smoke thèse)

### Diagnostic (mesuré, pas supposé)
- Probe env réel : après reset(seed=1729)+20 steps, barre 5m = **2026-05-01 13:45** ;
- Table S1 (`s1_train_s2718.npz`, sha 96a33cfb…) couvre **2017-08-20 → 2021-12-29** ;
- ⇒ `bisect` tombait TOUJOURS sur le dernier état (échu) → plan JAMAIS actif :
  `plan_active_steps=0`, `opens_total=0`, **0 TRADE_AUDIT_OPEN** à 2500 pas,
  2 refus `[PLAN_GATE]` — le smoke thèse était **VACUOLE** (portes G1/G2
  qualifiées par plans>0 auraient passé sans rien prouver) ;
- Cause racine : l'env chargeait `data/processed/indicators/train/BTCUSDT/`
  = petits parquets **2026** (5m : 7 991 barres 2026-05→2026-07 ; 1h/4h
  incohérents entre eux) — des artefacts d'ancienne pipeline, PAS la donnée
  du dataset de plans ;
- **Conséquence rétroactive majeure** : dans TOUS les runs antérieurs
  (mandat 2026-11-10 → v2 stoppé), l'obs `s1_plan_scores` était la dernière
  ligne de la table (2021-12-29) quasi CONSTANTE — le branchement S1 des runs
  précédents ne transportait aucune information. Correction intellectuelle
  consignée ; le run v2 n'était donc pas « S1 branché » au sens causal.

### Fix d'alignement (appliqué, mesuré)
- Le manifest du dataset de plans désigne la source :
  `data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet`
  (sha256 **3c4fd111…** = manifest `dataset_sha256` ✓ ; colonnes identiques
  21/21 aux petits parquets) ;
- Reconstruit `indicators/train/BTCUSDT/{5m,1h,4h}.parquet` depuis les
  featured parquets **tranchés sur le span S1** (2017-08-20 → 2022-01-01 :
  5m 457 673 barres, 1h 38 154, 4h 9 553) — chaque barre a un plan
  potentiel, aucune zone morte 2022-2026 ;
- Anciens petits parquets sauvegardés (`_small2026_backup/`) ; sha256 de
  chaque nouveau fichier consigné (`{tf}.sha256`) ;
- Probe post-fix : barre env dans le span (2021-10-06), **plan actif 50/50
  steps** ;
- Smoke thèse relancé sur données alignées : **42 TRADE_AUDIT_OPEN à ~529
  pas, 0 refus PLAN_GATE, equity mobile 18,79 $** — NON vacuole.

### Calibrage G6 (12 nov, smoke aligné #1 : EXIT=1, G6 tirée)
- Smoke aligné : 180 opens / 152 closes en 5 000 pas. Raisons :
  **AGENT_CLOSE 150, EPISODE_END 1, DRAWDOWN_KILL 1, MAX_DURATION 0** ;
- Durées (23 appariées) : médiane 12 pas (1,0 h), p90 22, max 84 (7 h) ;
- Lecture : **l'env est CONFORME à la thèse** — 0 clôture forcée (le timeout
  576 n'a jamais dû intervenir, EXIT politique survient avant) ; la fenêtre
  576 est disponible (max tenu 7 h par la politique) ;
- G6 a tiré sur une POLITIQUE ALÉATOIRE (25 % d'actions = EXIT à
  l'initialisation → churn d'exploration inévitable). Porte recalibrée :
  **G6_ACTIVE_FROM = 100 000 pas** (elle mesure la politique apprise, pas le
  bruit d'exploration) ; avant ce seuil : accumulation journalisée ;
- Le smoke #1 a écrasé son répertoire de sortie (réutilisé) — mesures
  consignées ici (source de vérité) ; le smoke #2 (G6 calibré) est en cours.
- Note positive : report `s1_obs_non_constant: true` — la série d'obs S1
  varie désormais dans le run (preuve d'alignement en-run, contre le défaut
  rétroactif documenté plus haut).

### Smoke #2 (12 nov) — PASS, non vacuole, EXIT=0
- 7 500 pas (surrender PPO), **EXIT=0**, erreur vide, ckpt `ppo500k_step_7500.zip`
  + `report_7500.json` ;
- **GATES PASS ×3** (évals 2500 / 5000 / 7500) :
  - G1 : fenêtre ENTER 428, opens 247 (plans actifs 4 998/5 000 pas) ;
  - G2 : argmax 58 % WAIT / 42 % HOLD — aucun verrou, sonde 0 erreur ;
  - G3 : equity mobile 12,17 → 21,52 $ (max) ;
  - G4 : min equity 12,17 $ ≥ 10,25 $ (50 % × 20,50 $) ; **kills 2 == resets 2** ;
  - G5 : disque OK ; G6 : accumulation (429 closes) — active à 100 k ;
- Sorties (346 closes parsées) : AGENT_CLOSE 341, DRAWDOWN_KILL 2,
  stop_loss 2, **MaxDuration 1 — le timeout thèse 576 pas a FRAPPÉ une fois**
  (preuve mécanisme fenêtre 48 h) ;
- PnL exploration : −0,082 $/trade (frais + politique aléatoire) — attendu,
  hors critères ;
- Report : `s1_obs_key_present=True`, **`s1_obs_non_constant=True`** (l'obs
  S1 varie dans le run — alignement prouvé en-run) ; hyperparams consignés
  gamma 0.998 / gae_lambda 0.95 / n_epochs 10 / thesis_48h True ;
- Répertoire smoke conservé comme artefact (pas de relance 500k sans feu
  vert du patron — il lit les hyperparamètres avant).

## 16. Instruction n°6 — feu vert conditionnel : décroissance ent_coef + G6 classifiée + éval VAL alignée

### Anti-contamination TRAIN/VAL (vérifiée, zéro chevauchement)
- Barres TRAIN alignées : 2017-08-20 → **2022-01-01 exclu** (457 673 barres 5m) ;
- Plans VAL (`val_v3_mae_trade_h576_tp15_20`) : états **2022-01-03 → 2023-12-29**
  (2 996 états, 23 444 plans) → **aucune barre de VAL dans le TRAIN** ✓ ;
- Découverte secondaire : `indicators/val/` contenait AUSSI des parquets 2026
  synthétiques → l'éval VAL finale aurait subi le même désalignement.
  Reconstruits du featured parquet sur span VAL (5m 210 224 barres, 1h 17 519,
  4h 4 380 ; 2022-01-01 → 2024-01-01 ; anciens sauvegardés `_small2026_backup/`,
  sha consignés `{tf}.sha256`) ;
- Table **S1 VAL** précalculée : `s1_val_s2718.npz` (2 996 états, sha 3cfcfd7d…)
  — inférence du checkpoint SCELLÉ s2718 (best_calibrated.pt sha 926e05fe…)
  avec le contrat de marché scellé (`ADAN_FEE_EVIDENCE_PATH` = preuve expirée
  2026-11-04 + `ADAN_REGISTRY_SHA256_ALLOWED` 6dac1c39…, méthode du run du
  10 nov, warning post-hoc consigné). AUCUNE fuite : le PPO n'entraîne que sur
  TRAIN 2017-2021 ; la table VAL sert à l'éval VAL de fin de run uniquement.

### Correctif 2a — ent_coef DÉCROISSANT (fiche `9f7c537`)
- Linéaire 0,01 → 0,002 sur `--steps` : `model.ent_coef = max(0.002, 0.01 −
  0.008 × t/steps)` appliqué À CHAQUE PAS dans `_on_step` ;
- Vérifié : SB3 PPO lit `self.ent_coef` à chaque update (ppo.py:256,
  `loss += self.ent_coef * entropy_loss`) → mutation effective au rollout
  suivant, pas de patch callback nécessaire ;
- Valeur effective consignée par éval : `ent_coef_effective` dans le JSONL.

### Correctif 2b — G6 CLASSIFIÉE (fiche `b603dec` + `9f7c537`)
- Registre des clôtures enrichi : `open_step` + `p_tp_first` du plan actif à
  l'ouverture (helper env `_current_s1_row`, même sémantique de fenêtre que
  `_enter_plan_active`) ;
- Médiane de holding ARGMAX : premier pas où l'argmax = EXIT (intent 3)
  pendant le trade (historique argmax complet au pas près) ; sinon la close
  du trade ;
- À partir de 100k pas (et ≥ 20 trades) :
  - **POLICY_CHURN** (TIRÉE) : médiane échantillonnée < 24 h ET médiane
    argmax < 24 h → STOP + diagnostic (reward MTM, coût de sortie,
    sélection des entrées) ;
  - **ENTROPY_CHURN** (NON tirée) : échantillonnée < 24 h MAIS argmax
    ≥ 24 h → flag `g6_flag` dans le JSONL, PAS de stop ; le patron arbitre
    ent_coef au prochain rapport.

### Éval VAL de fin de run (instr. n°6 §7)
- `replay_final_in_new_process(..., split="val")` : rollout déterministe
  400 pas en processus NEUF sur VAL 2022-2023 alignée + `--s1-scores-val`
  (défaut `data/s1_scores/s1_val_s2718.npz`) ;
- Report final : `report["val_eval"]` (intent_counts, opens) ; skippé
  explicitement si la table est absente.

### Re-smoke de qualification (instr. n°6 §3) — exigences
opens réels sur barres à plan actif ; G1–G5 vertes ; G6 en accumulation avec
les DEUX médianes présentes ; ent_coef décroissant visible ; s1 non constante.
- Résultat : **PASS, EXIT=0** — GATES ×3 (2500/5000/7500) ; opens cumulés 468 sur
  plans actifs (fenêtre 7500 : ENTER 485, opens 285, plans 4998/5000) ; les
  DEUX médianes présentes (0,42 h / 0,42 h à politique aléatoire) ;
  ent_coef_effective 0,006 → 0,002 (décroissance visible) ; EV par quartile
  p_tp calculée ; s1_obs_non_constant True ; PV 12,26 → 21,71 $ ; kills=resets.

### LANCEMENT 500k (instr. n°6 §4) — 2026-11-12
- **Heure Douala : 2026-11-12 09:47 CET (UTC+1) | UTC : 08:47 | PID 1063596**
- Commande validée telle quelle : `--steps 500000 --seed 1729 --n-steps 2500
  --batch-size 125 --gamma 0.998 --gae-lambda 0.95 --lr 3e-4 --ent-coef 0.01
  --ckpt-every 50000 --eval-every 5000 --s1-scores data/s1_scores/
  s1_train_s2718.npz --capital-tiers-sizing --thesis-48h --out
  models/ppo500k_s1729_v2_final/` (répertoire NOUVEAU) ;
- Truncateur de log actif (PID 1065094, 30 min) ;
- AUCUNE modification du service en marche à partir de maintenant ;
- Prochain point de contrôle : première éval 5k (portes G1–G6 + paper Phase E).

## 17. STOP du 500k à 100 000 pas — G6 POLICY_CHURN tirée (instr. n°6 §2b appliquée)

### Fait (artefact + exit code)
- **EXIT=1 à step 100 000** ; artefact `report_failed.json` (RuntimeError
  « PORTES VIOLÉES à step 100000 : G6 POLICY_CHURN ») ;
- Éval 100k écrite AVANT le raise (JSONL, `g6_flag: POLICY_CHURN`) ;
- Log préservé : `/tmp/opencode/ppo500k_v2_final_final_log_snapshot.log`
  (157 684 lignes ; truncateur tué PID 1065094 après la mort du run) ;
- Checkpoint disponible : `ppo500k_step_50000.zip` (le 100k jamais atteint) ;
- **le run a obéi à sa porte** : POLICY_CHURN = STOP obligatoire, exécuté.

### Chiffres à 100k
- holding échantillonné 0,83 h (10 pas) / argmax 0,75 h — < 24 h tous deux
  → critère patron FEE_WALL_CHURN (< 20 pas) AUSSI atteint ;
- EXIT échantillonné 3,0 % (plateau depuis ~50k : 4,8 % → 3,0 %) ;
- **argmax EXIT = 0,0 % depuis 10k pas** — la politique gourmande ne sort
  JAMAIS par EXIT ;
- ent_coef_effective 0,0084 ; entropy 1,11 stable ;
- EV/trade −0,054 $ constant depuis 20k ; EV par quartile p_tp plate
  (q1 −0,0535 / q2 −0,0592 / q3 −0,0536 / q4 −0,0514) → **aucune sélection
  d'entrées apprise** ;
- fenêtre finale du log : 217 AGENT_CLOSE / 74 MaxDuration / 11 SL / 1 TP ;
- kills 28 == resets 28 (hémorragie de frais → kill → reset, 28 cycles).

### Diagnostic honnête — la classification POLICY_CHURN est SUSPECTE
- Le calcul `holding_argmax_median_h` retombe sur la close ÉCHANTILLONNÉE
  du trade quand aucun EXIT argmax n'apparaît dans la fenêtre (fallback) ;
  or argmax EXIT = 0 % → l'argmax médian ≈ la médiane échantillonnée :
  la sonde ne mesure PAS la patience gourmande ;
- Classification pure (patron) : argmax EXIT 0 % ⇒ patience réelle en
  dimension EXIT ⇒ aurait dû être **ENTROPY_CHURN** (flag, PAS de stop) ;
- MAIS le critère indépendant du patron tient : médiane 10 pas < 20 pas à
  100k → **FEE_WALL_CHURN confirmé** de toute façon ;
- Replay GREEDY déterministe processus neuf (ckpt 50k, 4 000 pas) lancé
  pour trancher : holding médian + raisons de clôture sous argmax pur.
- Défaut de calibrage G6 v2 reconnu : symétrique du défaut G4 corrigé
  avant — la porte a tiré avec un fondement métrique contaminé. Le fix
  (argmax dur pur, sans fallback) est à faire avant toute relance.

### DÉCOUVERTE DÉCISIVE (replay greedy + audit code) — la fenêtre thèse 48h N'A JAMAIS été active
- **Preuve empirique** : `holding_frac_ge_48h = 0.0` dans TOUTES les évals du
  500k (et du re-smoke), avec des clôtures MaxDuration présentes ; replay
  greedy déterministe (ckpt 50k, 4 000 pas, processus neuf, DRAPEAUX RUN
  posés : ADAN_THESIS_48H=1 + ADAN_CAPITAL_TIERS_SIZING=1) → 51/58 clôtures
  MaxDuration à EXACTEMENT 4,1667 h = 50 pas ;
- **Preuve code** : `portfolio_manager.py` (~ligne 1300) force-close
  indépendant lit `trading_rules.duration_tracking.5m.max_duration_steps = 50`
  (config.yaml:1522) SANS consulter `plan_window_thesis` → la branche thèse
  de l'env (multi_asset_chunked_env.py ~8126 : max_steps = PLAN_HORIZON_STEPS
  = 576) est du code mort, le PM ferme avant ;
- **Correction rétroactive honnête** : la mention « timeout 576 déclenché 1× »
  du smoke d'octobre est CORRIGÉE — aucun trade n'a jamais atteint 48 h dans
  aucun run de la session ; la fenêtre fournie à la politique = 50 pas
  (4,17 h), PAS 576 (48 h) ;
- **Conséquence G6** : médiane ≥ 24 h était mathématiquement INFRAISIBLE
  (cap structurel 4,17 h) → le STOP POLICY_CHURN à 100k est un faux positif
  structurel, indépendamment du défaut de sonde argmax déjà consigné ;
- **Ce que le replay greedy établit VRAIMENT** (politique ckpt 50k, argmax
  pur) : EXIT argmax 0 %, 88 % des trades (51/58) tenus jusqu'au cap
  structurel de l'env (4,17 h), 6 SL, 1 TP, 0 sortie volontaire → la
  patience gourmande est RÉELLE ; classification honnête = ENTROPY_CHURN
  (flag, PAS de stop) ;
- **Signal S1 faible mais présent** : EV par quartile p_tp sous greedy —
  q4 +0,028 $/trade (n=15) POSITIF contre q1 −0,027 / q2 −0,113 / q3 −0,040 ;
  sous échantillonnage (run), tous les quartiles ≈ −0,05 plat ;
- **Le diagnostic économique tient** : EV globale négative (frais 0,4 % RT),
  churn échantillonné = équilibre rationnel, 28 kills==resets en 100k pas ;
- **Fix requis avant toute relance** : le PM doit respecter
  `plan_window_thesis` (passer la fenêtre effective au force-close PM) ;
  re-smoke de qualification ensuite ; relance sur arbitrage patron.

## 18. Instruction n°8 — correctifs fusible PM + sonde G6 v3 (run NEUF préparé)

### Inventaire EXHAUSTIF des sites de force-close (livrable patron)
| # | Site | Plafond | Statut |
|---|---|---|---|
| 1 | `portfolio_manager.py` ~1300 (check per-step) | `duration_tracking.5m = 50` | **LE BUG** → corrigé : plafond transmis à l'ouverture prime |
| 2 | `multi_asset_chunked_env.py` ~8126 « PROFILE-AWARE KILL SWITCH » | thèse→576 ; sinon 20/50/200/500 par profil | thèse-aware, aligné (frontière `>=`) |
| 3 | env 3198 `should_force_close_chunk` | fin de CHUNK (non temporel) : garde gagnants +2 %, ferme pertes unrealized >10 % | mécanisme différent, inchangé |
| 4 | env 2737/4043 `finalize_open_positions("EPISODE_END")` | fin d'épisode/chunk | contrat, inchangé |
| 5 | env 8574 `_should_force_close_timeframe` | — | **code mort** (jamais appelée) |
| 6 | PM 940 DBE hunt duration | `max_duration × rh_factor` | télémétrie, pas une clôture |
| 7 | DRAWDOWN_KILL (PM `economic_reset`) | drawdown −50 % | contrat (exclu par le patron) |
| — | SL / TP / EXIT volontaire | prix | inchangés, actifs |

### Correctif 1 — source de vérité UNIQUE (commit `26945f3`)
- `Position.max_duration_steps` : fixé À L'OUVERTURE par l'env via
  `_effective_max_duration_steps()` (= 576 en thèse, None en historique),
  transmis aux DEUX sites d'ouverture (8448 chemin thèse, 7489 force-trade) ;
- Check PM : le plafond transmis PRIME ; la config `duration_tracking` ne
  s'applique qu'aux positions ouvertes sans plafond (mode historique) ;
- Frontière `>=` alignée sur les DEUX sites (PM + env 8126) : à 576 pas
  écoulés la position est hors fenêtre plan (576 barres = open..open+575)
  → fermeture. Dérogation à l'ancien `>` stricte (fermait à 577), actée :
  sémantique contractuelle « 576 écoulés → MAX_DURATION » du patron.

### Correctif 2 — sonde G6 v3 (commit `bc1e3e6`)
- ARGMAX DUR + censure à droite : observé = premier EXIT argmax dans
  [open, close) ; aucun EXIT argmax → trade CENSURÉ (jamais la durée
  échantillonnée empruntée — défaut v2 corrigé) ;
- Champs JSONL : `holding_argmax_median_h` (observés seuls, None si 0),
  `holding_argmax_observed_n`, `holding_argmax_censored_n`,
  `max_hold_effective_steps` (détecteur de régression) ;
- Bannière au démarrage : `[INSTR8] BANNIÈRE: thesis_48h=… |
  max_hold_effective_steps=…` ;
- G6 v3 (règle ÉCRITE avant le run) :
  - `ENV_HORIZON_INVALID` si cap effectif ≠ 576 en mode thèse (alerte,
    jamais un stop — les tests T1/T2 l'attrapent avant lancement) ;
  - `INSUFFICIENT_SAMPLE` < 20 trades fermés ;
  - `POLICY_CHURN` : les DEUX politiques sortent tôt (env offrant 48 h) ;
  - `ENTROPY_CHURN` : échantillonnée tôt, déterministe conserve (argmax
    observé ≥ 24 h OU 100 % censurée = jamais d'EXIT argmax) ;
  - 100k = ALERTE seulement (FEE_WALL_CHURN échantillonné < 20 pas ;
    argmax < 12 pas ET zéro TP/SL sur le dernier tiers) ;
  - 250k = BLOQUANTE (médiane argmax < 50 pas) ;
  - 500k = lecture finale (aucun stop).

### Correctif 3 — tests T1/T2 (7 nouveaux, 27/27 verts avec l'existant)
T1 : 49/50/575 toujours ouverte ; 576 → MaxDuration ; TP avant 576 → TP ;
SL avant 576 → SL ; mode historique → fusible 50 préservé.
T2 : helper env (thèse=576 / historique=None) ; position porte le plafond.
Ces tests AURAIENT attrapé le bug du 12 nov.

### Replay de preuve point 3 (ckpt 50k, env corrigé, thèse ON) — RÉSULTAT PARTIEL
- 4 000 pas greedy déterministes, processus neuf : 9 clôtures ;
- holding médian **28,0 h** (>> 50 pas = 4,17 h exigés ✓) ; p90 47,92 h ;
- 55,6 % ≥ 24 h ✓ ; répartition : 2 MaxDuration / 4 SL / 3 TP / 0 EXIT ✓ ;
- **MAIS `frac_ge_48h = 0.0`** : les 2 MaxDuration ferment à **47,9167 h
  (575 barres de marché)** au lieu de 48,0 h — le critère littéral du
  patron n'est PAS satisfait ;
- Cause sous investigation (diagnostic off-by-one en cours) : le PM ferme à
  durée-step 576 (log « durée: 576 ») mais l'horodatage de la position
  (`opened_at`) et la barre de clôture sont décalés d'une barre de marché —
  l'ouverture s'exécute au fill (barre suivante, FILLED_AT_NEXT_OPEN)
  alors que le pas compté est celui de la décision ;
- Statut : NE PAS RELANCER le 500k avant résolution — le patron exige
  « preuve MaxDuration à 48,0 h ».

### Off-by-one 47,92 h vs 48,0 h — RÉSOLU (trace + fix, commit worktree `da5fb54`)
- **Trace instrumenté** (monkey-patch `close_position`, replay ckpt 50k) :
  MaxDuration open_step 282 → close 858 ; `opened_at` = 2021-10-07 **11:40**
  = ts(barre 283) = barre de FILL (T+1) ; `ts_arg`/`closed_at` = 10-09 11:35
  = ts(282) + 576 barres exactement. Décomposition (a) confirmée.
- **Lecture** : le PM ferme à exactement 576 pas écoulés (858−282) — le
  pas de décision T est l'ancrage du pas, mais `opened_at` est ancré à la
  barre de fill (T+1, FILLED_AT_NEXT_OPEN). Le contrat plan est
  [decision_open_ts, +576 barres) → la clôture est EXACTEMENT la fin de
  fenêtre contractuelle ; seule la durée MESURÉE du receipt était décalée
  d'une barre (575 barres = 47,9167 h), d'où frac_ge_48h = 0.0.
- **Fix** : `Position.decision_ts` transmis à l'ouverture (env site thèse :
  `decision_timestamp = ts fill − 300 s`, barres 5m uniformes crypto 24/7) ;
  receipt : `duration_seconds` = closed_at − decision_ts, champs
  `duration_anchor` ("decision_open_ts"|"fill") + `filled_at` pour l'audit.
  Le check MaxDuration (pas) reste inchangé — déjà exact à 576.
- **T3** : timeout plein = 48,0 h EXACT (172 800 s). Suite : 8/8 verts,
  non-régression 28/28 (`da5fb54`).

### Replay de preuve point 3 — FINAL (env corrigé + ancre décision) ✓ CRITÈRE SATISFAIT
- Artefact : `/tmp/opencode/greedy_replay_50k_final.json` (+ .err), ckpt
  `models/ppo500k_s1729_v2_final/ppo500k_step_50000.zip`, 4 000 pas greedy
  déterministes, processus neuf, thèse ON ;
- **holding médian 28,08 h** (>> 50 pas = 4,17 h ✓) ; p90 = **48,0 h** ;
- **frac_ge_48h = 0,2222 (2/9) > 0** ✓ — les 2 MaxDuration ferment à
  48,0 h EXACT (log « durée: 576 », ancre decision_open_ts) ;
- 55,6 % ≥ 24 h ; répartition : **2 MaxDuration / 4 SL / 3 TP / 0 EXIT** ✓
  (EXIT volontaire argmax = 0 : la politique déterministe tient tout ce
  que l'env permet) ;
- q4 −0,556 R (n=3) / q1 +0,59 R (n=2) : effectifs minuscules — signal
  exploratoire SEULEMENT, aucune conclusion (règle patron).
- Point 3 du mandat n°8 : SATISFAIT. Relance 500k = décision du patron.

### Re-smoke v3 (instr. n°8 point 4) — 13 nov, EXIT=0, portes vertes
- Répertoire NEUF `models/ppo7k5_s1729_v3_resmoke/`, 7 500 pas, miroir
  smoke #2, bannière `[INSTR8] BANNIÈRE: thesis_48h=True |
  max_hold_effective_steps=576 (48h OK)` ;
- G1 : ENTER 798 / opens 541 / plans 4 997/5 000 ✓ ; G2 : argmax 88 % WAIT
  / 6 % HOLD / 6 % EXIT, sonde 0 erreur ✓ ; G3 : equity 12,24 → 21,39 $ ✓ ;
  G4 : min 12,18 $ ≥ 10,25 $ ; kills 4 == resets 4 ✓ ; G5 ✓ ;
- G6 : accumulation (flag null) — DEUX médianes présentes (échantillonnée
  0,50 h / argmax 0,21→0,25 h à politique quasi aléatoire) ; sonde v3 :
  23 observés / 516 censurés à 7 500 (censure à droite fonctionne) ;
- ent_coef_effective 0,0073 → 0,0047 → 0,002 (décroissance visible) ✓ ;
- s1_obs_non_constant true ✓ ; `max_hold_effective_steps = 576` dans les
  3 lignes JSONL (détecteur de régression) ✓ ;
- holding_frac_ge_48h = 0.0 — NORMAL à 7 500 pas (~540 trades, aucun n'a
  atteint 576 barres : (1−0,03)^576 ≈ 10⁻⁸) ; la preuve 48 h = replay
  (frac 2/9, livrée au patron), pas le smoke ;
- **Défaut trouvé + corrigé** : preuve de reload finale échouée
  (FileNotFoundError `.zip.zip`) — chemin relatif + sous-processus
  `cwd=scripts/training`. Fix : chemins ABSOLUS ckpt + table S1 dans
  `replay_final_in_new_process` (TRAIN et VAL). Re-preuve en iso sur le
  ckpt 7500 (le smoke n'est pas relancé).

### Re-preuve reload en iso (fix 5dca6d5) — EXIT=0 ✓
- `replay_final_in_new_process(ckpt 7500 absolu, s1_train absolu, n=400)` :
  charge OK en processus NEUF (le défaut `.zip.zip` est mort) ;
- intents argmax 7,5 k : HOLD 247 / EXIT 153 / ENTER 0 / WAIT 0 — 2/4
  présents, ATTENDU au stade smoke (argmax ENTER = 0 % à 7,5 k, cf. G2) ;
  le critère « 4 types de décisions » s'applique à la preuve reload du
  500k final ;
- Point 4 du mandat n°8 : SATISFAIT (portes G1–G5 vertes, G6 v3 en
  accumulation, bannière INSTR8, ent_coef décroissant, preuve mécanique
  48 h portée par le replay frac 2/9).
- **Statut : tout le mandat n°8 pré-lancement est exécuté. Relance 500k =
  feu vert patron uniquement.**

## 19. Instruction n°9 — run NEUF 500k sélectif + paper (13 nov)

### Feu vert patron reçu — CHECKLIST PRÉ-LANCEMENT
- [x] n°8 CLOSE (vérification acceptée : trace 172 800 s, tests 28/28, smoke 7500)
- [x] ÉTAPE A demeurera mesurable POST-run : `ev_by_p_tp_quartile` + n par
  quartile déjà en JSONL ; sélectivité operationalisée AVANT lancement :
  - [x] quartiles p_tp de la POPULATION TRAIN gélés À L'INIT env
    (définis avant toute mesure de performance — anti-data-snooping) ;
  - [x] histogramme plans ACTIFS par quartile (dénominateur lift_q4, 1×/pas) ;
  - [x] `_opened_by_quartile_cum` au site d'ouverture (numérateur) ;
  - [x] champs JSONL par éval : `n_entered`, `p_tp_median_entered`,
    `entered_by_quartile` (n + part par fenêtre), `lift_q4`, bornes consignées ;
  - [x] `SELECTIVITY_DEGENERATE` : couvert par G1 (opens=0 & plans>0 → STOP
    existant n°4/5) — pas de double mécanisme, consigné tel quel ;
- [x] Commits : env `99ad0a9`, runner `e1be08f` ; tests 28/28 ;
- [x] Répertoire neuf VIERGE : `models/ppo500k_s1729_v3_thesis48h/` ;
- [x] G5 disque : 12 G libres (garde 2 Go) — 95 % occupé, consigné ;
- [x] Smoke de validation sélectivité 2 500 pas (jetable) — PENDING ;
- [ ] Lancement 500k (commande n°9 §4 telle quelle) + bannière [INSTR8] +
  premières lignes JSONL `max_hold_effective_steps=576` (sinon STOP immédiat) ;
- [ ] Truncateur ré-armé (PID + intervalle consignés) ;
- [ ] Paper (§6) : smoke puis live S1 déterministe, nice −19 — après le run.

### ETA honnête (arithmétique consignée)
7,38 pas/s mesurés (smoke v3) → 500 000 pas ≈ 18,8 h. ETA révisée à 100k sur
le débit réel. 12 h exigerait 11,6 pas/s soutenus — refusé d'amputer.

## 20. STOP du run v3 à 55 000 pas — G2 verrou argmax (13 nov 14:28 UTC)

### Fait (artefact + exit code)
- **EXIT=1 à step 55 000** ; `report_failed.json` : « PORTES VIOLÉES à step
  55000 (G1–G6, instruction n°4): G2: argmax 2 = 99,50 % sur fenêtre
  (n=201) > 99,5 % » — le run a OBEYÉ à sa porte (comme le STOP 100k v2) ;
- ckpt 50 000 : `ppo500k_step_50000.zip` sha `94b5a329…` (vérifié recomputé) ;
- 11 évals JSONL écrites (5 000 → 55 000) ; débit net mesuré 10,52 pas/s
  (wall 87,2 min pour 55k + évals) — ETA 500k aurait été ≈ 15 h ;
- **Limite de preuve consignée** : le truncateur a tronqué le log à
  ~14:01 (tick 30 min) ; les appends post-mv du runner ont été orphelinés
  (inode) → les 27 dernières minutes du log (raise inclus) sont absentes
  du fichier. La preuve du raise = `report_failed.json` (champ error) +
  EXIT=1 dans le log (écrit par le launcher après mort). Le truncateur
  devra cloner→swap le fd ou le run écrire en append-safe à l'avenir.

### Lecture des chiffres (honnête, aucun exploit)
- **Sélectivité : NON démontrée.** lift_q4 série [1,083 → 1,186], moyenne
  1,07 — pas de gradient net ; EV par quartile PLATE et négative
  (55k : q1 −0,057 / q2 −0,060 / q3 −0,053 / q4 −0,062, n≈750-830 par q)
  — q4 PAS meilleur que q1. La thèse sélective n'a pas émergé en 55k
  (11 % du budget).
- **Verrou argmax HOLD** : argmax action 2 (HOLD) 90 → 99 → 100 % de
  40k à 55k (ENTER/WAIT/EXIT argmax ≈ 0). Cohérent avec l'incitation du
  jeu thèse (HOLD gratuit, trades coûtent des frais) — mais c'est un
  verrou TOTAL sur une action : la politique déterministe a cessé
  d'utiliser les 3 autres actions. G2 (porte n°4/5 anti-verrou,
  TOUJOURS active au lancement — le n°9 §5 : « immédiat sur toute porte
  G1–G5 ») a tiré conformément au protocole.
- **Churn d'échantillonnage persiste** : holding médian échantillonné
  0,58-0,67 h ; closes majoritairement AGENT_CLOSE (sorties volontaires
  échantillonnées) — 1295 AGENT_CLOSE / 8 SL / 5 TP dans la fenêtre
  visible du log (50 Mo de queue) ; frac48 = 0. Le cas v2
  (ENTROPY_CHURN : argmax patient, échantillon churn) se répète INVERSE :
  ici argmax HOLD-lock, échantillon qui trade et sort vite.
- Integrity : pv_min jamais sous 12,23 $ (≥ 10,25 $) ; ent_coef 0,0091
  à la mort (décroissance linéaire n'a pas eu le temps d'agir — 55k =
  11 % du run).
- **Paper (§6) : NON construit** — `paper_s1_live.py` n'existe pas, la
  dette due depuis le 10-11 N'EST PAS payée. Constaté tel quel.

### Statut : attente d'arbitrage patron — aucune relance
Questions ouvertes pour l'arbitrage : (1) G2 anti-verrou vs optimum
HOLD-thèse — porte mal calibrée au nouveau jeu ou pathologie réelle ?
(2) lift_q4 ≈ 1,07 = PPO n'utilise pas p_tp pour entrer (au 55k) —
récompenser la sélectivité (conséquence n°9 §3 : pas de shaping) ou
attendre plus de pas ? (3) relance sans G2 / G2 en alerte / autre.

## 21. Diagnostic politique ckpt 50k (mandat patron 16 nov) — zéro entraînement
- **Test 2 TRANCHÉ par le code** (`policy_action_router.py:90+`) : WAIT et
  HOLD = tous deux des no-ops (« aucun side-effect financier ») ; EXIT sans
  position = rejet ; ENTER sans slot/plan = rejet → **HOLD à plat ≡ WAIT**.
  L'argmax 100 % HOLD ne mesure pas le comportement « en marché ».
- **G2 v2 réécrite AVANT tout run** (`d7bcdc3`) : verrou jugé sur la
  DISTRIBUTION ÉCHANTILLONNÉE + entropie normalisée (max(p_i)>0,90 ET
  H_norm<0,30 sur n≥200) — jamais l'argmax seul. Faux positif 55k
  structurellement impossible (argmax 100 % avec max(p)≈0,5 → alerte
  print, pas de stop). Champs JSONL : entropy_norm_sampled,
  p_max_sampled.
- **Truncateur v2** : copytruncate (tronque in place, fd survit) — le
  défaut du 13 nov (27 min de log orphelinées après tail+mv) est corrigé.
- Tests 1/3/4/5/6/7 : script `/tmp/opencode/diag_policy_50k.py` (4000 pas
  sampled + ablations s1_plan_scores zero/fixed_mean/shuffled + 2 replays
  4000 pas sampled/argmax) — en cours.

## 22. Sonde s1 obs + 2e diagnostic (autopsie ckpt 50k) — 16 nov

### Sonde s1_obs (1500 pas, copies anti-alias, seed 1729) — VERDICT
- **Mapping CORRECT** : match obs↔table (searchsorted ts_ns↔barre) =
  **1500/1500** → PAS de défaut d'injection ; la famille des défauts S1
  pré-fix est ÉCARTÉE pour l'obs `s1_plan_scores`.
- **MAIS obs morceau-constante PAR DESIGN** : 1500 pas → **29 lignes
  distinctes** (28 changements ≈ 1 nouveau plan tous les ~54 barres ≈
  4,5 h). La table S1 est indexée par PLAN (decision_open_ts), pas par
  barre : entre deux plans, l'entrée s1 est une constante sans info.
- **Conséquence structurelle** : le réseau ne peut discriminator sur S1
  qu'aux transitions de plan (~29 par épisode). Combiné aux poids S1
  minuscules (T3 diag : KL≈0 ; sensibilité logits ≈ 0,00177/unité, mesurée
  par amplification ×1000 → Δ jusqu'à +1,77), RIEN ne pouvait s'apprendre
  en 50k. Coût informatif : variance s1 intra-plan = 0 par construction.

### Hypothèse B (asymétrie reward) — lue dans le code v3 (16 nov)
- `reward_calculator.calculate()` (True Quant anti-hack) : pnl_net =
  trade_pnl − commission ; **coût d'entrée immédiat** (loss penalty
  −alpha·pnl/scale, alpha=2,0 + cost_penalty 0,001) ; failsafe force
  pnl_net<0 → reward<0. **MAIS** la branche MTM (ADAN_MTM_REWARD=1,
  GAP 3) remplace le crystallized-PnL par
  `mtm_delta_equity + mtm_trade_cost + behavior_penalty +
  cooldown_reentry_penalty + drawdown_penalty` → crédit du PnL latent
  PAR PAS. Le test 7 du diagnostic 1 (ENTER −0,0128 / HOLD −0,0005 /
  EXIT +0,0472) est la mesure empirique de cette structure.
- T7/T6 (diag 1) : avantage = bruit (var expliquée critique −0,397).

### Autopsie 2e diagnostic (mandat) — EN COURS
- Script `/tmp/opencode/autopsy_50k.py` (lecture seule, seed 1729) :
  Pass A 5000 pas PPO échantillonnée → T1 matrice états×probs+chaîne
  routage demandé→routé→exécuté→refus ; T2 matrice reward/valeur/avantage
  TD-1 par catégorie×action + frais par receipts (entry_fee/exit_fee/
  pnl_gross) ; T3 sensibilité S1 étendue (zero/fixed/shuffled/
  high_decile/low_decile, ΔP par action) ; Pass B sweep scripté 6 règles
  S1 (R0 admissible, R1 p_tp≥Q4, R2 p_tp≥p90, R3 net_return_pred≥q75,
  R4 p_tp Q4 & MAE≤méd, R5 p_win≥q75) × 3500 pas, même seed → EV nette
  par règle (test 4, TRAIN-only, frais réels env).

## 23. Autopsie ckpt 50k — résultats Pass A (17 nov)

### T1 — matrice probabilités par état (5000 pas échantillonnés)
- FLAT_plan_S1_low (n=1168) : [WAIT .198, ENTER .260, HOLD .467, EXIT .075]
- FLAT_plan_S1_high (n=282) : [WAIT .201, ENTER .235, HOLD .467, EXIT .098]
  → **anti-sélection au niveau d'état** : P(ENTER) 0,260 (S1 bas) > 0,235
  (S1 haut) ; greedy = HOLD 100 % partout ; l'échantillon trade.
- LONG_plan_valid (n=3550) : EXIT exécuté 84,5 % des demandes ; ENTER en
  position (rejeté, évidemment).
- **LONG_plan_deteriorated : n=0** — le plan ne se détériore JAMAIS sous
  la politique échantillonnée (hold ~7 barres ≪ horizon 48 h).

### Chaîne demandé→routé→exécuté : LE REFUSEUR
- **51 % des ENTER demandés à plat sont REFUSÉS** (Pass A : 48,8 % remplis)
  SANS qu'aucun compteur du routeur ne bouge → refus côté gates exécutives.
- Taxonomie lue dans `_execute_trades` (silencieuse pour le routeur) :
  fee_gate (EV p_min=(1+fee/SL)/(1+RR)×0,85 training), risk_gate (slot),
  cooldown_wait post-SELL (5m=5 pas), cooldown_omega4e (2 pas), daily_limit,
  cooldown_hold_min (SELL < 3 pas), min_notional, hysteresis, pm_rejected.
- Probe dédié (1200 pas scriptés) : cooldown_wait = refus dominant après
  une clôture (12/12 invalid) ; force-trades PHASE 2 DÉSACTIVÉS (autonome).

### T2 — reward / valeur / avantage TD-1 (A = r + γV(s′) − V(s))
- **Contraste mandaté** : FLAT plan S1 high : A(ENTER) = −0,0104 vs
  A(WAIT) = +0,0077 → **A(ENTER)−A(WAIT) = −0,0181** : PPO voit l'entrée
  PIRE que l'attente MÊME sur les plans S1 hauts (frais immédiats,
  crédit différé ; critic V(s) ≈ −3,0 FLAT / −2,4 LONG = drift appris).
- LONG_plan_valid : A(EXIT) = +0,0902 vs A(HOLD) = +0,0042 → sortir
  paraît systématiquement avantageux (crédit MTM rattrapé à la close).
- GLOBAL : ENTER adv −0,0081 (n=1338) / HOLD +0,0062 (n=2366) / EXIT
  +0,0594 (n=353) / WAIT +0,0035 — l'avantage pousse vers l'inaction.

### T3 — sensibilité S1 : VERDICT FINAL (négatif)
- zero / fixed_mean / shuffled / **high_decile / low_decile** : KL = 0
  (p90 ≤ 1e-6), ΔP par action ≈ 0 sur 600 états.
- Câblage vivant mais sensibilité naturelle ≈ 0,0018 logit/unité de s1 ;
  variation inter-plans Δs1 ≈ 0,03-0,05 → Δlogit ≈ 2e-4 : **négligeable**.
- Conclusion : le canal S1 estBranché mais le PPO ckpt 50k ne l'utilise
  PAS à l'échelle naturelle (ni haut ni bas quartile).

### Sonde chronologie (1500 pas scriptés R0, wrapper close_position)
- Séquence vraie : ENTER→fill pas 0 ; TP à pas 14 (+0,85) ; puis
  MaxDuration (fusible 576) à 595 et 1176 ; plan jamais détérioré.
- **BUG PASS B DÉTECTÉ ET CORRIGÉ** : le sweep scripté du 16 nov comptait
  hold_steps SANS reset à la fermeture → après la 1re close, chaque
  entrée héritait d'un compteur ~570 → EXIT parasite ~6 pas après
  l'ouverture → **les 219 trades AGENT_CLOSE et les EV du 1er sweep
  TRAIN sont des ARTEFACTS DE SCRIPT (INVALIDES)**. Sweep VAL du 16 nov
  tué (même bug). Deux sweeps corrigés relancés (train_sweep_fixed +
  val_sweep_r0_r5_fixed, reset hold à chaque close).

## 24. DÉCISION DIRECTRICE — correction MDP avant relance (17 nov)

- **NO-GO 500k sur le code actuel ; JAMAIS de reprise du ckpt 50k**
  (ferme la porte laissée par PHASE 4 du matin) ; poids neufs, seed 1729,
  hyperparamètres inchangés pour isoler l'effet des corrections.
- Ordre imposé : ACTION COHÉRENTE → REWARD COMPTABLE → OBS S1 EXPLOITABLE
  → ÉTAT POSITION ÉVOLUTIF → CRITIC FIABLE → SMOKE → PPO 500K NEUF.
- §1/§2 masque d'état (flat WAIT/ENTER ; position HOLD/EXIT) + chaîne
  sampled→validated→routed→attempted→result, AUCUN refus invisible.
- **§3 révision de mon plan de masque** : cooldowns stratégiques
  (cooldown_wait, omega4e) deviennent OBSERVABLES, PAS des blocages ;
  patience APPRISE par PPO. Blocages durs restants : risk_gate (slot),
  daily_limit, min_notional — explicites dans état + masque.
- §4 audit double comptage MTM latent/réalisé à la close (T2 autopsie :
  A(EXIT)−A(HOLD)=+0,086 suggère un rattrapage — à chiffrer par la
  conservation) ; décomposition par transition + tests comptables
  déterministes (gagnant/perdant/TP/SL/EXIT/48h).
- §6 état évolutif position détenue : MFE/MAE, horizon résiduel,
  évolution qualité plan détenu (extend plan_state fait le matin).
- §8 douze critères d'acceptation AVANT tout 500k (dont n°8 reset compteur
  détention — le bug exact des sweeps du 16 nov, corrigé).
- §9 sweeps TRAIN/VAL : conservés, terminés ; jamais de seuils sur VAL.
- Mandat KL (chef, après-midi) : DORMANT — prérequis A (corrections
  structurelles validées pré-vol) + B (sweeps livrés) ; règle retenue
  seulement si EV>0 à 0,004, ≥100 trades, même signe VAL 2022 ET 2023 ;
  sinon AUCUN KL. Biais β>0 documenté ; PPO final vs règle seule évalué.
- Fait (matin, §23+commit 4a0a0b1 worktree) : obs S1 enrichie opt-in
  (ctx 200/200 distinctes, tests 10/10, non-régression bit-exact).

## 25. §4 COMPTABILITÉ — autopsie + correction (17 nov, commit 43c901f worktree)

- **Test de conservation v1 : ÉCHEC** (corr −0,888, max gap 18,23, Σr +0,82
  vs ΔPV −1,16) → §4 prioritaire.
- **Autopsie par probes** (600 pas, puis 4000 pas, per-step) :
  * `get_portfolio_value() ≡ pm.equity` EXACT (diff max 0,000) ;
  * HOLD pur : corr **+1,000** ; aux ENTRY : r = Δpv (aucun écart) ;
  * **AUCUN double comptage MTM latent/réalisé** : aux AGENT_CLOSE,
    r − Δpv = +0,5 pile (= closure_bonus), PnL réalisé compté 1 fois ;
    fees s'annulent exactement (gross Δ + fees − fees) ;
  * **corr −0,888 = artefact d'UN pas** : t=3406, kill-switch drawdown →
    `economic_reset` restaure l'équité 12,27→20,50 (Δpv factice +8,23)
    + r = −10 (pénalité fixe) → gap −18,229 = le max gap ;
  * **le principal violeur = closure_bonus +0,5/AGENT_CLOSE gagnant** :
    Σ +21,0 sur 4000 pas (42 gagnants) vs ΔPV total −1,17 $ — Σr +1,51
    pendant que l'équité PERD.
- **Correction (commit 43c901f)** : mode `ADAN_REWARD_PURE=1` /
  `reward_shaping.mode="mtm_pure"` → reward = `net_equity_delta` =
  ΔEquity MTM nette EXACTEMENT ; closure_bonus/drawdown/promotion/
  patience/survie restent calculés et journalisés (`shaping_excluded`)
  mais EXCLUS du reward. Décomposition par transition ajoutée aux
  components : gross_mtm_delta, net_equity_delta, realized_pnl_delta,
  entry_fee, exit_fee, shaping_excluded, pure_accounting.
- Smoke 200 pas pur : max |r − Δpv| = 0,000000. Conservation v2 (4000 pas
  PPO échantillonné, kill-switch exclu/compté à part) en cours.
- **Sweeps R0–R5 corrigés livrés mais NON EXPLOITABLES en l'état** :
  TRAIN (in-sample) : R0 +0.265/12t, R1 +0.644/5t, R4 +0.687/5t,
  R5 +0.355/8t, R3 +0.094/10t (méd nég), R2 +0.189/2t — échantillons
  2-12 trades (critère ≥100 inatteignable sur 4000 pas), tp_n=0 PARTOUT.
  VAL 2022-2023 : R1/R2/R4 = 0 demandes (p_tp max aux moments flat+plan
  de la fenêtre échantillonnée = 0,6283 < seuil 0,632) ; R0 4 trades
  EV≈0 ; R3/R5 1 trade négatif. **→ règle du masque : AUCUNE POCHE —
  pas de masque, run sans prior, KL reste DORMANT (résultat rapporté tel
  quel).** MAIS défaut méthodologique détecté : fenêtres différentes par
  règle (plans_seen 13/1677/1101 sur VAL ; curseur/échantillon 4000 pas
  ≈ 14 jours d'un seul chunk) → sweep v2 lockstep (6 envs en parallèle,
  même fenêtre, fenêtre complète) requis avant de trancher
  définitivement.

## 26. CONSERVATION v2 : PASS (17 nov)

- Mode pur `ADAN_REWARD_PURE=1`, 4000 pas PPO échantillonné seed 1729 :
  corr **+1,000** exact ; max |r−Δpv| = **0,000000** ; Σr = ΣΔpv =
  −9,39646 (gap 0,0) ; 0 violation > 1e-6.
- 169 clôtures vérifiées (1 TP, 165 agent_close, 3 SL) : r − Δpv = 0,0
  PARTOUT — la close latent→réalisé ne rapporte plus rien (§4).
- Kill-switch (t=3406, r=−10 + economic_reset) compté à part, documenté.
- **CRITÈRE §4 VALIDÉ : le reward est un mesureur exact de l'équité.**
  Trajectoire ckpt 50k : equity 20,50 → 12,27 avant kill (drawdown
  catastrophique, cohérent avec le diagnostic crit/reward antérieur).

## 27. Contrôles patron 17 nov (après-midi) — faits mesurés

- **Quartiles s1_plan_ctx : PAS DE FUITE** — bornes [0.567977, 0.621893,
  0.631989] = EXACTEMENT p25/p50/p75 de la table TRAIN seule
  (s1_train_s2718, 5565 lignes). « Population » = population TRAIN ;
  TRAIN+VAL donnerait [0.5465, 0.6152, 0.6305] ≠ bornes utilisées.
- **Pas terminal kill-switch rendu EXPLICITE (2cbf13d)** : equity réelle
  mesurée AVANT economic_reset (MTM), consignée info
  (kill_real_equity_pre_reset, kill_open_positions) ; r=−10 identifié
  comme PÉNALITÉ TERMINALE FIXE (shaping risque, PAS Δequity) ;
  conservation v2 exclut ce pas, compté séparément.
- **Versions** : SB3 2.9.0, gymnasium 1.3.0, torch 2.13.0 ; sb3_contrib
  ABSENT — sb3-contrib 2.9.x compatible (exige sb3 ≥ 2.9.0) SANS mise à
  niveau de SB3.
- **Rapport action_space** : mode ACTUEL = discrete4 →
  `MultiDiscrete([4])` — nvec=[4], UNE SEULE tête, UNE décision GLOBALE
  par pas (n_assets=1 : BTCUSDT seul). `make_policy_action_space(n)`
  produirait MultiDiscrete([4]*n) (têtes par actif) mais l'env réel a 1
  actif → entrées simultanées structurellement impossibles. Contrainte
  conjointe restante : max_concurrent=1 (tier Micro) — avec >1 actif
  serait en cause, pas ici. → MaskablePPO standard = choix privilégié
  sans revoir la représentation d'action.

---

## §28 (17 nov, PM) — §3 FINI : cooldowns observables-pur + fee_gate non bloquant + chaîne corrigée

### §3 — cooldowns stratégiques = OBSERVABLES, JAMAIS bloquants (décision patron §24)
Trois sites de blocage retirés dans `_execute_trades` (aucun `continue`, aucune
pénalité, AUCUN incrément de `rejection_reasons` — les compteurs de REFUS ne
comptent plus des refus qui n'existent pas) :
- **cooldown_wait** (ex-WAIT_BLOCK, ~8860) : BUY post-SELL procède ;
  compteur d'observation `cooldown_seen["cooldown_wait"]` + log `[WAIT_OBS]`.
- **cooldown_omega4e** (~8903) : ENTER entre 2 BUY procède ;
  `cooldown_seen["cooldown_omega4e"]` + log `[OMEGA4E_OBS]`.
- **cooldown_hold_min** (chemin SELL, ~8739) : AGENT_CLOSE sous hold_min
  procède (l'ancienne branche `else` exclusive devient inconditionnelle) ;
  `cooldown_seen["cooldown_hold_min"]` + log `[HOLD_MIN_OBS]`.
Patience = APPRISE par PPO via `gates_state` (dims 3/4/5, normalisées).

### fee_gate — NON BLOQUANT (décision patron : pas de masque, pas d'élimination)
- Bloc EV-BASED FEE GATE (~8920) : le `continue` est retiré ; p_min requis
  pour EV>0 reste CALCULÉ et journalisé, le trade procède vers les gates
  DURES restantes (slot / daily_limit / sizing / min_notional).
- Économie du trade fournie à PPO : `self._last_fee_gate_ctx`
  {fees_pct, p_min_required, p_hmm, ev_net, sl_pct, tp_pct} →
  **gates_state étendu 8 → 11 dims** : [8] fees_pct round-trip,
  [9] p_min_required, [10] ev_net = p_hmm − p_min (clip [−1,1]).
  Causal : économie du DERNIER ENTER évalué — jamais une info future.
- Espace obs : `gates_state` Box(11,) (opt-in ADAN_S1_ENRICHED uniquement).

### Chaîne d'action — sémantique `validated` corrigée (§1)
Bug détecté au smoke v1 : `validated` reflétait la Box5 brute APRÈS expansion
(0/−1 observés) au lieu de l'intention. Corrigé : `validated` = intention
sémantique (0..3) capturée AVANT `_maybe_expand_policy_intents` —
**sampled, sauf ENTER-sans-plan → HOLD neutre (2)** (ventilation exécutive
exacte) ; `sampled` = int en discrete4, float brut en legacy_box5.
`box5_to_policy_intent` utilisée en mode legacy.

### Preuves (smoke 400 pas, flags MDP v4)
- 400/400 chaînes finalisées ; **0 incohérence masque/action ; 0 refus** —
  transitions `{(flat,0):244, (flat,1):60, (long,3):59, (long,2):37}`,
  validated ∈ {0..3} à 100 % (0 valeur Box5 brute).
- Cooldowns VUS mais jamais bloquants : wait 53, hold_min 51 (aucune cause
  `cause_*` dans les chaînes — 0 refus invisible restant).
- fee_gate ctx peuplé : fees 0.002, p_min 0.306, p_hmm 0.333, EV net +0.027
  → trade laissé à PPO, aucune élimination.
- Tests : masque 7/7 + comptabilité 6/6 + obs enrichie 10/10 = **23/23**.
- Non-régression flag OFF : **PASS** — clés obs = {1h,4h,5m,context_vector,
  portfolio_state,s1_plan_scores} exactement (bit-exact S1–S16), chaîne
  active sans flags, 60 pas sans crash.

### Avertissement cohérence sweeps v2 (à arbitrer par le patron)
Les sweeps v2 lockstep EN COURS tournent sur le module chargé AVANT §3 →
ils mesurent l'env avec cooldowns ENCORE bloquants et fee_gate bloquant.
Leur usage légitime : décision de SÉLECTIVITÉ du masque (prévalence p_tp
aux moments flat+plan — peu sensible aux cooldowns). En revanche TOUT
comptage de trades (critère ≥100 trades EV>0, mandat KL) devra être
REMESURÉ sur l'env post-§3 (sweep v3 ou pré-vol 30k), sinon le chiffre
ne correspond pas au MDP d'entraînement. Ne PAS mélanger les deux.

### sb3-contrib (étude masque, pas d'intégration)
2.9.0 installé ; SB3 RESTÉ 2.9.0 exact (une première tentative 2.9.2 a
monté SB3 → corrigé). Imports vérifiés : MaskablePPO (top-level),
MaskableEvalCallback = `sb3_contrib.common.maskable.callbacks`,
`get_action_masks(venv)` = `sb3_contrib.common.maskable.utils` (OBLIGATOIRE :
DummyVecEnv ne transmet PAS `action_masks()`). Prototype en cours
(niveau A synthétique + B smoke ADAN).

### Sweep v2 lockstep — DOUBLE TABLEAU TRAIN/VAL (fini, exit 0, 0 traceback)
Fenêtre IDENTIQUE par règle : 25 000 pas lockstep, 0,3 j de données
(ts TRAIN [1633522200e9 → 1633549200e9] = oct 2021 ; ts VAL [1696594200e9
→ 1696621200e9] = oct 2023) ; seuils gélés TRAIN-only
{ptp_q4_edge 0.631989, ptp_p90 0.635697, nrp_q75 −0.056286,
pwin_q75 0.613693, mae_median 0.640364}.
⚠️ Env PRE-§3 (cooldowns + fee_gate ENCORE bloquants pendant ces runs).

| règle | split | plans | dem. | eff. | trades | WR | EV moy | EV méd | PnL net | MDD | cov |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R0_all_admissible | VAL | 250 | 250 | 50 | 49 | 0.531 | **+0.0809** | +0.099 | +3.96 | 0.090 | 1.000 |
| R0_all_admissible | TRAIN | 602 | 602 | 80 | 79 | 0.329 | −0.0895 | −0.367 | −7.07 | 0.481 | 1.000 |
| R1_ptp_q4 | VAL | 18138 | 13 | 4 | 4 | 0.250 | −0.2088 | −0.273 | −0.84 | 0.044 | 0.0007 |
| R1_ptp_q4 | TRAIN | 12236 | 140 | 40 | 39 | 0.410 | −0.0756 | −0.435 | −2.95 | 0.340 | 0.0114 |
| R2_ptp_p90 | VAL | 19323 | 1 | 1 | 1 | 0.000 | −0.5341 | — | −0.53 | 0.027 | 0.0001 |
| R2_ptp_p90 | TRAIN | 18747 | 64 | 22 | 22 | 0.318 | −0.1229 | −0.450 | −2.70 | 0.255 | 0.0034 |
| R3_nrp_q75 | VAL | 13189 | 23 | 19 | 19 | 0.474 | **+0.0949** | −0.002 | +1.80 | 0.083 | 0.0017 |
| R3_nrp_q75 | TRAIN | 7879 | 175 | 56 | 55 | 0.309 | −0.1370 | −0.372 | −7.54 | 0.420 | 0.0222 |
| R4_ptp_q4_mae_ok | VAL | 18138 | 5 | 4 | 4 | 0.500 | −0.2029 | −0.262 | −0.81 | 0.042 | 0.0003 |
| R4_ptp_q4_mae_ok | TRAIN | 14998 | 76 | 30 | 29 | 0.517 | **+0.0045** | +0.030 | +0.13 | 0.233 | 0.0051 |
| R5_pwin_q75 | VAL | 16873 | 8 | 7 | 7 | 0.286 | −0.1646 | −0.084 | −1.15 | 0.071 | 0.0005 |
| R5_pwin_q75 | TRAIN | 9473 | 153 | 48 | 47 | 0.383 | −0.0978 | −0.415 | −4.60 | 0.371 | 0.0162 |

### VERDICT v2 (règle écrite appliquée mécaniquement)
Mandat : règle retenue ssi EV nette > 0 à 0,004 ET ≥ 100 trades ET même
signe sur les deux années. **AUCUNE règle ne qualifie** :
- R4 (la meilleure) : TRAIN EV +0.0045 (marge infime) mais 29 trades (<100)
  et VAL −0.2029 (signe opposé) ;
- R0/R3 positives sur VAL mais négatives sur TRAIN (signes opposés) ;
- R1/R2/R5 négatives partout ou quasi sans trades sur VAL.
→ **PAS de masque de sélectivité** (confirme v1, cette fois sur fenêtres
lockstep équitables et seuils TRAIN gélés). **KL reste DORMANT** ; run
sans prior. Les tableaux v1 ne sont PAS réutilisés.
⚠️ Comptages pre-§3 : blocked_after_demand est massif (ex. R0 TRAIN
522/602 bloqués). Une REMESURE post-§3 est nécessaire si le patron veut
re-tester le critère ≥100 trades sur le MDP réel — mais aucun signe ne
suggère qu'une poche émergerait : aucune règle ne satisfait le mandat.

## §29 (18 nov) — Kelly REJETÉ, croissance géométrique OFFLINE, couverture VAL réparée, sweep v3

### 1. Décisions du patron (18 nov) — ce qui change, ce qui ne change pas
| sujet | décision | statut implementation |
|---|---|---|
| Kelly comme calcul de taille | **REJETÉ** | rien à changer dans le sizing |
| Demi-Kelly / quart-Kelly | **REJETÉ** | idem |
| Coefficient θ (manipulation) | **SUPPRIMÉ** | non défini, non mesurable -> retiré |
| Paliers de capital / risques par palier | **INTANGIBLES** | `ADAN_CAPITAL_TIERS_SIZING` inchangé |
| Perception / jugement (S1) / décision+dimensionnement (PPO+sizing ADAN) / protection (PRM) | **CONSERVÉS** | inchangé |
| Reward `mtm_pure` | **CONSERVÉ** | `ADAN_REWARD_PURE=1` inchangé |
| Croissance logarithmique | **AJOUTÉE en évaluation offline** | `evaluation/growth.py` |
| Remplacement immédiat de la reward par log-equity | **NON** | mtm_pure reste la référence |
| Relance 500k sur la base de cette discussion | **NON** | portes §8 + pré-vol 30k |

Règle de conception retenue : **ADAN dimensionne avec son contrat de risque,
et mesure ensuite sa réussite avec la croissance composée réelle.** Kelly ne
modifie pas le premier terme ; sa théorie ne sert qu'à mesurer le second.

### 2. Croissance géométrique — module + sémantique (commit `0205138` worktree)
`src/adan_trading_bot/evaluation/growth.py` (aucune dépendance env/SB3) :
`growth_metrics(path)`, `trajectory_from_trace(trace)`, `GrowthResult`
(log-croissance total et par pas, moyenne géométrique, rendement cumulé,
drawdown shadow, temps en marché, kills/resets).

- Identité vérifiée : `Σ ln(E_t/E_{t-1}) = ln(S_final / S_0)` (sans reset).
- Cas de contrôle : +50 % puis −50 % → cumul **−25 %**, moyenne géométrique
  **−13,397 %** (pas −25 % : confusion cumul/moyenne corrigée).
- **Shadow equity et resets** : un reset économique restaure l'équité
  initiale — ce n'est PAS une création de richesse. Le reset est un facteur 1
  + rebase (jamais un saut multiplicatif artificiel) ; le kill compte la
  perte RÉELLE mesurée pré-reset. Test dédié : sans le rebase, 80 → 22 serait
  lu comme −72,5 % ; avec rebase, 80 reste 80 et le pas suivant est 22/20,5.
- Le drawdown shadow **traverse** les resets (pas de remise à zéro).
- Tests : **13/13** (`tests/test_growth_metrics.py`), y compris cas
  dégénérés (équité 0/négative → plancher, log jamais +inf ; NaN = pas neutre).

### 3. DÉCOUVERTE — la VAL n'était couverte que sur 87 jours (corrigé)
Symptôme : sweep v2 « 25 000 pas ≈ 0,3 j ». Diagnostic en trois temps :
1. la cadence est bien **1 pas = 1 barre 5m** (mesuré : 600 pas → 2,08 j,
   1 500 pas → 1 500 changements d'horodatage, delta unique 300 s) ;
2. `load_chunk(chunk_idx)` **ignorait `chunk_idx`** (docstring « non
   utilisé ») et renvoyait toujours les DERNIÈRES lignes du fichier ;
3. conséquence : les **8 chunks annoncés étaient le MÊME slice**
   `2023-10-06 08:00 → 2023-12-31 23:55` (24 960 barres), et le sweep
   s'arrêtait à la première troncature. La VAL « 2022-2023 » n'existait pas
   dans les faits.

Correctifs (commit `0205138`) :
- `_slice_chunk_window()` : découpe **chronologique** sur l'horloge MASTER 5m
  `[k·T, (k+1)·T[`, TF supérieurs découpés sur la même fenêtre (+ lookback)
  puis alignement master-clock (ffill causal) ;
- `_calculate_total_chunks()` : calcul sur le **master 5m** (avant : MAX sur
  les TF → 8 chunks fantômes pour 5 fenêtres réelles) ;
- env : `start_chunk_index` explicite = respecté (éval déterministe) ;
  sinon **curseur d'épisode** (round-robin) — avant, chaque reset repartait
  au chunk 0 ;
- `ADAN_CHUNK_LEGACY=1` restaure l'ancien comportement (reproduction).

VÉRIFICATION (loader VAL, 5 chunks) :
| chunk | barres 5m | début | fin |
|---|---|---|---|
| 0 | 49 952 | 2022-01-01 04:00 | 2022-06-23 14:35 |
| 1 | 50 000 | 2022-06-23 14:40 | 2022-12-14 05:15 |
| 2 | 50 000 | 2022-12-14 05:20 | 2023-06-05 21:15 |
| 3 | 50 000 | 2023-06-05 21:20 | 2023-11-26 11:55 |
| 4 | 10 224 | 2023-11-26 12:00 | 2023-12-31 23:55 |
0 chevauchement, index monotone, alignement 5m/1h/4h = même longueur, et
**1h réellement horaire** (239 variations de close sur 240 h).

TRAIN aussi recalculé (même bug, même correctif) : **10 chunks**, 49 952 /
50 000 ×8 / 7 673 barres, **2017-08-20 04:00 → 2021-12-31 23:55**,
0 chevauchement, index monotone, alignement OK.

### 4. Perf — l'observation coûtait 71 % du pas (corrigé, bit-exact)
Profileur (100 pas, chunk VAL 5) : 89 ms/pas dont 63 ms dans
`state_builder.build_observation`, à cause d'un `pd.concat(...).copy()` de la
frame **entière** (50 000 × 21) à chaque pas et par timeframe, pour ne lire
qu'une fenêtre de `window_size` lignes.
- Fix mono-actif : plus de concat/copie ; fenêtre découpée puis copiée
  localement comme avant. **Bit-exact vérifié** : 101 pas, hash SHA-256 de
  toutes les observations + reward + équité + chaîne d'action → **0 différence**.
- Flag d'évaluation `ADAN_EVAL_SKIP_OBS=1` (défaut OFF, jamais en training) :
  obs construite une fois puis zéros de même forme — les sweeps ne lisent pas
  l'obs. Dynamique économique **identique** sous flag (101 pas, 0 différence).
- Débit mesuré : 19 → 25-27 pas/s (fix copie) → **83-95 pas/s** (+flag).
- Tests après changement : masque 7/7, comptabilité 6/6, growth 13/13 = **26/26**.

### 5. Sweep v3 — toute la VAL, couverture mesurée (en cours)
`/tmp/opencode/sweep_v3_full_val.py` :
- itération **chunk par chunk** (`start_chunk_index=k`, `max_chunks_per_episode=1`) ;
- 6 règles en **lockstep**, reset COLLECTIF à toute terminaison (fenêtre
  identique par règle) ;
- seuils **TRAIN-only gelés** (les mêmes que v2, aucun recalcul sur VAL) ;
- **couverture mesurée** : barres 5m réellement visitées vs index du chunk
  par règle (fraction, trous, doublons, bornes inter-chunks) ;
- résultats **incrémentaux** (JSON réécrit après chaque chunk) → un arrêt
  laisse des résultats partiels exploitables et datés.

Statut : lancé en tâche de fond (VAL, 5 chunks, 6 règles) ; ETA ≈ 4-6 h sur
cette machine (load externe 7-8 sur 6 cœurs, daemon non contrôlé). **Aucun
chiffre v3 n'est encore un résultat** : les tableaux v2 restent la seule
mesure disponible, et ils sont explicitement non réutilisables comme preuve
économique (fenêtre 87 j, env pre-§3).

### 6. Ce qui reste bloqué
- Run/relance 500k : **bloqué** jusqu'aux 12 critères §8 + pré-vol 30k.
- Masque de sélectivité : **aucun** (v2) ; KL **dormant**.
- Intégration définitive MaskablePPO : après prototype validé (niveau A
  synthétique + niveau B smoke ADAN).
- Lean 4 (`adan-formal-verification`) : après stabilisation du MDP.

## §30 (18 nov) — Prototype MaskablePPO PASS + 2 bugs réels trouvés par l'instrumentation

### Prototype (étude, aucune intégration) — `/tmp/opencode/proto_maskable_ppo.py`
| niveau | contenu | résultat |
|---|---|---|
| A — env synthétique | train 1 500 pas + éval masquée + 200 pas `predict(action_masks=…)` | **PASS** : sb3 2.9.0, masques `(2,4)`, **0 action hors masque / 200** |
| B — smoke env ADAN | 200 pas réels, masque `(1,4)`, contrat patron | **PASS** : **0 violation**, états observés `{flat_wait_enter:78, flat_wait_only:20, long_hold_exit:102}` |

Le niveau B confirme que le contrat « flat+plan+gates → WAIT/ENTER ;
flat sans plan → WAIT seul ; long → HOLD/EXIT » est bien celui que
`action_masks()` expose, et que `get_action_masks(venv)` (obligatoire :
`DummyVecEnv` ne transmet pas `action_masks()`) fonctionne.

### Bug de protocole trouvé au passage (niveau A)
L'env synthétique ne terminait **jamais** (`done=False`) → `evaluate_policy`
bouclait indéfiniment (le prototype « tournait » 50 min sans produire de
sortie). Corrigé par une **troncature à 64 pas** dans l'env d'étude. Leçon
pour §8 : tout env d'éval doit avoir une borne de pas explicite.

### Bug PRODUIT trouvé au passage (portfolio) — commit `bd24241`
Dump `faulthandler` : `get_equity()` → `_emergency_reset_if_exploded()` →
`get_equity()` → … **~500 niveaux de récursion à chaque lecture d'équité**
(99 102 appels pour 100 pas au profileur). Ne crashait pas : les deux
`except Exception` avalaient le `RecursionError`. Corrigé (lecture de
l'attribut brut `self.equity` dans le contrôle d'explosion) →
**dynamique bit-exacte** (101 pas, 0 différence), tests 26/26.

## §31 (18 nov) — §6 FINI : état de position ÉVOLUTIF (MFE / MAE / horizon restant)

### Ce qui est ajouté (opt-in `ADAN_S1_ENRICHED=1`, défaut OFF)
`plan_state` passe de 5 à **8 dims** (Box mise à jour, flag OFF bit-exact) :
| dim | contenu | formule |
|---|---|---|
| 0..4 | **inchangées** (§5 gelé) | âge/576, ret depuis ancre, R latent, dist SL, dist TP |
| 5 | **MFE** latent en R depuis l'entrée | max(0, max_t((P_t−E)/E / SL)) clipé [0, 5] |
| 6 | **MAE** latent en R depuis l'entrée | min(0, min_t((P_t−E)/E / SL)) clipé [−5, 0] |
| 7 | **horizon restant du plan** | 1 − âge (0 = plan expiré) |

- Fonction pure `plan_state_vector_evolving(...)` (testable sans env) ;
  `plan_state_vector` (5) reste **inchangée** → aucun test §5 réécrit.
- Suivi `env._pos_exc` : mis à jour **barre par barre** sur le prix de clôture
  et l'**entrée réelle** de la position ouverte. Reparti de zéro dès que
  l'ancre change (nouvelle position) ou à la fermeture (flat). Idempotent
  dans une même barre (max/min sur le même prix) → deux appels de
  `_get_observation` dans le même pas ne divergent pas.
- MFE/MAE sont **nuls hors position** (aucune excursion à mesurer) et les
  valeurs non finies sont neutralisées à 0 (jamais de NaN dans l'obs).

### Bug réel trouvé par ce chantier (corrigé)
Le smoke a buté sur : `MFE 1,78 R → 0,00 R` au pas 109 **alors que la
position était toujours ouverte**. Cause : à l'expiration du plan (48 h),
`_s1_enriched_index_ts()` renvoie `i = None` et l'ancien code retournait
`zeros(5)` (puis `zeros(8)`) — les excursions de la position ouverte
disparaissaient. PPO aurait lu « trade jamais gagnant » sur 64 barres d'un
trade à +1,78 R.
Correctif : `plan_valid=False` → dims 0..4 et horizon restent à 0 (contrat
§5 inchangé) **mais MFE/MAE restent renseignés** — ils décrivent la
POSITION, pas la fenêtre du plan. Le suivi n'est plus remis à zéro à
l'expiration.

### Preuves
- `tests/test_s1_enriched_obs.py` : **16/16** (T1–T4 §5 inchangés + T5 §6 :
  préfixe identique, horizon 0..1, clips, NaN/inf → 0, excursions hors
  position nulles, monotonie MFE/MAE, plan échu → excursions conservées).
- Smoke env réel (`/tmp/opencode/probe_s6.py`, VAL chunk 4) : 193 pas dont
  **142 en position**, `plan_state` shape `(8,)` == espace, MFE max
  **1,78 R**, MAE min **−0,058 R**, **64 pas** en position avec plan échu
  et excursions conservées, 0 valeur non finie → **PASS**.
- **Flag OFF bit-exact** : 101 pas, hash SHA-256 obs + reward + équité +
  chaîne d'action → **0 différence**.
- Tests transverses : s1 enrichie + masque + comptabilité + growth =
  **42/42**.

Statut : §6 terminé. Reste §7 (instrumentation critic) puis §8 (12 critères
+ smoke), sweep v3 VAL toujours en cours.

## §32 (18 nov) — §7 : le CRITIC devient MESURABLE (EV + calibration)

Le run 500k doit être précédé d'une mesure de **fiabilité du critic**, pas
seulement de sa loss. Trois défauts qu'une loss qui baisse ne voit pas :
un critic constant (loss → variance des retours), un critic inversé (loss
élevée mais « stable »), un critic calibré en moyenne mais faux en queue.

`src/adan_trading_bot/evaluation/critic_diagnostics.py` (PUR numpy, aucune
dépendance SB3/env) :
| mesure | définition | lecture |
|---|---|---|
| `critic_explained_variance` | 1 − Var(G−V)/Var(G), convention SB3 | 1 = parfait ; 0 = aussi bon que la moyenne ; **< 0 = pire qu'une constante → NO-GO** |
| `bias` | moyenne(ŷ − y) | > 0 = critic optimiste |
| `mae` | moyenne\|ŷ − y\| | erreur absolue |
| `slope` | pente OLS y ~ ŷ | 1 = bonne amplitude ; > 1 = amplitude sous-estimée |
| `pearson` / `spearman` | corrélation linéaire / de rang | rang = robuste aux queues |
| `sign_agreement` | part de signes corrects (hors zéros) | un critic qui dit « gain » sur une perte est disqualifiant |
| `bins` | quantiles de PRÉDICTION, biais par tranche | révèle les défauts localisés (queue haute surestimée) |
| `returns_to_go` | `G_t = r_t + γ·G_{t+1}`, coupé aux `done` | cibles = retours réalisés, PAS rewards bruts |

Câblage entraînement (OFF par défaut, **aucun effet sur un run existant**) :
`--critic-diag-steps N` (0 = off) + `--critic-diag-split val` +
`--critic-diag-bins 10` → à chaque éval, deux rollouts bornés sur un env
DÉDIÉ (jamais l'env d'entraînement) : `coverage_probe` (aléatoire uniforme
sous masque, couverture uniquement) et `critic_diag` (distribution PPO
stochastique conditionnée par le masque, seul échantillon admissible pour C6).
`V(s_t)` est lu AVANT l'action. Le rapport donne `critic_explained_variance`,
intercept, effectifs valides/écartés, dégénérescence, métadonnées, bins et les
autres mesures ; une erreur est conservée dans le JSONL et ne devient pas PASS.

Tests : `tests/test_critic_diagnostics.py` **19/19** (EV parfaite/moyenne/
anti-corrélée/dégénérée ; identité des cibles ; coupure aux frontières ;
bootstrap final ; biais/pente/accord de signe ; bins à effectifs ~égaux et
détection d'une queue surestimée ; NaN/inf écartés ; tailles incohérentes →
ValueError).

## §33 (18 nov) — §8 PRÉ-ENREGISTRÉ : les 12 critères d'acceptation du pré-vol

Règle : **aucun critère n'est interprétable s'il n'a pas de contrôle négatif
qui l'échoue**. Chaque porte est donc rejouée « à rebours » sur un artefact
connu mauvais (colonne D) : une porte qui ne sait pas dire NON ne prouve rien.

| # | critère | PASS (seuil écrit AVANT) | instrument | contrôle négatif (doit ÉCHOUER) |
|---|---|---|---|---|
| C1 | Chaîne d'action cohérente | sur ≥ 400 pas : `sampled→validated→routed→attempted→result` présent à chaque pas, `validated ∈ 0..3`, 0 refus invisible | `info["action_chain"]`, `action_pipeline_counts` | run pre-§3 (`validated` −1/0 brut, 8 860 refus silencieux) |
| C2 | Rejeu déterministe | même seed → même hash de trajectoire (reward+équité+chaîne) sur 400 pas ; process NEUF recharge le ckpt et reproduit les 4 intentions | replay subprocess + SHA-256 | trajectoire d'un run non déterministe (hash instable) |
| C3 | Comptabilité reward | hors kill : \|r − Δequity_net\| ≤ 1e-9 à chaque pas ; Σr = ΣΔpv ; kill = pénalité terminale fixe comptée à part | `ADAN_REWARD_PURE=1` + test conservation | mode shaping pré-§4 (Σr +1,51 vs Δpv −1,17) |
| C4 | Obs S1 exploitable | ≥99 % des barres éligibles associées à la dernière ligne S1 disponible ; causalité `plan_ts ≤ bar_ts` partout ; `plan_state` évolue avec l'âge/prix/excursions même si les scores S1 sont réutilisés | préflight C4 couverture + causalité + état enrichi | association S1 manquante, timestamp futur, ou état enrichi constant |
| C5 | État position évolutif | MFE/MAE monotones PAR position, horizon ∈ [0,1], excursions conservées à l'expiration du plan, remises à 0 à la clôture | `plan_state[5..7]`, smoke §6 | obs 5 dims (MFE/MAE absents) → 0 détection |
| C6 | Critic fiable | `critic_explained_variance` > 0 **ET** \|bias\| < écart-type des retours **ET** pente ∈ [0,5 ; 2] **ET** accord de signe > 0,5 sur le rollout de la politique PPO | `critic_diag` (§32) | critic constant (EVc = 0) et critic inversé (EVc < 0, accord 0) |
| C7 | Masquage conforme | 0 action hors masque sur ≥ 200 pas ; flat+plan+gates → {WAIT, ENTER} ; flat sans plan → {WAIT} ; long → {HOLD, EXIT} ; cooldowns jamais masqués | `action_masks()` + test contrat | masque « long → WAIT/ENTER » (violations comptées) |
| C8 | Compteur de détention | holding médian identique (± 1 pas) entre `_closed_trades_global`, G6 argmax et registre de clôtures ; **compteur remis à zéro à CHAQUE ouverture** (bug des sweeps du 16 nov) | test dédié + drain de trades | compteur non remis à zéro → durées cumulées entre trades |
| C9 | Couverture données | VAL 5 chunks / TRAIN 10 chunks chronologiques, 0 chevauchement, 1 pas = 1 barre 5m ; sweep ≥ 99 % des barres attendues par chunk | sweep v3 `coverage_frac` | ancien loader (8 chunks = le MÊME slice 87 j) → couverture réelle 0,05 |
| C10 | Sélectivité / KL | aucun masque de sélectivité sans mandat (EV > 0,004 ET ≥ 100 trades ET même signe 2022/2023) ; sinon KL **dormant** | rapport v3 | appliquer R4 v2 (29 trades, VAL −0,2029) → doit être refusé |
| C11 | Portes G1–G6 (pré-vol 30k) | G1 ENTER > 0 ; G2 pas de verrou de distribution ; G3 équité mobile ; G4 intégrité ≥ 50 % ; G5 disque ≥ 2 Go ; G6 holding 48 h | `TrainMetrics` (JSONL) | run 55k (HOLD-lock G2) → doit STOP |
| C12 | Croissance géométrique | identité Σln = ln(S_final/S₀) ; resets sans création de richesse ; DD traverse les resets | `evaluation/growth.py` (13/13) | traiter 80 → 20,5 comme −74 % (sans rebase) → échoue |

Ordre d'exécution du pré-vol : C1→C2→C3→C4→C5→C6→C7→C8 (statique/mécanique),
puis C9/C10/C12 (mesures), puis C11 (30k pas). **Le feu du patron reste
requis** : ces critères sont nécessaires, pas suffisants.

## §34 (20 nov) — Diagnostic §7 et préflight réel

### Commits du worktree
- `555eed4` — seuils C4 corrigés : couverture des barres S1 causale (les
  scores réutilisés ne sont pas un défaut), contrôles négatifs C1/C3/C4/C5/
  C7/C8/C12 ; robustesse du critic quasi constant.
- `2a6efde` — sérialisation sans ambiguïté `critic_explained_variance`,
  intercept, observations totales/valides/écartées, cible dégénérée et
  verdict C6 appliquant les seuils gelés.
- `0276778` — contrôles C9/C10/C11 synthétiques, reset manquant détecté en
  C12 et tolérance explicite d'une barre pour C8.
- Tests du worktree : `test_critic_diagnostics.py` +
  `test_preflight_checks.py` **61/61 PASS** (1 warning pandas tiers).

### Probe historique §7 : données manquantes, C6 non statué
Le répertoire `/tmp/opencode` est vide ; aucun `metrics_eval.jsonl` n'a été
retrouvé dans ADAN0, le worktree ni `/home/ubuntu/webapp/MORNINGSTAR`.
Les valeurs rapportées auparavant (500 pas, σ=0 ; 1 000 pas, EV −2,78,
biais +0,068, σG=0,174) sont donc conservées comme **résultats rapportés,
non reproductibles ici** : impossible de vérifier leurs bins, pente,
intercept, effectifs, version MDP ou checkpoint. Le premier est dégénéré
d'après le compte rendu, pas un verdict C6 ; le second reste une alerte, pas
une certification.

Le câblage §7 émet maintenant deux traces distinctes : `coverage_probe`
(masked_random, couverture seulement) et `critic_diag` (distribution PPO
stochastique conditionnée par le masque, seule source du verdict C6). Le
critic est mesuré avant l'action, les cibles tronquées sont bootstrapées,
les générateurs aléatoires du diagnostic sont locaux et reproductibles.
`critic_diag` sérialise EVc, biais (prédiction−retour), pente/intercept,
accord de signe, bins/effectifs, valeurs valides/écartées et métadonnées.
Un smoke synthétique confirme les deux modes et l'exclusion des actions
masquées ; il ne constitue PAS une mesure d'un checkpoint entraîné.

### Préflight réel VAL
Commande : `preflight_gates.py --steps 2000 --split val --seed 1729`, données
S1 absolues `data/s1_scores/s1_val_s2718.npz`
(SHA-256 `3cfcfd7d...`), worktree `0276778`, flags MDP v4 ON et
`ADAN_EVAL_SKIP_OBS=0`. Rapport et journal durables :
`reports/adan_v3/preflight_val.json` et `preflight_val.log`.

| porte | résultat mesuré |
|---|---|
| C1 | PASS — 2 000 chaînes, 0 absente/incohérente, 1 kill explicite, 0 refus invisible |
| C3 | PASS — Σreward = ΣΔequity = −11,569148804630 ; écart 0 |
| C4 | PASS — 1 523/1 523 barres S1 éligibles associées (100 %), causalité 0 violation ; 41/41 groupes de scores réutilisés ont un état enrichi évolutif |
| C5 | PASS — 383 pas en position, aucune violation MFE/MAE/horizon |
| C7 | PASS — 0 action hors masque sur 2 000 |
| C8 | PASS — 180 clôtures, tolérance préenregistrée ±1 barre |
| C12 | PASS — 1 kill + 1 reset ; écart d'identité logarithmique 6,66e−16 |

### Rejeu C2
Deux processus neufs, 400 pas, mêmes seed/données/configuration/commits/
dépendances et manifeste. Les traces canoniques (masques, actions, hashes
d'observations, rewards, équité, chaîne et clôtures) ont le même SHA-256 :
`5d0d31ccbef5aa83b746aa1a0d921c75bb1b03265991fc8867e6d60715adcfd0`,
0 différence. Le contrôle négatif qui altère le masque au pas 1 échoue bien.
Captures, manifestes et verdict sont dans `reports/adan_v3/c2_*.json`.

Statut : portes mécaniques mesurées PASS, mais C6 reste **non mesurable sur
le checkpoint historique** ; C9/C10 attendent le sweep VAL 5/5 et C11 n'a
pas été exécutée. Aucun pré-vol 30k ni PPO 500k n'a été lancé.

### Sweep v3 — runner durable avant mesure
Runner et rapport installés sous `scripts/validation/` ; sorties prévues dans
`reports/adan_v3/` (hors `/tmp`). Le manifeste verrouille commits, données,
configuration, versions Python/dépendances, seed et seuils TRAIN. Les six
règles partagent les mêmes environnements temporels en lockstep ; chaque
chunk est écrit atomiquement, rapporté puis contrôlé avant tout chunk suivant.
Le runner traite la totalité des barres de chaque chunk (exigence minimale
gelée : 99 %). Le rapport accepte les métriques non définies sans trade et ne
publie C9/C10 qu'à 5/5.

Validation pré-lancement : compilation Python OK ; fixture de rapport 0/5
avec métriques nulles et fixture 5/5 avec C9/C10 OK. Aucun chunk n'a encore
été exécuté à cette étape ; pas de verdict sweep.

## §35 (23 nov) — état réel du sweep, M1/M2 (unicité + géométrie), runner corrigé

### Contrôle d'état (6 points, 23 nov)
- Aucun processus `sweep_v3_full_val.py` / `v3_report.py` actif.
- `CHUNK_DONE` : **0** ; `sweep_v3.log` s'arrête à `CHUNK_START 0/5`.
- Agrégat `reports/adan_v3/sweep_v3_val.json` : `completed_chunks=[]`.
- Commits : worktree `0276778` (arbre propre, HEAD détaché), ADAN0 `4747331`.
  Les modifications C9–C12 annoncées sont bien dans `0276778`/`4747331` ;
  l'échec `Not currently on any branch` était un no-op (rien à committer).
- Cause de la mort du run du 20 nov 22:03 : **OOM**, pas un bug de code.
  `_make_envs` construisait **six** envs simultanés (~0,6 Go chacun, mesuré),
  soit ~3,5 Go sur une machine à ~3 Go disponibles ; le 4e chargement tuait le
  processus sans traceback.

### M1 — unicité des plans (horizon 576 barres = 48 h)
`scripts/validation/m1m2_signal_baseline.py` → `reports/adan_v3/signal_baseline.{json,md}`

| split | plans | états | plans/état | espacement médian | κ moyen | κ max | u moyen | N_eff (n·ū) | fenêtres 48 h disjointes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | 45 426 | 5 565 | 8,16 | 280 min | 65,96 | 110 | 0,0152 | **689** | 796 |
| VAL | 23 444 | 2 996 | 7,83 | 175 min | 80,83 | 170 | 0,0124 | **290** | 363 |

Le chevauchement est massif : ~66 plans couvrent chaque barre en TRAIN. Le
nombre effectif d'observations indépendantes est de l'ordre de **700**, pas
45 426 — pour ~339 k paramètres. L'optimisme des scores TRAIN est la
conséquence attendue.

### M2 — baseline géométrique sur TP_FIRST (logistique `sl_pct`, `tp_pct`, fit TRAIN)
| bloc | AUC | IC95 (blocs de jours) |
|---|---:|---|
| VAL 2022 | 0,5771 | [0,5649 ; 0,5892] |
| VAL 2023 | 0,5651 | [0,5454 ; 0,5803] |
| VAL complet | 0,5721 | [0,5618 ; 0,5836] |
| TRAIN in-sample | 0,5680 | [0,5607 ; 0,5750] |

Baselines mécaniques VAL : `AUC(−tp_r) = 0,5726`, `AUC(−sl_pct) = 0,4457`,
`AUC(−tp_pct) = 0,5379`.

**Conséquence directe :** l'AUC System One rapportée (0,57) est au niveau de
la géométrie seule, et une unique variable mécanique (`−tp_r`) fait 0,5726.
Aucun supplément de marché n'est démontré par ces chiffres. L'EV nette reste
négative même dans le meilleur quintile géométrique : −0,184 R (2022),
−0,058 R (2023).

### Corrections du runner avant relance
1. **Exécution séquentielle** des six règles (un env à la fois) au lieu de six
   envs simultanés — même fenêtre de chunk, même seed, même seuils ; seule la
   mémoire change (~0,6 Go au lieu de ~3,5 Go).
2. **Horodatage** : l'index 5m est en `datetime64[us]` (pandas récent) ;
   `asi8` renvoyait des microsecondes alors que `_current_bar_ts_ns()` renvoie
   des nanosecondes. Normalisation `as_unit("ns")`.
3. **Fenêtre couvrable** : l'env démarre après `warmup_steps` (50 barres) ;
   la couverture est calculée sur `[offset, fin]`, sinon 100 % est impossible.
4. **`opens`** : `executed_trades_opened` est un compteur cumulé ; le runner
   prenait la valeur absolue (4 269 « ouvertures » pour 3 ENTER). Delta
   désormais.
5. La couverture n'accepte que les barres de la fenêtre attendue
   (`extra_bars_outside_window` compté séparément).

Débit mesuré après corrections : 65–101 pas/s (R0/R1, chunk 4). Le sweep est
relancé avec ces correctifs ; le manifeste est régénéré (ancien agrégat vide
archivé). Aucun verdict C9/C10 avant 5/5.

### §35 bis — deuxième cause de dégradation : RewardCollector de debug
Le relancement du 23 nov a tourné 6 h 16 sur le chunk 0 **sans le finir** et
avec une RSS montée à **4,28 Go** (au lieu de 0,7 Go au départ). Cause :
`RewardCollector.log_step` écrit un **JSONL par pas** (1,9 Go/heure dans
`logs/rewards/`) *et* conserve chaque dict en mémoire
(`self.step_data[worker_id].append(data)`), non borné.

Mesures : 14 pas/s avec le collecteur, **72,6 pas/s sans** (smoke 3 000 pas,
chunk 0, 0 nouveau JSONL). Le collecteur est de la télémétrie pure : le
désactiver (`REWARD_COLLECTOR_AVAILABLE = False`) ne change ni reward, ni
action, ni comptabilité. Ajout d'un `RULE_PROGRESS` tous les 5 000 pas
(étape, débit, RSS) et `gc.collect()` tous les 20 000 pas.

Nettoyage : suppression des JSONL créés par mes runs (`20261121_*`,
`20261123_*`, 2,1 Go) ; `logs/rewards` passe de 6,7 à 4,6 Go, disque de
3,9 à 6,0 Go libres. Les fichiers antérieurs au 21 nov sont conservés.

Le manifeste du sweep consigne désormais `reward_collector: disabled`.

## §36 (23 nov) — M3 apparié : la géométrie suffit, le marché n'ajoute rien

`scripts/validation/m3_paired_baseline.py` → `reports/adan_v3/paired_baseline.{json,md}`

Protocole gelé : mêmes lignes VAL, cible `Y_TP_FIRST`, fit TRAIN seul,
logistique standardisée C=0,5 ; M0 = (sl_pct, tp_r, tp_pct) ; M1 = 24
features de marché causales (5m/1h/4h) SANS géométrie ; M2 = M0+M1 ;
bootstrap 400 rééchantillonnages par blocs de jours **et** par groupes
d'état (les 8 plans d'un état partagent le même chemin de prix).

| modèle | VAL 2022 | VAL 2023 | VAL complet | log-loss | Brier |
|---|---:|---:|---:|---:|---:|
| M0 géométrie | 0,5779 | 0,5660 | **0,5728** | 0,6854 | 0,2462 |
| M1 marché seul | 0,5417 | 0,4820 | 0,5211 | 0,6978 | 0,2522 |
| M2 géométrie+marché | 0,5789 | 0,5248 | 0,5600 | 0,6910 | 0,2487 |

ΔAUC apparié :
- M2 − M0 = **−0,0128** [−0,0317 ; +0,0052], P(Δ≤0) = 0,900 ;
- M2 − M0 par groupes d'état = **−0,0128** [−0,0257 ; +0,0015], P = 0,955 ;
- M2 − M1 = +0,0389 [+0,0292 ; +0,0496].

EV nette à couverture fixe : **toutes négatives**, y compris top 10 %
(M0 2022 −0,193 R ; 2023 −0,087 R). Ajouter le marché ne fait pas passer
les frais.

Conclusion mesurée : **aucun gain prédictif du marché au-delà de la
géométrie**. Le marché seul est à peine au-dessus du hasard (0,521) et
**sous** le hasard en 2023 (0,482). System One reste une **baseline de
comparaison**, pas un modèle validé.

### Décisions de méthode (patron, 23 nov)
- Terminer le sweep v3 (C9/C10) sans changer d'objectif en cours de route.
- Ne pas lancer les 500k PPO.
- Phase de recherche ensuite, dans cet ordre : Event Trigger (CUSUM /
  structurel) → Plan Generator ancré à un `event_id` → Meta-Modèle de
  qualité (EV nette + LCB) → comparaison Contextual Bandit / SMDP / PPO 5m.
- VAL devient jeu de développement ; TEST reste scellé ; FDR/FDX si
  recherche de poches.
- Sizing ADAN, paliers, risques : intangibles. Kelly rejeté.

Corrections assumées de l'audit : `ent_coef` n'est pas une probabilité
d'action ; avec p(EXIT)=3 %, la durée médiane est 1,9 h (pas 0,6 h) ;
l'atténuation GAE est réelle mais le reward MTM dense n'est pas purement
terminal.

## §37 (23 nov) — Protocole de recherche GELÉ avant tout regard sur VAL

Enregistré **avant** la construction de la nouvelle génération d'événements.
Objet : isoler successivement l'événement, le plan et la décision, au lieu de
réentraîner un classifieur sur la population actuelle. Ce protocole ne
remplace pas le contrat MDP v4 (sweep v3 en cours) : il le suit.

### 37.1 Règles de conduite
- Aucune variante n'est choisie sur un résultat VAL. Les grilles et les
  critères ci-dessous sont figés ; VAL sert au **diagnostic** de la variante
  déjà choisie sur TRAIN.
- Tout choix interne (seuils de déclencheur, hyperparamètres, calibration)
  se fait en **walk-forward dans TRAIN** uniquement.
- TEST reste scellé : une seule évaluation finale, après gel de
  l'architecture. Si TEST est ouvert, il est consommé et ne sert plus.
- Toute recherche de poche (sous-groupe, seuil, paire) est corrigée par
  **Benjamini–Hochberg** au taux 5 % sur l'ensemble des tests déclarés.
- Un résultat négatif est publié tel quel ; pas de « sauvetage » par
  réajustement de seuil sur VAL.

### 37.2 Événements (E) — étape 1
Candidats, tous causaux (calculés sur les barres ≤ t, exécution à l'open t+1) :
- **E0** : événements actuels du `plan_dataset` (référence).
- **E1_down** et **E1_up** : CUSUM sur le log-prix, normalisé par volatilité
  glissante, **séparé par signe** (deux physiques opposées : flush baissier
  → achat bas ; impulsion haussière → momentum). `S_t = max(0, S_{t-1} +
  (r_t − μ)/σ_t)` pour `E1_up`, `S_t = min(0, S_{t-1} + (r_t − μ)/σ_t)` pour
  `E1_down` ; déclenchement quand `|S_t| ≥ h`. Grille : `h ∈ {1,0 ; 1,5 ;
  2,0 ; 2,5}`, `σ` sur `{4h ; 24h}` (8 configurations par signe). Le seuil
  **2 %** de la littérature n'est pas un défaut : il est testé comme les
  autres. Un CUSUM non signé est interdit : il mélangerait les deux.
- **E2** : filtre structurel simple, sans indicateur propriétaire :
  cassure de Donchian(96 barres) confirmée par expansion de volatilité
  (`ATR14/ATR50 ≥ q75` TRAIN) ou par compression préalable
  (`ATR14/ATR50 ≤ q25` TRAIN), une seule règle par variante.

Contraintes de recevabilité, mesurées sur TRAIN en walk-forward :
- densité non dégénérée : médiane ∈ [0,5 ; 20] événements/jour ;
- pas de doublon : un événement par barre au plus, `event_id` unique ;
- recouvrement des fenêtres 48 h déclaré (N_eff recalculé) ;
- aucune fuite : `event_ts` strictement antérieur à la première barre du plan.

Le choix entre E0/E1/E2 ne se fait **pas** sur l'AUC : il se fait sur l'EV
nette hors échantillon obtenue à l'étape 3, à couverture et coûts identiques.

### 37.3 Plans (P) — étape 2
**Résolution de la contradiction §37/§38 (23 nov).** La phase d'identification
utilise **une seule géométrie ATR-bornée par événement**, avec `TP_r` constant
par configuration : `SL = clip(1,5 × ATR_1h, 1,667 %, 3,0 %)`, horizon 576
barres. Avec `TP_r` constant, la géométrie se réduit à `sl_pct` (1-D) et le
raccourci `−tp_r` disparaît par construction. Le plancher 1,667 % vient de
`FEES_R_MAX = 0,30` à 0,5 % RT (`0,005 / 0,30`).

La grille à 12 plans par événement (`SL ∈ {1,0 ; 1,5 ; 2,0 ; 2,5} × ATR`,
`TP_r ∈ {1,5 ; 2,0 ; 3,0}`) n'est **pas** utilisée dans le même jeu
d'entraînement : elle ne revient qu'après démonstration d'un `ΔAUC > 0`
résiduel au-dessus de la baseline 1-D, et reste analysée par `event_id`.

**Correction technique mesurée :** `ATR_5m` est inutilisable comme base de SL.
Sur TRAIN, `1,5 × ATR_5m` a une médiane de **0,40 %** (q95 1,19 %) : tout
serait écrêté au plancher 1,667 %, la géométrie deviendrait constante et
`FEES_R_MAX` serait violé par construction. Le contrat ADAN utilise
`ATR_1h` (`SL_MIN = max(1,2 %, 1,0 × ATR_1h)`,
`SL_MAX = min(3,0 %, 2,5 × ATR_1h)`) : c'est cette référence qui est retenue,
avec `1,5 × ATR_1h` comme multiplicateur.

Libellés : `TP_FIRST`, `SL_FIRST`, `TIMEOUT` + `NET_RETURN` en R, coûts
comptés une seule fois (2 bps/côté dans les prix de fill + seuil de frais
0,004 tel que déjà appliqué). Conventions d'exécution inchangées.

**Unité d'inférence = `event_id`.** Même quand plusieurs géométries sont
évaluées, elles ne sont jamais additionnées : splits purgés, embargo ≥ 576
barres, bootstrap par blocs d'`event_id`. C'est la leçon directe de M1
(`κ = 65,96`, `N_eff = 689`).

### 37.4 Méta-modèle de qualité (Q) — étape 3
- Cible 3 classes + régression du rendement conditionnel au timeout.
- Calibration obligatoire (isotonic ou Platt ajusté sur TRAIN-CV) ; rapport
  log-loss, Brier, courbe de fiabilité par décile.
- EV nette estimée : `EV = p_TP·r_TP − p_SL·1 + p_TO·E[r_TO|TO] − C_R`.
- Décision d'entrée : `ENTER si LCB95(EV) > 0`, LCB par bootstrap de blocs
  d'`event_id` (≥ 400 rééchantillonnages).
- Références obligatoires sur les **mêmes lignes** : M0 géométrie seule,
  S1 actuel, aléatoire apparié à la couverture.
- Critère de succès (les trois, hors échantillon TRAIN walk-forward) :
  1. `ΔAUC(Q − M0)` IC95 excluant 0 **et** Δlog-loss < 0 ;
  2. EV nette sélectionnée > 0 après coûts, à couverture déclarée ;
  3. ≥ 100 trades et même signe d'EV sur deux folds consécutifs.
Si (1) passe mais (2) échoue → aucun avantage économique ; le méta-modèle
n'est pas retenu.

### 37.5 Décision (D) — étape 4
Trois architectures, mêmes événements, mêmes plans, mêmes protections
mécaniques TP/SL vérifiées toutes les 5 minutes :
- **A — Contextual Bandit** : ENTER/WAIT à l'événement, puis exécution
  jusqu'à TP/SL/timeout.
- **B — SMDP / Options** : décision à l'événement, puis HOLD/EXIT aux
  points de contrôle 1 h / 4 h ; récompense cumulée sur la durée de
  l'option et actualisation `γ^τ` (τ = pas écoulés).
- **C — PPO 5m** : action à chaque barre (contrat actuel).

Critère de rétention de PPO : son EV nette hors échantillon doit dépasser
celle de A **et** de B avec LCB > 0. Si A suffit, PPO n'est pas justifié
pour la transaction ; le sizing ADAN et les paliers restent inchangés dans
tous les cas.

### 37.6 Portes et sorties
- Préflight dédié avant tout run long : intégrité des `event_id`, absence
  de fuite, couverture, déterminisme (2 runs, hash), cohérence comptable.
- Sorties durables : `reports/adan_v3/research/*.{json,md}`.
- Aucun run long (500k ou équivalent) sans porte franchie et accord
  explicite.

## §38 (23 nov) — NO-GO définitif sur le pré-vol 30k branché sur s2718

Décision enregistrée pendant le sweep v3, sans le perturber.

**Constat qui clôt le débat pour s2718.** Sur la même population et les mêmes
lignes (M3) : géométrie seule **0,5728**, `−tp_r` seul **0,5726**, S1
rapporté **≈ 0,57** ; marché seul **0,5211** (et **0,4820** en 2023, sous le
hasard) ; ΔAUC(M2−M0) = **−0,0128** [−0,0257 ; +0,0015] par groupes d'état.
EV nette négative partout, y compris au top 10 % (M0 : −0,193 R en 2022,
−0,087 R en 2023).

Conséquence : un pré-vol de 30 000 pas sur le MDP v4 alimenté par s2718
reviendrait à faire apprendre à PPO une table de `−tp_r` dont l'EV est
négative à toute couverture. **Annulé.**

**Portée exacte de la décision.** Elle est close pour *cette* population de
plans et *ce* signal : s2718 n'a pas démontré d'information de marché
au-delà de la géométrie des barrières. Elle ne prouve pas qu'aucun signal de
marché existe sous une autre définition d'événement — c'est précisément
l'objet du chantier suivant.

**Ce que cela change dans §8.** C6 (critic fiable) et C11 (pré-vol 30k) sont
**retirés du chemin critique de s2718** : ils seront redéfinis pour le
nouveau contrat, pas mesurés sur un signal invalidé. C1–C5, C7, C8, C12
restent acquis au dossier v4. C9/C10 restent à publier à 5/5 pour la
traçabilité de l'expérience en cours — le sweep n'est ni interrompu ni
modifié.

**Chantier suivant (après 5/5, lecture seule sur TRAIN/VAL existants).**
Audit de déclencheurs primaires causaux à **barrière unique normalisée ATR**
(tp_r constant ⇒ le raccourci `−tp_r` disparaît par construction) :
- déclencheurs : CUSUM normalisé volatilité (grille §37), expansion de
  volatilité, structure 1h/4h ; espacement minimal pour borner κ ;
- mesures par année (TRAIN, puis VAL 2022 et VAL 2023 **séparément**) :
  N d'événements, N_eff / unicité, taux TP_FIRST, EV brute et **EV nette**
  après coûts, et gain résiduel vs baseline géométrique ;
- seuils calibrés en walk-forward **TRAIN uniquement** ; VAL = diagnostic ;
  TEST scellé ; tests multiples déclarés et corrigés (BH 5 %) ;
- aucun run long, aucun PPO, aucun réentraînement de s2718.

Le mandat détaillé est attendu du patron ; aucun processus lourd ne sera
lancé avant la fin du sweep.

## §38 bis (23 nov) — mandat Brique A/B reçu et outillé, exécution après 5/5

Mandat retenu : `Event Trigger → baseline 1-D → méta-modèle`, en lecture seule
sur les parquets existants, un seul processus léger, après la fin du sweep v3.

**Corrections de protocole appliquées.**
1. Contradiction §37 (12 géométries) / §38 (barrière unique) levée : la phase
   d'identification utilise **une géométrie par événement**, `TP_r` constant
   par configuration (`TP_r ∈ {1,0 ; 1,5}`). La grille à 12 plans n'est pas
   mélangée au même jeu d'entraînement ; elle revient seulement après un
   `ΔAUC > 0` résiduel.
2. CUSUM **séparé par signe** : `E1_down` (flush → achat bas) et `E1_up`
   (impulsion), grilles `h ∈ {1,0 ; 1,5 ; 2,0 ; 2,5}` × `σ ∈ {4h ; 24h}`.
3. Correction technique mesurée avant exécution : `SL = clip(1,5 × ATR_5m,
   1,667 %, 3 %)` est dégénéré (`1,5 × ATR_5m` médian = 0,40 % sur TRAIN →
   100 % écrêté, géométrie constante, `FEES_R_MAX` violé). Le contrat ADAN
   utilise `ATR_1h` ; le multiplicateur retenu est `1,5 × ATR_1h`
   (médiane 1,74 %, 45 % au plancher, donc variation réelle).

**Famille déclarée avant tout résultat** : 38 configurations
(19 déclencheurs × 2 `TP_r`), densité recevable `[0,5 ; 15]` événements/jour
sur TRAIN seul, espacement minimal 48 barres, horizon 576, embargo 576,
BH 5 %, bootstrap par blocs de jours, TEST scellé (`< 2024-01-01`).
`atr_pct` et `bb_width` sont exclus de M1 : ce sont des niveaux de volatilité
dont dépend `SL`, les laisser dans M1 permettrait de reconstruire la géométrie.

**Livrables.** `scripts/validation/event_trigger_audit.py` (pipeline complet,
`--limit-bars` pour le smoke, `--skip-gbdt`) et
`tests/test_event_trigger_audit.py` — **8/8 PASS** (pas de fuite au-delà de
l'horizon, SL plancher/plafond, TP/SL/timeout et ambiguïté SL-first, CUSUM
signé, unicité/N_eff, BH, exclusion des niveaux de volatilité de M1).
Sorties prévues : `reports/adan_event_research/` (mandat long retenu ;
l'ancienne mention `adan_v4_events` est superseded).

Aucune exécution lancée : le sweep v3 (PID 2939054) garde la machine.

## §38 ter (23 nov) — objectif corrigé : TP FIXE +1,5 %, pas 1R ni 1,5R

Le mandat corrige la définition du trade : ADAN choisit **où poser une ligne
d'entrée**, puis le marché a 48 h pour clôturer 1,5 % au-dessus.

    TP_PRICE = ENTRY_PRICE × 1,015          (fixe, en prix)
    SL       = clip(1,5 × ATR_1h, 1,667 %, 3,0 %)   (variable distincte)
    HORIZON  = 576 barres 5m

Conséquence arithmétique : `tp_r = 1,5 % / sl_pct ∈ [0,5 ; 0,9]`. Ce n'est ni
1R ni 1,5R. Le taux de réussite d'équilibre est
`p* = (1 + fee_R) / (1 + tp_r)` avec `fee_R = 0,5 % / sl_pct` :
**68,4 % à SL = 1,667 %**, **77,8 % à SL = 3 %**. D'où l'obligation de
regarder les pertes et le MAE, pas seulement le taux d'atteinte.

**Corrections dans `event_trigger_audit.py`.**
- `label_fixed_tp` : target = entrée × 1,015 ; stop = entrée × (1 − sl).
- Séparation explicite **contact intrabougie** (`TIME_TO_TP`, high ≥ target)
  et **clôture** (`TIME_TO_TP_CLOSE`, close ≥ target) : un high qui touche
  101,50 ne vaut pas une clôture au-dessus.
- Issue exécutable = TP-first si le contact précède le SL ; ambiguïté
  intrabougie → SL-first.
- MAE/MFE **censurés à la sortie effective** ; timeout = close de la barre
  576, avec statistique « timeout clôturé au-dessus de l'entrée ».
- Vue trader : Naïf E0, Naïf exécutable (une position à la fois), sélection
  brute, sélection M2, M2 exécutable, et **échantillon aléatoire de même
  taille** (200 tirages, IC95). Résultats 2022 et 2023 séparés, en % et en $
  sur notionnel 100 $, frais 0,5 % RT et 0,2 % RT.
- Rendu : `naive_vs_selected_overview.png` (capital cumulé + nuage MAE/MFE)
  et `sample_trades_candles.png` (2 naïfs + 3 sélectionnés sur bougies,
  ligne d'entrée, TP, SL, fenêtre 48 h, sortie).
- Famille déclarée réduite à **19 configurations** (le TP n'est plus un axe).

Tests : **14/14 PASS** (`tests/test_event_trigger_audit.py`), dont le rendu
PNG et le tableau Markdown sur données synthétiques.

Aucune exécution lancée : sweep v3 toujours en cours (PID 2939054).

## §39 (23 nov) — endpoint trader r48 : le marché paie la clôture, pas le MFE

Test demandé : « si j'achète ici et je ne touche à rien pendant 48 h, à combien
je vends ? » Ce n'est ni le MFE ni le MAE, c'est un point :

    r48[t] = close[t+576] / close[t] - 1

`scripts/validation/r48_endpoint_val.py` (lecture seule, VAL 2022-2023, entrées
dont la fenêtre 48 h tient entièrement dans VAL ; TEST scellé). Aucune AUC,
aucun IC, aucun bootstrap. 4 tests PASS (`tests/test_r48_endpoint.py`).

**Naïf, 209 648 barres** : P(r48 ≥ +1,5 %) = **26,80 %**, P(≥ 0) = 49,97 %,
moyenne **+0,05 %**, médiane 0,00 %, q25 −1,80 %, q75 +1,68 %.
Après 0,5 % RT : moyenne **−0,45 %**. Tenir 48 h sans stop n'est pas viable.

**Par année** : 2022 moyenne −0,46 %, 2023 +0,57 %. Le point de sortie est
presque entièrement expliqué par la dérive de la période, pas par l'état local.

**Conditions (extrait, VAL complet)** :

| Condition | n | P(+1,5 %) | P(≥0) | Moyenne | Médiane |
|---|---:|---:|---:|---:|---:|
| Naïf | 209 648 | 26,80 % | 49,97 % | +0,05 % | 0,00 % |
| drawdown 24 h < −3 % | 36 044 | 32,61 % | 52,21 % | −0,09 % | +0,14 % |
| range 24 h bas | 42 889 | 28,85 % | 51,53 % | −0,26 % | +0,07 % |
| range 4 h bas ∩ bull | 9 787 | 26,95 % | 49,42 % | +0,16 % | −0,03 % |
| compression ATR 1h/24h < 0,7 | 61 598 | 25,42 % | 50,10 % | +0,14 % | 0,00 % |
| bull (close > MA200 5m) | 103 698 | 26,24 % | 47,91 % | +0,18 % | −0,11 % |
| bear (close < MA200 5m) | 105 950 | 27,34 % | 51,99 % | −0,07 % | +0,10 % |

Deux constats de trader :

1. **Aucune condition ne déplace durablement le point de sortie.** Le seul
   filtre qui monte le taux d'atteinte est `drawdown 24 h < −3 %`
   (+5,8 pts sur VAL, +9,7 pts en 2023), mais il **dégrade la moyenne en 2022**
   (−0,57 % contre −0,46 % naïf) : c'est un rebond de bear market, pas une
   ligne. `range 24 h bas` monte le taux (+2,1 pts) mais baisse la moyenne
   (−0,26 %). La compression ATR baisse le taux (−1,4 pt).
2. **`MA200_5m` n'est pas un régime.** Elle bascule ~12 fois par jour (16 h de
   mémoire) : bull et bear donnent le même 26,4 % en 2023 à la 4e décimale.
   Les vraies poches sont mensuelles (P(+1,5 %) va de 7,9 % en juillet à
   40,2 % en janvier 2023), donc il faudra un régime multi-jours, pas une MA
   de 200 barres 5m.

Rappel d'interprétation : 26,8 % de clôtures ≥ +1,5 % n'est pas comparable aux
45-55 % de « TP +2 % touché » : le MFE ne paie pas, la clôture paie.

Sorties : `reports/adan_event_research/r48_endpoint_val.{json,md}`.

## §39 bis (23 nov) — sweep v3 : frontière de chunk, la boucle infinie corrigée

Symptôme : chunk 0/5, règle R0, `steps=120 000` pour **49 902** barres
attendues, sans jamais terminer.

Cause exacte, confirmée par l'arithmétique : `110 000 = 2 × 49 901 + 10 198`.
`multi_asset_chunked_env.step()` incrémente `step_in_chunk` puis tronque dès
`step_in_chunk >= data_length - 1` : la barre d'indice `data_length - 1`
n'est **jamais** stepée. Or `_make_env` renvoyait `ts[start:]`, qui l'inclut.
La couverture plafonne donc à 49 901/49 902 = 99,998 %, la condition de sortie
`len(visited_timestamps) >= expected_ts.size` est inatteignable, et chaque
`truncated` relance une passe identique. Le garde-fou 100× n'aurait déclenché
qu'au bout de ~36 h, sans écrire de résultat.

Correctif (aucune règle, aucun seuil, aucun contrat modifié) :
- `_expected_window(ts, start, data_length)` renvoie `ts[start:data_length-1]`,
  soit exactement les barres que l'env peut observer ;
- filet de sécurité dans `_run_rule` : si une passe complète n'ajoute plus
  aucun timestamp, on sort avec `left_window` au lieu de réessayer ;
- `RULE_PROGRESS` publie désormais `visited` et `resets`, pour que ce type de
  blocage soit visible au premier coup d'œil.

Tests : `tests/test_sweep_v3_window.py` **4/4 PASS** (dont
`2 × 49 901 + 10 198 = 110 000`, la signature exacte de l'ancien run).
Run relancé sur chunk 0/5, mêmes règles, mêmes seuils.

## §39 ter (23 nov) — sweep v3 : le kill drawdown ne doit pas rejouer le chunk

Deuxième blocage, indépendant de la frontière : au bar 14 384 du chunk 0
(≈ 50 jours après le 1er janvier 2022), l'env rend `terminated` via
`_check_drawdown_termination`. Le seuil est le `max_drawdown_pct` du palier
(2,5 % à 3,75 %) : une règle qui entre partout (R0) le franchit vite. Le
runner réagissait par `env.reset()`, qui **recharge le chunk depuis le début**
→ même chemin, même kill, couverture bloquée à 29 %.

S'y ajoutait `environment.max_steps = 25 000` pour une fenêtre de 49 901
barres : même sans kill, la troncature temporelle aurait ramené au début.

Contrainte du contrat : C12 (`check_growth_identity`) **exige** un marqueur
`reset` immédiatement après chaque `kill`
(`missing_reset_after_kill`). On ne peut donc pas ignorer le kill.

Correctif (le contrat économique n'est pas modifié) :
- `_boundary_decision(is_kill, visited, last_visited)` : un kill **poursuit la
  même fenêtre** — l'env a déjà exécuté son `economic_reset` (nouvelle vie du
  portefeuille) ; on marque `pending_reset` pour C12, sans recharger le chunk ;
- une troncature qui n'est pas un kill, ou une passe sans nouveau timestamp,
  sort avec `left_window` et publie la couverture réelle ;
- `max_steps` est calé sur la longueur de la fenêtre (le sweep parcourt, il
  n'entraîne pas) ;
- chaque kill est tracé (`KILL ... reason=... equity=...`) et compté dans le
  résumé (`kills`), pour que C10 sache combien de vies la règle a consommées.

Tests : `tests/test_sweep_v3_window.py` **7/7 PASS**.

<!-- sweep-v3-chunk-0 -->
### Sweep v3 — CHUNK_DONE 0/5

Couverture : 49901/49901 (100.0000%), 49901 timestamps uniques, 7 revisites, 0 trous 5m ; 2022-01-01T08:10:00+00:00 → 2022-06-23T14:30:00+00:00.

| règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | DD max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0_all_admissible | 1127 | 196 | 256 | 256 | 253 | 0.316 | — | -0.119001 | 7.598992 | 86.5089% |
| R1_ptp_q4 | 1127 | 77 | 107 | 107 | 106 | 0.330 | — | -0.108530 | 3.502901 | 51.8582% |
| R2_ptp_p90 | 1127 | 44 | 47 | 47 | 47 | 0.340 | — | -0.091134 | 1.653062 | 30.6306% |
| R3_nrp_q75 | 1127 | 101 | 105 | 105 | 104 | 0.260 | — | -0.160521 | 2.931994 | 65.6190% |
| R4_ptp_q4_mae_ok | 1127 | 55 | 65 | 65 | 65 | 0.354 | — | -0.083816 | 2.128020 | 32.2097% |
| R5_pwin_q75 | 1127 | 90 | 99 | 99 | 99 | 0.293 | — | -0.123855 | 2.933352 | 52.9345% |

Verdict global : **EN ATTENTE** — exigence 5/5 non atteinte.

<!-- sweep-v3-chunk-1 -->
### Sweep v3 — CHUNK_DONE 1/5

Couverture : 49949/49949 (100.0000%), 49949 timestamps uniques, 1 revisites, 0 trous 5m ; 2022-06-23T18:50:00+00:00 → 2022-12-14T05:10:00+00:00.

| règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | DD max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0_all_admissible | 913 | 149 | 168 | 168 | 167 | 0.365 | — | -0.064957 | 5.229681 | 54.2839% |
| R1_ptp_q4 | 913 | 49 | 51 | 51 | 51 | 0.412 | — | -0.012711 | 1.919116 | 21.6209% |
| R2_ptp_p90 | 913 | 24 | 25 | 25 | 25 | 0.400 | — | -0.070162 | 0.919688 | 16.1851% |
| R3_nrp_q75 | 913 | 72 | 75 | 75 | 75 | 0.387 | — | -0.062654 | 2.339608 | 31.5997% |
| R4_ptp_q4_mae_ok | 913 | 29 | 30 | 30 | 30 | 0.267 | — | -0.119450 | 1.007484 | 23.7049% |
| R5_pwin_q75 | 913 | 63 | 67 | 67 | 67 | 0.358 | — | -0.052690 | 2.277726 | 27.1921% |

Verdict global : **EN ATTENTE** — exigence 5/5 non atteinte.

<!-- sweep-v3-chunk-2 -->
### Sweep v3 — CHUNK_DONE 2/5

Couverture : 49949/49949 (100.0000%), 49949 timestamps uniques, 0 revisites, 16 trous 5m ; 2022-12-14T09:30:00+00:00 → 2023-06-05T21:10:00+00:00.

| règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | DD max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0_all_admissible | 562 | 106 | 120 | 120 | 120 | 0.400 | — | -0.036009 | 4.216911 | 28.1847% |
| R1_ptp_q4 | 562 | 26 | 29 | 29 | 29 | 0.483 | — | 0.059059 | 1.130081 | 11.6535% |
| R2_ptp_p90 | 562 | 14 | 17 | 17 | 17 | 0.529 | — | 0.108872 | 0.676402 | 11.1400% |
| R3_nrp_q75 | 562 | 39 | 42 | 42 | 42 | 0.452 | — | 0.001831 | 1.557609 | 20.2989% |
| R4_ptp_q4_mae_ok | 562 | 18 | 21 | 21 | 21 | 0.524 | — | 0.119585 | 0.838530 | 11.1401% |
| R5_pwin_q75 | 562 | 28 | 33 | 33 | 33 | 0.485 | — | 0.058343 | 1.362001 | 10.5475% |

Verdict global : **EN ATTENTE** — exigence 5/5 non atteinte.

<!-- sweep-v3-chunk-3 -->
### Sweep v3 — CHUNK_DONE 3/5

Couverture : 49949/49949 (100.0000%), 49949 timestamps uniques, 0 revisites, 0 trous 5m ; 2023-06-06T01:30:00+00:00 → 2023-11-26T11:50:00+00:00.

| règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | DD max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0_all_admissible | 287 | 73 | 80 | 80 | 80 | 0.450 | — | 0.002707 | 2.958959 | 25.8758% |
| R1_ptp_q4 | 287 | 4 | 5 | 5 | 5 | 0.800 | — | 0.226361 | 0.194451 | 5.1204% |
| R2_ptp_p90 | 287 | 1 | 1 | 1 | 1 | 1.000 | — | 0.846855 | 0.038745 | 0.6984% |
| R3_nrp_q75 | 287 | 23 | 25 | 25 | 25 | 0.440 | — | -0.001563 | 0.904417 | 12.9569% |
| R4_ptp_q4_mae_ok | 287 | 2 | 3 | 3 | 3 | 0.667 | — | -0.067565 | 0.108959 | 3.6558% |
| R5_pwin_q75 | 287 | 8 | 9 | 9 | 9 | 0.556 | — | 0.105908 | 0.346159 | 7.4736% |

Verdict global : **EN ATTENTE** — exigence 5/5 non atteinte.

<!-- sweep-v3-chunk-4 -->
### Sweep v3 — CHUNK_DONE 4/5

Couverture : 10173/10173 (100.0000%), 10173 timestamps uniques, 0 revisites, 0 trous 5m ; 2023-11-26T16:10:00+00:00 → 2023-12-31T23:50:00+00:00.

| règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | DD max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0_all_admissible | 109 | 21 | 21 | 21 | 21 | 0.476 | — | 0.036069 | 0.814614 | 8.0745% |
| R1_ptp_q4 | 109 | 1 | 1 | 1 | 1 | 0.000 | — | -0.534128 | 0.035977 | 2.6598% |
| R2_ptp_p90 | 109 | 1 | 1 | 1 | 1 | 0.000 | — | -0.534128 | 0.035977 | 2.6598% |
| R3_nrp_q75 | 109 | 7 | 7 | 7 | 7 | 0.286 | — | -0.022425 | 0.261523 | 6.9661% |
| R4_ptp_q4_mae_ok | 109 | 1 | 1 | 1 | 1 | 0.000 | — | -0.534128 | 0.035977 | 2.6598% |
| R5_pwin_q75 | 109 | 2 | 2 | 2 | 2 | 0.000 | — | -0.527169 | 0.071018 | 5.1960% |

Les cinq chunks sont terminés ; la couverture ne certifie pas la chronologie.
Voir la réévaluation du 26 novembre : C9/C10 restent non certifiés faute de
journal par timestamp et en présence de revisites après kill.

---

## Session 2026-11-26 — Audit d'entrée VAL et contrôle post-kill

### Réalisé et vérifié

- Corrigé `scripts/validation/event_trigger_audit.py` : jointure des features
  marché sur les positions de décision, calibration isotone qui préserve les
  prédictions OOF manquantes, séparation 2022/2023 et sortie au prochain open.
- Corrigé le test walk-forward : 8 000 observations produisent quatre plis
  OOF attendus après purge/embargo. `tests/test_event_trigger_audit.py` :
  **17/17 PASS**.
- Exécution VAL complète du runner logistique (`--skip-gbdt`), TRAIN 2017–2021,
  VAL 2022–2023, TEST scellé. Rapport et empreintes d'entrée :
  `reports/adan_event_research/event_trigger_audit.{md,json}` et
  `reports/adan_event_research/manifest.json`.
- Résultat principal : les candidats naïfs E0 atteignent une clôture +1,5 %
  dans 65,35 % des cas en 2022 et 61,00 % en 2023 ; après restriction à une
  position, 68,29 % et 61,18 %. EV nette moyenne sous le contrat de frais
  0,5 % RT : −0,585 % par trade exécutable 2022, −0,274 % en 2023.
  La sélection M2 ne retient **aucun** événement VAL (EV prédite moyenne
  −0,00537 après coûts) ; il n'existe donc pas de contrôle aléatoire même-N
  interprétable. Zéro configuration passe BH (5 %). Résultat diagnostique,
  pas une preuve de rentabilité ni une évaluation complète avec GBDT.
- Le sweep historique a couvert 5/5 fenêtres, mais son agrégat comporte
  **8 revisites** (7 dans chunk 0, 1 dans chunk 1). Inspection du code du
  worktree actif : le kill retourne `terminated=True` avant l'avancement du
  curseur ; le runner rappelait `step()` sur le même timestamp sans `reset()`.
  Le journal ancien ne contient pas les occurrences horodatées ni l'identifiant
  de vie permettant d'en certifier les transitions.
- Le rapport sweep a été rétrogradé : `reports/adan_v3/sweep_v3_report.md`
  affiche maintenant **C9 FAIL / C10 NOT CERTIFIED**. Le runner arrête désormais
  au terminal Gymnasium, exige la confirmation du `economic_reset`, journalise
  les occurrences par timestamp, les revisites et `portfolio_episode_id`.
  Il ne reprend pas la fenêtre après kill tant qu'un reset Gymnasium qui
  préserve explicitement le curseur de marché n'existe pas.
- Tests sweep + audit : **27/27 PASS** ; scripts modifiés compilés.

### Limites et prochaines portes

1. Concevoir et tester un reset Gymnasium post-kill qui commence une nouvelle
   vie financière sans rewind du marché ; vérifier timestamps strictement
   croissants, une décision par barre, `chunk_id` distinct de
   `portfolio_episode_id`, et equity shadow conservée. Le runner actuel s'arrête
   au kill : une nouvelle mesure complète n'est pas encore certifiable.
2. Relancer le sweep avec ce contrat et les traces complètes ; C9 puis C10
   seulement si toutes les occurrences sont vérifiables.
3. Compléter l'audit trader avec un contrôle aléatoire même-N si une sélection
   non vide existe, et publier equity/drawdown d'un portefeuille exécutable
   selon le sizing déjà défini. Le champ historique `capital_end` était une
   somme de PnL sur notionnel fixe, pas une equity simulée ; le rapport n'a
   pas encore de drawdown/equity cumulée réaliste. Le champ est renommé
   `pnl_total_fixed_notional_usd` pour ne pas le confondre avec du capital.
4. Répéter l'évaluation dans l'environnement Python 3.12 supporté, puis avec
   GBDT si la ressource le permet. L'hôte courant est Python 3.14 sans
   `pandas_ta`; le run a contourné l'import global du package pour utiliser
   uniquement l'implémentation canonique d'ATR, sans modifier les données.

**Aucun PPO, TEST, changement de sizing, paper trading ou lancement officiel
n'a été effectué. ADAN n'est pas prêt au lancement : C9/C10 ne sont pas
certifiés et la sélection VAL est vide.**

## Session 2026-11-26 — mesure du trade +1,5 % / 48 h

### Réalisé et vérifié

- Créé `scripts/validation/entry_target_15pct_48h.py`, labeler autonome et
  lecture seule : signal à `close[t]`, entrée à `open[t+1]`, premier close
  au-dessus de +1,5 % sur 576 bougies, contact High distinct, MAE avant cible,
  MFE, endpoint 48 h et sortie au prochain open après confirmation (ou après
  l'horizon si la cible n'est pas atteinte). Aucun stop n'a été ajouté.
- `NAIVE` reprend les **2 996 timestamps E0 du plan** et non toutes les bougies
  5m. Les résultats clos-cible reproduisent exactement l'audit existant :
  2022 **65,35 %** (2 055 signaux), 2023 **61,00 %** (941). Les 16 valeurs
  d'indicateurs ne sont pas utilisées.
- Le parquet contient un gap VAL; les **576 fenêtres 5m** qui le traversent
  sont censurées et ne deviennent pas des échecs. Aucun des timestamps E0 ne
  traverse ce gap.
- La sélection reprend les scores S1 sauvegardés, vérifiés contre les 2 996
  décisions, avec le seuil `ptp_q4=0.631989` gelé TRAIN. Elle contient 354
  signaux. Le contrôle aléatoire utilise le même nombre dans chaque mois,
  200 répétitions, seed 1729.
- Sorties générées : `reports/adan_event_research/entry_target_15pct_48h.json`,
  `.md`, `entry_target_15pct_48h_monthly.png` et
  `entry_target_15pct_48h_path_example.png`. Le rapport compare NAIVE,
  SELECTED, RANDOM_CONTROL, CUSUM down, cassures structurelles 1h/4h et régime
  négatif 7j, avec résultats annuels et mensuels.
- Résultat diagnostique : la sélection S1 a un taux de clôture cible de
  **73,73 %** et une EV nette de **−0,350 %** (0,5 % RT); le contrôle même-N
  donne **68,85 %** en moyenne (IC95 % 64,41–72,60 %) et **−0,527 %** d'EV.
  La sélection est meilleure sur ces mesures VAL, mais son EV reste négative
  après frais. En simulation à une position, son EV est **−0,288 %**. Ces
  années VAL restent des données de développement, non une validation
  indépendante.
- Frais RT de 0,5 % et 0,2 %, plus 2 bps de slippage par fill. Le drawdown
  publié est celui d'un index diagnostique à notionnel fixe de 100 $, pas
  l'equity réelle du compte ADAN ni une modification de son sizing.
- `tests/test_entry_target_15pct_48h.py` : **2/2 PASS**; script compilé et
  exécution complète des rapports réussie.

### À réaliser / limites

- Examiner les tableaux et graphiques avant toute conclusion sur une règle
  d'entrée; ne pas présenter la sélection VAL comme une validation finale.
- Si un drawdown de compte est requis, le calculer uniquement avec le sizing
  ADAN déjà défini et ses règles de capital, plutôt qu'avec l'index fixe de
  référence.
- Aucun entraînement, PPO, pré-vol, sweep_v3, changement de sizing ou accès au
  TEST n'a été effectué pour cette mesure.

## Probe swing macro (BTC 5m, VAL 2022–2023)

- Script : `scripts/validation/swing_macro_probe.py`; tests : `tests/test_swing_macro_probe.py`.
- Comparaison exploratoire de quatre régimes macro, deux déclencheurs et trois géométries, en simulation chronologique avec une seule position, frais RT 0,5 %/0,2 %, slippage, priorité au stop et censure des gaps/fin d'année.
- Les données analysées s'arrêtent au **2023-12-31 23:55**; aucun résultat TEST n'est inclus. Les rapports sont `reports/adan_event_research/swing_macro_probe.{json,md}`.
- Pas de configuration dont l'EV nette à 0,5 % RT soit positive avec un échantillon convaincant sur 2022 et 2023. Le seul couple positif les deux années est `R_CROSS_1D × G3_TRAIL3_14D × BREAKOUT_4H` : EV **+0,141 % sur 2 trades en 2022** et **+0,958 % sur 23 trades en 2023**. Le résultat 2022 est trop petit pour constituer une preuve de rentabilité; les nombreuses EV positives de 2023 ne démontrent pas la robustesse au marché baissier.
- Conclusion : conserver ce couple comme piste à examiner, pas comme stratégie validée. Aucun PPO, entraînement, sweep_v3, changement de sizing ou accès au TEST n'a été effectué.
- Vérification : **5/5 tests PASS**, script compilé et matrice des 48 configurations contrôlée.

## Validation swing G2/G3 sur TRAIN 2018–2021

- Ajout de `scripts/validation/swing_macro_train_2018_2021.py` et de tests ciblés. Le scan Parquet a été filtré jusqu'au **2021-12-31 23:55** (454 217 lignes, warm-up depuis septembre 2017); aucune barre 2022+ n'a été chargée.
- Simulation annuelle complète de **64 cellules** : G2/G3 × quatre régimes macro × deux déclencheurs, une position simultanée, mêmes frais/slippage et même traitement causal des bougies/gaps que le probe précédent. Rapports : `reports/adan_event_research/swing_macro_train_2018_2021.{json,md}`.
- Constat principal : toutes les cellules sont négatives à 0,5 % RT en 2018. En 2019, certaines combinaisons BREAKOUT sont positives; 2020 est mixte; toutes les cellules sont négatives en 2021. Aucun filtre ne démontre une protection robuste des années baissières tout en restant profitable sur les autres années.
- Classifieur G2 PERIODIC, label TARGET avant STOP (timeouts séparés), features causales au signal et CV chronologique purgée avec embargo 10 jours : AUC M2 **0,495 (2019)**, **0,550 (2020)**, **0,578 (2021)** contre baseline géométrie seule M0=0,5. Le fold 2018 n'est pas évaluable en walk-forward faute d'entraînement antérieur. Signal prédictif faible/inconstant, pas une justification pour lancer PPO.
- Vérification : **9/9 tests ciblés PASS**, script compilé, JSON valide, matrice 64-cellules complète, cutoff et embargo vérifiés. Aucun PPO, sweep_v3, changement de sizing ou accès aux données post-2021.

## Session 2026-11-26 — BTC seul, horloge 1h et barrières 5m sous 72h

### Réalisé et vérifié

- Le périmètre de cette phase était BTCUSDT seul; DOGE était reporté à cette date.
  Il est repris dans la section de session suivante. Le parquet PPO TRAIN est
  limité à 2018–2021. TEST (2024+) n'est pas chargé.
- Baseline TRAIN exécutée : EV nette négative chaque année, à 0,5 % RT comme à
  0,2 % RT. Résultats détaillés dans
  `reports/adan_event_research/72h_asym_baseline_btc.{json,md}`.
- Environnement opt-in `ADAN_CLOCK_1H_72H=1` créé :
  `src/adan_trading_bot/environment/clock_1h_72h_env.py`; décisions horaires,
  barrières vérifiées sur les bougies 5m, TP=2R, BE, plafond 72h et reward
  égal à la variation exacte d'equity réalisée. La validation d'observation et
  les masques WAIT/ENTER/HOLD/EXIT sont couverts par des tests.
- Smoke PPO réussi : `check_env` PASS, 10 240 pas effectifs, 1 540 entrées,
  explained variance du critic **0,717**, rechargement du modèle et prédiction
  réussis. Rapport :
  `models/ppo_1h_72h_v1/smoke_10k/smoke_report.json`.
- Le runner d'évaluation VAL
  `scripts/evaluation/eval_ppo_1h_72h.py` compare PPO, politique baseline
  always-enter et HOLD avec la même exécution/sizing. Il borne le scan à
  2022–2023, gère les gaps en préservant l'equity entre segments et rapporte le
  kill-switch. Sa traversal VAL et les resets ont été exercés sans modèle.
- Contrôle préliminaire de la baseline sur VAL (sans données 2024+) :
  2022, 654 trades, EV **−0,656 %** à 0,5 % RT et **−0,357 %** à 0,2 %;
  2023, 352 trades, EV **−0,313 %** et **−0,013 %**. Dans l'environnement
  sized, le kill-switch de −40 % a arrêté la baseline avant la fin de chaque
  année. Ce résultat n'est pas celui du PPO.
- PPO final entraîné sur **200 704 transitions** (200 000 demandées), seed
  1729, explained variance **0,4212**, 5 940 entrées, aucune action masquée;
  `check_env` et reload/prédiction PASS. Rapport :
  `models/ppo_1h_72h_v1/training_report.json`. SHA-256 du modèle :
  `a0340932efeff1cd4e4ffac903f03b6f3c1f6af760f593558b5cfb7e7af08044`;
  normalizer : `282c132e4372a8e3bf59d797a3507972ff1057be7979bab8b6c614da1a519b07`.
- Évaluation déterministe finale, processus neuf, VAL coupé au
  **2023-12-31 23:55**; aucun TEST chargé. Rapport :
  `reports/adan_event_research/ppo_1h_72h_val.json`. Rendements sized :
  2022 PPO **−28,06 %** (77 entrées), baseline **−41,37 %** (kill-switch),
  HOLD **0 %**; 2023 PPO **−0,16 %** (3 entrées), baseline **−41,03 %**
  (kill-switch), HOLD **0 %**. Le PPO bat la baseline mais perd contre HOLD
  les deux années : **il n'est pas promu au paper**. Les deux stratégies
  tradées sont non rentables sous ce protocole; le PPO reste expérimental.
- Paper BTC lancé en lecture seule : PID **310649**, DB
  `reports/paper_live/paper_72h.db`, configuration enregistrée
  `orders_enabled=false`; connexion au flux public BTCUSDT 5m confirmée.
  Premier candle clôturé reçu et enregistré dans SQLite; le warm-up ATR live
  de 14 heures est en cours, sans entrée encore.
- Tests ciblés baseline/environnement/paper : **10/10 PASS**; scripts modifiés
  compilés.

### En cours / à réaliser

1. Laisser tourner le paper BTC en lecture seule, surveiller la progression des
   bougies dans SQLite et le warm-up ATR (14 heures). Il n'y a pas de bascule
   PPO tant qu'il ne bat pas aussi HOLD.
2. Aucun résultat ne démontre une stratégie profitable. Ne pas engager d'ordres
   réels ni ouvrir les données TEST. La suite DOGE locale est consignée dans la
   section suivante et ne télécharge rien.

## Session 2026-11-26 — détail BTC et reprise DOGE locale

### BTC — métriques détaillées et paper identifié

- Baseline TRAIN à notionnel fixe : `reports/adan_event_research/72h_asym_baseline_btc.json`
  inclut maintenant trades, exposition 5m, win/gain/perte, EV net aux deux frais,
  rendement composé diagnostique, Max DD réalisé et motifs de sortie.
- Évaluation BTC VAL aux frais RT 0,5 % et 0,2 %, avec actions, exposition,
  EV/trade, win/gains/pertes, rendement wallet, Max DD réalisé et sorties :
  `reports/adan_event_research/ppo_1h_72h_val.{json,md}`. À 0,2 %, PPO fait
  +6,62 % en 2022 (26 clôtures) et +0,65 % en 2023 (3 clôtures); à 0,5 %, il
  fait −28,06 % (77 clôtures) et −0,16 % (3 clôtures). Les scénarios sont
  rejoués avec les frais correspondants; ils ne constituent pas une promesse de
  rendement. HOLD reste à 0 %.
- Le paper **PID 310649 n'a pas été modifié** : le code et `meta.configuration`
  montrent la baseline ATR déterministe, pas PPO. Au relevé lecture seule,
  SQLite avait 3 candles clôturés, 0 `entry_signal` et 0 trade; ATR live attend
  14 heures. Le flux public est connecté, `orders_enabled=false`.

### DOGE — baseline et smoke

- Fichier local confirmé : `data/processed/DOGEUSDT_binance/DOGEUSDT_5m_featured.parquet`;
  scan sans téléchargement, coupé avant le 2022-01-01 pour TRAIN. Sa première
  barre est le **2019-07-05 12:00** : 2018 n'a aucune couverture, 2019 est
  partiel; aucune performance DOGE ne doit être attribuée à 2018.
- Baseline détaillée générée :
  `reports/adan_event_research/72h_asym_baseline_doge.{json,md}`. EV nette
  0,5 % / 0,2 % : 2019 partiel **−0,544 % / −0,245 %** (325 trades),
  2020 **−0,470 % / −0,171 %** (872), 2021 **−0,587 % / −0,289 %** (2 202).
  Les rendements composés à notionnel fixe tendent vers −100 %; ce n'est pas
  l'equity micro-capital, mais confirme que la règle baseline n'est pas viable.
- Smoke PPO DOGE PASS : 10 240 pas, 1 590 entrées, critic explained variance
  **0,3421**, reload et prédiction réussis. Rapport :
  `models/ppo_1h_72h_doge_v1/smoke_10k/smoke_report.json`.
- PPO DOGE TRAIN terminé : **200 704 transitions** (200 000 demandées), seed
  1729, critic explained variance **0,8603**, 8 365 entrées, aucune action
  masquée; `check_env` et reload/prédiction PASS. Rapport :
  `models/ppo_1h_72h_doge_v1/training_report.json`.
- Évaluation DOGE déterministe finale, processus neuf, VAL coupé au
  2023-12-31 23:55 : `reports/adan_event_research/ppo_1h_72h_doge_val.{json,md}`.
  PPO à 0,5 % RT : 2022 **−40,34 %**, 108 clôtures, kill-switch; 2023
  **+0,29 %**, 3 clôtures. À 0,2 % RT : 2022 **−41,31 %**, 202 clôtures,
  kill-switch; 2023 **+1,65 %**, 4 clôtures. HOLD = 0 % sur les deux ans.
  L'EV fixe-notionnel de la baseline DOGE reste négative en 2022/2023 aux deux
  frais. Échantillon 2023 minuscule; **DOGE n'est pas promu au paper**.
- SHA-256 modèle PPO DOGE :
  `12d9fe79ebb9ee3007322ce126d1c59cf713d9fe9298771ab1df37189c20d190`;
  VecNormalize : `2b24d139885ef1fa3ecc6678c3fdee364a1d945573e9864ec0131fac295b2fc7`.

### Limites / suite

- Le smoke-test de l'évaluateur avec le checkpoint DOGE 10k est seulement un
  contrôle technique, pas un résultat final ni un modèle à promouvoir.
- Garder le paper BTC en lecture seule et surveiller son warm-up; ni PPO BTC
  ni DOGE ne sont validés contre HOLD aux frais contractuels. Aucun ordre réel,
  aucun téléchargement et aucun accès aux données TEST.

## Audit PPO avant 500k — correction de l'observation H4

- Audit lecture seule des observations BTC/DOGE sur TRAIN 2018–2021, VAL 2022
  et VAL 2023 : pas de dérive médiane massive des indicateurs de marché en
  2023. Par exemple, pour BTC les médianes normalisées TRAIN/VAL 2023 restent
  proches de zéro sur les tendances H1/H4/D1; l'ATR H1 2023 est plus bas
  (médiane brute 0,548 % contre 0,958 % en TRAIN), mais demeure dans la plage
  couverte par TRAIN.
- Le contraste d'actions reste net : BTC VAL 2023 = 8 747 WAIT, 3 ENTER, 6
  HOLD, 2 EXIT sur 8 758 décisions (99,87 % WAIT). DOGE VAL 2023 = 8 737 WAIT,
  3 ENTER, 15 HOLD, 3 EXIT (99,76 % WAIT). En 2022, BTC a 77 entrées et DOGE
  108 à 0,5 % RT.
- Les EXIT_PPO BTC 2023 vérifiés se produisent tous à la durée minimale de
  4 heures; DOGE sort à 4–10 heures selon le scénario de frais. Ce n'est pas
  une violation du masque : le contrat existant autorise EXIT après 4 heures.
  Ce minimum est conservé plutôt que modifié sans preuve qu'il s'agit d'un bug.
- Défaut trouvé dans la feature `ret4` : le rendement H4 était calculé après
  répétition de la dernière clôture H4 sur la série 5m. Il tombait donc à zéro
  aux décisions horaires intermédiaires. Le calcul utilise maintenant le
  rendement de la dernière bougie H4 clôturée, propagé causalement jusqu'à la
  clôture H4 suivante. Un test dédié vérifie cette persistance.
- Validation après correction : tests environnement **6/6 PASS**; smoke BTC
  **10 240 pas**, `check_env` PASS, 1 531 entrées, critic explained variance
  **0,4901**, aucun masque invalide, rechargement/prédiction PASS.
- Nouvel entraînement BTC **500 000 pas** lancé avec seed 1729 et checkpoints
  tous les 25 000, dans
  `models/ppo_1h_72h_v2_featurefix_500k/`. Il repart avec un VecNormalize neuf
  et n'écrase pas le checkpoint 200k. Terminé à **501 760 transitions**,
  critic explained variance **0,7166**, 11 573 entrées, aucune action masquée,
  reload PASS; rapport `training_report.json`.
- Évaluation déterministe en processus neuf, uniquement VAL jusqu'au
  2023-12-31 23:55 : `reports/adan_event_research/ppo_1h_72h_v2_featurefix_val.{json,md}`.
  À 0,5 % RT : 2022 **−40,62 %**, 59 entrées, kill-switch; 2023 **+0,21 %**,
  une seule clôture. À 0,2 % RT : 2022 **−40,97 %**, 184 entrées, kill-switch;
  2023 **+0,75 %**, une seule clôture. HOLD reste à 0 %. La correction et les
  500k n'ont donc pas résolu le sous-trading 2023 ni validé la performance;
  modèle non promu au paper.
- SHA-256 modèle : `e427ab486c642e4607d7160bb31aa836ef4d999cda9d422fd62809a2ccf26049`;
  VecNormalize : `69a53be6ad8f3d723f496c8527810154bc5923aeeb9dfb75baf6fec13ebf88da`.
  Paper PID 310649 non touché et toujours actif au dernier contrôle; SQLite
  contient 18 candles, 0 trade et seulement `feed_connected`,
  `process_started`, `atr_warmup`; `orders_enabled=false`. Aucun TEST chargé.
