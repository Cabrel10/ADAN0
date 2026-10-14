# Exécution modèle ADAN0 — 2026-10-14

## Reprise conservatrice
Branche `genspark_ai_developer`. Aucune suppression/reset/changement destructif.
Le smoke supervisé existe : `models/observability_supervised_smoke/{last,best,best_calibrated}.pt`,
4 updates, report_4.json. Les quatre comparaisons au prior VAL sont FALSE : ce
smoke valide l'exécution, pas l'apprentissage utile. Ne pas le refaire.
Probe PPO natif : 32 transitions contrôlées, aucun apprentissage ; le booléen
_last_trade_executed n'est pas une preuve fiable de fill (cash/inventaire ont changé).
Audit Git : 15 changements config, 32 commits environnement ; source conservée.
Trace/API tests : 49 PASS. Build React PASS (bundle 937.86 kB avant correction).
Replay TRAIN inventaire : 36 755 traces, compte exact réconcilié ; VAL 500 ; contrôle
stride 7 : 1 000 traces / équivalence 1 000 / toutes phases 1–12. Aucun job replay/training
encore actif à la reprise. Frontend/backend locaux secondaires, read-only.
État machine : `data/observability/execution_model_state.json`.

## Critère économique PRÉ-ENREGISTRÉ avant le lancement
Aucune consultation de TEST. Les modèles simples sont Ridge(alpha=1, standardisation
fit TRAIN exclusivement) et DecisionTreeRegressor(max_depth=3, min_samples_leaf=50,
seed=1729). Entrées : les 283 features vérifiées transformées par l'encodeur existant,
plus le plan explicite ; aucune colonne outcome en entrée. Target NET_RETURN existante.
Pas de recherche d'hyperparamètres ni de sélection opportuniste sur VAL.
Pour CHAQUE prédicteur, décile supérieur prédit par horizon ; comparer à tout acheter
et 100 sélections aléatoires de même taille, seed 1729. Trois horizons fixes 48/144/288.
PASS seulement si au moins deux horizons ont EV VAL > 0, borne basse IC95 > 0
(bootstrap par blocs temporels d'états, 2 000 réplications) et ≥200 états distincts.
Les insuffisances de support sont FAIL/insuffisant, pas un PASS. La même règle fixe
s'applique au fallback DOGE ; nouveaux horizons/horloges explicités avant son test.

Sensibilité aux coûts préalable : 0.15/0.20/0.30/0.40/0.50% A/R. Recalcul exact
NET_RETURN = (NET_RETURN_orig + fees_rt_orig / SL) − coût / SL, sans toucher aux
colonnes d'origine. Coût d'équilibre en moyenne R = mean(gross_R)/mean(1/SL).
Si coût d'équilibre <0.15% sur TRAIN ou VAL : arrêter l'expansion lourde BTC spot 5m,
passer DOGE 1h/4h. Ne pas contourner un FAIL en modifiant les coûts ou labels.
Les frais restent CONFIGURÉS / fee_verified=false : pas de validation économique réelle.

## Livraison mécanique prioritaire
Charger/rejouer le checkpoint existant dans un processus neuf ; petit apprentissage
contrôlé autorisé avec frais configurés, puis checkpoint rechargeable et métriques.
Entraînement lourd/dataset 500K BTC conditionnels au gate ci-dessus. Un FAIL ne doit
pas faire disparaître le premier modèle mécanique ni entraîner une revendication d'alpha.
Aucun ordre réel, aucun accès aux clés, TEST scellé tant que la sélection n'est pas close.

## Phases à compléter
1. PASS récupération ; 2. PASS contrat minimal déjà testé ; 3. PENDING dataset/gate ;
4. RUNNING livraison mécanique ; 5. PENDING PPO A/B/C ; 6. PENDING inférence/évaluation ;
7. PENDING dossier final et une seule tentative de push (auth précédente échouée).

## Fallback DOGE pré-enregistré (avant génération)
Réutiliser la source Binance DOGE 5m réelle et le builder existant, sans nouveaux
labels. Décisions exclusivement à la clôture civile 1h (minute source 55) ou 4h
(heure source mod4=3, minute55). Ce n'est PAS un changement des unités de l'ATR :
les 283 features restent produites et vérifiées sur le flux 5m causal. L'exécution
hypothétique reste au prochain open5m et les trois horizons restent 48/144/288
barres5m = 4h/12h/24h ; cette définition est enregistrée avant le test.
3 200 décisions par split/cadence (ou toutes si moins), mêmes SL/TP/coûts/seed et
même gate fixé ridge/arbres/IC95/support. Ni TEST ni optimisation sur VAL.
