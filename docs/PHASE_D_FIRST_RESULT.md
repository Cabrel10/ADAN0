# Phase D — premier résultat d'apprentissage réel (2026-10-25)

## Verdict en deux lignes

1. **L'apprentissage supervisé fonctionne** : un run réel de 300 pas termine, avec checkpoint et
   métriques VAL. Sur les **mêmes 50 000 plans VAL**, le modèle bat le prior (NLL 0,486 vs 0,623)
   et le baseline « plan seul » (0,547), soit **−11,1 % de NLL** par rapport au plan seul.
2. **Aucune arête de rentabilité n'est trouvée** : 0/648 cellules TRAIN éligibles passent
   (EV > 0 **et** IC bootstrap par blocs > 0) à 0,5 % comme à 0,2 % de frais. VAL 2022 et 2023 :
   0 cellule passante. **Pas de PPO, pas d'ordre réel.**

---

## 1. Datasets (stride 7, grille TP figée, oracle indépendant)

| Split | États | Plans | Admission | Phases | Oracle |
|---|---:|---:|---:|---:|---|
| TRAIN | 7 772 | 462 753 | 97,15 % | 12 (min 8,18 %) | 1 000 états, **0 divergence** |
| VAL | 5 934 | 359 622 | 98,90 % | 12 (min 8,27 %) | 1 000 états, **0 divergence** |

- `extended_sl_grid=true`, `tp_grid=[1.5, 2.5, 3.5]`, frais de référence 0,5 % RT.
- Le live reste **3,5 R uniquement** via `select_best_plan`; 1,5/2,5 R ne servent qu'à la recherche.
- Reachability TRAIN à 24 h : TP1,5 = 20,17 %, TP2,5 = 8,79 %, TP3,5 = 4,14 %.
  Le rendement moyen net est **négatif partout** à 0,5 % RT.

## 2. Entraînement supervisé (cascade FiLM, seed 1729)

- 300 mises à jour, batch 256, lr 3e-4, 215 397 paramètres, **39 min** sur un hôte à load 30–38.
- Checkpoint : `models/plan_system_one_v2/cascade_seed1729/best_calibrated.pt`
- Rapport : `models/plan_system_one_v2/cascade_seed1729/report_300.json`

### Comparaison sur les **mêmes 50 000 lignes VAL** (`torch.linspace`, comme `evaluate()`)

| Métrique | Prior TRAIN | Plan seul (logistic) | Modèle (calibré) |
|---|---:|---:|---:|
| NLL outcome | 0,6232 | 0,5470 | **0,4861** |
| Brier outcome | — | — | 0,2746 |
| NLL win | — | — | 0,5881 |
| Brier win | — | — | 0,2000 |
| ECE win / TP-first | — | — | 0,0065 / 0,0030 |

- NLL non calibrée : 0,4877 → la calibration (T=0,918 / 0,762) n'explique pas le gain.
- Le baseline « plan seul » complet (359 622 lignes) donne NLL 0,5495 ; sur le sous-échantillon
  apparié il donne 0,5470. Le gain n'est donc pas un artefact d'échantillonnage.
- **Réserves honnêtes** : un seul seed, un seul point d'évaluation (pas de sélection de checkpoint),
  VAL utilisé uniquement pour la température. Le NLL TRAIN (0,6049) est plus élevé que le NLL VAL,
  ce qui suggère un décalage de régime 2017–2021 → 2022–2023, pas une fuite. **TEST reste scellé.**

## 3. Scan phase-conditionné (seuils non assouplis)

Critères : EV > 0, IC95 bootstrap par blocs > 0, ≥ 200 états distincts, 200 permutations,
TRAIN puis VAL 2022 et VAL 2023 séparés, frais 0,5 % et 0,2 %.

| Frais RT | Cellules TRAIN éligibles | Passantes | Meilleur excès | IC95 | p permutation |
|---|---:|---:|---:|---|---:|
| 0,5 % | 648 | **0** | +0,0623 R | [−0,2204 ; +0,0128] | 1,0 |
| 0,2 % | 648 | **0** | +0,0623 R | [−0,0625 ; +0,1708] | 1,0 |

- À 0,5 %, les meilleures cellules ont un **EV absolu négatif** (−0,11 R).
- À 0,2 %, l'EV devient positif mais l'IC inclut 0 : aucune significativité.
- **VAL 2022/2023** : 0 cellule passante. Le fichier primaire `scan_v2.json` conserve le garde-fou
  pré-enregistré `scan_min_plans=500`, qui rend 0 cellule VAL éligible (max 487 et 495 plans/cellule).
  La sensibilité `scan_v2_sensitivity.json` retire **uniquement** ce plancher redondant : 648 cellules
  éligibles en 2022, 558 en 2023, toujours **0 passante**. Le verdict ne dépend donc pas du seuil.
- Le p-value de permutation est plafonné à 1,0 : la null est dominée par la queue lourde de NET_R
  (q95 ≈ 1,10 R), mais le critère primaire est l'IC, pas la p-value.

## 4. Ce qui n'est pas prouvé / blocages

- **Pas de rentabilité** : aucun edge phase-conditionné ne survit aux frais. C'est un résultat
  négatif propre, pas un échec de pipeline.
- **5 runs sur 6 non lancés** (cascade 2718/3141, flat ×3) : l'hôte est saturé (load 30–38 sur
  6 cœurs). Un run prend ~39 min ; la matrice complète coûterait ~4 h.
- **Frais 0,5 % RT non vérifiés** contre le broker (`fee_verified=false`).
- **PPO non lancé** : `stage_p` reste `ready_not_launched`. Aucun ordre réel n'a été émis.

## 5. Reprise

```bash
# scan (déjà fait, idempotent) — réécrit data/observability/scan_v2.json
PYTHONPATH=src python scripts/auto/pipeline.py --stages s

# runs supervisés restants : réduire CONFIG["seeds"] avant de lancer
PYTHONPATH=src python scripts/auto/pipeline.py --stages m
```

Le run `cascade_seed1729` est réutilisé si `report_300.json` existe ; le déplacer pour le rejouer.

## 6. Provenance

- `5a45c34` Phase R (369 features, intégrité 12 shapes stricte)
- `5242d7f` grille SL étendue + flag
- `675e0d9` grille TP figée, ATR caché, builder borné, pipeline
- `8530c8c` fenêtre de graphe partagée trainer/inférence (débloque l'entraînement)

Le rapport du run 1 mentionne `git_commit=675e0d9` : le trainer lisait `HEAD` alors que le patch
de fenêtre de graphe n'était pas encore commité. Le patch utilisé est exactement `8530c8c`.
