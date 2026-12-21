# Phase D — sélection par le modèle et test de masquage (2026-10-26)

Checkpoint testé : `models/plan_system_one_v2/cascade_seed1729/best_calibrated.pt`
(SHA-256 `7cef7db2…`, 300 pas, un seul seed). TEST jamais lu, aucun ordre.

## 1. Le modèle choisit-il mieux qu'un tirage aléatoire dans le même état ?

Protocole verrouillé avant lecture de VAL (`data/observability/selection_protocol.json`) :
- espace d'action = plans **TP=1,5 R** uniquement (la grille live 3,5 R est atteinte par ~4 % des états) ;
- score = `expected_net_return_r` du checkpoint ;
- par état, plan choisi = **argmax** du score ;
- seuil primaire = **médiane TRAIN** des argmax par état (−0,0416 R), écrit dans
  `selection_threshold.json` avant le chargement de VAL ;
- contrôle = **200 tirages avec remise** dans les plans du même état ;
- statistique = delta apparié (choisi − moyenne aléatoire), IC95 bootstrap par **jours**,
  2 000 tirages, 2022 et 2023 séparés, frais 0,5 % et 0,2 %.

### Lignes primaires (`gate=train_median`)

| Année | Frais RT | EV choisie | EV aléatoire | Delta | IC95 | États delta>0 | Percentile choisi | Spearman |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 2022 | 0,5 % | −0,1156 | −0,2377 | **+0,1221** | [+0,0842 ; +0,1409] | 67,7 % | 0,612 | 0,324 |
| 2023 | 0,5 % | −0,0790 | −0,1640 | **+0,0850** | [+0,0568 ; +0,0998] | 67,5 % | 0,613 | 0,297 |
| 2022 | 0,2 % | −0,0555 | −0,1160 | **+0,0606** | [+0,0226 ; +0,0795] | 61,0 % | 0,612 | 0,324 |
| 2023 | 0,2 % | −0,0186 | −0,0423 | +0,0237 | [−0,0042 ; +0,0389] | 57,3 % | 0,613 | 0,297 |

**Lecture** : le modèle **classe réellement mieux** que le hasard intra-état. À 0,5 % de frais,
les deux années ont un IC strictement positif. À 0,2 %, 2022 est significatif, 2023 ne l'est pas.
Mais l'**EV absolue reste négative partout** : le modèle réduit la perte, il ne la transforme pas
en gain. Le plan choisi est en moyenne au 61e percentile de son état, avec un Spearman de 0,30 et
un écart à l'oracle de 0,40–0,51 R : il reste beaucoup de marge.

Sensibilité (top décile TRAIN, 366/434 états) : deltas +0,119/+0,088 à 0,5 %, +0,058/+0,027 à 0,2 %.
Même conclusion ; l'IC 2023 à 0,2 % inclut 0.

Fichiers : `data/observability/selection_test.jsonl`, `selection_threshold.json`,
`selection_protocol.json`. Reproductible : `scripts/auto/selection_test.py`.

## 2. Que lit réellement le modèle ? (masquage par fenêtres réelles)

Baseline non calibrée sur les mêmes 50 000 lignes VAL : **NLL outcome 0,487745**, NLL win 0,593515
(identique au rapport du trainer, ce qui valide le chemin d'inférence rapide).
Chaque groupe est remplacé par la **fenêtre réelle** d'un état situé à ≥ 7 jours (médiane 7,02 j).

| Cas | Groupes remplacés | Δ NLL outcome | Δ NLL win |
|---|---|---:|---:|
| `identity` | — | 0 | 0 |
| `foreign_state` | bar+seq+c1h+c4h | +0,00719 | +0,00218 |
| `mask_c1h` | c1h | **−0,00100** | +0,00010 |
| `mask_c4h` | c4h | **−0,00008** | −0,00006 |
| `mask_seq_5m` | seq 5m | **+0,01176** | +0,00227 |
| `mask_bar_5m` | bar 5m | +0,00613 | +0,00040 |
| `mask_1h_4h` | c1h+c4h | **−0,00109** | +0,00005 |
| `mask_5m_block` | bar+seq | +0,00549 | +0,00219 |

**Lecture** : le modèle lit surtout la **séquence 5m** (+0,0118) et la **barre 5m** (+0,0061).
Remplacer c1h et c4h par une fenêtre réelle d'un autre jour **améliore** légèrement la NLL
(−0,0010 et −0,0011) : les timeframes 1h/4h de la cascade FiLM sont **inutilisées**. Ce n'est pas
un modèle hiérarchique de régime ; c'est un modèle 5m avec deux branches mortes.
Conséquence : le gain NLL vient du 5m et du plan, pas d'une lecture 4h/1h. Une formation plus
longue ne corrigera pas cela sans changer la supervision ou la fusion.

Fichiers : `data/observability/masking_test.jsonl`. Reproductible : `scripts/auto/masking_test.py`.

## 3. Décision

- Le NLL plus bas n'est **pas** qu'un artefact : il y a un pouvoir de sélection mesurable.
- Ce pouvoir ne suffit pas à rendre l'EV positive, même à 0,2 % de frais.
- Le test à 1,5 R est le bon ; à 3,5 R l'événement est encore plus rare.
- Avant PPO : entraînement plus long (5 000 pas, 2 seeds, cascade vs plat) et vérification
  des frais. Aucun seuil du scan n'est modifié.

## 4. Run long (détaché)

- Racine : `models/plan_system_one_v2_long` (le checkpoint 300 pas est préservé).
- 5 000 mises à jour, batch 96 → **480 000 présentations** (< 500 000, donc le garde-fou
  `fee_verified=false` n'est pas contourné), seeds 1729 et 2718, cascade puis plat.
- Évaluation/checkpoint tous les 1 000 pas pour survivre à une coupure.
- Commande : `PYTHONPATH=src python scripts/auto/pipeline.py --stages m`.
- Vitesse observée sur l'hôte chargé : ~2–3 s/pas à batch 96, soit ~3–4 h par run.
