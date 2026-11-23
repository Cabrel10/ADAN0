# M1/M2 — unicité des plans et baseline géométrique

Généré : 2026-11-23T14:26:35.241998+00:00

## M1 — chevauchement des labels (horizon 48 h)

| split | plans | états | plans/état | espacement médian | κ moyen | κ max | u moyen | N_eff (n·ū) | N_eff (Σu)²/Σu² | fenêtres 48 h disjointes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | 45426 | 5565 | 8.16 | 280 min | 65.96 | 110 | 0.0152 | 689 | 29229 | 796 |
| VAL | 23444 | 2996 | 7.83 | 175 min | 80.83 | 170 | 0.0124 | 290 | 11791 | 363 |

## M2 — AUC géométrie seule (sl_pct, tp_pct), ajustée sur TRAIN

| bloc | AUC | IC95 (blocs de jours) | n | positifs |
|---|---:|---|---:|---:|
| val_all | 0.5721 | [0.5618; 0.5836] | 23444 | 11986 |
| val_2022 | 0.5771 | [0.5649; 0.5892] | 16628 | 8341 |
| val_2023 | 0.5651 | [0.5454; 0.5803] | 6816 | 3645 |
| train_in_sample | 0.5680 | [0.5607; 0.5750] | 45426 | 24563 |

Baselines mécaniques (VAL, sans modèle) : AUC(−sl_pct) = 0.4457, AUC(−tp_r) = 0.5726, AUC(−tp_pct) = 0.5379.

## EV nette (R) par quintile de score géométrique

| année | moyenne R | top quintile R | P(TP first) top quintile | n top |
|---|---:|---:|---:|---:|
| 2022 | -0.2946 | -0.1844 | 0.6155 | 3326 |
| 2023 | -0.1413 | -0.0578 | 0.6465 | 976 |

Lecture : si l'AUC géométrie ≈ l'AUC S1 rapportée (0,57), alors System One n'ajoute presque rien au-delà de la forme du plan. Aucune conclusion économique n'est tirée ici : le sweep C9/C10 reste nécessaire, mais il doit être lu APRÈS cette référence.
