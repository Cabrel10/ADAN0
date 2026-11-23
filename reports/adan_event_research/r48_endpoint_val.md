# ADAN — endpoint 48 h (r48), VAL 2022-2023

Généré : 2026-11-23T22:07:05.320170+00:00

`r48[t] = close[t+576] / close[t] - 1` — point de sortie à 48 h, ni MFE ni MAE. Aucune AUC, aucun IC, aucun bootstrap.

Entrées VAL `2022-01-01 00:00:00` → `2024-01-01 00:00:00`, fenêtre 48 h entièrement contenue dans VAL (dernières 576 barres écartées). n < 1000 = « n insuffisant ».

## Naïf — toutes les barres

| n | P(r48 ≥ +1,5 %) | P(r48 ≥ +1,0 %) | P(r48 ≥ +0,5 %) | P(r48 ≥ 0) | Moyenne | Médiane | q25 | q75 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 209648 | 26.80 % | 32.66 % | 40.49 % | 49.97 % | +0.05 % | -0.00 % | -1.80 % | +1.68 % |

## Tableau demandé

| Condition | n | %r48 ≥ +1,5 % | %r48 ≥ 0 | Moyenne r48 | Médiane r48 |
|---|---:|---:|---:|---:|---:|
| Naïf (toutes barres) | 209648 | 26.80 % | 49.97 % | +0.05 % | -0.00 % |
| A_bull | 103698 | 26.24 % | 47.91 % | +0.18 % | -0.11 % |
| B_bear | 105950 | 27.34 % | 51.99 % | -0.07 % | +0.10 % |
| C_range4h_bas | 40814 | 27.51 % | 51.30 % | -0.10 % | +0.06 % |
| D_range4h_haut | 45827 | 27.18 % | 47.87 % | +0.09 % | -0.11 % |
| E_range24h_bas | 42889 | 28.85 % | 51.53 % | -0.26 % | +0.07 % |
| F_range24h_haut | 44583 | 27.09 % | 47.24 % | +0.21 % | -0.17 % |
| G_range4h_bas_bull | 9787 | 26.95 % | 49.42 % | +0.16 % | -0.03 % |
| H_range24h_bas_bull | 553 | n insuffisant | n insuffisant | n insuffisant | n insuffisant |
| I_drawdown24h_m3 | 36044 | 32.61 % | 52.21 % | -0.09 % | +0.14 % |
| J_compression | 61598 | 25.42 % | 50.10 % | +0.14 % | +0.00 % |
| E_range24h_bas_bear | 42336 | 28.98 % | 51.71 % | -0.25 % | +0.08 % |
| G_range4h_bas_bear | 31027 | 27.68 % | 51.90 % | -0.18 % | +0.10 % |
| I_drawdown24h_m3_bull | 3861 | 31.91 % | 51.88 % | +0.12 % | +0.10 % |
| J_compression_bull | 30930 | 24.59 % | 49.15 % | +0.18 % | -0.04 % |

## Par année

| Année | Condition | n | %r48 ≥ +1,5 % | %r48 ≥ 0 | Moyenne | Médiane |
|---|---|---:|---:|---:|---:|---:|
| 2022 | Naïf (toutes barres) | 105120 | 27.22 % | 45.03 % | -0.46 % | -0.34 % |
| 2022 | A_bull | 50285 | 26.10 % | 43.02 % | -0.42 % | -0.43 % |
| 2022 | B_bear | 54835 | 28.24 % | 46.87 % | -0.50 % | -0.24 % |
| 2022 | C_range4h_bas | 21661 | 28.51 % | 46.68 % | -0.57 % | -0.24 % |
| 2022 | D_range4h_haut | 22213 | 27.11 % | 42.66 % | -0.50 % | -0.53 % |
| 2022 | E_range24h_bas | 25736 | 28.70 % | 45.77 % | -0.66 % | -0.35 % |
| 2022 | F_range24h_haut | 22913 | 25.14 % | 40.53 % | -0.51 % | -0.59 % |
| 2022 | G_range4h_bas_bull | 4816 | 27.53 % | 46.62 % | -0.32 % | -0.21 % |
| 2022 | H_range24h_bas_bull | 380 | n insuffisant | n insuffisant | n insuffisant | n insuffisant |
| 2022 | I_drawdown24h_m3 | 26089 | 31.28 % | 45.36 % | -0.57 % | -0.50 % |
| 2022 | J_compression | 25244 | 25.94 % | 42.89 % | -0.47 % | -0.49 % |
| 2022 | E_range24h_bas_bear | 25356 | 28.98 % | 46.10 % | -0.64 % | -0.32 % |
| 2022 | G_range4h_bas_bear | 16845 | 28.79 % | 46.70 % | -0.64 % | -0.26 % |
| 2022 | I_drawdown24h_m3_bull | 3015 | 31.97 % | 46.73 % | -0.25 % | -0.26 % |
| 2022 | J_compression_bull | 12984 | 24.98 % | 42.48 % | -0.47 % | -0.49 % |
| 2023 | Naïf (toutes barres) | 104528 | 26.37 % | 54.94 % | +0.57 % | +0.22 % |
| 2023 | A_bull | 53413 | 26.37 % | 52.51 % | +0.74 % | +0.12 % |
| 2023 | B_bear | 51115 | 26.37 % | 57.48 % | +0.39 % | +0.32 % |
| 2023 | C_range4h_bas | 19153 | 26.37 % | 56.53 % | +0.44 % | +0.28 % |
| 2023 | D_range4h_haut | 23614 | 27.25 % | 52.78 % | +0.65 % | +0.14 % |
| 2023 | E_range24h_bas | 17153 | 29.09 % | 60.18 % | +0.34 % | +0.40 % |
| 2023 | F_range24h_haut | 21670 | 29.15 % | 54.33 % | +0.97 % | +0.24 % |
| 2023 | G_range4h_bas_bull | 4971 | 26.39 % | 52.14 % | +0.63 % | +0.10 % |
| 2023 | H_range24h_bas_bull | 173 | n insuffisant | n insuffisant | n insuffisant | n insuffisant |
| 2023 | I_drawdown24h_m3 | 9955 | 36.08 % | 70.14 % | +1.18 % | +0.77 % |
| 2023 | J_compression | 36354 | 25.07 % | 55.11 % | +0.56 % | +0.21 % |
| 2023 | E_range24h_bas_bear | 16980 | 28.97 % | 60.08 % | +0.33 % | +0.39 % |
| 2023 | G_range4h_bas_bear | 14182 | 26.36 % | 58.07 % | +0.37 % | +0.34 % |
| 2023 | I_drawdown24h_m3_bull | 846 | n insuffisant | n insuffisant | n insuffisant | n insuffisant |
| 2023 | J_compression_bull | 17946 | 24.30 % | 53.98 % | +0.65 % | +0.18 % |

## Définitions

- `MA200` : moyenne mobile 200 barres 5m, `bull` = close > MA200, `bear` = close < MA200.
- `range_pos_4h` / `range_pos_24h` : (close − plus-bas) / (plus-haut − plus-bas) sur 48 / 288 barres.
- `drawdown_24h` : close / plus-haut des closes sur 288 barres − 1.
- `ATR_1h` / `ATR_24h` : moyenne du true range sur 12 / 288 barres 5m (même définition des deux côtés, ratio auto-cohérent).
- Toutes les conditions n'utilisent que l'information ≤ t ; `r48` est la seule quantité future.
