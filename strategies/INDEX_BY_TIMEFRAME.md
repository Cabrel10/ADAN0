# Index par timeframe — stratégies et patterns ADAN

Classes : `OBS_5M/1H/4H/1D` (observable sur la temporalité), `GENERAL` (détecteur mono-TF portable),
`INTER` (exige ≥2 temporalités simultanément, barre HTF close uniquement).

## Stratégies (242) — comptes par classe

| Classe | Nombre |
|---|---|
| OBS_5M | 225 |
| OBS_1H | 239 |
| OBS_4H | 227 |
| OBS_1D | 221 |
| GENERAL | 210 |
| INTER | 26 |

## Stratégies — TF explicites du catalogue (avant portabilité GENERAL)

| TF listée applicable | Nombre |
|---|---|
| 5m | 37 |
| 1h | 182 |
| 4h | 195 |
| 1d | 100 |

## Stratégies INTER_TIMEFRAME (liste exhaustive)

- S003 `1h+4h` — SR Breakout and Retest Flip
- S035 `1h+4h+1d` — EMA 20/50/200 Bull Alignment Pullback
- S073 `5m+1h` — Opening Range Volatility Expansion
- S083 `1h+4h` — Symmetrical Triangle Breakout
- S104 `1h+4h` — Descending Channel Bounce
- S133 `1h+4h` — Stochastic Fast Cross from Oversold in Uptrend
- S145 `1h+4h` — CCI Oversold Trend Pullback
- S180 `4h+1d` — External Liquidity Draw (HTF Target)
- S188 `1h+4h` — SMT Divergence (BTC vs ETH Corr Asset)
- S191 `5m+1h+1d` — Elder Triple Screen (1d bias / 1h wave / 5m trigger)
- S192 `5m+1h+4h` — HTF Bias + LTF SR Trigger
- S193 `5m+1h+4h` — HTF Supply/Demand + LTF CHoCH Entry
- S194 `1h+4h+1d` — Daily Trend, 4H Pullback, 1H Alligator Entry
- S195 `5m+1h` — London Open Range Breakout (LORB)
- S196 `5m+1h` — New York Session Momentum Continuation
- S197 `5m+1h` — Asia Range Fade (Low Volatility Session)
- S198 `1h+4h` — Weekend Low-Volatility Range Fade
- S199 `5m+1h` — Session Open Drive Continuation
- S200 `5m+1h+4h+1d` — Multi-TF EMA Alignment Pullback (All TFs Up)
- S201 `1h+1d` — HTF Fibonacci + LTF Pin Confluence
- S202 `1h+1d` — Higher TF Range, Lower TF Breakout Trade
- S203 `5m+1h` — Time-of-Day Volatility Window Momentum
- S204 `1h+4h+1d` — Weekly Bias / Daily Pullback / Hourly Trigger
- S205 `1h+4h+1d` — Fibonacci Time + Price Confluence MTF
- S206 `4h+1d` — Relative Strength BTC vs Market Proxy Rotation
- S227 `4h+1d` — OI Reset Continuation (Trend Cleanse)

Combos inter : {'1h+4h': 7, '1h+4h+1d': 4, '5m+1h': 6, '4h+1d': 3, '5m+1h+1d': 1, '5m+1h+4h': 2, '5m+1h+4h+1d': 1, '1h+1d': 2}

## Patterns

- Templates mono-TF par temporalité : {'5m': 426, '1h': 900, '4h': 900, '1d': 732} (total 2958)
- Templates inter-TF (niveau HTF + déclencheur LTF) : 168
- Tous les patterns nommés sont des détecteurs mono-TF donc `GENERAL` (portables), déclinés par temporalité dans les templates.

## Observation ADAN (schéma v2, voir schema_annotation.json)
- Bloc par temporalité : `chart_features_5m`, `chart_features_1h`, `chart_features_4h` (+`1d` optionnel) — même primitive causale par TF.
- Bloc général : agreement/agrégats inter-TF des flags mono-TF (combinaison ligne-à-ligne au timestamp de décision).
- Bloc inter : biais HTF, alignment multi-TF, confluence niveau HTF × déclencheur LTF — calculés sur barres closes uniquement.
