# AUDIT INDICATEURS TECHNIQUES — ADAN0
**Date**: 2026-11-03 | **Session**: audit_indicators  
**Cwd**: /home/ubuntu/webapp/MORNINGSTAR/ADAN0

---

## SYNTHÈSE EXÉCUTIVE

| Composant | Status | Détail |
|-----------|--------|--------|
| Parquet (source) | ✅ | 16 indicateurs présents |
| StateBuilder | ✅ | 17 indicateurs extraits (5m/1h/4h) |
| NestedStateBuilder | ❌ | **ZÉRO indicateur** (ATR seulement) |
| Feature Registry | ✅ | 20+ features ATR détectées |
| Pipeline complet | ⚠️ | **FLUX BRISÉ** entre StateBuilder → NestedStateBuilder |

---

## 1. INDICATEURS PARQUET (Source de données brutes)

**Fichier**: `data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet`

**16 colonnes (hors OHLCV)**:
```
1. ema_20_ratio        ✅ Utilisé dans StateBuilder
2. macdh_12_26_9       ✅ Utilisé dans StateBuilder
3. rsi_14              ✅ Utilisé dans StateBuilder
4. adx_14              ✅ Utilisé dans StateBuilder
5. di_delta            ✅ Utilisé dans StateBuilder
6. atr_pct             ✅ Utilisé dans StateBuilder
7. bb_percent_b_20_2   ✅ Utilisé dans StateBuilder
8. obv_slope           ✅ Utilisé dans StateBuilder
9. volume_ratio_20     ✅ Utilisé dans StateBuilder
10. volatility_ratio_14_50 ✅ Utilisé dans StateBuilder
11. fib_ratio          ✅ Utilisé dans StateBuilder
12. price_action       ✅ Utilisé dans StateBuilder
13. vwap_ratio         ✅ Utilisé dans StateBuilder
14. market_structure   ✅ Utilisé dans StateBuilder
15. bb_width_20_2      ✅ Utilisé dans StateBuilder
16. log_return         ✅ Utilisé dans StateBuilder
```

**Référence**: Colonne 17 = `close_ema20_ratio` (dérivée par StateBuilder si absent)

---

## 2. INDICATEURS STATEBUILDER (Étape 1 du pipeline)

**Fichier**: `src/adan_trading_bot/data_processing/state_builder.py:211-218`

**Configuration 5m** (17 features):
```python
"5m": [
    "volume",                    # Absolue
    "ema_20_ratio",              # Ratio normalisé EMA20/close
    "macdh_12_26_9",             # MACD Histogram
    "rsi_14",                    # RSI 14
    "adx_14",                    # ADX 14
    "di_delta",                  # DI+ - DI-
    "atr_pct",                   # ATR en %
    "bb_percent_b_20_2",         # Bollinger Bands %B
    "obv_slope",                 # OBV slope
    "volume_ratio_20",           # Volume ratio vs SMA20
    "volatility_ratio_14_50",    # Volatility ratio
    "fib_ratio",                 # Fibonacci ratio
    "price_action",              # Price action feature
    "vwap_ratio",                # VWAP ratio
    "market_structure",          # Market structure
    "bb_width_20_2",             # Bollinger Bands width
    "log_return",                # Log return
    "close_ema20_ratio",         # Close to EMA20 ratio
]
```

**Identique pour 1h et 4h** (avec paramètres ajustés: EMA50/100, MACD 21-42/26-52, RSI 21/28)

✅ **Status**: **EXTRACTEURS FONCTIONNELS**  
StateBuilder charge le parquet et expose ces 17 indicateurs par timeframe.

---

## 3. INDICATEURS NESTEDSTATEBUILDER (Étape 2 du pipeline)

**Fichier**: `src/adan_trading_bot/data/nested_state_builder.py`

**Recherche de patterns**:
```bash
grep -n 'rsi_14|macdh|atr_pct|ema_20_ratio|adx_14' nested_state_builder.py
# Résultat: NO MATCHES
```

**Colonnes extraites par NestedStateBuilder**:
```
1. ✅ OHLCV brutes (open, high, low, close, volume)
2. ✅ Wicks (wick_up, wick_dn) — dérivés
3. ✅ Body (close - open) — dérivé
4. ✅ Phases de contenants (phase_1h, phase_4h)
5. ✅ Positions normalisées (pos_in_1h, pos_in_4h)
6. ✅ Sweeps (sweep_high/low_1h/4h)
7. ✅ Formes de bougies (candle_shapes_5m, shape_1h/4h_forming/prev)
8. ✅ Range context (range_ctx_4h)
9. ✅ Pentes normalisées (slope_1h_8, slope_4h_6)
10. ✅ ATR 1h (canonical_atr_1h via canonical_atr.py)
11. ✅ Portfolio state (cash, exposure, pnl, trades, cooldown)
```

❌ **Status**: **INDICATEURS IGNORÉS**  
Les 16 indicateurs du parquet **ne sont jamais lus** par NestedStateBuilder.

---

## 4. INDICATEURS FEATURE REGISTRY (Étape 3)

**Fichier**: `src/adan_trading_bot/features/feature_registry.py` + `grouped_perception.py`

**Résultat de l'audit**:
```
Indicateurs détectés dans layout: 20
Correspond à: 16 × ATR (lag 0-11, range_ctx, shapes) + quelques autre métriques
```

Les features du registry **ne trouvent pas de correspondance directe** avec les 17 indicateurs StateBuilder.

**Problème structurel identifié**:
```
Parquet (16 indicateurs bruts)
    ↓
StateBuilder.load() [17 features extraites, jamais utilisées]
    ↓
NestedStateBuilder.snapshot() [ZÉRO indicateur injecté]
    ↓
States.parquet [Uniquement OHLCV + Geometric features]
    ↓
Feature Registry [Reconstruit à partir de geometry, pas d'indicateurs]
    ↓
Model input (369 features — essentiellement ATR + shapes + context)
```

---

## 5. FLUX CRITIQUE & RECOMMANDATIONS

### A. FLUX ACTUEL (Brisé ⚠️)

```
1. raw_parquet (16 indicateurs)
   ↓ [Chargé par StateBuilder]
2. state_builder (17 features stockées localement)
   ↓ [JAMAIS transmis]
3. nested_state_builder (zéro indicateur)
   ↓ [Seules shapes + ATR])
4. states.parquet (aucun indicateur)
   ↓
5. feature_registry (reconstruit depuis zéro)
   ↓
6. Model (369 features: ATR + geometry, pas d'indicateurs)
```

### B. SOLUTION RECOMMANDÉE

**Injection des 16 indicateurs dans LivingStateSnapshot**:

1. **Ajouter dans `nested_state_builder.py`** (LivingStateSnapshot dataclass):
```python
# Intégrer les 16 indicateurs du parquet
indicators: Optional[dict] = None  # {ema_20_ratio, macdh, rsi, ...}
```

2. **Importer depuis StateBuilder ou données brutes**:
```python
# Dans snapshot(i) method, chercher les 16 indicateurs parquet pour la barre i
# Exemple: lire depuis df[['ema_20_ratio', 'macdh_12_26_9', ...]][i]
```

3. **Expulser dans states.parquet** pour feature_registry.

4. **Inscrire au feature_registry** pour that model reçoive 16 + 20 = 36 features indicateurs.

---

## 6. PATCH PROPOSÉ

**Fichier**: `src/adan_trading_bot/data/nested_state_builder.py`

### Étape 1: Enrichir LivingStateSnapshot
```python
@dataclass(frozen=True)
class LivingStateSnapshot:
    # ... [existing fields] ...
    
    # NEW: 16 indicateurs techniques du parquet (S16)
    indicators: Optional[dict] = None  # Clés: ema_20_ratio, macdh_12_26_9, rsi_14, ...
```

### Étape 2: Injection dans snapshot()
```python
def snapshot(self, i: int,
             portfolio: Optional[np.ndarray] = None,
             indicators_df: Optional[pd.DataFrame] = None) -> LivingStateSnapshot:
    """Construit S_i avec injection des 16 indicateurs techniques."""
    
    # ... [existing code] ...
    
    # Extraction des 16 indicateurs pour la barre i
    indicators_dict = None
    if indicators_df is not None:
        INDICATOR_COLS = [
            'ema_20_ratio', 'macdh_12_26_9', 'rsi_14', 'adx_14', 'di_delta',
            'atr_pct', 'bb_percent_b_20_2', 'obv_slope', 'volume_ratio_20',
            'volatility_ratio_14_50', 'fib_ratio', 'price_action', 'vwap_ratio',
            'market_structure', 'bb_width_20_2', 'log_return'
        ]
        try:
            row = indicators_df.iloc[i]
            indicators_dict = {col: float(row[col]) for col in INDICATOR_COLS
                             if col in row.index and np.isfinite(row[col])}
        except (IndexError, KeyError):
            pass  # Barre hors limites ou indicateur manquant → None
    
    return LivingStateSnapshot(
        # ... [existing fields] ...
        indicators=indicators_dict,  # NEW
        # ... rest ...
    )
```

### Étape 3: Intégration dans build_series()
```python
def build_series(self, indicators_df: Optional[pd.DataFrame] = None) -> list[LivingStateSnapshot]:
    """Pré-calcul avec injection des indicateurs."""
    return [self.snapshot(i, indicators_df=indicators_df) for i in range(self.n)]
```

---

## 7. VÉRIFICATION DE COHÉRENCE

**Avant patch**:
- StateBuilder: 17 indicateurs extraits ✅
- NestedStateBuilder: 0 indicateurs injectés ❌
- Model: 369 features (geometry only) ⚠️

**Après patch**:
- StateBuilder: 17 indicateurs extraits ✅
- NestedStateBuilder: 16 indicateurs injectés ✅
- Model: 369 + 16 = 385 features (geometry + indicators) ✅

---

## CONCLUSION AUDIT

| Criterion | Verdict |
|-----------|---------|
| Indicateurs parquet présents | ✅ OUI (16/16) |
| Indicateurs StateBuilder extraits | ✅ OUI (17/17) |
| Indicateurs NestedStateBuilder injectés | ❌ NON (0/16) |
| Indicateurs Feature Registry | ⚠️ PARTIEL (ATR seulement) |
| **Pipeline complet** | **❌ BRISÉ** |

**Recommandation**: Implémenter le patch proposé §6 pour restaurer le flux d'indicateurs.

---

**Généré par**: kiro audit_indicators  
**Mode**: Production  
**Prochaine étape**: Appliquer patch + recalculer states.parquet + re-train model
