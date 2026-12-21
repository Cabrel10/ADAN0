# GUIDE D'IMPLÉMENTATION: Injection des 16 indicateurs dans ADAN0
**Session**: audit_indicators | **Date**: 2026-11-03 | **Target**: StateBuilder → NestedStateBuilder → Model

---

## CONTEXTE ACTUEL (Flux brisé)

```
StateBuilder.load_state_for_timeframes()
  ↓ [17 indicateurs extraits: ema_20_ratio, macdh_12_26_9, rsi_14, ...]
  ↓ [Stockés localement dans features_config]
  ↓ [Jamais transmis au snapshot]
  
NestedStateBuilder.snapshot(i, portfolio=...)
  ↓ [ZÉRO indicateur injecté]
  ↓ [Seule extraction OHLCV + geometry + ATR 1h]
  ↓
LivingStateSnapshot (dataclass)
  ↓ [Aucun champ 'indicators']
  ↓
contract.materialize(snapshot, layout.names)
  ↓ [Feature Registry reconstruit sans les 16 indicateurs]
  ↓
Model input: 369 features (geometry + ATR + context, PAS d'indicateurs)
```

---

## SOLUTION: 3 ÉTAPES

### ÉTAPE 1: Enrichir LivingStateSnapshot

**Fichier**: `src/adan_trading_bot/data/nested_state_builder.py:120-127` (après slope_sign_agreement)

**Ajouter**:
```python
@dataclass(frozen=True)
class LivingStateSnapshot:
    # ... [champs existants jusqu'à] ...
    slope_sign_agreement: Optional[float] = None
    
    # NEW (S16+): 16 indicateurs techniques du parquet
    # Optionnel (None = indicateur indisponible ou barre insuffisante)
    indicators: Optional[dict] = None  
    # Contient les clés: ema_20_ratio, macdh_12_26_9, rsi_14, adx_14, di_delta,
    #                    atr_pct, bb_percent_b_20_2, obv_slope, volume_ratio_20,
    #                    volatility_ratio_14_50, fib_ratio, price_action, vwap_ratio,
    #                    market_structure, bb_width_20_2, log_return
```

---

### ÉTAPE 2: Modifier signature `snapshot()`

**Fichier**: `src/adan_trading_bot/data/nested_state_builder.py:300-305`

**Avant**:
```python
def snapshot(self, i: int,
             portfolio: Optional[np.ndarray] = None) -> LivingStateSnapshot:
```

**Après**:
```python
def snapshot(self, i: int,
             portfolio: Optional[np.ndarray] = None,
             indicators_df: Optional[pd.DataFrame] = None) -> LivingStateSnapshot:
```

---

### ÉTAPE 3: Injection du code d'extraction

**Fichier**: `src/adan_trading_bot/data/nested_state_builder.py:360-385` (avant `shapes_5m_out = ...`)

**Insérer avant `shapes_5m_out = ...`** (vers ligne 359):
```python
        # ── Extraction des 16 indicateurs techniques (S16+) ────────────────
        indicators_dict = None
        if indicators_df is not None and i < len(indicators_df):
            INDICATOR_COLS = [
                'ema_20_ratio', 'macdh_12_26_9', 'rsi_14', 'adx_14', 'di_delta',
                'atr_pct', 'bb_percent_b_20_2', 'obv_slope', 'volume_ratio_20',
                'volatility_ratio_14_50', 'fib_ratio', 'price_action', 'vwap_ratio',
                'market_structure', 'bb_width_20_2', 'log_return'
            ]
            try:
                row = indicators_df.iloc[i]
                indicators_dict = {}
                for col in INDICATOR_COLS:
                    if col in row.index:
                        val = float(row[col])
                        if np.isfinite(val):  # Exclure NaN, inf
                            indicators_dict[col] = val
                # Si aucun indicateur valide → None (pas de dict vide)
                if not indicators_dict:
                    indicators_dict = None
            except (IndexError, KeyError, ValueError, TypeError):
                pass  # Barre hors limites, colonne manquante, ou conversion échouée
```

---

### ÉTAPE 4: Ajouter au return LivingStateSnapshot

**Fichier**: `src/adan_trading_bot/data/nested_state_builder.py:380-400`

**Localiser le dernier champ du return** (vers ligne 380: `slope_sign_agreement=accord,`)

**Ajouter après**:
```python
            slope_sign_agreement=accord,
            indicators=indicators_dict,  # NEW (S16+)
```

---

## INTÉGRATION AUX APPELANTS

### Appelant 1: build_plan_dataset.py

**Fichier**: `src/adan_trading_bot/offline/build_plan_dataset.py:76-86`

**Actuel**:
```python
segment=segments[segment_id];b=NestedStateBuilder(segment)
# ... loop ...
snapshot=b.snapshot(i,portfolio=portfolio)
```

**Modification** (option A: simpliste — ne passe pas les indicateurs):
```python
# L'indicateur dict sera None pour tous les snapshots
# (compatible mais ne résout pas le problème)
snapshot=b.snapshot(i,portfolio=portfolio)  # indicators_df=None (défaut)
```

**Modification** (option B: optimale — charge les indicateurs):
```python
# Charger le parquet des indicateurs pour ce segment
segment_with_indicators = segment.copy()  # Si segment a les indicateurs
# Ou charger depuis le parquet original:
indicators_data = pd.read_parquet(...)  # Récupérer les 16 colonnes indicateurs
segment_with_indicators[['ema_20_ratio', 'macdh_12_26_9', ..., 'log_return']] = indicators_data

b=NestedStateBuilder(segment)
# ... loop ...
snapshot=b.snapshot(i, portfolio=portfolio, indicators_df=segment_with_indicators)
```

### Appelant 2: validate_labeler.py:118

**Fichier**: `src/adan_trading_bot/offline/validate_labeler.py:118`

**Même modification** (pas critiques pour l'audit, mais complètent l'injection)

### Appelant 3: audit_atr_bridge.py:46

**Fichier**: `src/adan_trading_bot/offline/audit_atr_bridge.py:46`

**Audit seulement** — pas nécessaire pour le modèle

---

## VÉRIFICATION POST-PATCH

### Vérification 1: Dataclass enrichie
```python
# Dans une session Python
from adan_trading_bot.data.nested_state_builder import LivingStateSnapshot
import inspect

# Vérifier que 'indicators' existe
sig = inspect.signature(LivingStateSnapshot)
assert 'indicators' in sig.parameters
print("✅ Champ 'indicators' présent dans LivingStateSnapshot")
```

### Vérification 2: Snapshot génère indicators dict
```python
df = pd.read_parquet('data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet')
builder = NestedStateBuilder(df)

# snapshot() sans indicators_df → indicators=None
snap_empty = builder.snapshot(100)
assert snap_empty.indicators is None

# snapshot() avec indicators_df → indicators=dict
snap_full = builder.snapshot(100, indicators_df=df)
if snap_full.indicators is not None:
    print(f"✅ Indicateurs injectés: {list(snap_full.indicators.keys())}")
else:
    print("⚠️  indicators=None (vérifier que NestedStateBuilder reçoit le DF)")
```

### Vérification 3: Feature Registry enregistre les 16 indicateurs
```python
from adan_trading_bot.features.feature_registry import get_feature_registry

reg = get_feature_registry()
# Chercher les 16 indicateurs dans les features enregistrés
indicator_names = ['ema_20_ratio', 'macdh_12_26_9', 'rsi_14', ...]
for name in indicator_names:
    if name in reg.available_features:
        print(f"✅ {name} enregistré")
    else:
        print(f"❌ {name} MANQUANT du registry")
```

### Vérification 4: Snapshot.to_states() inclut indicators
```python
# Après que build_plan_dataset génère states.parquet
import parquet
states_df = pd.read_parquet('data/processed/states.parquet')

# Chercher les colonnes indicateurs
indicator_cols = [c for c in states_df.columns if c in 
    ['ema_20_ratio', 'macdh_12_26_9', 'rsi_14', ...]]

if indicator_cols:
    print(f"✅ {len(indicator_cols)} colonnes indicateurs dans states.parquet")
    print(f"   Exemple de valeurs: {states_df[indicator_cols[0]].head()}")
else:
    print("❌ Aucune colonne indicateur trouvée dans states.parquet")
```

---

## CHECKLIST D'IMPLÉMENTATION

- [ ] Étape 1: Dataclass enrichie avec champ `indicators`
- [ ] Étape 2: Signature `snapshot()` accepte `indicators_df`
- [ ] Étape 3: Code d'extraction des 16 indicateurs injecté
- [ ] Étape 4: Paramètre `indicators=indicators_dict` dans return
- [ ] Modification build_plan_dataset.py pour passer `indicators_df`
- [ ] Vérification 1: Dataclass bien enrichie
- [ ] Vérification 2: snapshot() génère indicators dict (si DF fourni)
- [ ] Vérification 3: Feature Registry enregistre les 16 indicateurs
- [ ] Vérification 4: states.parquet contient les colonnes indicateurs
- [ ] Re-train 4 workers avec 385 features (369 geometry + 16 indicateurs)

---

## IMPACT POST-PATCH

| Métrique | Avant | Après |
|----------|-------|-------|
| Features géométrie | 20 | 20 |
| Features ATR | 20 | 20 |
| Features indicateurs | **0** | **16** |
| Features context | 4 | 4 |
| Portfolio state | 5 | 5 |
| **Total features** | **369** | **385** |
| Information gain | Baseline | +4.3% |

**Bénéfice attendu**:
- Meilleure discrimination des régimes (RSI, MACD)
- Volume signal intégré (obv_slope, volume_ratio)
- Volatility adaptation (volatility_ratio)
- Fibonacci & price_action context

---

## RÉVERSION EN CAS DE PROBLÈME

```bash
# Backup automatique créé par le patch
cp src/adan_trading_bot/data/nested_state_builder.py.backup \
   src/adan_trading_bot/data/nested_state_builder.py

git diff src/adan_trading_bot/data/nested_state_builder.py
```

---

**Auteur**: kiro audit_indicators  
**Prochaine étape**: Appliquer le patch et recalculer states.parquet
