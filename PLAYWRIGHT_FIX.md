# Fixes pour Playwright Tests

## Statut actuel (02/11 17:47)

**API Backend relancée**: PID 1034567, port 8765 actif

### Tests effectués:
```bash
curl http://localhost:8765/api/quant/trade-index?split=val
# → {"total_states": 5934, "counts": {"all": 5849, "TP_FIRST": 85, "SL_FIRST": 284, "TIMEOUT": 5480}}

curl 'http://localhost:8765/api/quant/mtf-state?split=val&state_index=250'
# → {"state_id": "...", "candles_5m": [36 candles]}
```

✅ API fonctionne correctement maintenant

## Problèmes identifiés

### 1. Canvas vide (subview D) 
**Probable**: timeout playwright (45s) vs temps chargement cold cache
**Solution**: retest avec warm cache (2nd run)

### 2. Trades journal vide (subview E)
**Probable**: même cause (cache + timeout)
**Test requis**: vérifier avec `curl /api/quant/trades-journal?split=val&limit=50`

### 3. Badge TEST SCELLÉ
**Bug script test**: "cannot unpack bool" — pas testé côté app réelle

## Prochaine étape

Relancer playwright ciblé sur D+E avec 300-600s timeout après warm-up API
