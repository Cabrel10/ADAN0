# État et prochaine action

## Bugs identifiés
1. ✅ `trade_log` slicing: corrigé (defensive cast)
2. ✅ SELL_EXIT bloqué: gate hysteresis ligne 7149 bloque si unrealized_pnl<0.15%

## Cause racine SELL_EXIT
- Gate anti-fees bloque sortie agent si PnL<0.15%
- SL frappe AVANT que agent puisse sortir sur seeds testés
- Agent ne peut PAS apprendre cycle complet buy→hold→sell volontaire

## Prochaine action
Corriger gate hysteresis : soit supprimer seuil 0.15%, soit rendre configurable, soit déplacer check APRÈS SL/TP (pas avant action agent).

Lancer run PPO 20K pas, 1 seed, arm B sealed, observer 7 indicateurs santé:
- parameter_delta_l2>0
- gradients finis
- explained_variance>0
- entropie varie
- distribution actions pas plate
- SELL_EXIT exécuté au moins 1×
- reward variance>0

Commande: `nohup python scripts/ppo_health_check.py --steps 20000 --seed 42 >ppo_health.log 2>&1 &`
