# Protocole de validation des stratégies — sans fuite temporelle

## Causalité
- Détections sur bougies closes uniquement ; pivots confirmés à `t+k` (lag explicite).
- Alligator/Bollinger/Keltner/ATR : calculs récursifs causals, aucun décalage futur.
- Test d’invariance au préfixe obligatoire pour tout nouveau détecteur
  (features à `t` identiques avec ou sans les bougies `> t`) — voir `structural_chart_signals.py`.

## Splits (inchangés vs pipeline officiel)
- Découverte/normalisation : TRAIN historique antérieur (≤2019 pour les stats).
- Entraînement/tri : TRAIN 2020-2021, avec **purge = horizon des labels** (48-72 h) aux frontières.
- VAL 2022-2023 : évaluation finale uniquement, jamais de sélection.
- TEST ≥ 2024 : intouché.

## Économie (contractuelle, inchangée)
Capital 20,50 $/épisode ; 5 paliers (caps 90/65/48/28/20 %) ; 3 crédits, restitution 48 h ;
commission 0,20 %/côté + slippage 0,02 %/côté ; taille minimale 11 $ ; stop 4 % ;
surveillance des barrières à chaque bougie 5m. Aucune stratégie ne contourne ces règles.

## Métriques par stratégie (simulation continue, frais compris)
trades, EV nette/trade, profit factor, drawdown maximal, exposition (% barres détenues),
détention moyenne, winrate, part des sorties par barrière (TP/SL/BE/AGENT_CLOSE),
sensibilité au régime (range vs tendance). Une stratégie n’est retenue que si
l’EV nette reste positive après frais **et** si le contrôle négatif
(signal décalé d’une barre / entrées permutées) s’effondre.

## Garde-fous modèle
Pour chaque nouveau groupe de features : perturbation > 0 (influence sur les logits)
**et** gradients > 0 sur acteur **et** critique, via `btc_checks.influence`.
Un groupe présent mais sans effet est déclaré non intégré.
