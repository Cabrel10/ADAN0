# ADAN0 — Contrat de validation W1 sur 48 heures

15 décembre 2026 · Simulation BTCUSDT, VAL, chunk 1 · Aucune optimisation

## Périmètre

Activer uniquement avec ADAN_VALIDATE_CONTRACT48=1 et le diagnostic probe_48h.py. Le manifeste archivé conserve la version antérieure. Les sources générées sous reports/adan_v3/contract48_20261215/source_v2 combinent la base 0276778 et trois fichiers 8d077a4, la réparation HMM de v3_source.py et contract48.patch. Le HEAD seul ne reproduit pas ce résultat. Les profils, les seuils de capital et la fonction size_tier_position restent intacts. Le SL qui entre dans la fonction change et peut donc modifier le nominal. La référence de cette validation est workers.w1.trading_parameters. Les autres profils restent hors périmètre.

## Règles vérifiables

- À l'horodatage t du plan, sélectionner une action licite. Exécuter au premier prix d'ouverture de la ligne t + 5 min, augmenté de 0,02 %. Utiliser des barres 5 min contiguës. Une ouverture manquante invalide le scénario.
- Pour un achat exécuté à E, le SL vaut 0,992 E et le TP 1,015 E. Le DBE doit fournir ce couple. Les seuils hérités du profil sont consignés. Le masque et la taille utilisent le même SL. Le TP est brut.
- Sur les bougies à partir du fill, vérifier low et high. Si les deux barrières sont franchies sur la même bougie, retenir le SL. Horodater le constat à la fin de la bougie. La simulation suppose une exécution au seuil avant glissement et ne modélise pas les gaps au-delà du stop.
- Le plan expire à t + 576 × 5 min. Après une barre de délai, il reste 575 barres exposées. À la dernière clôture, une barrière touchée prime sur l’expiration. Sinon liquider au close. Une vente volontaire utilise l'ouverture suivante. Déduire 0,02 % une seule fois du prix vendeur.
- Pour une quantité q, une sortie exécutée X et f = 0,002 par côté, résultat net = q × [X(1−f) − E(1+f)]. Le glissement est inclus dans les fills. La somme des variations de capital sur le scénario fermé doit égaler ce résultat.
- Sur les seuls scénarios TP/SL, poser G = 1,015 × 0,9998 × 0,998 − 1,002 et L = 0,992 × 0,9998 × 0,998 − 1,002. Le seuil −L/(G−L) vaut 53,082 %. Les expirations et ventes anticipées ajoutent leurs propres probabilités et gains conditionnels dans la somme des espérances. Aucune probabilité de succès calibrée n’est fournie. La confiance HMM n’est pas utilisée pour ce seuil.

## Chemin vers PPO

gates_state[8:13] reçoit SL, TP, commission, glissement et seuil binaire. L'extracteur concatène les 13 champs et les 8 champs de plan_state avant sa fusion. Les six scores S1 restent distincts. Cette dimension modifiée exclut la reprise directe des anciens poids. La variation de logits sur perturbation démontre uniquement une sensibilité numérique locale. Aucun apprentissage ni avantage économique démontré.

## Témoin BTCUSDT

Le 23 juin 2022 à 18 h 50 UTC, PPO initialisé avec la graine 1729 choisit WAIT. Une fixture impose ENTER sous masque valide. À 18 h 55, open 20 415,55, fill 20 419,63311. Premier TP dans la bougie de 19 h 25, enregistré à 19 h 30. Sortie 20 721,78242113 pour 0,000903542189 BTC. Frais 0,0369 et 0,0374460093 USDT. Résultat net +0,1986586407 USDT. Ne pas utiliser ce cas imposé pour qualifier C10.

## Reproduction depuis la racine ADAN0

Utiliser trading_env et GNU patch. Les tests isolés doivent être exécutés dans un processus Python distinct de la suite historique.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export ADAN_VALIDATE_CONTRACT48=1
python scripts/validation/probe_48h.py
export PYTHONPATH="$PWD/reports/adan_v3/contract48_20261215/source_v2/src:$PWD/scripts/validation"
python -m pytest -q -p no:cacheprovider --noconftest tests/unit/test_val48_execution.py
```

À contrôler séparément avant généralisation, la causalité de toutes les variables d'entrée, les sorties forcées exceptionnelles, la calibration hors échantillon, System One et Future Arena. Aucune autorisation d'entraînement ou d'ordre réel.
