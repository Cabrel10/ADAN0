# ADAN0 · representation33

Deux environnements de recherche en Spot long. Les décisions de la simulation ne sont jamais envoyées à un courtier. Les lectures sont limitées aux données historiques 2018–2021, aux poids gelés E1729 et E2718 et à un instantané de règles Spot publiques. Aucun secret ni jeton requis.

## Exécution depuis la racine ADAN0

Les chemins sont définis dans settings.py. Les anciennes expériences sont des dépendances privées du VPS. Le dépôt de code seul ne contient ni les séries, ni les journaux, ni les poids. Vérifier la présence de structure20, alpha24, representation31.0wWg et representation32.bDVoAg avant tout rejeu. Un rejeu régénère les fichiers de recherche R33 uniquement.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="$PWD/.adan-ml/venv/bin/python"
cd research/representation33
sha256sum --quiet -c check.sha256
"$P" acquire.py
"$P" prepare.py main
"$P" prepare.py early
"$P" frozen.py
"$P" test_replay.py
"$P" study.py
"$P" study.py --early
"$P" rejected.py
"$P" lots.py
"$P" diagnostics.py
"$P" diagnostics.py --early
"$P" completed.py
"$P" verify.py
```

acquire.py consulte les archives publiques Spot et exchangeInfo. frozen.py réutilise les archives vérifiées et télécharge les mois de bougies 1 h ou 4 h manquants si nécessaire. Les autres modules travaillent hors ligne. Les feuilles de résultats restent dans reports/adan_v3/structure20/alpha24/representation33, ignoré par Git.

## Lecture des résultats

- protocol.md conserve le protocole initial. L'identité des prix d'exécution et l'ordre des transactions sont contrôlés contre les journaux antérieurs via le symbole, les instants et le gain net. Deux scénarios de frais sont reproduits.
- results.csv et early_results.csv séparent trajet continu et remises à 20,50 USD. Les champs de drawdown et de CAGR sont des fractions. Le Calmar divise le taux de croissance annualisé par le repli historique. Le Sharpe emploie les rendements simples quotidiens, les jours en cash, un taux nul et la racine de 365.
- BTC_decomposition.csv contient le détail des entrées, la note reconstruite et les excursions. Les prix extrêmes manquants ne sont pas inventés. La bougie du stop ne compte que jusqu'au prix de sortie. Les scores E48 sont des prévisions de rendement à 48 heures, pas des probabilités calibrées de perte. Un trade de plusieurs semaines a un autre horizon.
- Le scénario principal réutilise les données 5 min observées, sans veto si le score manque. La sensibilité complétée remplace les agrégats manquants par des bougies officielles déjà fermées. Les dates antérieures à 2020 ne reçoivent jamais de prédictions pour évaluation.
- Les délais et tailles font partie du résultat. Les suppressions de dates relancent toute la trajectoire, y compris les entrées ultérieures sur la même tendance. friction.csv distingue cette trajectoire des gains recalculés à quantités et dates fixes.
- comparisons.csv fournit les effectifs face aux placebos. Le témoin BTC décale les signaux circulairement. Le témoin multi tire dans les candidats éligibles. S4 mélange par blocs le signal de refus. Ces contrôles ne sont pas des tests indépendants, les fenêtres ont déjà servi à la conception.
- rejection_groups.csv sépare les jours admissibles sous le précédent sommet de 20 jours, à moins de 2 %, de 2 à 5 % et au-delà. Chaque admission hypothétique est isolée. Les deltas de capital ne s'additionnent pas. Les moyennes à horizon fixe excluent les horizons incomplets.
- slots.csv et early_slots.csv isolent le nombre de places à stop identique. La taille expérimentale de 32,5 % par position en Small vise au plus 65 % au total. L'exposition cible minimale de 35 % par ordre n'est donc pas satisfaite dans cette variante. Aucun changement au contrat de référence.
- lots.csv superpose les pas de quantité et le minimum notionnel observés aujourd'hui à des prix historiques. Les seuils historiques exacts, la profondeur et le prix moyen de contrôle de la bourse restent inconnus. Les seuils d'entrée respectent aussi le plancher interne de 11 USD. Les sorties sont libres.
- Les plafonds sont contrôlés sur clôtures à cinq minutes et la sortie de protection se fait à la prochaine ouverture disponible. Une discontinuité des prix peut entraîner un dépassement entre deux observations.
- Un seul signal d'entrée par jour. Aucune fréquence artificielle. La disponibilité et la qualité des archives historiques limitent la portée des conclusions. Aucun test ne justifie à lui seul un déploiement.
