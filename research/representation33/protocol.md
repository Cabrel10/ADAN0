# ADAN · representation33

Deux portefeuilles isolés, BTC et multi-actifs. TRAIN 2018–2021 exclusivement.
Conserver les sources figées de R32 et les comptes virtuels. Aucun apprentissage.
Référence de comparaison S0 identique à fixed_engine.txt du lot 32 sur 2020–2021.
Taux aller-retour de 0,24, 0,44, 0,60 et 0,80 % incluant 0,02 % de glissement par côté.
Capital de 20,50 USD. Décision quotidienne à 00 h 05 UTC. Maximum de trois crédits.
Les tests de sensibilité retirent les dates exactes des 1, 3 et 5 meilleurs gains de S0.
Un jour ultérieur peut donc ouvrir une nouvelle position sur la même tendance.
Pour le classement, reproduire les 100 graines de R32 et publier la fraction battue
en capital, Sharpe quotidien annualisé à taux nul et Calmar sur deux ans.
Le décalage circulaire BTC reste un placebo rétrospectif.

S1 suspend une entrée du candidat classé premier si le score moyen du modèle E à 48 h
est dans le cinquième inférieur des 90 jours précédents. Utiliser 30 observations
valides au minimum. Ce score est un indicateur indirect de risque à vérifier.
S2 et S3 appliquent le même budget de filtrage à la volatilité réalisée sur 30 jours
et au momentum à 7 jours. Mêmes dates admissibles, même continuation, aucune substitution.
Sans historique suffisant, retour à S0. S4 permute le signal de veto S1 par blocs
de 7 jours, 100 graines de 33000 à 33099. Témoin rétrospectif uniquement.
Les refus BTC sont évalués à 48 h et 72 h, stop 4 %, puis par réinsertion isolée
dans le portefeuille jusqu'à la fin de la période. Aucun signal fictif dans S0.
Régime descriptif à l'entrée selon le signe du rendement BTC à 30 jours.

Stress multi 2018–2019 sur les paires USDT historiquement disponibles hors monnaies
stables, sélection par volume passé sur 30 jours, au plus 15. Préchauffage de 38 jours
sans lire 2017. Le panier diffère de celui de 2020–2021, figé en décembre 2019.
Test séparé de deux places Small avec 32,5 % chacune au maximum et risque cumulé
inchangé, scénarios de contrôle à une place et deux places, réduction de la distance
au stop uniquement en test séparé si nécessaire. Jamais de modification du direct.
Les filtres publics Spot actuels sont un contrôle de faisabilité indépendant.
Ne pas les traiter comme des filtres historiques ou des preuves d'exécution.
