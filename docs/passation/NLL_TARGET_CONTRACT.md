Cible NLL System-One : triplet mutuellement exclusif Y_h ∈ {TP_FIRST, SL_FIRST, TIMEOUT} évalué simultanément sur les 3 horizons h ∈ {48, 144, 288} barres 5m (4h, 12h, 24h) avec pondération uniforme 1/3 par horizon.
Prior de référence P_A(Y_h) : fréquences empiriques marginales observées exclusivement sur le split TRAIN (2017–2021) par horizon h, figées sans lissage ni lecture de VAL/TEST.
Métrique d'évaluation : NLL(M) = -E_{(s,p)} [ sum_{h in {48,144,288}} (1/3) log p_M(Y_h | s, p) ], comparée directement à NLL(A) = -E [ sum_h (1/3) log P_A(Y_h) ] sous frais aller-retour 0,50 %.
Inférence statistique (tests A/B/C/D/E) : intervalles de confiance à 95 % calculés par bootstrap par blocs temporels contigus de 7 jours calendaires (2 016 barres 5m) sur les écarts journaliers ΔNLL.
