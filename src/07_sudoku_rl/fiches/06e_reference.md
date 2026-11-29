# 06e — La référence : mesurer sur des grilles jamais vues

Script : [`../scripts/06e_reference.py`](../scripts/06e_reference.py)
Outil : [`protocole.py`](../tools/protocole.py)
Sorties archivées : `logs/07_sudoku_rl/sudoku_reference_baselines_sortie.txt`, `logs/07_sudoku_rl/sudoku_reference_sortie.txt`, `logs/07_sudoku_rl/sudoku_test_ids.csv`

## L'essentiel en 30 secondes

- Jusqu'ici le test venait du même mini-pool de 1 000 grilles que l'entraînement. On construit un **jeu de test indépendant** : 512 grilles du dataset complet (128 par difficulté), hors du pool, graine 12345.
- Chaque agent joue ces 512 grilles avec **4 tirages**, **sans mémoire des refus**.
- Quatre réseaux de référence (graines d'entraînement 0 à 3) : **80,0 ± 1,2 coups**, 99,4 % résolues. Hasard : 91,6. MRV : 56,1.
- Le plat comble ≈ un tiers de l'écart entre le hasard et MRV.

## Les mots à connaître

| Mot | Sens |
|---|---|
| coups | actions jouées, refusées comprises ; une partie non résolue compte l'horizon (150) |
| faux | coups refusés (case vide mais mauvais chiffre) |
| répétitions | coups faux déjà refusés sur cette grille |
| graine d'entraînement | graine de l'entraînement : un checkpoint par graine |
| MRV | case ayant le moins de chiffres légaux, puis chiffre légal au hasard (référence externe, jamais une cible) |

## Les chiffres

| Agent | Résolues | Coups | Faux | Répétitions |
|---|---|---|---|---|
| Hasard + masque | 100,0 % | 91,6 | 39,0 | 9,2 |
| MRV | 100,0 % | 56,1 | 3,5 | 0,5 |
| Réseau plat, 4 graines | 99,4 % ± 0,2 | **80,0 ± 1,2** | 27,6 | 14,7 |

L'écart-type est calculé **entre les checkpoints** (n − 1) : c'est lui qui dit si une différence est réelle.

## Critères d'arrêt posés avant la mesure

Résolues ≥ 99 % (atteint), **coups ≤ 65 (non atteint)**, stabilité entre graines (atteinte). Le modèle n'est donc pas encore « un joueur » au sens de ces critères ; ils sont consignés dans `src/07_sudoku_rl/suivi_experiences.md`.

## Ce qu'on en déduit

- Un jeu de test indépendant coûte quelques lignes et évite de se tromper soi-même : l'écart avec l'ancien essai 10 (81,7 contre 78,4 pour la graine 0) **n'est pas attribuable avec certitude** à la généralisation, car checkpoints, grilles et tirages diffèrent.
- Les nombres tirés dépendent de l'appareil (GPU ou CPU) : ne comparer que des mesures faites dans les mêmes conditions.
