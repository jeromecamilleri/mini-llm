# 06f — Références A détaillées (avec oracle)

Script : [`../scripts/06f_references_A.py`](../scripts/06f_references_A.py)
Outil : [`protocole.py`](../tools/protocole.py)
Sorties archivées : `logs/07_sudoku_rl/sudoku_reference_A_sortie.txt`, `logs/07_sudoku_rl/sudoku_reference_A_par_grille.csv`

## L'essentiel en 30 secondes

- **A** désigne l'environnement avec oracle (celui de l'entraînement). `06f` en donne une mesure détaillée, **grille par grille**, avec la configuration (commit, empreintes des données et des checkpoints).
- Nouveau : le **hasard factorisé** (case uniforme, puis chiffre légal uniforme). Sans aucun apprentissage, il fait **82,8 coups**, soit 8,6 de moins que le hasard plat (91,4) et seulement 2,8 de plus que le réseau entraîné (80,1).
- Les diagnostics par `k` n'entrent **jamais** dans l'entraînement : ils décrivent seulement.
- Le script refuse un checkpoint qui voit les refus.

## Les mots à connaître

| Mot | Sens |
|---|---|
| hasard plat | action légale tirée uniformément : une case a une chance proportionnelle à son nombre de chiffres légaux |
| hasard factorisé | case uniforme parmi celles qui ont un chiffre légal, puis chiffre légal uniforme |
| `k` | nombre de chiffres légaux dans la case jouée |
| P(k=1 ∣ dispo) | part des coups qui jouent une case à chiffre unique, quand il en existe une |

## Les chiffres (CPU, 512 grilles, 4 tirages)

| Agent | Coups | Faux | Répétitions |
|---|---|---|---|
| Hasard plat | 91,4 | 38,8 | 9,1 |
| Hasard factorisé | 82,8 | 30,2 | 5,6 |
| Réseau plat (4 graines) | 80,1 ± 1,0 | 27,7 ± 1,0 | 14,8 ± 1,1 |
| MRV | 56,1 | 3,5 | 0,6 |

P(k=1 ∣ dispo) : hasard plat 0,336 ; hasard factorisé 0,417 ; **réseaux 0,384 ± 0,003** ; MRV 1,000.

## Ce que ces chiffres disent… et ne disent pas

- **Dit** : une partie du gain apparent du réseau vient simplement de la **distribution des cases** (biais en `k`) : un hasard bien choisi reprend déjà 8,6 coups.
- **Dit** : à k = 2 le réseau n'est pas meilleur que le hasard (0,47 à 0,51 de faux contre 0,50) ; à k ≥ 3 il l'est.
- **Ne dit pas** : si le gain restant vient du choix des cases ou du choix des chiffres. Non isolé.
- Les répétitions mesurent la concentration de la politique, pas un manque de mémoire : elles **baissent** mécaniquement pour le hasard factorisé.

## Ce qu'on en déduit

- Avant de comparer deux politiques, comparer leur **hasard de départ** : sinon on attribue à l'apprentissage un gain qui était déjà là.
- Une métrique est utile quand elle sépare les agents : « faux avec k = 1 » vaut 0 % pour tout le monde.
