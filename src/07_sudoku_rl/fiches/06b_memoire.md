# 06b — La mémoire des coups refusés (évaluation seule)

Script : [`../scripts/06b_memoire.py`](../scripts/06b_memoire.py)
Outil : [`env_lots.py`](../tools/env_lots.py) (option `memoire=True`)

## L'essentiel en 30 secondes

- Un coup **faux** laisse la grille inchangée : un joueur qui prend toujours « le meilleur coup » rejoue donc le même coup faux jusqu'au timeout.
- Idée testée : l'environnement **retire du masque** un coup déjà refusé sur cette grille (`memoire=True`).
- Mesuré sur l'essai 8 (30 cases vides) : meilleur coup **18 % → 100 %** de grilles résolues, et ≈ 2 coups gagnés même au tirage, **sans réentraîner**.
- Mesuré sur les grilles complètes : lot 64 : 78,4 → 67,1 coups ; lot 256 : 79,4 → 63,4.
- **Ce n'est pas une mesure officielle** : la mémoire utilise le verdict de l'oracle. Depuis la décision du plan sans labels, seul compte le **tirage sans mémoire**.

## Les mots à connaître

| Mot | Sens |
|---|---|
| glouton | toujours jouer le coup de plus grande probabilité |
| mémoire (de l'environnement) | liste des coups déjà refusés sur la grille, retirés des choix possibles |
| tirage | jouer un coup selon les probabilités du réseau |

## Pourquoi le glouton échoue sans mémoire

Le coup refusé ne change pas l'état ; le réseau, qui ne voit pas ses essais, recalcule exactement la même décision. Un réseau déterministe boucle jusqu'au timeout : mesuré 7 à 28 % de grilles résolues au meilleur coup, 0 % sur grilles complètes.

## Pourquoi on ne la retient pas

- Elle dépend du verdict de l'oracle : elle suppose qu'on sait qu'un coup est faux.
- Elle « répare » un défaut du joueur au lieu de l'améliorer : le nombre de coups baisse sans que le réseau ait appris quoi que ce soit.
- Le plan `src/07_sudoku_rl/archives/plan_reprise_initial.md` l'exclut explicitement.

## Ce qu'on en déduit

- Une mesure peut sembler très bonne et ne rien prouver : 100 % de grilles résolues avec mémoire cachait que le réseau seul rejoue ses erreurs.
- Le code est conservé pour mémoire et pour la comparaison historique ; il n'entre dans aucune référence.
