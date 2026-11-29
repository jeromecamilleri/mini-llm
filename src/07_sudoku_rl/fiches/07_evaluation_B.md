# 07 — Évaluation B : jouer sans oracle

Script : [`../scripts/07_evaluation_B.py`](../scripts/07_evaluation_B.py)
Outil : [`env_sans_oracle.py`](../tools/env_sans_oracle.py)
Spécification : [`src/07_sudoku_rl/specifications/environnement_B.md`](../specifications/environnement_B.md)
Sorties archivées : `logs/07_sudoku_rl/sudoku_reference_B_sortie.txt`, `logs/07_sudoku_rl/sudoku_reference_B_par_grille.csv`

## L'essentiel en 30 secondes

- Dans **A** (avec oracle), un chiffre légal mais faux est refusé : la grille n'est jamais abîmée. Dans **B** (sans oracle), tout coup **légal est inscrit**, même faux.
- Dès qu'une case vide n'a plus aucun chiffre légal, c'est une **contradiction** : la partie s'arrête en échec. Pas de retour arrière.
- Mesuré sur les 512 grilles de test : **aucun des 4 réseaux entraînés ne résout une grille** (1 partie sur 8 192 en tirage, 0 sur 2 048 à l'argmax). MRV qui devine : **29,0 %**.
- Les réseaux placent ≈ 6 cases correctes avant de se contredire (le hasard : ≈ 2) et se trompent pour la première fois au rang ≈ 2.
- **Les résultats de A et de B ne se mélangent jamais.**

## Les mots à connaître

| Mot | Sens |
|---|---|
| contradiction | une case vide sans aucun chiffre légal : la grille ne peut plus être finie |
| succès | grille complète valide, cases données inchangées (sans utiliser la solution) |
| limite | garde-fou de 81 actions : jamais atteint, signal d'alerte si oui |
| première erreur | rang de la première action dont le chiffre n'est pas celui de la solution |
| latence | nombre d'actions entre la première erreur et la fin |

## Les chiffres (512 grilles, solution unique pour toutes)

| Agent | Succès | Cases correctes | 1re erreur |
|---|---|---|---|
| Hasard plat | 0 % | 2,1 | 1,4 |
| Hasard factorisé | 0 % | 2,4 | 1,5 |
| MRV qui devine | **29,0 %** (facile 66,4 % ; diabolique 10,7 %) | 23,7 | 6,8 |
| Réseaux plats (tirage) | **0 % ± 0** | 5,8 | 2,1 |
| Réseaux plats (argmax) | 0 % ± 0 | 6,6 | 2,3 |

## Ce qu'on peut affirmer, et pas plus

- **Mesuré** : la performance obtenue avec l'oracle ne se transfère pas à la résolution autonome.
- **Interprétation, non testée** : l'apprentissage dans A améliore surtout le choix des cases, pas celui des chiffres quand `k ≥ 2`.
- **Précaution** : « cases correctes », « première erreur » et « latence » comparent à la solution stockée ; elles supposent une solution **unique** (vérifiée ici sur les 512 grilles).

## Ce qu'on en déduit

- Un taux de grilles résolues dans A ne dit rien de l'autonomie : il faut une évaluation dont les erreurs ont de vraies conséquences.
- MRV, qui n'utilise que les règles, résout presque un tiers des grilles : le jeu est faisable sans solution mémorisée, mais le réseau actuel ne l'a pas appris.
