# 06c — Où le réseau se trompe-t-il ?

Script : [`../scripts/06c_diagnostic.py`](../scripts/06c_diagnostic.py)
Sortie archivée : `logs/07_sudoku_rl/sudoku_diagnostic_lot256_sortie.txt`

## L'essentiel en 30 secondes

- Le réseau plafonne vers 80 coups pour ≈ 52 cases à remplir : ≈ 28 coups sont faux. Avant de changer un réglage, on regarde **d'où viennent ces erreurs**.
- Sur 256 grilles, tirage sans mémoire (checkpoint de l'essai 11) : 20 532 coups, **34 % faux**.
- **60 % des coups faux sont des répétitions** d'un coup déjà refusé sur la même grille.
- Quand une case n'a **qu'un chiffre légal** (k = 1), le réseau ne se trompe jamais (0 % de faux). Dès que k ≥ 2, il est à peine meilleur que le hasard.

## Les mots à connaître

| Mot | Sens |
|---|---|
| `k` | nombre de chiffres légaux dans la case jouée |
| répétition | coup faux qui rejoue un coup déjà refusé sur cette grille |
| taux « hasard » | choisir au hasard parmi `k` chiffres se trompe `(k−1)/k` fois |

## Les chiffres

| k | coups | faux (réseau) | faux (hasard) |
|---|---|---|---|
| 1 | 7 782 | **0 %** | 0 % |
| 2 | — | 53 % | 50 % |
| 3 | — | 55 % | 67 % |
| 4 | — | 54 % | 75 % |
| 5 | — | 58 % | 80 % |

Selon l'avancement : 54 % de faux dans les premiers 20 % de la partie, 8 % dans les derniers (les cases se resserrent). La part de répétitions reste ≈ 60 % partout.

## Attention à une lecture trop rapide

- « 0 % de faux avec k = 1 » **ne prouve pas que le réseau a appris** : le masque ne laisse qu'un chiffre, qui est forcément le bon (solution unique). Même le hasard fait 0 %. Ce qu'il faut regarder est **la part des coups qui choisissent une case à chiffre unique** quand il en existe une : 0,38 pour les réseaux, 0,34 pour le hasard (voir `06f`).
- Cette mesure date d'avant le test indépendant : elle porte sur des grilles du pool d'entraînement.

## Ce qu'on en déduit

- Deux causes distinctes : le réseau ne **déduit** pas (k ≥ 2) et il **rejoue** ses erreurs.
- Régler `lr`, lot ou itérations ne s'attaque à aucune des deux ; c'est ce qui a orienté vers les essais 14 et 15, puis vers la politique et les évaluations A/B.
