# 06 — REINFORCE : le réseau apprend en jouant

Script : [`../scripts/06_reinforce.py`](../scripts/06_reinforce.py)
Outil : [`reinforce.py`](../tools/reinforce.py)
Journal complet des essais : [`src/07_sudoku_rl/suivi_experiences.md`](../suivi_experiences.md)

## L'essentiel en 30 secondes

- Le réseau joue des parties, puis on augmente la probabilité des coups qui ont rapporté plus que d'habitude et on diminue les autres : c'est **REINFORCE**.
- Réglage retenu comme référence (essai 10) : grilles complètes (≈ 50 cases vides), lot de 64 parties, `lr` 3e-3, `GAMMA` 0, 500 itérations.
- Résultat mesuré : en moyenne **80,0 ± 1,2 coups** par grille (hasard 91,4 ; MRV 56,1 ; minimum ≈ 52), 99,4 % de grilles résolues, sur 512 grilles jamais vues (quatre graines).
- Le réseau **ne devient pas autonome** : sans l'oracle, il ne résout aucune grille (voir fiche `07_evaluation_B`).
- Piège principal : un réseau trop sûr de lui n'apprend plus (voir fiche `06d_divergence`).

## Les mots à connaître

| Mot | Sens |
|---|---|
| retour `G` | somme des récompenses futures d'un coup ; avec `GAMMA` 0, c'est la seule récompense du coup |
| `GAMMA` | poids des récompenses futures (0 = on ne juge un coup que sur son résultat immédiat) |
| avantage | `G` moins la moyenne des coups joués **au même numéro de tour**, divisé par l'écart-type |
| entropie | mesure de l'hésitation du réseau (voir plus bas) ; 0 = il joue toujours le même coup |
| tirage / glouton | tirer un coup selon les probabilités / toujours jouer le plus probable |
| itération | une série de 64 parties jouées, puis un pas d'apprentissage |

## Les trois temps d'une itération

1. Jouer les 64 parties **sans gradient** (rapide).
2. Calculer pour chaque coup le retour (`retours`).
3. Rejouer les mêmes décisions **avec gradient**, par paquets, puis un pas d'Adam : `perte = − log π(coup) × avantage`.

Détails qui comptent : la base de comparaison est calculée **par numéro de coup** (sans cela, un coup faux tôt dans la partie semblait meilleur qu'un coup juste tard : mesuré 23,3 contre 21,2) ; `GAMMA` 0 a amélioré les 4 graines (gain de 2,1 à 2,8 coups) ; la **tête de valeur du réseau n'est pas utilisée** par cette perte (ses poids ne bougent pas, vérifié).

## Entropie

`H = −Σ p·ln p` sur les 729 actions, en **nats**, moyennée sur toutes les décisions de l'itération. De 0 à `ln(actions légales)` pour une décision. Repère historique : environ 0,9 à 1,2 en fin d'entraînement pour la référence ; sous 0,3 avec de moins en moins de grilles résolues = divergence.

## Ce qu'on a essayé (mesuré, coups au test sur grilles du pool)

| Essai | Changement | Résultat |
|---|---|---|
| 10 | référence (lot 64, 500 it.) | 78,2 à 78,4 ; plateau ≈ 80 sur la courbe |
| 11 | lot 256 | 79,4 au tirage ; ≈ 4 coups mieux sur la courbe, pas au test |
| 12 | `lr` décroissant | 81,3 : pas mieux |
| 13 | 2 000 itérations | 77,4 : ≈ 1 coup de gain pour 4 fois plus de temps |
| 14 | le réseau voit les refus | **divergence** (0 % résolues) |
| 15 | + bonus d'entropie 0,02 | divergence plus lente, toujours là |

Les essais 14 et 15 ont été abandonnés (décision du plan : aucune mémoire des refus visible par le réseau). Leur code (`--refus`, `--entropie`) reste disponible mais n'est pas utilisé.

## Option ajoutée pour la variante D

`--correction-k` soustrait `log k_c` aux scores de chaque case (voir fiche `06g_tests_variante_D`). Absente par défaut : les anciens résultats ne changent pas.

## À savoir avant de lancer

- Les valeurs par défaut du script (`--gamma 0.99`, `--lr 3e-4`) **ne sont pas** celles de la référence : donner `--gamma 0 --lr 3e-3 --vides 0 --horizon 150 --lot 64 --iterations 500`.
- La docstring du script décrit encore `GAMMA` 0,99 et une base globale : elle est périmée (à corriger).
- Seuls les poids finaux sont sauvegardés (pas de point intermédiaire).

## Ce qu'on en déduit

- REINFORCE apprend ici surtout à **mieux utiliser l'oracle**, pas à résoudre : le gain porte sur le nombre de coups faux, pas sur la compréhension du Sudoku.
- Un plateau n'est pas forcément définitif (essai 13) mais il est très lent : 4 fois plus d'itérations pour ≈ 1 coup.
- Suivre l'entropie pendant l'entraînement évite de découvrir une divergence après coup.
