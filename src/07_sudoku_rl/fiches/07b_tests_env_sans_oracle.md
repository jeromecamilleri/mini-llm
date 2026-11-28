# 07b — Tester l'environnement B

Script : [`../scripts/07b_tests_env_sans_oracle.py`](../scripts/07b_tests_env_sans_oracle.py)
Outil : [`env_sans_oracle.py`](../tools/env_sans_oracle.py)

## L'essentiel en 30 secondes

- L'environnement B (sans oracle) est vérifié par **16 tests** de la spécification, plus la monotonie des chiffres légaux et le bilan évaluateur. Chaque test s'arrête sur un `assert` en cas d'écart.
- Précondition **P0** : B refuse un puzzle invalide (doublon, mauvaise forme, valeur hors de 0 à 9, case vide sans chiffre légal) et accepte les 1 512 grilles du test et du mini-pool.
- B se construit **sans solution** et n'en garde aucune : elle n'intervient qu'après la partie, dans `bilan_evaluateur`.
- Sur des coups tous corrects, A et B donnent **les mêmes grilles et les mêmes masques** à chaque coup.

## Les mots à connaître

| Mot | Sens |
|---|---|
| précondition P0 | le puzzle de départ doit être valide, sinon B le rejette |
| priorité de fin | succès, puis contradiction, puis limite |
| gelée | une partie terminée ignore les actions suivantes |
| monotonie | les chiffres légaux d'une case ne peuvent que diminuer |

## Ce que les tests vérifient

- une action légale fausse **est inscrite**, une action illégale lève une erreur et ne change rien ;
- une contradiction est détectée dès qu'une case vide n'a plus de chiffre légal ;
- succès : grille complète valide, cases données intactes, sans lire la solution ;
- limite de coups, avec priorité du succès et de la contradiction sur la limite ;
- masques de B égaux à ceux de A (deux implémentations de A) et jamais de chiffre légal qui réapparaît ;
- 512 + 1 000 grilles jouées au hasard et à MRV : aucune partie ne finit par la limite ; un succès égale la solution stockée.

## Limites connues

- Le test 12 compare les masques sur 13 états intermédiaires seulement (les parties au hasard se contredisent vite) ; la couverture longue vient du test 15.
- Les impasses subtiles (un chiffre sans case possible dans une ligne) ne sont pas détectées : ce serait de l'aide experte ; elles finissent plus tard en contradiction.

## Ce qu'on en déduit

- Une règle de jeu se vérifie par des cas qui l'exercent : ici, la limite et la contradiction ont chacune leur test.
- La propriété « une grille complète construite par B est valide » **n'est vraie que sous P0** : sans la précondition, elle est fausse.
