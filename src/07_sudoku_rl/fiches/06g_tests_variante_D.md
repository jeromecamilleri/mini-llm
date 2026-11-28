# 06g — Variante D : corriger le biais des cases

Script de tests : [`../scripts/06g_tests_variante_D.py`](../scripts/06g_tests_variante_D.py)
Outil : [`reseau.py`](../tools/reseau.py) (option `correction_k`) ; entraînement : `06_reinforce.py --correction-k`
Spécification complète : [`src/07_sudoku_rl/specifications/variante_D.md`](../specifications/variante_D.md)

## L'essentiel en 30 secondes

- La politique plate donne à une case une chance proportionnelle à son nombre de chiffres légaux `k` : elle visite plus souvent les cases les moins contraintes.
- La **variante D** soustrait `log k` aux scores des chiffres de la case. Avec des scores nuls, elle tire « une case uniforme, puis un chiffre légal uniforme ».
- **Aucun paramètre ajouté** (301 898 comme avant). `k` vient du masque, donc des règles seules : pas de label, pas de solution, pas de mémoire des refus.
- Testé sans entraînement : D non entraîné joue **comme le hasard factorisé** (82,79 contre 82,83 coups).
- **L'entraînement de D n'est pas encore lancé** : il attend l'autorisation de Jérôme.

## Les mots à connaître

| Mot | Sens |
|---|---|
| `k_c` | nombre de chiffres légaux de la case `c` |
| tampon (buffer) | valeur sauvegardée avec le modèle mais qui n'est pas apprise |
| variante plate corrigée | politique à 729 sorties avec le terme `−log k_c` |

## Les formules

- Plate au départ : `p(case) = k_c / Σk` puis `p(chiffre ∣ case) = 1/k_c`.
- D au départ : `p(case) = 1 / (cases jouables)` puis `p(chiffre ∣ case) = 1/k_c`.

Exemple : une case à 1 chiffre légal et une case à 4. Plate : la case à 4 reçoit 4 fois plus de chance. D : les deux ont la même, puis le chiffre est choisi dans la case.

## Les 8 tests (512 grilles de test, CPU)

1. aucun paramètre ajouté ; 2. plate au départ conforme à la formule ; 3. D au départ conforme ; 4. probabilité nulle hors masque, somme 1, pas de NaN, masque vide OK ; 5. premier coup correct : **plate 0,2925, D 0,3321** ; 6. le gradient passe ; 7. la variante survit à la sauvegarde, un ancien checkpoint se charge comme plate ; 8. parties complètes : D non entraîné ≈ hasard factorisé.

**Non-régression** : les logits et valeurs des 4 checkpoints de référence sont strictement identiques avant et après la modification.

## Ce qu'on a vérifié avant d'entraîner

- Grilles d'entraînement identiques entre plate et D à graine égale ; poids initiaux identiques.
- Les trajectoires ne sont **pas** identiques (non-déterminisme du GPU, politiques différentes).
- Prédiction posée avant : D finit entre 77 et 82 coups ; critère « retenir D » = gain ≥ 3 coups (D ≤ 77,1). Sur B, 0 % de succès est une **hypothèse**, pas une conséquence de D.

## Ce qu'on en déduit

- D isole **une seule variable** : la distribution initiale des cases. Si D rattrape les 3 coups qui séparent le hasard factorisé du réseau plat, la tête factorisée n'est probablement pas nécessaire.
- Un biais caché dans le point de départ peut valoir plus qu'un réglage : on le mesure avant d'ajouter des mécanismes.
