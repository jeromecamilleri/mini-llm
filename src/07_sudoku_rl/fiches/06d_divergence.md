# 06d — Étude de cas : une divergence

Script : [`../scripts/06d_divergence.py`](../scripts/06d_divergence.py)
Sortie archivée : `logs/07_sudoku_rl/sudoku_divergence_refus_sortie.txt`
Détail : section « Étude de cas : la divergence de l'essai 14 » de [`src/07_sudoku_rl/suivi_experiences.md`](../suivi_experiences.md)

## L'essentiel en 30 secondes

- Essai 14 : le réseau qui **voit ses refus** s'effondre. Dès l'itération ≈ 300 : 0 % de grilles résolues, 150 coups par partie, entropie 0,000, jusqu'à la fin.
- Le réseau final rejoue **150 fois le même coup faux** (action 118, probabilité 1,000000).
- Cause directe : les scores explosent. Sur les mêmes grilles, les scores des coups autorisés vont de −76 à +14 (essai 10) mais de **−3 714 964 à +4 734 267** (essai 14).
- Une fois la probabilité à 1, le signal d'apprentissage devient (presque) nul : **état absorbant**.

## Les mots à connaître

| Mot | Sens |
|---|---|
| logits (scores) | nombres produits par le réseau avant le softmax |
| softmax | transforme les scores en probabilités : `p = exp(score) / somme` |
| saturation | un score dépasse tellement les autres que `p` vaut 1 |
| état absorbant | situation dont on ne sort plus, car plus rien ne change |

## Ce qui s'est passé, chiffre par chiffre

- Les trois premières itérations sont identiques à l'essai 10 (même graine). Ensuite : entropie 0,80 contre 1,35 à l'it. 30 ; 0,45 contre 1,14 à l'it. 100 ; 0,11 contre 1,17 à l'it. 200. L'essai 10 reste ≥ 0,886 jusqu'au bout.
- Premier creux sous 50 % de grilles résolues à l'it. 218, puis rechutes (it. 282) : la divergence est arrivée **par à-coups**, avec des signes avant-coureurs.
- Le réseau voit bien le refus (son score baisse de 174 437 à 153 158) mais l'écart avec le coup suivant reste de 153 158.

## Pourquoi le gradient s'éteint

Le gradient sur le score du coup joué est proportionnel à `(1 − p)`. Une correction à retenir (contre-expertise) : en float32, avec un écart de scores de 20, le gradient du coup joué vaut exactement 0 mais celui de l'autre action vaut encore ≈ 2×10⁻⁹. Il faut un écart bien plus grand pour que **tout** s'éteigne, ce qui est le cas ici (écarts de plus de 100 000).

## Ce qui est mesuré et ce qui est une hypothèse

- **Mesuré** : chronologie, scores énormes, répétition d'un seul coup, gradient éteint.
- **Hypothèse, non prouvée** : les canaux de refus donnent au réseau plus de moyens de devenir sûr de lui trop tôt ; blocs résiduels sans normalisation qui amplifient les scores. Un seul essai, une seule graine.
- Bonus d'entropie 0,02 (essai 15) : divergence ralentie, pas évitée.

## Ce qu'on en déduit

- Une courbe qui remonte après un creux n'est pas forcément un retour à la normale : ici les creux annonçaient la chute.
- **L'entropie est un instrument de contrôle** : sous ≈ 0,1, le réseau n'explore plus. Règle d'alerte retenue : entropie glissante (50 it.) sous 0,3 **et** grilles résolues sous 0,9 en même temps (voir `src/07_sudoku_rl/specifications/variante_D.md`).
- Sauvegarder un point intermédiaire aurait suffi (vers l'it. 200, 80 % de grilles résolues) : le script ne le fait pas encore.
