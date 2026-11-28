# Bilan — `01_fundamentals`

## L'essentiel en 30 secondes

**Les 11 leçons sont réalisées.** On a construit un réseau qui apprend le XOR, une fonction qui répond 1 lorsque ses deux entrées binaires diffèrent. On a calculé ses gradients à la main, retrouvé ces calculs avec PyTorch, puis observé qu'apprendre les exemples ne suffit pas à réussir sur des données nouvelles.

Ce chapitre apporte la mécanique de l'apprentissage, pas une recette universelle pour choisir un réseau.

[Leçons et scripts](README.md) · [Parcours du projet](../../README.md)

## Ce qui est construit

Un réseau NumPy `[2, 4, 1]` à 17 paramètres, sa propagation avant, sa perte et sa rétropropagation. La descente de gradient et Adam corrigent ces paramètres. La seconde partie reprend le problème avec PyTorch, le calcul automatique des gradients, les lots de données et la validation.

Le passage à PyTorch ne remplace donc pas l'explication : il automatise un calcul déjà étudié.

## Ce que les expériences ont montré

Chiffres consignés dans les fiches, pour leurs réglages et graines :

| Expérience | Observation | Ce qu'elle apporte |
|---|---|---|
| [Gradients faits main contre PyTorch](fiches/pytorch/09_pytorch.md) | Écart maximal de l'ordre de 10⁻¹⁷ en précision 64 bits | Les deux calculs concordent sur ce petit réseau |
| [Comparaison des activations](fiches/a_la_main/07_comparer_activations.md) | Sur 10 graines : tanh réussit 10 fois, ReLU 7 fois | Un seul départ aléatoire peut masquer la fragilité d'un réglage |
| [Adam contre descente simple](fiches/a_la_main/08_adam.md) | Avec tanh : médiane de 58 époques pour Adam à 0,05, contre 318 pour la descente à 0,5 | La règle de mise à jour et son taux changent fortement la vitesse |
| [Validation sur un XOR continu](fiches/pytorch/11_validation.md) | Graine 0 : 85,2 % de bonnes réponses au meilleur état, contre 81,8 % à la fin | Continuer à réduire l'erreur d'entraînement peut dégrader les résultats sur d'autres points |

## Les limites à garder

Le XOR ne permet pas de conclure que tanh est la meilleure activation pour un GPT, ni qu'Adam est toujours plus rapide. La concordance des gradients concerne ce réseau et ces données, pas toutes les architectures.

La validation sert aussi à choisir le meilleur état du réseau : ce n'est pas un troisième jeu de test indépendant qui mesurerait une performance finale sans participer au choix.

## Ce qu'on en déduit

**L'objectif pédagogique est atteint : comprendre comment les poids changent et pourquoi mesurer ailleurs que sur l'entraînement.** Il n'est pas nécessaire de continuer à optimiser le XOR pour avancer.

La suite est déjà réalisée dans [`02_tokenizer`](../02_tokenizer/bilan.md), puis ces mécanismes sont réutilisés pour le GPT dans [`04_training`](../04_training/bilan.md).

Un prolongement facultatif serait de faire varier uniquement la quantité de données du XOR continu : à partir de quand l'écart entraînement/validation diminue-t-il ? Cette expérience n'est pas un chantier engagé.
