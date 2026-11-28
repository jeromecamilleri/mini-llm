# Bilan — `03_transformer`

## L'essentiel en 30 secondes

**Les 7 leçons sont réalisées : un petit GPT complet est assemblé en NumPy.** Il transforme une suite de tokens en scores pour prédire la suite. Ses poids restent aléatoires dans ce chapitre : produire du charabia n'est donc pas un échec d'entraînement.

L'acquis est de comprendre l'architecture et de voir ce que chaque mécanisme change dans le calcul.

[Leçons et scripts](README.md) · [Parcours du projet](../../README.md)

## Ce qui est construit

L'attention mélange les informations des tokens. Les projections Q, K et V servent respectivement à former les requêtes, les clés comparées à ces requêtes et les valeurs à mélanger. Le masque causal interdit de lire le futur ; les vecteurs de position indiquent la place des tokens.

Plusieurs têtes d'attention sont assemblées avec un petit réseau appliqué à chaque token, une normalisation et des connexions résiduelles, qui ajoutent l'entrée au résultat. Ces blocs empilés, entourés des embeddings et de la projection de sortie, forment le GPT.

## Ce que les démonstrations ont montré

Observations consignées dans les fiches, notamment sur « le chat dort . » :

| Démonstration | Observation | Ce qu'elle apporte |
|---|---|---|
| [Masque causal](fiches/02_masque_causal.md) | Modifier le dernier token change les sorties antérieures sans masque, mais pas avec masque | La restriction d'accès au futur a un effet observable |
| [Positions](fiches/04_positions.md) | Dans l'exemple d'attention étudié, permuter `le` et `chat` devient visible dans le vecteur de `dort` après ajout des positions | Le contenu des mots ne suffit pas à représenter leur ordre dans ce calcul |
| [GPT complet](fiches/07_petit_gpt.md) | Modèle de 1 888 paramètres ; sortie `(4, 13)` ; perte initiale 2,381 | Toute la chaîne fonctionne, sans avoir encore appris à produire du texte correct |

## Les limites à garder

Ce chapitre ne contient pas la rétropropagation complète du GPT NumPy. L'entraînement est réalisé en PyTorch dans le chapitre suivant : ce n'est plus une étape manquante du dépôt.

Les démonstrations de causalité portent sur les exemples exécutés ; elles ne constituent pas une suite de vérifications couvrant toutes les tailles, positions et variantes.

La comparaison NumPy/PyTorch existe dans [`04_training`](../04_training/bilan.md), mais les deux normalisations n'emploient pas exactement la même formule. Une proximité des sorties sur un exemple n'est pas une équivalence numérique générale.

## Ce qu'on en déduit

**L'objectif pédagogique est atteint : savoir assembler et lire le calcul d'un GPT, sans architecture préfabriquée.** La structure rend l'apprentissage possible ; elle ne fournit pas à elle seule la connaissance du langage.

La suite est déjà réalisée dans [`04_training`](../04_training/bilan.md), qui ajuste les poids de cette famille d'architecture.

Un prolongement facultatif serait de systématiser l'expérience de causalité : modifier chaque position future sur plusieurs séquences et comparer toutes les sorties antérieures. Cela renforcerait une propriété comprise ici, sans ajouter de framework d'entraînement.
