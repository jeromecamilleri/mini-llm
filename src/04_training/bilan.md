# Bilan — `04_training`

## L'essentiel en 30 secondes

**Les 3 leçons sont réalisées : le GPT apprend sur le mini-corpus, ses métriques et ses checkpoints sont enregistrés.** Un checkpoint est un fichier qui permet de reconstruire un état du modèle.

Le résultat principal n'est pas un modèle de langage généraliste : on observe l'apprentissage, puis le surapprentissage, et on conserve un état antérieur plutôt que seulement le dernier.

[Leçons et scripts](README.md) · [Parcours du projet](../../README.md)

## Ce qui est construit

Le GPT est réécrit avec les briques de base de PyTorch. La boucle calcule l'erreur de prédiction du token suivant, ses gradients, puis corrige les poids avec AdamW. Les données sont séparées avant de tirer les fenêtres d'entraînement et de validation.

Le script de checkpoints enregistre les poids, la configuration du modèle, l'étape et la perte de validation ; l'état de l'optimiseur peut aussi être sauvegardé. Il conserve le meilleur état observé **tout en poursuivant les 600 étapes** : ce n'est pas un arrêt automatique dès que la validation remonte.

## Ce que les expériences ont montré

Chiffres consignés dans les fiches, pour le modèle de 26 432 paramètres :

| Expérience | Observation | Ce qu'elle apporte |
|---|---|---|
| [Boucle d'entraînement](fiches/02_entrainement.md) | Perte d'entraînement de 2,536 à 0,463 ; validation de 1,164 à l'étape 100 à 2,353 à l'étape 600 | Progresser sur l'entraînement ne garantit pas de progresser sur la validation |
| [Choix du checkpoint](fiches/03_checkpoints.md) | Avec une mesure toutes les 20 étapes, meilleur état à l'étape 80 : validation 0,960 | « Meilleur » désigne le meilleur état parmi ceux évalués selon cette mesure |
| [Rechargement](fiches/03_checkpoints.md) | La validation 0,960 est retrouvée après rechargement | Sauvegarder permet de réutiliser le modèle sans recommencer l'entraînement |

## Les limites à garder

La validation ne contient que **7 tokens**. Elle est trop petite pour conclure sur la maîtrise du français ou classer solidement des architectures. Le vocabulaire est construit à partir de tout le mini-corpus avant la coupure : les fenêtres sont séparées, mais la préparation du vocabulaire n'est pas strictement indépendante de la validation.

La [comparaison NumPy/PyTorch](fiches/01_gpt_pytorch.md) rapporte un écart maximal de 9·10⁻⁵. Cet écart ne vient pas uniquement des arrondis : NumPy divise par `écart-type + epsilon`, PyTorch par `sqrt(variance + epsilon)`. L'epsilon est une petite constante de stabilité numérique. **L'équivalence stricte reste à établir**, notamment lorsque la variance est faible.

Enfin, recharger les poids ne prouve pas qu'une reprise retrouvera exactement la même trajectoire d'entraînement. Le checkpoint de ce chapitre ne conserve ni les états des générateurs aléatoires ni la correspondance complète entre tokens et identifiants.

## Ce qu'on en déduit

**L'objectif pédagogique est atteint : entraîner, observer et conserver un mini-GPT réutilisable.** Il ne faut ni confondre perte basse et qualité générale, ni considérer la sauvegarde comme une preuve de reproductibilité complète.

La suite est déjà réalisée dans [`05_inference`](../05_inference/bilan.md), puis à plus grande échelle dans [`06_corpus`](../06_corpus/bilan.md).

Des prolongements facultatifs seraient d'aligner les normalisations pour comparer les deux implémentations, ou de comparer un entraînement continu à un entraînement interrompu puis repris. Ce sont des travaux distincts, non réalisés par cette mise à jour documentaire.
