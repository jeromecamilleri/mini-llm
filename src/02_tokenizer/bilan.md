# Bilan — `02_tokenizer`

## L'essentiel en 30 secondes

**Les 5 leçons sont réalisées.** Le texte devient des tokens, c'est-à-dire des unités de texte, puis des identifiants et des vecteurs appris. On sait préparer les entrées et les réponses attendues pour prédire le token suivant.

Le résultat important n'est pas seulement de pouvoir encoder « le chat dort . » : le choix du découpage change ce que représente une fenêtre de contexte et le coût du modèle.

[Leçons et scripts](README.md) · [Parcours du projet](../../README.md)

## Ce qui est construit

Trois découpages sont explicités : caractères, mots et BPE, qui fusionne progressivement les paires fréquentes. Une petite table de vecteurs, les **embeddings**, est entraînée à prédire le mot suivant. Enfin, le texte est découpé en fenêtres et les cibles sont décalées d'un token.

Les premières leçons utilisent un texte d'exemple ; les embeddings et les séquences utilisent le corpus d'animaux partagé avec les chapitres suivants.

## Ce que les expériences ont montré

Chiffres consignés dans les fiches :

| Expérience | Observation | Ce qu'elle apporte |
|---|---|---|
| [Fusions BPE](fiches/03_bpe.md) | Sur le texte d'exemple, 15 fusions font passer de 146 à 83 tokens, avec un vocabulaire de 18 à 33 unités | Des séquences plus courtes se paient par un vocabulaire plus grand |
| [Embeddings appris](fiches/04_embeddings.md) | Graine 0 : la similarité de direction entre `chat` et `chien` passe de −0,91 à +1,00 | Des mots suivis des mêmes mots peuvent acquérir des représentations proches |
| [Séquences](fiches/05_sequences.md) | 67 tokens donnent 63 fenêtres de longueur 4 avant séparation ; la coupure entraînement/validation donne 60 et 7 tokens | Beaucoup de fenêtres ne signifie pas beaucoup de données indépendantes |

## Les limites à garder

Le tokenizer de mots met en minuscules, normalise les espaces au décodage et remplace les mots inconnus par `<inc>` : **il ne restitue pas le texte original à l'identique**.

Le BPE de ce chapitre part des caractères présents dans son corpus, pas de tous les octets possibles. Un mot nouveau reste encodable si ses caractères sont connus ; un caractère absent du vocabulaire provoque une erreur. « Aucun mot inconnu » n'est donc pas une garantie sur n'importe quel texte.

Des vecteurs proches montrent ici une proximité d'usage, pas une compréhension générale des animaux. La séparation des fenêtres évite leur chevauchement entre entraînement et validation ; elle ne suffit pas, à elle seule, à garantir l'indépendance de toute la préparation des données.

## Ce qu'on en déduit

**L'objectif pédagogique est atteint : rendre visible le passage du texte aux exemples d'apprentissage.** Les identifiants ne portent pas de sens par leur valeur numérique ; les vecteurs sont appris à partir de la tâche et du corpus.

La suite est déjà réalisée dans [`03_transformer`](../03_transformer/bilan.md). Le passage à un corpus plus important est traité dans [`06_corpus`](../06_corpus/bilan.md).

Un prolongement facultatif serait de comparer les trois découpages sur un même petit texte hors corpus, contenant des accents et des mots nouveaux : que conserve chacun, que perd-il, que refuse-t-il ? Cette comparaison n'est pas engagée ici.
