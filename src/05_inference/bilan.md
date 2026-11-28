# Bilan — `05_inference`

## L'essentiel en 30 secondes

**Les 3 leçons sont réalisées.** On recharge les modèles, on génère du texte token après token et on règle le tirage sans réentraîner.

La surprise du chapitre est importante : le checkpoint ayant la meilleure perte de validation n'est pas celui qui produit le plus de phrases conformes à la petite grammaire du corpus. Une mesure ne résume pas toutes les qualités d'un modèle.

[Leçons et scripts](README.md) · [Parcours du projet](../../README.md)

## Ce qui est construit

La génération est **autorégressive** : chaque token produit est ajouté à l'entrée du tour suivant. Le modèle ne relit que sa fenêtre de contexte.

La température rend les probabilités plus concentrées ou plus réparties. Top-K ne garde que les K candidats les plus probables ; Top-P garde les candidats nécessaires pour atteindre une probabilité cumulée donnée. Aucun de ces réglages ne modifie les poids appris.

Les leçons utilisent les fichiers écrits par `04_training/scripts/03_checkpoints.py`.

## Ce que les expériences ont montré

Chiffres consignés dans les fiches, pour les checkpoints de référence :

| Expérience | Observation | Ce qu'elle apporte |
|---|---|---|
| [Échantillonnage après `le chat`](fiches/02_echantillonnage.md) | Sur 2 000 tirages, 77,5 % de verbes à température 2 ; 100 % avec Top-K 3 ajouté | Le filtrage change les erreurs et la diversité, sans nouvel apprentissage |
| [Modèle non entraîné](fiches/03_comparaison.md) | 0 % de phrases conformes à la grammaire évaluée | Une architecture seule ne fournit pas les régularités du corpus |
| [Meilleur et dernier checkpoints](fiches/03_comparaison.md) | Meilleur : validation 0,960 et 90,6 % de phrases correctes ; dernier : 2,353 et 98,6 % | La perte sur la petite validation et le respect de la grammaire ne classent pas les modèles de la même façon |

## Les limites à garder

Les pourcentages de phrases correctes portent sur les phrases complètes extraites de 200 générations de 24 tokens ; les fins incomplètes ne sont pas notées. La grammaire vérifie une forme très simple, pas la vérité d'un propos ni sa cohérence sur un long texte.

Les 100 % de verbes concernent un prompt et un protocole précis : Top-K 3 ne garantit pas une génération entière sans erreur. La température ne crée pas de connaissances absentes des poids.

La fenêtre est de 4 tokens et le vocabulaire de 13 unités. Un mot comme `tigre` devient `<inc>` ; le modèle n'acquiert pas sa signification parce qu'on le met dans le prompt.

## Ce qu'on en déduit

**L'objectif pédagogique est atteint : distinguer ce que le modèle a appris, la manière de tirer sa réponse et la manière de la noter.** Le « meilleur modèle » n'existe qu'en référence à un critère et à des données.

Le passage aux livres et au théâtre est déjà réalisé dans [`06_corpus`](../06_corpus/bilan.md). Ce n'est plus une étape simplement annoncée pour plus tard.

Un prolongement facultatif serait de compter aussi les fins incomplètes et les répétitions dans la comparaison : le classement reste-t-il le même lorsque la mesure change ? Ce protocole élargi n'est pas engagé ici.
