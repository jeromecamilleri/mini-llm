# 06 — Du corpus aux expériences sur un GPT

## L'essentiel en 30 secondes

Les 17 leçons couvrent la préparation des livres, le tokenizer BPE, l'entraînement du GPT, la génération et les expériences sur le filtrage et le théâtre. **Le parcours est implémenté et les expériences sont consignées.** Le modèle produit du texte plausible, mais n'est pas devenu un assistant conversationnel fiable.

Lire le [bilan](bilan.md) pour les résultats et limites, le [suivi](suivi_experiences.md) pour les réglages et mesures, et le [guide pratique](guide_pratique.md) pour les commandes.

## Parcours

| Leçon | Sujet | État |
|---|---|---|
| 1 | extraire le texte d'un `.mobi` / `.azw3` | réalisé sur le corpus, après les premiers essais sur 3 livres |
| 2 | nettoyer (en-têtes, lettrines, espaces) | réalisé sur le corpus, après les premiers essais sur 3 livres |
| 3 | métadonnées et statistiques par livre | fait |
| 4 | repérer les livres suspects (triage) | fait |
| 5 | tokenizer BPE rapide sur le corpus | fait |
| 6 | tokeniser le corpus, livres de validation | fait |
| 7 | entraîner un GPT sur les livres | réalisé : référence, variantes et P4 + théâtre ; résultats dans le suivi |
| 8 | générer du texte (température, Top-K, Top-P) | fait |
| 9 | tracer la courbe d'apprentissage | fait |
| 10 | parler au modèle (chat simplifié) | fait |
| 11 | filtrer le bruit du corpus (expérience D) | fait |
| 12 | tokeniser le texte filtré (`train_v2.bin`) | fait |
| 13 | ce que le modèle a mis dans ses embeddings (cosinus, voisins, ACP) | fait |
| 14 | A et D sur une validation filtrée (le test était-il équitable ?) | fait |
| 15 | Perte sur toute la validation, fenêtre glissante, bits par octet | fait |
| 16 | Nettoyer le théâtre importé (Claire, TheatreGratuit) : format, didascalies, texte déformé | fait |
| 17 | Tokeniser le théâtre, réserver des dialogues de validation | fait |

## Expériences : ne pas confondre réalisé et restant à explorer

La référence, B (contexte), A (taille), D (filtrage), P4 et P4 + théâtre ont été entraînés et évalués. P1 et P2 ont été arrêtés volontairement avant la durée prévue. P3 (têtes), C (durée) et E (réglages) restent des pistes, pas des lancements engagés. Ces noms appartiennent au suivi corpus, pas au programme initial ni au Sudoku.

Les comparaisons systématiques de domaines, volumes et langues du [programme initial](../../docs/programme_initial.md) ne sont pas toutes réalisées : ce programme ne peut pas être considéré comme entièrement accompli.

Le théâtre améliore la prédiction des dialogues dans les mesures consignées, mais cela ne démontre pas une capacité à répondre correctement aux questions.

## Organisation

`scripts/` contient les leçons, `fiches/` leurs explications, et `tools/` les modules réutilisables : lecture MOBI, nettoyage, BPE, filtrage et chargement des données.

Le bilan, le suivi des expériences et le guide pratique sont à la racine de ce même chapitre, à côté de ce README. [Retour au parcours du projet](../../README.md).

Depuis la racine du dépôt : `.venv/bin/python src/06_corpus/scripts/01_extraction.py` (nécessite vos propres fichiers dans `datasets/originals/`). Les scripts d'entraînement ne sont pas des vérifications : consulter les réglages et choisir un nom d'expérience distinct avant de les lancer.

Les livres sont protégés par le droit d'auteur : ils restent en local, jamais commités (voir `.gitignore`).
