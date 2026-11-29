# Fiche 09 — Bilan : le test fermé et tes propres questions

Leçons : `scripts/09_bilan_rag.py` (test fermé), `scripts/09b_questions_interactives.py` (tes questions).

## L'essentiel en 30 secondes

- Le **test fermé** (40 questions jamais vues pendant les réglages) a été ouvert **une seule fois**.
- Le mini-GPT ajusté avec Wikipédia répond correctement en première ligne à **2 questions sur 30** (sans document : 0/30). Avec la phrase de preuve donnée à la main : 5/27.
- Verdict fixé avant la mesure : **« Wikipédia aide un peu, non démontré »** (p = 0,5 : 2 gains, 0 perte, trop peu de cas).
- La recherche BM25 fonctionne mieux que la lecture : la bonne phrase est dans les 3 premiers passages 14 fois sur 30 (47 %), dans les 10 premiers 21 fois sur 30.
- Goulot d'étranglement : **lire** le passage, pas le trouver. Le modèle (17,8 M de paramètres, contexte de 256 tokens) est trop petit.

## Vocabulaire

- **Test fermé** : questions mises de côté, ouvertes une fois pour la note finale. Si on règle quelque chose après les avoir vues, la note ne vaut plus rien.
- **Première ligne** : seule la première ligne générée est évaluée ; le modèle recopie ensuite des lignes parasites (« C'est la Terre… »).
- **Test des signes** : on compte les questions gagnées et perdues entre deux situations ; p est la probabilité d'un tel écart par hasard.

## Résultats (30 questions répondables)

| Situation | 1re ligne |
|---|---|
| base, sans document | 0/30 |
| base + RAG | 0/30 |
| ajusté, sans document | 0/30 |
| **ajusté + RAG** | **2/30** (« trois » pour la comète ; « Solanacées » pour la tomate) |
| ajusté + phrase de preuve | 5/27 |

Sur les 10 questions **sans réponse**, l'ajusté dit « Je ne sais pas » en première ligne 7 fois sans document, 5 fois avec RAG : le document le pousse à inventer. Sur les 30 répondables, il dit « Je ne sais pas » à tort 13 à 14 fois.

Développement : ajusté + RAG 6/88 (≈ 7 %) ; test : 2/30 (≈ 7 %). Même ordre de grandeur : le résultat n'était pas un accident de réglage, il est simplement faible.

## Ce qu'on en déduit

1. Sur ce modèle, Wikipédia ne donne pas encore de connaissance exploitable : l'effet est positif mais non démontré.
2. La chaîne **recherche → contexte → lecture** casse à la lecture. Même avec la phrase de preuve seule, 5 réussites sur 27.
3. Le fine-tuning apprend le format (réponse courte, « Je ne sais pas ») bien plus que la compréhension.
4. Pistes : un modèle plus grand ou plus long en contexte, des questions plus simples (nombre ou nom propre écrit tel quel), un encodeur de recherche entraîné séparément. Une seule variable à la fois.

## La chaîne complète : où elle casse

Répondre juste demande que **tous** les maillons réussissent : corpus (le sujet est-il dans les articles ?) → découpage → recherche BM25 (solide : 14/30 au top 3) → contexte (distracteurs, 256 tokens) → **lecture (maillon faible : 5/27 même avec la phrase de preuve)** → format de sortie (pas de fin apprise, lignes parasites) → honnêteté (« Je ne sais pas » à tort ou invention).

Tableau détaillé et pistes d'amélioration (non testées) : `bilan.md`.

Exemples observés en mode interactif :
- « Comment prépare-t-on une mayonnaise ? » : sujet absent, BM25 rend des passages sans rapport.
- « Qui a inventé le téléphone ? » : le modèle recopie « Isaac Newton », un nom propre lu dans un mauvais passage.
- « Quelle est la planète la plus proche du Soleil ? » : la bonne phrase est au rang 3, mais le rang 1 contient « Mercure, et non Vénus » ; le modèle répond « Vénus ».
- « Quel volcan est le plus haut sommet du Japon ? » : la réponse (mont Fuji) est dans le contexte, noyée parmi d'autres « plus haut » ; réponse « Je ne sais pas ».
- Sortie « la mer » suivie de « C'est le Danube… » : seule la première ligne compte, et elle est ici tronquée (« la mer Noire » attendu).

## Faire ses propres tests

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/09b_questions_interactives.py
.venv/bin/python src/08_rag_wikipedia/scripts/09b_questions_interactives.py "Dans quelle mer la Seine se jette-t-elle ?"
```

Le script montre les 3 passages trouvés, le contexte donné au modèle, puis la réponse avec et sans Wikipédia. Commandes : `:base`, `:ajuste`, `:aide`, `:q`. Ces essais sont libres : ils ne modifient pas le bilan du test fermé.

Exemple réel : « Dans quelle mer la Seine se jette-t-elle ? » — BM25 trouve la phrase (« La Seine se jette dans la Manche… »), le modèle répond « Je ne sais pas. » Le défaut est bien la lecture.

Les sujets connus sont les 196 articles de l'export ; hors de ceux-ci, BM25 rend des passages sans rapport.

Journaux : `logs/08_rag_wikipedia/rag_09_bilan_rag.txt`, `rag_09_sorties_test.json`.
