# Leçon 6 — Comparer les réponses

## L'essentiel en 30 secondes

Les leçons 4 et 5 ont vérifié la recherche et le contexte, sans jamais faire parler le GPT. Ici on le fait répondre à 88 questions dans trois situations : **sans document**, avec **la phrase de preuve** (le meilleur contexte possible) et avec le **RAG** de la leçon 05. Résultat : **0/88, 0/88 et 1/88**. Même quand la bonne phrase est sous ses yeux, ce petit GPT ne la reformule pas. Le problème n'est donc pas la recherche, c'est le modèle.

[Script](../scripts/06_comparer_reponses.py) · [Sortie complète](../../../logs/08_rag_wikipedia/rag_06_comparer_reponses.txt) · [Parcours](../README.md)

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py
```

## 1. Pourquoi trois situations ?

Fil rouge : « Où dort le chat ? » avec la source « le chat dort dans la cuisine. ».

| Situation | Ce qu'elle isole |
|---|---|
| Sans document | Le plancher : ce que le GPT sait ou devine seul |
| Phrase de preuve | Le plafond : le GPT sait-il **lire** une source qui contient la réponse ? (c'est un **oracle** : la phrase est choisie grâce à l'annotation, ce qu'un vrai système ne peut pas faire) |
| RAG | Le système réel : recherche + contexte de la leçon 05 |

Si la phrase de preuve échoue, aucune amélioration de la recherche ne peut aider.

## 2. Mesure (fixée avant de lancer)

- Génération **gloutonne** (token le plus probable), 24 tokens : résultat reproductible.
- Réussite : une réponse acceptée apparaît **comme mot entier** dans les 24 tokens. Mesure indulgente.
- 93 questions répondables ; 5 exclues car la phrase de preuve ne tient pas dans le budget ou contient un caractère inconnu (D01, D14, D64, D65, D73) : **88 comparables**. Le test fermé reste fermé.
- Test des signes entre situations, seuil p < 0,05.

## 3. Résultats

| Situation | Réponse acceptée | « ne sais pas » | Réponse présente dans la source |
|---|---|---|---|
| Sans document | 0/88 (0 % – 4 %) | 57 | 0 |
| Phrase de preuve | 0/88 (0 % – 4 %) | 14 | 88 |
| RAG | 1/88 (0 % – 6 %) | 7 | 75 |

Écarts : sans document → RAG : 1 gagnée (D11), 0 perdue, p = 1 ; sans document → phrase de preuve : 0 / 0. **Rien n'est démontré.**

## 4. Ce qu'on observe

- Sans document, le GPT répète « Je ne sais pas » (57 fois sur 88) : il suit la consigne, sans savoir.
- Avec la source, il répond **autre chose** : il recopie des bouts (« la photo », « les États-Unis ») ou boucle. La réponse est dans le prompt 88 fois sur 88, il ne la copie pas.
- Le contexte réduit le refus (57 → 14, 7) : il **change** la sortie, mais ne la rend pas juste.

## 5. Ce qu'on en déduit

- **Le goulot est le GPT**, pas la recherche : avec l'oracle, 0 réponse juste.
- Les leçons 4 et 5 restent valides (la preuve arrive bien dans le contexte), mais leur gain ne se verra pas dans la réponse tant que le modèle ne sait pas lire une source.
- Ce modèle a appris à prédire des livres, pas à répondre à des questions depuis un texte : on ne lui a jamais montré le format « source → question → réponse ».
- Le seul succès (D11) est probablement fortuit.

## Limites

- Génération gloutonne et 24 tokens seulement ; un autre réglage pourrait montrer autre chose, mais l'écart serait à tester séparément.
- Mesure par présence du mot : elle ne juge pas la cohérence.
- Un seul checkpoint a été essayé.
