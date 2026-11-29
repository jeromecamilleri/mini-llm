# Leçon 8 — La recherche vectorielle avec les embeddings du GPT

## L'essentiel en 30 secondes

BM25 compare des **mots**. La recherche vectorielle compare des **vecteurs** : chaque texte devient une liste de 384 nombres (la moyenne des vecteurs de ses tokens), et on cherche les passages dont le vecteur pointe dans la même direction que celui de la question (**similarité cosinus**). On a testé si les vecteurs que notre GPT a appris en prédisant des tokens servent à **chercher**. Réponse : **non**. Sur les 73 questions de développement, BM25 trouve la preuve dans les 3 premiers résultats 47 fois ; la meilleure variante vectorielle, 14 fois.

[Script](../scripts/08_recherche_vectorielle.py) · [Sortie](../../../logs/08_rag_wikipedia/rag_08_recherche_vectorielle.txt) · [Parcours](../README.md)

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/08_recherche_vectorielle.py
```

## 1. Les idées

- **Embedding :** vecteur de nombres associé à un token. Notre GPT en apprend un par token (`emb_mots`).
- **Vecteur d'un texte :** moyenne des vecteurs de ses tokens (« mean pooling »). Exemple : « le chat dort . » → moyenne des vecteurs de « le », « chat », « dort », « . ».
- **Statique :** moyenne des embeddings d'entrée, sans contexte (un sac de mots appris).
- **Contextuelle :** moyenne des états de sortie du GPT, qui tiennent compte des voisins, mais qui servent à prédire le token **suivant**, pas à résumer le texte.
- **Cosinus :** produit de deux vecteurs ramenés à la longueur 1 ; proche de 1 = même direction.
- **Centrage :** retirer le vecteur moyen de tous les passages. Sans cela, les vecteurs d'un GPT pointent presque dans la même direction (cosinus moyen entre deux passages : 0,32 en statique, 0,66 en contextuel), donc le tri est peu discriminant. Après centrage, ce cosinus tombe à 0,001.

## 2. Résultats (73 questions de développement, preuve annotée)

| Méthode | Rang 1 | Rang 3 | Rang 10 |
|---|---|---|---|
| **BM25** (référence, identique à la leçon 04) | 34/73 | **47/73** | 59/73 |
| vecteurs statiques | 7/73 | 13/73 | 21/73 |
| statiques centrés | 7/73 | 14/73 | 22/73 |
| contextuels | 2/73 | 7/73 | 11/73 |
| contextuels centrés | 1/73 | 3/73 | 8/73 |

- **Contrôle de l'implémentation :** un passage se retrouve lui-même au rang 1 dans 200/200 cas, pour les quatre variantes. Le code n'est donc pas en cause.
- **Contre BM25 au rang 3 :** 1 question gagnée pour 34 à 45 perdues, p < 0,001. L'union BM25 + vecteurs donne 48/73 (+1) : aucune complémentarité utile.
- **Centrer** aide un peu en statique (13 → 14), et **fait baisser** en contextuel (7 → 3).

## 3. Décision (règles écrites avant la mesure)

« Les vecteurs du GPT ne servent pas à chercher (ni seuls, ni en complément). » On garde BM25.

## 4. Ce qu'on en déduit

- Un GPT entraîné à prédire le token suivant n'apprend pas des vecteurs faits pour **comparer des sens** : ses états de sortie encodent surtout « quel mot vient après ». Les vecteurs statiques, plus proches du sac de mots, font mieux que les contextuels.
- Les moteurs vectoriels du commerce utilisent des modèles entraînés **pour la recherche** (paires question/passage, perte contrastive). Notre GPT de 17,8 M de paramètres, entraîné sur des livres, n'a jamais vu cette tâche.

## 5. Limites et suite possible (non lancée)

- Passages tronqués à 256 tokens ; pas de pondération des mots fréquents (IDF) dans la moyenne.
- Piste pédagogique, **une variable à la fois** : entraîner un petit encodeur à part avec une perte contrastive sur des paires (question à trou, passage source) fabriquées comme en 07a. Cela ouvrirait une leçon sur l'apprentissage de représentations, mais sort de la question du chapitre.
- Le test fermé n'a pas été ouvert.
