# Leçon 3 — Rechercher avec BM25

## L'essentiel en 30 secondes

Parmi 28 377 passages, on cherche ceux qui ressemblent à la question. **BM25** donne un score à chaque passage d'après les mots qu'il partage avec elle : un mot rare compte beaucoup, un mot courant presque pas, et un passage très long est un peu pénalisé.

C'est une recherche **lexicale** : elle compare des mots écrits, pas des sens. Elle n'utilise pas le GPT, n'entraîne rien et ne dit pas si un passage contient la réponse.

[Script](../scripts/03_recherche_bm25.py) · [Module](../tools/bm25.py) · [Vérifications](../scripts/03b_tests_bm25.py) · [Journal](../../../logs/08_rag_wikipedia/rag_03_bm25.txt) · [Parcours](../README.md)

## 1. Le principe sur « le chat dort . »

Question : « Où dort le chat ? ». Un passage qui contient « chat » et « dort » obtient des points pour chacun. Les petits mots (« où », « le ») apparaissent presque partout : ils rapportent très peu. Le passage « le chat dort dans la cuisine » gagne donc sans que le programme comprenne rien : il a seulement reconnu des mots.

## 2. Les trois ingrédients

| Ingrédient | Question posée | Effet |
|---|---|---|
| **IDF** (*inverse document frequency*, rareté d'un mot) | Dans combien de passages ce mot apparaît-il ? | « de » (24 578 passages) pèse 0,14 ; « photosynthèse » (84) pèse 5,82 |
| **Saturation** (`k1 = 1,5`) | Combien de fois le mot est-il répété ? | Trois « chat » aident plus qu'un, trente n'aident pas dix fois plus |
| **Longueur** (`b = 0,75`) | Le passage est-il plus long que la moyenne (55,6 mots) ? | Un passage long doit contenir plus de preuves pour égaler un court |

La formule complète est dans l'en-tête de [`bm25.py`](../tools/bm25.py). Les valeurs 1,5 et 0,75 sont des réglages usuels, **non optimisés ici**.

## 3. L'index inversé

Parcourir 28 377 passages pour chaque question serait inutile. On construit une fois une table « mot → passages qui le contiennent », comme l'index à la fin d'un livre. Pour une question, on ne regarde que les passages liés à ses mots. Sur ce corpus : 65 716 mots distincts, index en environ 2 s, réponse en 30 à 65 ms.

La **normalisation** met en minuscules et retire les accents ; elle ne ramène pas « chats » à « chat ». Les mots vides ne sont pas supprimés : l'IDF réduit déjà leur poids.

## 4. Ce que le premier essai a montré

| Question | Résultat | Lecture |
|---|---|---|
| Quel gaz les plantes absorbent-elles pendant la photosynthèse ? | Nébuleuse, Chlorophylle, puis Photosynthèse | « absorbent », « gaz » et « elles » (de « absorbent-elles ») pèsent plus que « photosynthèse » dans le premier passage |
| Où vit le chat domestique ? | Trois passages de l'article Chat | Bon article, mais dénomination et domestication : aucun ne parle de l'habitat |
| Quelle est la température à la surface du Soleil ? | Pluton, Soleil, Naine blanche | Écart de 0,08 point entre les deux premiers ; les mots communs ne suffisent pas à départager |
| À quoi sert la sève des arbres ? | Léopard, Arbre, Abies alba | « sert » ramène un passage sur les pattes du léopard |

Ces quatre cas sont des **exemples lus à la main**, pas un taux de réussite. Aucun réglage n'a été modifié pour les améliorer.

## 5. Vérifier la formule

Huit contrôles sur des passages inventés vérifient la normalisation, le poids des mots rares, un score recalculé à la main, la pénalité de longueur, la saturation et l'ordre déterministe des résultats. Les contributions affichées par mot s'additionnent exactement au score.

`.venv/bin/python src/08_rag_wikipedia/scripts/03b_tests_bm25.py`

## Ce qu'on en déduit

BM25 est rapide, transparent (chaque score s'explique mot par mot) et suffisant pour une première recherche. Ses faiblesses sont visibles : il ignore les synonymes, se laisse attirer par des mots fréquents dans la question (« absorbent », « sert ») et confond sujet et réponse.

On ne sait pas encore à quelle fréquence un passage utile arrive dans les premiers rangs. La [leçon 04](../README.md) construira des questions annotées avec leurs passages justificatifs et comparera BM25 à un passage tiré au hasard, avant toute génération par le GPT.
