# Fiche 11 — BM25 contre bge-m3 (vrais embeddings) et recherche hybride

Leçon : `scripts/11_bm25_contre_bge.py`. Journal : `logs/08_rag_wikipedia/rag_11_bm25_contre_bge.txt`.

## L'essentiel en 30 secondes

- La leçon 10 a déplacé le goulot vers la **recherche** : la bonne phrase n'est dans le contexte que pour 75 questions sur 88.
- On remplace BM25 (mots en commun) par `bge-m3` (vecteurs de sens, 1 024 dimensions, servi par Ollama). Seul le calcul des vecteurs est délégué ; le cosinus, le classement et la fusion sont faits à la main (NumPy).
- Résultat sur 73 questions de développement : la preuve est dans les 3 premiers passages **60 fois avec bge contre 47 avec BM25** (16 gagnées, 3 perdues, p = 0,004). L'hybride (fusion de rangs) fait 59, sans aucune perte.
- Décision (règle écrite avant) : **bge remplace BM25** pour la recherche. Contraste avec la leçon 08 (preuve au rang 3 sur 73 questions) : les vecteurs de notre mini-GPT en trouvaient 13 ou 14, BM25 47, bge 60. Un encodeur entraîné pour chercher fait donc 13 questions de mieux que BM25 et environ 46 de mieux que les vecteurs du mini-GPT, qui prédit le mot suivant et n'a pas été entraîné à retrouver un passage.
- Prix : 21 minutes de GPU pour encoder 28 377 passages (31 Mo de texte).

## Vocabulaire

- **Embedding** : vecteur de nombres qui représente le sens d'un texte ; deux textes de sens proche ont des vecteurs proches.
- **Cosinus** : mesure de proximité entre deux vecteurs (1 = même direction).
- **Fusion de rangs (RRF)** : score = 1/(60 + rang BM25) + 1/(60 + rang bge) ; le 60 est la valeur usuelle, non réglée ici.

## Résultats (preuve annotée aux rangs 1, 3, 10)

| Questions | Méthode | @1 | @3 | @10 |
|---|---|---|---|---|
| 73 développement | BM25 | 34 | 47 | 59 |
| | bge | **44** | **60** | **70** |
| | hybride | 42 | 59 | 64 |
| 20 confirmation (contrôle) | BM25 | 14 | 18 | 19 |
| | bge | 16 | 19 | 20 |
| | hybride | 16 | 19 | 19 |

- Au rang 3, BM25 ∪ bge trouve 63/73 : bge trouve seul 16 questions, BM25 seul 3. Trois questions ne sont trouvées par aucun (D07, D44, D67 : abeilles, lapin en Australie, James Webb).
- Contrôle : 200/200 passages se retrouvent eux-mêmes.
- Le contrôle sur la confirmation va dans le même sens (19 contre 18), sans valeur statistique à 20 questions.

## Ce qu'on en déduit

1. Pour **chercher**, un bon encodeur de sens bat BM25 sur nos questions reformulées. Un encodeur bien entraîné compte, la taille d'un mini-GPT ne suffit pas.
2. L'hybride n'ajoute rien à bge seul au rang 3 (59 contre 60) : on garde bge, plus simple. BM25 reste utile quand le sujet est un nom rare ou un nombre exact.
3. **Coût** : 1 254 s pour 28 377 passages, soit environ 23 passages par seconde sur la GTX 1070. Extrapolation (non mesurée) pour Wikipédia français entier : plusieurs dizaines de millions de passages, donc de l'ordre de **deux semaines** de calcul sur cette carte, contre quelques minutes pour indexer BM25. À cette échelle, on utilise des GPU de centre de données et un petit encodeur.
4. L'effet sur la **réponse finale** n'est pas mesuré ici : il faudra refaire la leçon 10 avec les passages de bge.

## Limites

73 questions, un seul encodeur, aucune relecture des preuves annotées (une phrase équivalente non annotée compte pour un échec). bge-m3 a peut-être vu Wikipédia à l'entraînement. Le passage encodé contient le titre et la section ; BM25 est ici indexé sur le texte seul, comme à la leçon 08 (mêmes chiffres 34/47/59). Le test fermé n'est pas utilisé.

## Essayer soi-même

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/09b_questions_interactives.py
```
Commandes : `:bm25 | :bge | :hybride` (recherche) et `:ajuste | :base | :llama | :qwen` (lecteur). Exemple : « Qui a inventé le téléphone ? » ; l'article n'existe pas dans l'export : avec Qwen, la source ne contient rien d'utile et il le dit, alors que sans document il répond « Alexander Graham Bell » de mémoire.
