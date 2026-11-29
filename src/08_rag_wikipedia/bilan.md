# Bilan du chapitre 08_rag_wikipedia

## Question posée

Un mini-GPT de 17,8 M de paramètres peut-il répondre à des questions sur des articles Wikipédia français en lisant des passages retrouvés, sans être agrandi ?

## Réponse

**Pas de façon fiable.** Sur le test fermé (30 questions répondables), le modèle ajusté avec RAG obtient 2/30 en première ligne contre 0/30 sans document (p = 0,5, non démontré). Développement : 6/88. Avec la phrase de preuve donnée à la main : 5/27.

## Ce qui a fonctionné

- Recherche BM25 explicable sur 196 articles / 28 377 passages : preuve dans les 3 premiers rangs 47/73 (développement) et 14/30 (test).
- Fine-tuning de lecture (leçon 07) : phrase de preuve de 0/88 à 16/88, au prix d'un oubli ; réglage retenu : cumul 2 500 à trous + 2 500 PIAF, 3 époques, LR 1e-4.
- Méthode : règles de décision écrites avant chaque mesure, un seul changement par essai, test ouvert une fois.

## Ce qui n'a pas fonctionné

- Vecteurs du GPT pour la recherche (leçon 08) : nettement inférieurs à BM25.
- Plus de pas ou d'exemples : plateau ; le plafond est la taille du modèle.
- Abstention : avec document, le modèle s'abstient moins sur les questions sans réponse (5/10 contre 7/10).

## Contre-épreuve avec des modèles ouverts (leçon 10)

Mêmes contextes donnés à `llama3.2:3b` et `qwen3:8b` (Ollama) : RAG 66/88 et 72/88 contre 6/88 pour le mini-GPT, p < 0,001. Le goulot était donc bien la capacité de lecture ; le plafond se déplace vers la recherche (la réponse est dans la source pour 75/88 questions seulement). Détails : `fiches/10_plafond_modeles_ouverts.md`.

## Recherche : bge-m3 contre BM25 (leçons 11 et 10b)

bge-m3 (Ollama) place une preuve dans les 3 premiers passages pour 60/73 questions de développement contre 47 pour BM25 (16 gagnées, 3 perdues, p = 0,004) ; l'hybride n'est pas meilleur. Coût : 1 254 s d'encodage pour 28 377 passages. Mais sur la réponse finale (leçon 10b, mêmes lecteurs et contextes), le gain est petit et non démontré : llama 66 → 72/88, qwen 72 → 76/88 (p = 0,26 et 0,34). La recherche n'est donc plus le seul plafond : la troncature à 256 tokens et la lecture comptent encore.

## Limites

30 questions : intervalles de Wilson très larges (ajusté + RAG 2 %–21 %). La mesure « mot entier » surestime d'environ un quart. Une seule graine. Les 196 articles ne couvrent qu'un domaine restreint.

## La chaîne complète : où elle casse

Répondre à une question précise demande une chaîne ; le résultat final est le produit de tous les maillons. Chaque maillon a été mesuré un à la fois.

| Maillon | Rôle | Ce qui a été observé |
|---|---|---|
| 1. Corpus | Avoir les bons articles | 196 articles, 28 377 passages. Sujet absent (mayonnaise, téléphone) : réponse impossible, le modèle invente. |
| 2. Découpage | Passages courts et autonomes | Les phrases longues (plus de 40 mots) restent difficiles à lire. |
| 3. Recherche (BM25) | Retrouver le bon passage | Preuve dans le top 3 : 47/73 (développement), 14/30 (test). Les vecteurs du GPT font bien moins bien (13-14/73) ; bge-m3 fait mieux : 60/73 au rang 3 (leçon 11). |
| 4. Contexte | Tenir dans 256 tokens | Environ 150 tokens de source ; les passages voisins servent de distracteurs (phrase « non Vénus » pour Mercure). |
| 5. Lecture | Repérer la réponse dans le contexte | **Maillon faible** : 5/27 même avec la phrase de preuve seule ; mots rares mal recopiés (« le mur Fuji »). |
| 6. Format de sortie | Répondre court et s'arrêter | Pas de fin de réponse apprise : lignes parasites après la première ; seule la première ligne est notée. |
| 7. Honnêteté | « Je ne sais pas » à bon escient | S'abstient à tort 14 fois sur 30 avec document ; invente quand le passage est faux (Newton pour le téléphone). |

Conclusion : le goulot n'est pas la recherche mais la **capacité de lecture** du modèle (17,8 M de paramètres, T_max = 256). Le fine-tuning apprend surtout le format, peu la compréhension.

## Pistes d'amélioration (non testées)

Ce sont des propositions, pas des résultats. Chacune est une nouvelle expérience : une seule variable, règles écrites avant, mesure sur le développement et non sur le test déjà ouvert.

| Piste | Maillon visé | Idée |
|---|---|---|
| Ne donner que la meilleure phrase, pas trois passages | 4, 5 | Moins de distracteurs ; la phrase de preuve seule aide parfois. |
| Raccourcir ou couper les phrases longues | 2, 5 | Phrases plus faciles à lire pour un petit modèle. |
| Marque de fin de réponse dans le fine-tuning | 6 | Le modèle apprend à s'arrêter ; plus de lignes parasites. |
| Seuil de score BM25 → « sujet absent » | 1, 7 | Évite d'inventer à partir de passages sans rapport. |
| Exemples de réponse « Je ne sais pas » avec passage faux | 7 | Apprendre à refuser quand le document ne répond pas. |
| Modèle plus grand ou contexte plus long | 5 | Seule piste qui s'attaque au plafond ; coûteuse sur GTX 1070, à chiffrer d'abord. |
| Encodeur de recherche contrastif séparé | 3 | Éventuellement combiné à BM25 (l'union des deux couvre 48/73 au rang 3). |
| Mélange de livres pendant le fine-tuning | 6 | Réduit l'oubli ; priorité faible. |

Détails : `suivi_experiences.md`, `fiches/09_bilan_rag.md`.
