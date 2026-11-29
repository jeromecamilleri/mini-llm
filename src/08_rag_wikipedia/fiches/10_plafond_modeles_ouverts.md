# Fiche 10 — Le plafond avec des modèles ouverts

Leçon : `scripts/10_plafond_modeles_ouverts.py`. Journal : `logs/08_rag_wikipedia/rag_10_plafond_modeles_ouverts.txt` ; sorties complètes : `rag_10_sorties_llama3.2_3b.json`, `rag_10_sorties_qwen3_8b.json`.

## L'essentiel en 30 secondes

- On donne **les mêmes contextes** que ceux du mini-GPT (mêmes 88 questions, mêmes passages BM25, même budget de 256 tokens) à deux modèles ouverts : `llama3.2:3b` (3 milliards de paramètres) et `qwen3:8b` (8 milliards), via Ollama.
- Résultat : avec le RAG, ils répondent juste à **66/88** (llama) et **72/88** (qwen), contre **6/88** pour notre mini-GPT.
- Sans document : 14/88 et 28/88 (ils savent un peu par cœur). Le RAG ajoute donc **+52** et **+44** réussites.
- Conclusion : le maillon faible du chapitre était bien la **capacité de lecture** du modèle, pas la recherche. Avec le même BM25, un modèle plus grand lit.

## Vocabulaire

- **Ollama** : programme local qui fait tourner des modèles ouverts ; le script l'appelle par HTTP (`localhost:11434`), sans nouvelle bibliothèque Python.
- **Modèle à réflexion** : modèle qui écrit un raisonnement avant sa réponse. Désactivé ici (`think: false`) pour avoir une réponse courte, comparable.
- **Quantification 4 bits (Q4)** : poids stockés sur 4 bits pour tenir en mémoire ; léger biais possible.
- **Instrument de mesure** : ces modèles ne sont pas « faits main » ; ils servent de point de comparaison, ils ne remplacent pas le parcours.

## Résultats (88 questions, première ligne ; règles écrites avant)

| Situation | mini-GPT ajusté | llama3.2:3b | qwen3:8b |
|---|---|---|---|
| sans document | 0/88 | 14/88 | 28/88 |
| RAG (3 passages) | 6/88 | **66/88** (75 %) | **72/88** (82 %) |
| phrase de preuve | 16/88 | 74/88 | 84/88 |

La réponse figure dans la source du RAG pour 75/88 questions : c'est le plafond de la recherche. Qwen en réussit 72 : il lit presque tout ce que BM25 lui donne. Le plafond est désormais la **recherche** (13 questions sans la bonne phrase), plus la lecture.

Tests des signes : RAG contre mini-GPT : 60 gagnées, 0 perdue (llama) ; 66 gagnées, 0 perdue (qwen) ; p < 0,001. Sans document → RAG : 56 gagnées et 4 perdues (llama), 49 et 5 (qwen). Phrase de preuve contre RAG : 18 et 10 (llama, p = 0,185, non démontré) ; 12 et 0 (qwen, p < 0,001 : la phrase seule aide encore un peu).

## Ce qu'on en déduit

1. Le résultat négatif du mini-GPT vient de sa **taille** : avec exactement la même entrée, les modèles ouverts répondent juste dans la plupart des cas.
2. Le RAG aide nettement les modèles ouverts ; le gain est visible même quand ils savent déjà un peu (Qwen sans document : 28/88).
3. Le goulot se déplace vers la **recherche** : 13 questions sur 88 n'ont pas la bonne phrase dans le contexte.
4. Une réponse jugée fausse n'est pas toujours fausse : « sud du Pérou » pour « Andes » ou « Amérique du Sud », « mer du Nord » pour la Seine (contexte piégé par les autres fleuves). La mesure par mot accepté est stricte.
5. Un modèle ouvert quantifié en 4 bits tourne sur la GTX 1070, en inférence seule.

## Limites

88 questions, un seul prompt, température 0, aucune relecture à la main des réussites (le « sans document » mesure aussi la mémoire du modèle). Le test fermé est déjà ouvert ; il n'est pas utilisé ici.

Piste suivante : améliorer la recherche (maillon 3), par exemple avec `bge-m3` (déjà dans Ollama) à comparer à BM25.
