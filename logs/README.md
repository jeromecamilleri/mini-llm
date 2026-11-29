# logs/ — mesures brutes des expériences

Un sous-dossier par chapitre, au nom identique à celui de `src/`. Les mesures restent ici, les explications dans `src/<chapitre>/` (fiches, `suivi_experiences.md`).

| Dossier | Contenu |
|---|---|
| `01_fundamentals/` | courbes des leçons 01 (activations, perceptron) |
| `04_training/` | courbe d'entraînement du mini-corpus d'animaux |
| `06_corpus/` | pertes d'entraînement (`entrainement_*.csv`), sorties, validations, embeddings |
| `07_sudoku_rl/` | essais REINFORCE, références A et B (`sudoku_*`) |
| `08_rag_wikipedia/` | journaux des leçons et essais du RAG (`rag_*`) |

**Conventions**
- Un script qui écrit ici crée son sous-dossier et garde un nom d'expérience distinct : on n'écrase pas une mesure de référence.
- Les liens se font avec le chemin complet, par exemple `logs/08_rag_wikipedia/rag_04_evaluer_recherche.txt` ; depuis une fiche, `../../../logs/<chapitre>/<fichier>`.
- Déplacer un fichier ici impose de corriger ses références : `grep -rn "logs/" src README.md notebooks`.
- Les petits `csv`, `txt` et `png` sont suivis par Git ; ni livres, ni extraits protégés, ni checkpoints.
