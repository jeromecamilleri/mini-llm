# mini-llm

Laboratoire pédagogique : construire un petit modèle de langage de type GPT **à la main** (NumPy, puis PyTorch), l'entraîner sur ses propres livres, et mesurer comment le corpus et les réglages changent le résultat.

## L'essentiel en 30 secondes

**État au 28 novembre 2026.** Le parcours du neurone au mini-GPT est réalisé et ses expériences pédagogiques sont documentées. Les modèles sur les livres et le théâtre ont été entraînés et évalués. Le Sudoku a permis d'étudier l'apprentissage avec oracle, mais l'objectif de résolution autonome n'est pas atteint : les essais sont arrêtés à ce stade.

La suite est [`08_rag_wikipedia`](src/08_rag_wikipedia/README.md) : apporter des documents au mini-GPT sans augmenter sa taille. **Les leçons 01 à 04 sont réalisées : essai avec un document écrit à la main, préparation de 196 articles Wikipédia, recherche BM25 construite à la main, puis mesure sur 73 questions de développement : la bonne preuve est au rang 3 dans 47 cas sur 73.**

**Un chapitre = un endroit.** Son README donne accès aux leçons, au code, au bilan et, lorsqu'il y en a, aux expériences détaillées.

## Parcours

| Chapitre | Réalisation et résultat | Prendre du recul |
|---|---|---|
| [`01_fundamentals`](src/01_fundamentals/README.md) | 11 leçons : réseaux et gradients, NumPy puis PyTorch ; optimiseurs comparés et surapprentissage observé sur le XOR | [Bilan](src/01_fundamentals/bilan.md) |
| [`02_tokenizer`](src/02_tokenizer/README.md) | 5 leçons : caractères, mots, BPE, embeddings et séquences ; compression et proximités d'usage observées | [Bilan](src/02_tokenizer/bilan.md) |
| [`03_transformer`](src/03_transformer/README.md) | 7 leçons : attention, causalité et GPT NumPy complet ; poids non entraînés dans ce chapitre | [Bilan](src/03_transformer/bilan.md) |
| [`04_training`](src/04_training/README.md) | 3 leçons : GPT PyTorch, entraînement, validation et checkpoints ; apprentissage sur un mini-corpus, validation de seulement 7 tokens | [Bilan](src/04_training/bilan.md) |
| [`05_inference`](src/05_inference/README.md) | 3 leçons : génération, température, Top-K/Top-P ; validation et grammaire ne classent pas les checkpoints de la même façon | [Bilan](src/05_inference/bilan.md) |
| [`06_corpus`](src/06_corpus/README.md) | 17 leçons : 346 livres, préparation, entraînement et expériences, puis théâtre ; texte plausible, mais pas d'assistant fiable | [Bilan](src/06_corpus/bilan.md) |
| [`07_sudoku_rl`](src/07_sudoku_rl/README.md) | Environnements, réseau et évaluations A/B réalisés ; progrès avec oracle, autonomie presque nulle, essais arrêtés | [Conclusion](src/07_sudoku_rl/conclusion.md) |
| [`08_rag_wikipedia`](src/08_rag_wikipedia/README.md) | Leçons 01–11 réalisées : 196 articles, 28 377 passages, BM25 puis bge-m3, fine-tuning, test fermé, modèles ouverts ; le goulot passe de la lecture à la recherche | [Bilan](src/08_rag_wikipedia/bilan.md) |
| [`09_agents`](src/09_agents/README.md) | Leçons 00 à 06 réalisées (boucle, outils, contrôles, planification, mémoire, vérification des réponses) ; 07 à 09 non commencées | [Fiche 06](src/09_agents/fiches/06_verification.md) |

**Implémenté ne signifie pas objectif atteint.** Les bilans distinguent les mécanismes construits, les observations consignées et leurs limites. Les prolongements proposés ne sont pas des travaux engagés ; les chiffres viennent des fiches et suivis, pas de nouvelles mesures.

## Où trouver les choses ?

```text
src/<chapitre>/
├── README.md       # entrée du chapitre et parcours
├── bilan.md        # acquis et limites (conclusion.md pour le Sudoku)
├── fiches/         # explications par leçon
├── scripts/        # leçons exécutables
└── tools/          # modules réutilisables
```

Les chapitres qui en ont besoin regroupent aussi leur `suivi_experiences.md`, leurs guides et leurs spécifications au même endroit. Le Sudoku conserve ses rapports datés dans `audits/` et ses anciens plans dans `archives/` : ils éclairent l'historique, pas les travaux à lancer.

`docs/` contient seulement les documents transversaux : [installation PyTorch](docs/installation_pytorch.md) et [programme initial](docs/programme_initial.md). Ce programme est une archive ; ses « À faire » et ses lettres A–D ne décrivent pas l'avancement actuel.

Les mesures brutes restent dans `logs/<chapitre>/` (un sous-dossier par chapitre, au nom identique à celui de `src/`), les illustrations dans `img/`. Les données et modèles ne sont pas déplacés.

## Lancer une leçon

```bash
pip install -r requirements.txt
python src/01_fundamentals/scripts/a_la_main/01_neurone.py
```

Matériel visé : GPU GTX 1070 (8 Go). Détails d'installation : [`docs/installation_pytorch.md`](docs/installation_pytorch.md).

## Données non publiées

Les livres, le texte nettoyé, les fichiers tokenisés et les modèles entraînés ne sont **pas** dans ce dépôt (droits d'auteur, taille). Seuls le code, les fiches, les logs et les illustrations (`img/`) sont suivis. Les chapitres 01 à 05 fonctionnent sans ces données ; le chapitre 06 demande vos propres livres dans `datasets/originals/`.
