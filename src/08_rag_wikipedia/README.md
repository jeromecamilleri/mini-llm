# 08 — Wikipédia peut-elle rendre notre mini-GPT plus utile sans augmenter sa taille ?

## L'essentiel en 30 secondes

**Statut au 28 novembre 2026 : leçons 01 à 11 réalisées, plus la mesure 10b (bilan : `bilan.md`).** Sur le document écrit à la main, le modèle ne restitue pas le lieu attendu. L'export ciblé de Wikipédia français contient maintenant **196 articles et 28 377 passages**. Une recherche BM25 explicable parcourt ces passages ; sur 73 questions de développement, elle place un passage justificatif dans les 3 premiers résultats dans 47 cas sur 73 (59 sur 73 dans les 10 premiers). Le test fermé (40 questions) a été ouvert une seule fois (leçon 09) : ajusté + RAG 2/30 contre 0/30 sans document, « aide un peu, non démontré ». Le fine-tuning (leçon 07) fait passer la phrase de preuve de 0/88 à 16/88 (réglage retenu : cumul de 2 500 exemples à trous et 2 500 PIAF, 3 époques), au prix d'un oubli des livres ; la leçon 08 (recherche vectorielle) est négative : BM25 est gardé ; la leçon 09 est le bilan sur test fermé. `09b_questions_interactives.py` permet de poser ses propres questions.

[Commencer par la fiche 01](fiches/01_question_et_document.md) · [Script 01](scripts/01_question_et_document.py) · [Observations consignées](suivi_experiences.md)

Depuis la racine : `.venv/bin/python src/08_rag_wikipedia/scripts/01_question_et_document.py`. La leçon nécessite le checkpoint local P4 + théâtre et `bpe_4000.json` de `06_corpus`, sans les recréer.

La [fiche 02](fiches/02_preparer_wikipedia.md) explique l'export, les sources et le découpage. Relire les données locales : `.venv/bin/python src/08_rag_wikipedia/scripts/02_preparer_wikipedia.py`. L'option `--telecharger` autorise explicitement l'acquisition des sources absentes.

Le **RAG** (*Retrieval-Augmented Generation*, génération augmentée par recherche documentaire) consiste à retrouver des passages dans une base de documents, puis à les fournir au modèle pour l'aider à répondre.

Nous conservons le mini-GPT déjà entraîné et lui donnons accès à un petit sous-ensemble de Wikipédia en français. La question n'est pas « peut-on fabriquer un grand assistant ? », mais :

> À modèle identique, des passages bien choisis améliorent-ils les réponses à des questions factuelles ?

Le premier cycle ne change **ni les poids, ni le tokenizer, ni l'architecture, ni la taille de contexte**. La base documentaire augmente, en revanche, le stockage, la mémoire et le travail du système : le RAG n'est pas gratuit.

[Parcours du projet](../../README.md) · [Bilan du GPT sur les livres](../06_corpus/bilan.md) · [Conclusion du Sudoku](../07_sudoku_rl/conclusion.md)

## Pourquoi ce chapitre après le Sudoku ?

Le Sudoku a montré qu'un progrès avec une aide ne garantit pas une réussite autonome. Nous reprenons cette méthode de diagnostic, pas son réseau ni son entraînement :

- retrouver un bon document n'est pas encore répondre correctement ;
- recevoir la réponse dans un passage n'est pas encore savoir l'exploiter ;
- produire une phrase plausible n'est pas une preuve de fidélité à la source.

Le but du RAG est justement d'utiliser une aide externe, de façon explicite et mesurée. Le Sudoku reste en pause ; ce chapitre revient au GPT construit dans les chapitres précédents.

| Acquis | Réutilisation |
|---|---|
| `02_tokenizer` : tokens et embeddings, vecteurs associés aux tokens | Compter la place disponible et expérimenter une représentation des passages |
| `03_transformer` : attention et contexte | Comprendre comment une source est fournie au modèle, sans être ajoutée à ses poids |
| `04_training` : architecture PyTorch et checkpoints | Recharger un état fixe du GPT, sans l'entraîner de nouveau |
| `05_inference` : génération | Conserver les mêmes réglages pour comparer les réponses |
| `06_corpus` : nettoyage, BPE et modèles sur les livres | Préparer des documents et réutiliser le tokenizer exact du modèle choisi |
| `07_sudoku_rl` : références et évaluations séparées | Localiser l'échec : recherche, préparation du contexte ou génération |

## L'expérience concrète

Question proposée : **« Quel gaz les plantes absorbent-elles pendant la photosynthèse ? »**

Le moteur cherche des passages, puis le système prépare une entrée :

```text
Source [P17] — Photosynthèse
[Court passage retenu dans l'export Wikipédia]

Question : Quel gaz les plantes absorbent-elles pendant la photosynthèse ?
Réponds brièvement à partir de la source.
Si elle ne permet pas de répondre, indique-le.
Réponse :
```

La réponse attendue et ses variantes acceptables sont définies après lecture de la source. La consigne ne garantit ni la bonne réponse ni l'abstention : ces comportements seront évalués.

Le premier exemple de mécanique, avant l'import Wikipédia, peut rester entièrement écrit à la main :

```text
Source : le chat dort dans la cuisine.
Question : où dort le chat ?
Réponse attendue : dans la cuisine.
```

Il sert à expliquer le circuit, pas à établir un résultat sur Wikipédia.

## Périmètre du premier cycle

**Point de départ proposé :** environ 200 articles dans quelques thèmes simples, par exemple animaux, plantes, astronomie et géographie. Questions courtes, factuelles, dont la réponse se trouve dans un seul passage. Les synthèses longues, questions d'actualité et raisonnements entre plusieurs articles restent hors périmètre.

Utiliser un export Wikipédia français identifié et figé. Choisir sa méthode d'obtention avant l'import : un petit export ciblé suffit au pilote ; télécharger tout Wikipédia n'est pas un prérequis.

Conserver pour chaque article : titre, identifiant, URL, révision si disponible, date de l'export et informations de licence et d'attribution. Vérifier les conditions de réutilisation de l'export choisi avant toute redistribution. Les textes importés restent locaux pour ce pilote.

Préparer les passages par paragraphes ou phrases, avec titre de section et identifiant stable. Documenter le traitement du balisage, des modèles et des redirections ; exclure d'abord les tableaux complexes, listes et pages d'homonymie. Un texte mal extrait ne doit pas être confondu avec une erreur du GPT.

**Modèle :** choisir un checkpoint existant de `06_corpus`, puis figer son fichier et le BPE associé. Vérifier leur compatibilité et lire la configuration réelle, notamment `T_max`, au lieu de supposer que tous les checkpoints ont 256 positions. Pas de nouveau modèle préentraîné ni de framework RAG.

## Parcours : réalisé et prévu

Les leçons 01 à 11 sont disponibles (09b : questions interactives avec choix de la recherche et du lecteur ; 10 : modèles ouverts via Ollama ; 11 : bge-m3 contre BM25 ; 10 et 11 hors du fait-main). Chaque leçon a une fiche de même nom, ouverte par « L'essentiel en 30 secondes », et ne sera marquée réalisée qu'après exécution et consignation de ses observations.

| Leçon prévue | Construction | Ce qu'on observe |
|---|---|---|
| [01 — question et document](scripts/01_question_et_document.py) — **réalisée** ([fiche](fiches/01_question_et_document.md)) | Exemple écrit à la main ; checkpoint chargé ; contrôle de dimensions du BPE et comptage du contexte | La source tient dans le contexte, mais le modèle répète « Je ne sais pas » |
| [02 — préparer Wikipédia](scripts/02_preparer_wikipedia.py) — **réalisée** ([fiche](fiches/02_preparer_wikipedia.md)) | Export API, nettoyage, découpage, métadonnées et identifiants | 196 articles, 28 377 passages ; 4 titres exclus, 176 passages trop longs signalés |
| [03 — recherche BM25](scripts/03_recherche_bm25.py) — **réalisée** ([fiche](fiches/03_recherche_bm25.md)) | Comptage des mots, index inversé et recherche **BM25**, un score lexical qui tient compte de leur rareté et de la longueur des passages | Index de 65 716 mots en 2 s ; classements expliqués mot par mot ; sur 4 cas lus, des passages hors sujet côtoient les bons articles |
| [04 — évaluer la recherche](scripts/04_evaluer_recherche.py) — **réalisée** ([fiche](fiches/04_evaluer_recherche.md)) | [118 questions annotées](questions_wikipedia.json) (développement fermé du test), phrases de preuve, comparaison avec le hasard | Développement : preuve au rang 1/3/10 dans 34/47/59 cas sur 73 ; bon article 73/73 au rang 10 ; hasard < 0,1 %. Essais 1 à 4 : mots interrogatifs et réordonnancement écartés, titre et section adoptés (rang 1 sur 93 questions : 52 % → 63 %) |
| [05 — construire le contexte](scripts/05_construire_contexte.py) — **réalisée** ([fiche](fiches/05_construire_contexte.md)) | Assemblage question/source/consigne selon le budget BPE réel (T_max = 256, 24 tokens de réponse) ; trois façons de remplir la place | La phrase de preuve est dans le contexte pour 55, 57 et 62 questions sur 93 (plafond de la recherche : 59 et 69) ; correction de l'apostrophe `’` démontrée (56 → 62, p = 0,031) ; aucun écart démontré entre stratégies |
| [06 — comparer les réponses](scripts/06_comparer_reponses.py) — **réalisée** ([fiche](fiches/06_comparer_reponses.md)) | Comparaison sans document, avec phrase de preuve (oracle), puis avec le RAG de la leçon 05 ; génération gloutonne, 88 questions | 0/88, 0/88 et 1/88 : même avec la bonne phrase, le GPT ne répond pas ; le goulot est le modèle, pas la recherche |
| `07_apprendre_a_lire_une_source.py` | Petit fine-tuning (nouveau checkpoint) sur des exemples « source → question → réponse » fabriqués automatiquement à partir de Wikipédia, hors phrases des questions annotées ; puis mesure de la leçon 06 refaite à l'identique | Le GPT sait-il lire une source une fois qu'on lui a montré le format ? **réalisée** ([fiche](fiches/07_apprendre_a_lire_une_source.md)) : phrase de preuve 0/88 → 6-7/88 avec un seul jeu, **16/88 avec le cumul retenu** (2 500 à trous + 2 500 PIAF, 3 ép.), oubli des livres +0,46 toléré ; le gain vient surtout du nombre de pas, plateau au-delà de ~940 pas ; chiffres surestimés d'environ un quart d'après la relecture |
| `08_recherche_vectorielle.py` | Moyenne des embeddings du GPT, normalisation, similarité cosinus ; comparaison à BM25 | Ces vecteurs sont-ils utiles pour chercher des réponses, plutôt que prédire des tokens ? **réalisée** ([fiche](fiches/08_recherche_vectorielle.md)) : non, 13-14/73 au rang 3 pour la meilleure variante contre 47/73 pour BM25 ; aucune complémentarité (union 48/73) |
| `09_bilan_rag.py` | Tableaux de résultats et exemples d'erreurs représentatifs | Réponse à la question du chapitre et décision motivée sur la suite |
| `09b_questions_interactives.py` | Tes propres questions, avec et sans Wikipédia | Voir les maillons de la chaîne casser |
| `10_plafond_modeles_ouverts.py` | Mêmes contextes donnés à `llama3.2:3b` et `qwen3:8b` (Ollama) | Le maillon faible est bien la taille du modèle |
| `11_bm25_contre_bge.py` | Recherche : BM25, `bge-m3` (Ollama) et fusion des deux | bge trouve la preuve au rang 3 pour 60/73 questions contre 47 |
| `10b_rag_avec_bge.py` | Mêmes modèles ouverts que la leçon 10, passages choisis par bge au lieu de BM25 | Réponse finale : llama 66 → 72/88, qwen 72 → 76/88 ; non démontré (p = 0,26 et 0,34) |

BM25 est construit pas à pas ; une base de données vectorielle n'est pas nécessaire à cette échelle. Pour les vecteurs, une matrice NumPy et une recherche exhaustive suffisent. La **similarité cosinus** compare la direction de deux vecteurs.

Le [diagnostic 05b](scripts/05b_diagnostic_pertes.py) explique les 13 preuves perdues
entre les passages retrouvés et le contexte : 9 rejets pour caractères inconnus
et 4 pour place déjà occupée. Il ne change pas la stratégie ; les détails sont dans
la [fiche 05](fiches/05_construire_contexte.md).

Les [vérifications de préparation](scripts/02b_tests_preparation.py) utilisent des textes inventés, sans réseau : `.venv/bin/python src/08_rag_wikipedia/scripts/02b_tests_preparation.py`.

La moyenne des embeddings est une référence expérimentale simple, **pas un encodeur sémantique réputé performant**. Les tokens spéciaux seront exclus ; la règle de regroupement sera identique pour les questions et passages. BM25 et cette méthode utiliseront exactement les mêmes documents et questions. Le RAG n'exige pas de recherche vectorielle.

## Protocole : séparer les trois difficultés

### 1. Des questions préparées avant les réglages

Budget proposé : **60 questions rédigées et vérifiées manuellement**.

- 20 questions de développement pour régler découpage, recherche et consigne.
- 40 questions de test, réservées à la comparaison finale ; éviter les mêmes articles et leurs quasi-doublons dans les deux groupes.
- Parmi ces questions, prévoir respectivement 5 et 10 cas sans réponse dans la base retenue, afin d'évaluer l'abstention.

Pour les cas répondables, noter réponse attendue, variantes acceptées et passages justificatifs. Une question ne doit pas simplement recopier le titre : inclure quelques reformulations lexicales.

Les articles nécessaires au test restent dans l'index : c'est une base de connaissances, pas un jeu d'entraînement du GPT. En revanche, ne pas régler le système à partir des questions de test. Si un affinage est engagé plus tard, ses exemples devront aussi exclure ces questions et leurs articles.

Ne pas prétendre que ces faits sont forcément inconnus du modèle : ses livres d'entraînement peuvent déjà en contenir. La comparaison avec et sans source reste nécessaire.

### 2. Évaluer la recherche sans génération

Mesurer la présence d'au moins un passage justificatif en première position et dans les trois premières positions, sur les questions répondables. Afficher aussi les passages retournés : un bon titre ne suffit pas si le texte ne contient pas la preuve.

Comparer BM25 à une recherche aléatoire de référence, puis aux embeddings. Consigner temps de recherche, taille de l'index et paramètres du découpage. Un score de recherche n'est pas une probabilité que la réponse soit correcte ; tout seuil d'abstention sera choisi sur le développement seulement.

### 3. Évaluer les réponses à modèle fixe

| Condition | Information fournie | Ce qu'elle permet de distinguer |
|---|---|---|
| Sans document | Question et consigne | Référence du GPT seul |
| Passage justificatif choisi manuellement | Question, consigne et preuve, pour les cas répondables | Capacité à utiliser une bonne source ; diagnostic, pas système déployable |
| Passage retrouvé par BM25 | Même format, résultat du moteur | Performance du premier RAG complet |
| Passage non pertinent contrôlé | Même format, passage sans réponse vérifié manuellement | Sensibilité à une information inutile et abstention |
| Passage retrouvé par vecteurs, ensuite | Même format et même budget, moteur différent | Effet propre du mode de recherche |

Ajouter une référence **sans génération** : afficher simplement le passage BM25 et sa provenance. Si cette lecture est plus utile que la reformulation du GPT, le bilan doit le dire.

Figer checkpoint, tokenizer, format de consigne, budget de réponse et mode de génération. Commencer par le choix du token le plus probable pour limiter la variation ; un essai avec tirage et graines fixes pourra venir séparément.

Noter pour chaque réponse : exactitude, appui réel dans le passage, information inventée, abstention et éventuelle troncature. Une citation affichée par l'interface indique la source fournie, **pas une preuve que la réponse lui est fidèle**. Relire les réponses avec une grille commune ; pas de grand LLM externe utilisé comme juge.

Rapporter les comptes bruts et les pourcentages, les cas améliorés et dégradés par rapport au GPT seul, ainsi que les résultats répondables/non répondables séparément. Avec 40 questions de test, un petit écart reste exploratoire : ne pas annoncer un gain général sur cette seule base.

## Le contexte court : une contrainte à mesurer

Le générateur actuel de [`05_inference`](../05_inference/tools/generation.py) ne conserve que les `T_max` derniers tokens. Un prompt trop long peut donc perdre sa source silencieusement.

Compter avec **le BPE du checkpoint**, pas en caractères ou en mots. Pour le premier protocole, imposer :

```text
tokens(consigne + passage + question) + budget maximal de réponse <= T_max
```

Commencer avec un seul passage court. Enregistrer l'entrée exacte et sa longueur ; ne pas couper une preuve au milieu pour la faire entrer. Les questions dont la preuve ne tient pas sont signalées comme limites de préparation du contexte, pas supprimées discrètement du score final.

Le classement des trois premiers passages sert d'abord au diagnostic de recherche, pas à imposer trois extraits dans une fenêtre trop petite. Augmenter le contexte serait une autre expérience, hors du premier cycle.

## Points de décision : quand poursuivre, quand s'arrêter ?

| Observation | Décision raisonnable |
|---|---|
| Les preuves ne sont pas retrouvées | Travailler extraction, découpage et recherche sur le développement, pas entraîner le GPT |
| Le bon passage ne tient pas dans la fenêtre | Réduire proprement la taille des passages ou borner les questions ; documenter les exclusions et cas non traitables |
| Le GPT échoue même avec une preuve bien placée | Conclure que la lecture de documents n'est pas acquise ; ne pas grossir l'index pour masquer ce problème |
| Le GPT utilise la preuve, mais le RAG complet échoue | Améliorer la recherche ou la sélection du passage, à modèle fixe |
| Les réponses progressent avec les sources | Chiffrer aussi les erreurs nouvelles, le coût et les limites ; élargir la base seulement dans une expérience distincte |
| BM25 fait aussi bien ou mieux que les vecteurs | Garder la méthode simple ; c'est un résultat valable, pas un échec du chapitre |

**Premier jalon utile :** une petite base inspectable, un moteur BM25 évalué et la comparaison GPT seul / bonne source / source retrouvée. Ne pas attendre la recherche vectorielle pour établir ce diagnostic.

Un **affinage supervisé**, poursuite de l'entraînement sur des exemples « document + question → réponse », restera une suite conditionnelle. Il demanderait un nouvel accord, un budget mesuré, des données séparées et un checkpoint distinct. Il garderait éventuellement la même taille de modèle, mais changerait ses poids : ses résultats ne seraient pas mélangés avec ceux du RAG sans réentraînement.

## Organisation et livrables

Tout le chapitre reste ici : ce `README.md` porte le plan ; `scripts/` et `fiches/` contiennent les leçons 01 à 04. `tools/wikipedia.py` porte l'export et le découpage réutilisables, `tools/bm25.py` l'index et le score, `tools/evaluation.py` les mesures ; `questions_wikipedia.json` porte les questions et leurs preuves ; `articles_fr.txt` conserve la sélection des titres.

Avant toute création de données, ajouter les nouveaux dossiers à `.gitignore`. Emplacements proposés :

- `datasets/wikipedia_fr/` : export source conservé intact, textes extraits, passages, index et annotations locales, dans des sous-dossiers distincts ;
- `logs/08_rag_wikipedia/` : petites mesures et sorties, avec noms d'expérience distincts ; vérifier licences et contenu avant de versionner des extraits ou réponses ;
- [`suivi_experiences.md`](suivi_experiences.md) : protocole effectif et observations, ouvert avec la leçon 01 ;
- `src/08_rag_wikipedia/bilan.md` : conclusions appuyées sur les résultats, à rédiger ensuite, pas à inventer maintenant.

Enregistrer les empreintes des fichiers de modèle, tokenizer, export et index, les identifiants des questions, la configuration et les versions utiles. Le système doit fonctionner localement, sans envoyer le corpus à un service externe.

Commencer sur CPU pour l'import borné et les recherches. Le GPU reste une possibilité pour la génération ; aucune durée n'est promise avant mesure sur un petit lot. La GTX 1070 n'a pas à contenir tout l'index documentaire.

## Ce qu'on souhaite apprendre

À la fin, on doit pouvoir expliquer **où réside une information**, comment la retrouver, comment la fournir au modèle et comment vérifier qu'il l'a utilisée correctement.

Un résultat négatif reste utile : « la bonne source est retrouvée, mais notre mini-GPT ne sait pas encore en tirer une réponse fiable » serait un diagnostic plus précis que « il faut un modèle plus gros ».
