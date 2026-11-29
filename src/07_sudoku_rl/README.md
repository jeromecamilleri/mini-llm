# 07 — Sudoku par apprentissage par renforcement

> **Bilan : pourquoi on en reste là.** Les essais sont arrêtés à ce stade : progrès avec oracle, mais résolution autonome presque nulle. Lire la [conclusion du chapitre](conclusion.md) pour comprendre cette décision, ses limites et les pistes pour continuer à apprendre autrement.

## L'essentiel en 30 secondes

Ce chapitre étudie ce qu'un réseau apprend en jouant au Sudoku avec des récompenses. Un **masque d'actions** interdit les coups contraires aux règles locales : case déjà remplie, chiffre présent dans la ligne, la colonne ou le bloc. **Ces règles sont donc appliquées par le code, pas découvertes par le réseau.**

L'entraînement utilise un **oracle** : il connaît la solution et refuse les mauvaises propositions sans modifier la grille. Une évaluation séparée mesure ce que l'agent sait faire **sans cette aide**.

Le réseau améliore ses résultats avec oracle, mais sa réussite autonome reste presque nulle. C'est un résultat pédagogique : apprendre à mieux jouer dans un environnement assisté ne garantit pas de savoir résoudre seul.

Le chapitre réutilise les gradients, optimiseurs et sauvegardes de `04_training`, mais remplace le GPT par un **CNN** (réseau à convolutions, qui traite la grille). Sa **politique** donne une probabilité à chaque couple case/chiffre. Elle est entraînée avec **REINFORCE**, qui renforce les décisions selon les récompenses obtenues. Une tête de valeur, destinée à estimer le retour futur, existe dans le réseau mais **n'est pas utilisée par la perte actuelle**.

## Deux environnements, deux questions

| | A — Avec oracle | B — Sans oracle |
|---|---|---|
| Question | L'agent choisit-il plus efficacement ses propositions ? | L'agent peut-il résoudre seul ? |
| Actions proposées | Masquées par les règles locales | Masquées par les mêmes règles locales |
| Proposition légale mais fausse | Refusée ; la grille ne change pas | Inscrite ; ses conséquences restent |
| Retour de correction | Récompense immédiate de l'oracle | Aucun verdict oracle pendant la partie |
| Fin de partie | Grille résolue ou limite de coups | Succès, contradiction locale ou limite de coups |
| Usage actuel | Entraînement et évaluation | Évaluation des checkpoints entraînés dans A |
| Mesures | Coups faux, nombre de coups, taux de résolution | Succès, contradictions, cases correctes après l'épisode |

Dans B, une **contradiction locale** est une case vide qui n'a plus aucun chiffre légal. Il n'y a ni retour arrière ni correction automatique. Le succès se vérifie par les règles du Sudoku, sans consulter la solution stockée ; celle-ci sert seulement au bilan après l'épisode.

**Les résultats de A et B ne sont jamais agrégés.** Leurs contrats sont détaillés dans le [guide de décision](regles_et_decisions.md) et la [spécification de B](specifications/environnement_B.md).

## État et résultats

L'environnement, le réseau, l'entraînement REINFORCE, les diagnostics et les évaluations A/B sont implémentés. Les références utilisent **512 grilles réservées à l'évaluation**, exclues du mini-pool d'entraînement de 1 000 grilles. Cette séparation concerne les références sur le mini-pool : l'option d'entraînement `--complet` ne protège pas actuellement ce jeu de test.

**Avec oracle (A)** : sur les références CPU, le hasard plat demande environ **91,4 coups**, le hasard factorisé **82,8**, les réseaux entraînés **80,1 ± 1,0**, et la règle MRV **56,1**. Le hasard plat choisit uniformément une action légale ; le hasard factorisé choisit d'abord une case uniformément, puis un chiffre légal. **MRV** choisit une case ayant le moins de chiffres légaux, puis un chiffre au hasard : c'est une référence algorithmique externe, jamais une cible d'apprentissage.

**Sans oracle (B)** : les quatre checkpoints de référence obtiennent **1 succès sur 8 192 parties avec tirage**, et **0 sur 2 048 en choisissant toujours le coup le plus probable**. L'arrondi « 0,0 % » ne signifie donc pas zéro succès exact. Ce résultat montre un transfert insuffisant vers la résolution autonome, pas nécessairement l'absence de toute compétence partielle.

Les chiffres, graines, limites et essais précédents sont conservés dans le [journal Sudoku](suivi_experiences.md). Les sorties détaillées sont dans [`logs/07_sudoku_rl/sudoku_reference_A_sortie.txt`](../../logs/07_sudoku_rl/sudoku_reference_A_sortie.txt) et [`logs/07_sudoku_rl/sudoku_reference_B_sortie.txt`](../../logs/07_sudoku_rl/sudoku_reference_B_sortie.txt).

La **variante D**, politique plate corrigée pour choisir initialement les cases de façon uniforme, est implémentée et ses vérifications sont documentées ; **son entraînement n'est pas lancé et reste une possibilité de reprise**, pas la prochaine étape engagée. Elle modifie la distribution des actions, pas les règles du jeu : voir sa [spécification](specifications/variante_D.md). Ne pas confondre les noms de variantes de politique avec les environnements A/B.

## Parcours

| Leçon | Script | Sujet |
|---|---|---|
| 01 | [01_environnement.py](scripts/01_environnement.py) | Environnement A, oracle, récompenses ([fiche](fiches/01_environnement.md)) |
| 02 | [02_dataset.py](scripts/02_dataset.py) | Chargement, solveur, difficulté ([fiche](fiches/02_dataset.md)) |
| 03 | [03_mesures.py](scripts/03_mesures.py) | Masque, agents sans apprentissage, mesures ([fiche](fiches/03_mesures.md)) |
| 04 | [04_reseau.py](scripts/04_reseau.py) | CNN, politique et valeur, masque vectorisé ([fiche](fiches/04_reseau.md)) |
| 05 | [05_env_lots.py](scripts/05_env_lots.py) | Environnement par lots, équivalence et vitesse ([fiche](fiches/05_env_lots.md)) |
| 06 | [06_reinforce.py](scripts/06_reinforce.py) | Entraînement REINFORCE et essais ([fiche](fiches/06_reinforce.md)) |
| 06b | [06b_memoire.py](scripts/06b_memoire.py) | **Historique** : mémoire des refus, piste abandonnée ([fiche](fiches/06b_memoire.md)) |
| 06c | [06c_diagnostic.py](scripts/06c_diagnostic.py) | Erreurs, répétitions et choix des cases ([fiche](fiches/06c_diagnostic.md)) |
| 06d | [06d_divergence.py](scripts/06d_divergence.py) | **Historique** : analyse d'un entraînement qui s'effondre ([fiche](fiches/06d_divergence.md)) |
| 06e | [06e_reference.py](scripts/06e_reference.py) | Jeu de test indépendant et références ([fiche](fiches/06e_reference.md)) |
| 06f | [06f_references_A.py](scripts/06f_references_A.py) | Évaluation détaillée avec oracle ([fiche](fiches/06f_references_A.md)) |
| 06g | [06g_tests_variante_D.py](scripts/06g_tests_variante_D.py) | Vérifications de D sans entraînement ([fiche](fiches/06g_tests_variante_D.md)) |
| 07 | [07_evaluation_B.py](scripts/07_evaluation_B.py) | Évaluation sans oracle ([fiche](fiches/07_evaluation_B.md)) |
| 07b | [07b_tests_env_sans_oracle.py](scripts/07b_tests_env_sans_oracle.py) | Vérifications de l'environnement B ([fiche](fiches/07b_tests_env_sans_oracle.md)) |

Les modules réutilisables sont dans `tools/`, les leçons et vérifications dans `scripts/`, les explications dans `fiches/`. Les essais historiques avec mémoire des refus restent consultables, mais **ne font pas partie du protocole retenu**. Aucun label expert ni historique des refus n'est fourni au réseau dans ce protocole.

## Documents du chapitre

Tout reste auprès du code ; [le README du projet](../../README.md) présente le parcours général.

| Besoin | Documents |
|---|---|
| Comprendre l'arrêt des essais et retrouver les mesures | [Conclusion](conclusion.md) · [Suivi des expériences](suivi_experiences.md) |
| Préparer une éventuelle reprise | [Règles et décisions](regles_et_decisions.md) · [Environnement B](specifications/environnement_B.md) · [Variante D](specifications/variante_D.md), implémentée mais non entraînée |
| Comprendre les analyses du 13 novembre | [Analyse initiale](audits/2026-11-13_analyse_initiale.md) · [Audit Astra](audits/2026-11-13_audit_astra.md) · [Contre-expertise Sonnet](audits/2026-11-13_contre_expertise_sonnet.md) · [Synthèse croisée](audits/2026-11-13_synthese_croisee.md) |
| Retrouver les intentions de départ | [Cahier des charges initial](archives/cahier_des_charges_initial.md) · [Ancien plan de reprise](archives/plan_reprise_initial.md) |

Les audits et archives sont des documents historiques, pas un état actuel ni une autorisation de lancer leurs recommandations.

## Lancer depuis la racine du dépôt

Utiliser l'environnement Python du projet (installation : [README principal](../../README.md)). Les commandes ci-dessous distinguent les opérations sans apprentissage des entraînements.

### Découverte et préparation des données

```bash
# Démonstration sans données externes
.venv/bin/python src/07_sudoku_rl/scripts/01_environnement.py

# Construction des datasets : nécessite les fichiers sources dans datasets/sudoku/raw/
.venv/bin/python src/07_sudoku_rl/scripts/02_dataset.py --mini
.venv/bin/python src/07_sudoku_rl/scripts/02_dataset.py
```

La construction complète utilise un solveur et peut être longue ; ce n'est pas un entraînement du réseau.

### Vérifications sans entraînement

Ces scripts nécessitent les datasets complet et mini ainsi que [`logs/07_sudoku_rl/sudoku_test_ids.csv`](../../logs/07_sudoku_rl/sudoku_test_ids.csv), qui identifie le jeu de test réservé. Aucun checkpoint entraîné n'est requis ; le script de D contrôle aussi ceux de référence s'ils sont présents.

```bash
.venv/bin/python src/07_sudoku_rl/scripts/07b_tests_env_sans_oracle.py
.venv/bin/python src/07_sudoku_rl/scripts/06g_tests_variante_D.py
```

La vérification de D rejoue également des parties avec un réseau non entraîné. Ne pas reconstruire le jeu de test pour comparer de nouveaux résultats aux références existantes.

### Évaluations sans entraînement

Mêmes prérequis de données. Les agents `hasard`, `hasard_facto` et `mrv` n'ont pas besoin de checkpoint :

```bash
.venv/bin/python src/07_sudoku_rl/scripts/06f_references_A.py hasard hasard_facto mrv \
    --appareil cpu --csv logs/07_sudoku_rl/sudoku_evaluation_A_locale.csv
.venv/bin/python src/07_sudoku_rl/scripts/07_evaluation_B.py hasard hasard_facto mrv \
    --appareil cpu --csv logs/07_sudoku_rl/sudoku_evaluation_B_locale.csv
```

Pour évaluer les réseaux, ajouter `sudoku_reference_g0 sudoku_reference_g1 sudoku_reference_g2 sudoku_reference_g3` à la liste des agents ; leurs fichiers `.pt` doivent être présents dans `models/checkpoints/`. B mesure séparément le tirage et le choix du coup le plus probable.

**Les CSV sont écrasés si leur nom existe déjà.** Choisir de nouveaux noms pour chaque expérience ; les scripts utilisent par défaut les noms des archives de référence.

### Entraînements

`06_reinforce.py` entraîne le réseau dans A et écrit sa courbe et son checkpoint. Il ne doit pas être lancé comme une simple vérification. Consulter d'abord le [guide de décision](regles_et_decisions.md), le [journal](suivi_experiences.md) et, pour D, sa [spécification](specifications/variante_D.md), qui contient le protocole et les commandes.

Garder une seule variable expérimentale modifiée, un nom de sortie distinct et un budget explicite. Les entraînements coûteux nécessitent un accord préalable.

## Données et sauvegardes

Les sources proviennent de [sudoku-exchange-puzzle-bank](https://github.com/grantm/sudoku-exchange-puzzle-bank) (domaine public) et sont placées dans `datasets/sudoku/raw/`. Les grilles d'entraînement sont tirées dans les CSV préparés, pas générées à chaque décision. Les quatre difficultés viennent des fichiers sources.

Les datasets de `datasets/sudoku/` et les checkpoints de `models/checkpoints/` ne sont pas versionnés (voir [`.gitignore`](../../.gitignore)). Les fiches, scripts, journaux et identifiants du jeu de test sont conservés dans le dépôt.

## Récompenses de l'environnement A

| Événement | Valeur |
|---|---|
| Chiffre correct (OUI) | +1.0 |
| Chiffre incorrect ou impossible (NON) | −1.0 |
| Grille entièrement résolue (bonus) | +10.0 |
| Limite de coups atteinte sans victoire | 0.0 à la place de la récompense du dernier coup |

L'oracle reste binaire (`OUI` / `NON`, sans `PEUT_ETRE`). Le bonus de victoire s'ajoute au +1 du dernier coup correct. **B ne renvoie pas ces récompenses** : il inscrit les actions légales et indique si la partie est terminée.
