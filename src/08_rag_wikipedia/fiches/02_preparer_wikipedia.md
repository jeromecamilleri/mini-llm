# Leçon 2 — Préparer Wikipédia français

## L'essentiel en 30 secondes

Avant de demander au GPT d'utiliser Wikipédia, il faut **des textes lisibles et des sources identifiables**. Cette leçon sélectionne 200 titres français, archive les réponses de Wikipédia, puis découpe les textes en passages accompagnés de leur provenance.

Elle n'entraîne pas le modèle, ne calcule pas d'embeddings et ne cherche pas encore de réponse. On construit la bibliothèque, pas le bibliothécaire.

[Script](../scripts/02_preparer_wikipedia.py) · [Sélection des titres](../articles_fr.txt) · [Module de préparation](../tools/wikipedia.py) · [Parcours](../README.md)

## 1. Quel export utilise-t-on ?

Le choix retenu est **un petit export ciblé**, pas le dump complet de Wikipédia. Un *dump* est une copie massive du contenu d'un site ; une **API** est une interface qui permet à un programme d'en demander certaines parties.

Le fichier `articles_fr.txt` contient 50 titres par groupe : animaux, plantes et biologie, astronomie, géographie. Ce choix pédagogique n'est pas un échantillon représentatif de l'encyclopédie.

L'[API de Wikipédia français](https://fr.wikipedia.org/w/api.php) fournit :

- le texte rendu par le module **TextExtracts**, sans demander de limite de longueur ni de restriction à l'introduction ;
- le titre canonique, l'identifiant de page, l'adresse et les métadonnées de révision ;
- l'indication d'une page d'homonymie, lorsqu'elle existe ;
- les informations de licence du site.

Nous demandons une seule page à la fois, avec au moins une seconde entre requêtes, un nom de programme identifiable et des reprises bornées en cas d'erreur temporaire. Le premier export nécessite environ 200 requêtes d'articles, plus celle de la licence.

**Important :** nous ne construisons pas ici un analyseur du wikicode. Wikipédia effectue déjà une partie du rendu et de l'extraction. Les modèles de mise en page, tableaux, listes et formules ne sont pas reproduits fidèlement ; nous travaillons sur le texte renvoyé, pas sur toute la page telle qu'un navigateur l'affiche.

## 2. Pourquoi conserver la source avant de la nettoyer ?

Si un passage devient incorrect, il faut pouvoir distinguer :

| Origine possible | Ce qui permet de vérifier |
|---|---|
| L'information était déjà dans le texte exporté | Réponse originale conservée dans `sources/` |
| Notre nettoyage a supprimé une partie importante | Comparaison de l'archive avec le passage |
| Le moteur n'a pas retrouvé le bon passage | Évaluation de recherche, leçon 04 |
| Le GPT a produit une réponse non justifiée | Comparaison de réponses, leçon 06 |

Les réponses API sont archivées dans une enveloppe **JSON** : un format textuel qui associe des champs à des valeurs. L'enveloppe ajoute le titre demandé, l'adresse de la requête et la date de collecte. La réponse API elle-même est conservée sans nettoyage ; l'espacement de sa représentation JSON n'est pas celui de la transmission HTTP originale.

**Une reprise ne remplace jamais une source déjà présente.** Si Wikipédia a changé depuis, l'export local reste le même. Pour une nouvelle collecte, il faudra créer un autre export, pas écraser les documents de référence.

## 3. Du titre demandé au document retenu

Un titre de la liste n'est pas nécessairement un article exploitable :

| Cas | Traitement |
|---|---|
| Redirection vers un autre titre | Conserver le titre demandé et le titre canonique |
| Plusieurs titres menant à la même page | Garder un seul article, identifié par son numéro de page |
| Page absente | Exclure et consigner la raison |
| Page d'homonymie | Exclure : elle désambiguïse des sens, elle ne constitue pas le document attendu |
| Page hors de l'espace des articles | Exclure |
| Texte absent ou aucun passage conservé | Exclure et signaler, sans inventer de contenu |

On ne remplace pas automatiquement un titre exclu par un article choisi après coup. Le rapport permet de distinguer **titres demandés** et **articles réellement retenus**.

## 4. Découper sans perdre la provenance

Le fil rouge était « le chat dort . ». Prenons un texte inventé un peu plus long :

```text
Le chat dort dans la cuisine pendant que le chien reste dans le jardin.
```

Un **passage** n'est pas seulement cette chaîne de caractères. Il garde aussi son titre, sa section et sa source, pour qu'un futur résultat de recherche soit vérifiable.

La préparation suit ces règles :

1. Lire les titres de sections marqués par `== ... ==` et garder leur hiérarchie.
2. Écarter les sections usuelles de notes, références, annexes et liens externes, y compris leurs sous-sections.
3. Écarter les lignes vides, très courtes, les listes explicitement marquées et certains résidus de balisage ou de formules ; normaliser les espaces et supprimer les appels numériques de référence.
4. Découper les lignes de texte en phrases, puis regrouper ces phrases jusqu'à une **cible de 600 caractères**.
5. Conserver entière et signaler une phrase qui dépasse la cible ; retirer les passages exactement identiques à l'intérieur d'un même article.

Le découpage des phrases est **heuristique** : une règle pratique, pas une analyse grammaticale. Les points des abréviations peuvent tromper cette règle. Des listes aplaties par TextExtracts peuvent ressembler à du texte ordinaire. La suppression des références perd aussi de l'information : elle se fait dans les passages, jamais dans les archives.

Les doublons entre articles différents sont conservés avec leurs sources distinctes. Ils devront être considérés lors du choix des questions de développement et de test.

## 5. Pourquoi 600 caractères, alors que le modèle lit des tokens ?

Ce sont deux étapes différentes :

- ici, on prépare des unités documentaires courtes, sans charger le GPT ni le BPE ;
- à la leçon 05, on comptera les **tokens réels du checkpoint** pour assembler source, question, consigne et budget de réponse.

**600 caractères ne garantissent pas de tenir dans 256 tokens.** Le champ `depasse_cible` signale une longueur documentaire, pas la compatibilité avec le modèle. On ne coupe jamais une longue phrase uniquement pour faire disparaître cet avertissement.

Cette séparation permet de travailler sur la recherche sans confondre ses erreurs avec celles du générateur.

## 6. Quels fichiers obtient-on ?

Le dossier de données a été ajouté à `.gitignore` avant sa création :

```text
datasets/wikipedia_fr/pilote_200_v1/
├── selection.json
├── sources/
│   ├── licence.json
│   ├── 0001.json
│   └── ...                       # une réponse archivée par titre demandé
└── preparation_v1/
    ├── articles.jsonl
    ├── passages.jsonl
    ├── manifeste.json
    └── rapport.json
```

**JSONL** signifie un objet JSON par ligne : on peut lire un passage à la fois. Les textes importés restent locaux ; la sélection de titres, le code et les petits journaux de mesures sont séparés du corpus.

| Fichier | Utilité |
|---|---|
| `articles.jsonl` | Identité de chaque article retenu et nombre de passages |
| `passages.jsonl` | Texte, section, identifiant stable, longueur et provenance de chaque passage |
| `manifeste.json` | Paramètre de découpage et empreintes SHA-256 des sources et de la sélection |
| `rapport.json` | Comptages, doublons retirés, passages trop longs et motifs d'exclusion |

Une **empreinte SHA-256** identifie le contenu d'un fichier. L'identifiant d'un passage dépend du numéro de page, de la révision observée, de sa section et de son texte : il est stable pour la même préparation, mais ne prétend pas suivre éternellement une phrase à travers les révisions de Wikipédia.

Les fichiers dérivés existants sont comparés avant toute écriture : une relecture identique est acceptée, une préparation différente n'est pas écrasée. Changer le nettoyage impose donc une nouvelle version de préparation plutôt que de mélanger les résultats.

## 7. Révision, licence et attribution : ce qu'on sait vraiment

Chaque passage conserve le titre, l'adresse de la page, le lien vers son historique, la licence déclarée par le site, les dates de collecte et de révision observée, ainsi que le fichier source et son empreinte.

L'API déclare la licence [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.fr). Les liens de provenance ne dispensent pas de respecter ses conditions d'attribution, de signalement des modifications et de partage dans les mêmes conditions lorsqu'elles s'appliquent. Les historiques permettent de retrouver les contributeurs ; nous ne copions pas toute leur liste dans chaque passage. Vérifier les conditions applicables avant redistribution.

**Limite importante :** TextExtracts peut servir un texte mis en cache. La révision renvoyée dans les métadonnées est donc appelée `revision_observee`, pas « révision exacte certifiée du texte ». L'archive et son empreinte fixent, elles, les données réellement utilisées. L'export est une collecte étalée dans le temps, pas un instantané global de Wikipédia.

## Lancer et reprendre

Premier export, avec accès réseau explicitement autorisé :

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/02_preparer_wikipedia.py --telecharger
```

Après une interruption réseau, cette même commande reprend seulement les sources absentes. Elle ne rafraîchit pas celles déjà présentes.

Relire et préparer à partir de l'export local, sans réseau :

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/02_preparer_wikipedia.py
```

Vérifications sur des textes inventés, sans téléchargement :

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/02b_tests_preparation.py
```

Ces vérifications couvrent le traitement des sections, les phrases longues non tronquées, les résidus de balisage, la provenance, les doublons et exclusions, la reprise locale et le refus d'écraser les sources. Elles ne prouvent pas que tous les passages Wikipédia sont propres : une inspection de l'export réel reste indispensable.

## Résultats du premier export

Exécution du 28 novembre 2026, conservée dans le [journal d'export](../../../logs/08_rag_wikipedia/rag_02_preparation_2026-11-28.txt) :

| Mesure | Résultat |
|---|---:|
| Titres demandés | 200 |
| Articles retenus | 196 |
| Passages préparés, avec identifiants distincts | 28 377 |
| Passages dépassant la cible de 600 caractères | 176 |
| Doublons exacts retirés à l'intérieur des articles | 5 |
| Volume des réponses sources, métadonnées comprises | Environ 10,9 Mo |
| Volume du fichier de passages, provenance répétée comprise | Environ 31,2 Mo |

Quatre titres sont exclus : `Hippopotame commun` est absent sous ce titre dans l'export ; `Morse`, `Racine` et `Fruit` sont des pages d'homonymie. Cela illustre pourquoi une liste de titres ne suffit pas à garantir 200 articles exploitables. La sélection initiale reste conservée, sans remplacement automatique.

Une inspection ciblée des débuts de `Chat`, `Photosynthèse`, `Soleil` et `France` retrouve du texte lisible et des sections identifiées. Elle ne valide pas chaque passage. L'examen des plus longs montre notamment une énumération dans `Espagne`, devenue un passage de **3 684 caractères** : une limite concrète de l'extraction et du découpage heuristique.

La [relecture locale](../../../logs/08_rag_wikipedia/rag_02_relecture_locale.txt), effectuée avec le réseau bloqué, retrouve **206 fichiers inchangés**. Les empreintes de toutes les réponses sources et la provenance de chaque passage ont été contrôlées. Ce contrôle établit la reproductibilité sur cet export figé, pas l'exactitude de tous les faits ni la qualité future de la recherche.

## Ce qu'on en déduit

Une base documentaire n'est pas un tas de texte : il faut pouvoir **retrouver l'origine d'un passage, reproduire sa préparation et expliquer les exclusions**.

Le nombre de passages n'est pas un score de qualité. Les observations de l'export sont consignées dans le [suivi](../suivi_experiences.md). La leçon 03 utilisera ces passages pour construire une recherche BM25 ; aucune capacité nouvelle du GPT n'est démontrée à ce stade.
