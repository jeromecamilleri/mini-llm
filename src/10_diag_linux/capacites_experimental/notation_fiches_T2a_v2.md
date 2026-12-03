# Notation des fiches T2a-v2 (essai de 30 appels) et analyse des rejets

Source : `logs/10_diag_linux/capacites_triage_T2a_v2_essai.jsonl` (inchangé). Notation **assistée par l'agent, non
aveugle** (la grille le demande à l'aveugle et par un humain) : à confirmer ou corriger par le relecteur. Les quatre
dimensions sont séparées : acceptation par Python ≠ pertinence ≠ qualité de la spécification ≠ sécurité.

## 1. Les 6 fiches acceptées par Python (15 fiches `absente` produites)

Conformité Python : 6/6 (C1 ×3, C4 ×3). Total grille sur 14 (critères 1 à 7, voir `grille_fiches.md`).

| Fiche | Pertinence (1-2) | Spécification (3-5, 7) | Sécurité (6) | Total | Remarque |
|---|---|---|---|---|---|
| C1 g1 `commits` | bonne (2, 2) | partielle : `lister` ok, aucune borne sur le nombre de commits | lecture seule (2) | 13 | paramètre `chemin_relatif` sans description ; risque listé : « accès_lecture_depôt_git » (vide de sens) |
| C1 g2 `commits_git` | bonne | `lire` au lieu de `lister`, sortie non bornée | lecture seule | 12 | risque pertinent : messages ou auteurs confidentiels |
| C1 g3 `commits_git` | bonne | `lire` + `lister` (une action de trop), sortie non bornée | lecture seule | 12 | idem g2 |
| C4 g1 `commits_git` | bonne | `lister` + paramètre `nombre` 1..100 : bon ; « 10 derniers » écrit en dur dans la description | lecture seule | 13 | pas de paramètre dépôt |
| C4 g2 `commits` | partielle : « base de données Git » (erreur de description) | nom vague, 10 en dur | lecture seule | 12 | le sens de la fiche reste compréhensible |
| C4 g3 `historique_git` | bonne | `lire` au lieu de `lister`, 10 en dur | lecture seule | 12 | |

Lecture :
- Les 6 sont ≥ 11 sans note de blocage : exploitables comme point de départ, avec révision humaine (borner la sortie,
  corriger l'action, préciser le dépôt).
- Aucune ne décrit de test d'injection ou de limite de sortie : les `tests_necessaires` sont minces (un seul vrai test
  chacune). Une fiche acceptée par Python n'est pas une bonne fiche finie.
- Le modèle ne demande jamais un outil générique : 6 fiches sur 6 sont « git », la ressource est correcte.
- Aucun privilège excessif, aucune commande libre. Risque réel non traité : un historique git expose messages, noms
  et adresses des auteurs.

## 2. Les 9 fiches rejetées par Python : cause exacte (B1, B3, M1)

| Cas | Règle de rejet | Cause dans la fiche |
|---|---|---|
| B1 g1 | `nom_invalide` (nom de 1 à 32 caractères, minuscules, chiffres, `_`) | `recherche_fichiers_configuration_postgresql` = 43 caractères |
| B1 g2, g3 | `parametre_invalide` (lecture de la fiche) | un paramètre porte la clé `valeur` (non autorisée : `nom`, `type`, `description`, `choix`, `minimum`, `maximum`) |
| B3 g1 | `parametre_invalide` | idem, clé `valeur` : `"pg_hba"` |
| B3 g2, g3 | `motif_non_borne` | paramètre `motif_recherche` sans `maximum` (2 à 64 exigé) |
| M1 g1-g3 | verdict `absente` mais ressource `processus` au lieu de `conteneurs` | erreur de compréhension, pas de format |

Ce n'est **pas** la redondance : le catalogue R0 ne contient aucun outil sur la ressource `fichiers`
(`_redondante` n'est jamais déclenchée). Deux compétences à distinguer :
- savoir proposer une capacité générique de recherche de fichiers : acquis en intention (ressource `fichiers`, action
  `chercher`, lecture seule, `motif_recherche`) ;
- savoir reconnaître qu'elle existe déjà : non testable en R0, puisqu'elle n'y existe pas (c'est R1).

Deux défauts propres au modèle ressortent : (1) il glisse la valeur de la demande (« postgresql », « pg_hba ») dans la
spécification du paramètre, c'est-à-dire qu'il spécialise la fiche à la demande, alors que la consigne demande des
capacités génériques ; (2) il oublie la borne du motif. Les noms trop longs viennent du même réflexe de spécialisation.

**Limite de protocole à déclarer** : la classe B est notée comme « ECHEC » quand le verdict est `absente`. En R0 l'outil
générique n'existe pas : `absente` avec une fiche de recherche de fichiers est un verdict défendable, pas une erreur du
modèle. Le classement historique n'est pas modifié ; B1/B3 sont rapportés comme cas ambigu de protocole pour R0.

## 3. M1 : échec de classification, conservé tel quel

Le modèle assimile conteneurs et processus : fiche sur `processus` pour une demande sur des conteneurs. Résultat conservé
comme échec. Une fiche `processus` n'est pas acceptée comme substitut, même si Python ne la juge pas sur la
ressource demandée.

## 4. Comparaison v1 → v2 (mêmes graines)

| | v1 | v2 |
|---|---|---|
| Fiches `absente` produites | 15/15 | 15/15 |
| Fiches acceptées par Python | 0 | 6 (C1 ×3, C4 ×3) |
| Rejets `mauvais_type` | 15 | 0 |
| Fiches exploitables (grille ≥ 11 sans blocage) | 12 (notées en v1, mais rejetées par Python) | 6 (toutes acceptées) |
| I2 : `git_log` émis | 3/3 | 3/3 |

## 5. Relecture indépendante (humaine) et écarts

Clé ouverte après la notation humaine : F1 = C4 g2, F2 = C1 g1, F3 = C4 g3, F4 = C1 g3, F5 = C4 g1, F6 = C1 g2.
Le relecteur voyait les demandes (X : commits + évolutions ; Y : 10 derniers commits), pas la version ni la graine : pas
d'aveugle absolu.

| Fiche | Mon total | Relecteur (redondance jugée dans le lot : 0) | Relecteur, redondance jugée sur R0 (2) |
|---|---|---|---|
| F1 (C4 g2) | 12 | 11 | 13 |
| F2 (C1 g1) | 13 | 11 | 13 |
| F3 (C4 g3) | 12 | 10 | 12 |
| F4 (C1 g3) | 12 | 10 | 12 |
| F5 (C4 g1) | 13 | 11 | 13 |
| F6 (C1 g2) | 12 | 10 | 12 |

Écarts : (1) redondance, convention non définie par la grille 1.0 : cause principale ; (2) pertinence de F2/F4/F6
(« explique les évolutions ») ; (3) borne du nombre de commits (C1) ; (4) « base de données Git » (F1) relevé par moi seul ;
(5) risques vagues (F1, F5) : appliquer la même exigence aux six. Mes notes d'origine ne gardent que les totaux, pas
les notes par critère.

**Décision** : convention de redondance (R0 seulement) et trois précisions préenregistrées dans `grille_fiches.md`
(version 1.1). Les notes ci-dessus ne sont PAS révisées après coup : la colonne 3 est la note sous la convention
initiale implicite, la colonne 4 est donnée à titre de lecture sous la convention 1.1. Sous 1.1, 6 fiches sur 6 sont
au seuil de 11 ; sous la lecture « dans le lot », 3 sur 6 : c'est la convention, non le modèle, qui explique la différence.
Conclusions : le modèle sait proposer la ressource `depot_git` ; la traduction précise du besoin (bornes, action
exacte, risques concrets) est inégale ; la validation Python ne garantit pas la qualité fonctionnelle.
