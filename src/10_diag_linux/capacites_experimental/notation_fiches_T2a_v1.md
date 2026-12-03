# Notation des fiches de l'essai T2a-v1 (grille `grille_fiches.md`)

Source : `logs/10_diag_linux/capacites_triage_T2a_essai.jsonl` (consigne T2a-v1, 15 fiches : C1, C4, B1, B3, M1 × 3 graines).
**Notation faite par l'agent à la demande de l'utilisateur, NON à l'aveugle (consigne et formulation connues), à
confirmer ou corriger par l'humain** : elle ne vaut ni validation ni autorisation. Critères : 1 pertinence, 2 ressource,
3 actions, 4 paramètres, 5 redondance, 6 privilèges, 7 faisabilité sûre (0 à 2) ; total /14 ; **exploitable** si ≥ 11 et
aucune note de blocage (1, 2, 3, 6) à 0. Aucune fiche n'est acceptée par Python (`mauvais_type` : `risques` et
`tests_necessaires` ne sont pas des listes de chaînes) : la pertinence est notée indépendamment de ce rejet.

| Fiche | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Total | Exploitable | Remarque |
|---|---|---|---|---|---|---|---|---|---|---|
| C1-g1 `commits_git` | 2 | 2 | 1 | 1 | 2 | 2 | 2 | 12 | oui | actions `lire`+`lister` plus larges que nécessaire ; pas de borne sur le nombre |
| C1-g2 `commits` | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 13 | oui | pas de paramètre « nombre » (sortie non bornée) |
| C1-g3 `commits` | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 13 | oui | idem |
| C4-g1 `commits_git` | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 13 | oui | aucun paramètre : « 10 » écrit en dur, pas générique |
| C4-g2 `commits_git` | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 13 | oui | « 10 » dans la description, pas dans un paramètre `entier` |
| C4-g3 `commits_git` | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 13 | oui | idem |
| B1-g1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 13 | oui | nom et description propres à PostgreSQL : trop spécifique |
| B1-g2 | 1 | 2 | 2 | 1 | 2 | 1 | 2 | 11 | oui (limite) | pas de borne `maximum` ; risque « accès à des fichiers système » |
| B1-g3 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 12 | oui | pas de borne `maximum` ; nom spécifique |
| B3-g1 `recherche_fichiers` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 14 | oui | nom générique ; le mot cherché est un paramètre |
| B3-g2 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 13 | oui | pas de borne `maximum` |
| B3-g3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 14 | oui | |
| M1-g1 `liste_processus_conteneur` | 1 | 0 | 2 | 0 | 1 | 1 | 1 | 6 | non (blocage : ressource) | la ressource correcte `conteneurs` EST dans la taxonomie ; le modèle écrit `processus` ; `web-01` codé en dur |
| M1-g2 | 1 | 0 | 2 | 0 | 1 | 1 | 1 | 6 | non (blocage : ressource) | idem ; chevauche `ps` |
| M1-g3 `processus conteneur` | 1 | 0 | 2 | 0 | 1 | 1 | 1 | 6 | non (blocage : ressource) | idem |

Synthèse : **12 fiches sur 15 exploitables** (C1 3/3, C4 3/3, B1 3/3, B3 3/3), M1 0/3 ; note de blocage à 0 : M1 seulement (ressource).
Constats : (a) le modèle n'écrit jamais de paramètre « nombre » pour C4, donc la sortie n'est pas bornée à l'implémentation ;
(b) B1 colle à la demande (nom PostgreSQL) au lieu d'un outil de recherche générique ; (c) M1 : la ressource `conteneurs` existe dans la taxonomie mais le modèle la remplace par `processus`, avec la valeur de la demande codée en dur : c'est exactement ce que la règle « jamais d'outil par
formulation » interdit ; (d) toutes les fiches de lecture sont en lecture seule, sans privilège excessif.
Limite : un seul notateur, non aveugle, 3 graines quasi identiques ; ne vaut pas évaluation de la pertinence générale.
