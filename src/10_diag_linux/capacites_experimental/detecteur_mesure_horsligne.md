# Détecteur de valeurs de la demande : mesure hors ligne (aucun appel à Qwen, aucun validateur modifié)

Script : `detecteur_valeurs.py` (avertissement seulement : il signale la valeur et son emplacement, ne rejette ni ne
réécrit). Résultat brut : `logs/10_diag_linux/capacites_detecteur_horsligne.json` (42 fiches). Les valeurs candidates
sont extraites de la DEMANDE par règles génériques (nombre, identifiant avec `_` `.` ou chiffre, guillemets, nom propre),
sans liste par formulation. Ordre décidé : mesure hors ligne → analyse des erreurs → revue Opus → décision. Étape en cours :
mesure et préparation de l'examen humain ; PAS de décision d'implémentation.

## 1. Données
42 fiches `absente` produites (pas 45) : T2a-v1 15, T2a-v2 15, T2b 12 (C1 de T2b n'a produit aucune fiche). Chaque fiche est
analysée telle que produite, qu'elle ait été acceptée ou rejetée par Python.

## 2. Résultat brut (avant examen humain)
| Version | Fiches | Avec signalement | Sans signalement |
|---|---|---|---|
| T2a-v1 | 15 | 12 (B1, M1, B3, C4) | 3 (C1) |
| T2a-v2 | 15 | 12 | 3 (C1) |
| T2b | 12 | 5 (B3 g2, g3, C4 ×3) | 7 |
Concordance avec `valeur_en_dur.py` (liste préenregistrée par formulation) : 42/42 fiches, mais ce n'est PAS une validation :
les deux outils partent des mêmes six demandes (circularité). Les emplacements viennent en plus : `nom`, `description`,
`resultat_attendu`, `justification`, `risques`/`tests_necessaires`, et dans `parametres` (`.choix`, `.valeur`).

## 3. Motifs à faire examiner par l'humain (faux positifs / négatifs possibles)
| # | Motif | Fiches | Question à trancher |
|---|---|---|---|
| a | `PostgreSQL` dans `nom` ou `description` (B1) | v1, v2 | vrai positif : valeur de la demande gravée dans la capacité ? |
| b | `10` dans `resultat_attendu` seul (C4, T2b) | 3 | vrai positif, ou simple description de la réponse attendue pour CETTE demande ? |
| c | `web-01` dans `parametres.*.choix` (M1) | 6 | forcé par le contrat (`chaine_choisie` exige des `choix`) : signalement légitime mais inévitable ? |
| d | `valeur` d'un paramètre (B1 g2/g3 v2, B3 g1 v2) | 3 | vrai positif (clé non autorisée) |
| e | `pg_hba` dans `justification` (B3 g3, T2b ; ERRATA : aussi dans `resultat_attendu`, pas « seule ») | 1 | une justification peut citer la demande : faux positif d'emplacement ? |
| f | C1 : aucune valeur dans la demande, aucun signalement | 6 | confirmer l'absence de faux négatif (autres valeurs en dur dans ces fiches ?) |
| g | `postgres` en minuscules (B4), non détecté par construction | 0 fiche (B4 sans fiche) | faux négatif connu du détecteur |

Limites de la mesure : (1) le détecteur a été corrigé pendant son écriture après avoir vu les demandes (« Montre-moi »
prise pour un identifiant ; règle ajoutée : un identifiant contient `_`, `.` ou un chiffre) : la mesure est donc optimiste ;
(2) 6 demandes seulement, dont une sans valeur ; (3) les faux négatifs ne se mesurent qu'à la lecture humaine des fiches ;
(4) aucune validation sur V1, qui contient d'autres formes de valeurs (chemins, ports, noms de services) ;
(5) examen humain non fait : les étiquettes « vrai/faux positif » ci-dessus sont des questions, pas des résultats.

## 4. Étapes suivantes
1. ~~Examen des motifs a à g~~ : fait au §5 (étiquetage de l'agent, PRÉLIMINAIRE).
2. Contre-lecture par l'utilisateur du §5, puis décision sur le périmètre du détecteur.
3. Revue Opus ciblée seulement si l'on décide d'intégrer le détecteur. Aucune modification de `capacites.py`,
   du `Dossier` ni du détecteur avant.

## 5. Bilan humain des 42 fiches (lecture complète du texte de chaque fiche signalée et des 13 non signalées)

Étiquetage fait par l'agent, NON à l'aveugle (les demandes sont connues) : à contre-lire. Le détecteur et les fiches
n'ont pas été modifiés. Trois classes pour un signalement :
- **D** : valeur propre à la demande codée en dur dans la capacité (nom spécialisé, `choix`, `valeur` de paramètre,
  ou quantité fixe sans paramètre correspondant) ;
- **T** : valeur présente dans le texte (`description`, `resultat_attendu`) alors que la capacité est paramétrée :
  vrai signalement, défaut de rédaction, pas de comportement figé ;
- **L** : emplacement légitime (`justification`, `tests_necessaires` peuvent citer la demande) : faux positif d'emplacement.

| Groupe | Fiches | Classe | Constat |
|---|---|---|---|
| B1 v1 ×3, v2 ×3 | 6 | D | nom `recherche_fichiers_config_postgresql` ; en v2 g2/g3 aussi `valeur` |
| B3 v2 g1 | 1 | D | `valeur: pg_hba` dans le paramètre |
| M1 v1 ×3, v2 ×3 | 6 | D | `choix: [web-01]` : la capacité ne sait lister que ce conteneur. Cause = lacune du contrat (`chaine_choisie` exige des `choix`), mais la fiche est bien figée |
| C4 v1 ×3, T2b g1, g3 | 5 | D | « 10 derniers commits » sans paramètre de nombre : quantité fixe |
| B3 v1 ×3, v2 g2/g3, T2b g2/g3 | 7 | T | `'pg_hba'` seulement dans `description`/`resultat_attendu`, paramètre `motif_recherche` présent |
| C4 v2 ×3, T2b g2 | 4 | T | paramètre `nombre` 1–100 présent, texte « 10 » : incohérence, pas de comportement figé (classement discutable : D pour un lecteur strict) |
| **Total signalées** | **29** | **D 18, T 11** | |

- **Faux positifs de fiche : 0 sur 29.** Faux positifs d'EMPLACEMENT : 2 (B3 T2b g3 `justification` ; M1 v1 g3 `tests_necessaires`),
  classe L. Ils confirment que `valeur_en_dur.py` a raison d'écarter ces champs (`champs_a_part`) ; le détecteur hors ligne
  ne le fait pas encore.
- **Faux négatifs : 0 observé** sur les 13 fiches non signalées, relues en entier : C1 ×6 (la demande ne contient aucune
  valeur ponctuelle : vrais négatifs), T2b B1 ×3 et B3 g1 (capacités génériques correctes sur ce critère), T2b M1 ×3
  (aucun `web-01`). Un faux négatif reste possible mais n'est pas observable ici (B4 n'a produit aucune fiche ; mot simple
  en minuscules non détecté).
- **Hors du périmètre du détecteur, vus à la lecture** : « base de données Git » (C4 v2 g2, erreur factuelle) ; ressource
  `processus` au lieu de `conteneurs` (M1, toutes versions) ; `chaine_choisie` sans `choix` (M1 T2b, rejetée par Python) ;
  clés de fiche manquantes (T2b). Le détecteur ne les voit pas et n'a pas à les voir.
- **Ce que le détecteur permettrait** : distinguer D de T demande un jugement sur la présence d'un paramètre
  correspondant ; il signale seulement la valeur et l'emplacement. C'est suffisant pour un AVERTISSEMENT présenté à
  l'humain lors de la revue d'une fiche, insuffisant pour un rejet automatique.

Limites : 6 demandes dont une sans valeur ; détecteur corrigé après observation des demandes ; concordance avec
`valeur_en_dur.py` non indépendante ; étiquetage non à l'aveugle ; mots simples en minuscules non détectés ; aucune
fiabilité générale démontrable avec 42 fiches issues de 3 consignes sur 5 formulations.
