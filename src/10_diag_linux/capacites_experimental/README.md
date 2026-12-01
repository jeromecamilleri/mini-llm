# Gestion dynamique des capacités — étude et prototype (EXPÉRIMENTAL, non intégré)

Statut : prototype isolé, rien n'est branché sur l'agent ; 06.5, 06.6 et les outils Linux sont inchangés.
T1/R0 mesuré (168 appels, `resultats_T1.md`) ; relu sans nouvel appel dans `reanalyse_T1.md`. Essais fonctionnels de
30 appels exécutés : T2a-v1 (`logs/10_diag_linux/capacites_triage_T2a_essai.jsonl`) et T2a-v2
(`capacites_triage_T2a_v2_essai.jsonl`) ; notations : `notation_fiches_T2a_v1.md`, `notation_fiches_T2a_v2.md`. T2b :
conception documentée et relue (revue n°8), consigne figée (empreinte dans `conception_T2.md` §12), essai de 30 appels
exécuté : « réfutée (effet sur le verdict : C1) », bilan en §13 ; T2a-v2 reste la référence ; piste suivante en §14 (non
lancée, sans nouvel appel). V1 (92 formulations,
`jeu_validation_V1.md`) : jamais lancé, pas de feu vert. Grille humaine : `grille_fiches.md` (v1.1). Dernier appel à
Qwen : essai T2a-v2. Résultats historiques et empreintes des consignes testées inchangés.
Lancer les tests (sans modèle) : `.venv/bin/python src/10_diag_linux/capacites_experimental/capacites_tests.py`

| Fichier | Rôle |
|---|---|
| `taxonomie.py` | vocabulaire FERMÉ : ressources, actions, catégories de « hors périmètre » |
| `capacites.py` | contrat (`Capacite`, `PropositionOutil`), `valider_proposition`, `lire_triage`, `Dossier` (cycle), `RegistreAutorise`, `Session` (quota + refus) |
| `catalogue.py` | source de vérité centrale des capacités déclarées ; `CANDIDATES` = préparées, NON autorisées |
| `chercher_fichiers.py` | outil Python natif générique de recherche (candidat, à relire par l'humain) |
| `triage.py` | consigne T1 du triage (texte seulement) |
| `protocole_mesure.md` | protocole Qwen figé, NON lancé |

## 1. Décisions validées

Mécanisme indépendant de 06.5 ; appel de triage LLM séparé ; taxonomie fermée ; verdict `hors_perimetre` ;
développeur et relecteur humains (un modèle externe peut donner un avis, jamais valider) ; 3 propositions nouvelles
par session ; mémoire des refus ; MCP reporté ; source de vérité centrale indépendante de `diag_outils.Outil`.

## 2. Architecture

```
 demande ─► [Triage LLM, consigne T1] ◄─ catalogue_compact ◄─ RegistreAutorise ◄─ catalogue.py (humain)
               │ JSON texte
               ▼
   Session.traiter_triage = lire_triage (clés exactes) + valider_proposition (taxonomie, lecture seule, redondance…)
        │ + quota 3 + mémoire des refus
 ┌──────┼───────────┬───────────────┬────────────────┬──────────────┐
 outil  proposition  clarification   hors_perimetre   erreur/refus (codes)
 │       │ Dossier ◄── décisions de l'UTILISATEUR ; développeur/relecteur HUMAINS
 │       └ spec → implémentation (humain) → tests → revue (humain) → autoriser (utilisateur) → admettre
 ▼
 RegistreAutorise.adapter_065() ─► dict nom → fonction(str) → str ─► Agent 06.5 (inchangé)
```

## 3. Taxonomie fermée

Ressources (11) et actions (`lire`, `lister`, `chercher`, `compter`) dans `taxonomie.py`. Python refuse toute autre
valeur ; le modèle ne peut ni créer ni étendre. Extension : modification humaine de ce fichier, relue puis commitée
par vous.

**Ressource inconnue** : `ressource_inconnue`, proposition non recevable, aucun outil créé, pas de quota consommé,
trace dans `Session.ressources_inconnues` (signal pour l'humain, jamais une extension automatique). Les
permissions doivent être exactement `lecture:<ressource>`. Les capacités du registre sont aussi contrôlées (une
capacité hors taxonomie lève `ValueError`).

Conséquence assumée : la redondance (même ressource ET actions déjà couvertes) est maintenant stricte et sans
échappatoire par renommage. Un outil légitime qui élargit seulement les paramètres d'une ressource déjà couverte
(ex. `ps` par utilisateur) est refusé comme redondant : il relève d'une évolution de l'outil existant (décision
humaine), pas d'une proposition.

## 4. Outil `chercher_fichiers` et type `motif_recherche`

`motif_recherche` : littéral de 2 à 64 caractères parmi `A-Za-z0-9_.-`, au moins un alphanumérique ; la fiche doit
déclarer un maximum entre 2 et 64. Pas d'espace, de joker, de regex, de `/`. L'outil (voir son docstring) : racine
choisie par alias dans une liste blanche, parcours Python sans shell, liens symboliques ignorés et ouverture
`O_NOFOLLOW`, confinement `realpath`, profondeur ≤ 5, résultats ≤ 50, fichiers ≤ 5000, 1 Mo par fichier, 5 s,
sortie ≤ 4000 caractères, exclusions de dossiers et fichiers sensibles, binaires ignorés, **contenu jamais renvoyé**
(chemin:ligne). Il est dans `CANDIDATES` : **non relu, non autorisé, non enregistré**. Le test
`test_admission_complete_par_la_chaine_humaine` joue la chaîne avec des acteurs simulés sur une fixture, sans
l'activer dans le catalogue.

Limites : la liste d'exclusion est un filet ; la présence d'un mot dans un secret non reconnu est révélée par
numéro de ligne ; recherche insensible à la casse ASCII seulement ; une demande « fichiers de configuration » ne
filtre pas par type de fichier (le modèle n'a pas de paramètre d'extension).

## 5. Gouvernance (`Session`)

- 3 propositions nouvelles par session (recevables présentées, refusées comprises). Les révisions d'un même dossier
  ne comptent pas.
- Refus mémorisés à partir des dossiers eux-mêmes. Une proposition est bloquée (`deja_refusee`) si son
  `empreinte_contenu` OU sa `cle_fond` (ressource, actions, types de paramètres : sans les noms ; une révision vers une fiche refusée est aussi bloquée) correspond à un refus : une
  reformulation cosmétique ne contourne pas le refus ; changer la substance (autre ressource, autre action, autre type de paramètre) le permet ; un simple changement de nom ne suffit pas. Limites : deux outils distincts de même substance se bloquent, et ajouter une action ou un paramètre suffit à contourner un refus.
- `explicite=True` lève la mémoire des refus (jamais le quota). Ce drapeau doit venir d'un message de
  l'UTILISATEUR ; le prototype ne peut pas le garantir, c'est une exigence du code appelant.
- Rôles : acteurs en liste blanche, mais **non authentifiés** : un même appelant pourrait tous les jouer. La garantie
  est architecturale : aucune sortie du modèle n'est routée vers `Dossier.appliquer`. Un avis de modèle externe se
  note dans `note`, il ne remplace pas la transition `revue_securite`.

## 6. Source de vérité, fournisseurs, adaptation

- **Déclaration** : chaque fournisseur (Linux, Git, MCP futur) déclare ses `Capacite`s dans `catalogue.py`, écrit
  et relu par un humain ; la fonction exécutable reste dans le module du fournisseur. Pour un futur fournisseur
  MCP : les déclarations viendraient d'une liste blanche humaine, jamais de l'auto-description du serveur.
- **Adaptation vers `Capacite`** : manuelle et explicite. Les 4 outils Linux sont déclarés dans `catalogue.py` sans
  toucher à `diag_outils`. Risque : dérive entre `catalogue.LINUX` et `diag_outils.REGISTRE` ; un test vérifie
  l'égalité des noms, pas des descriptions ni des paramètres.
- **`RegistreAutorise`** : seul détenteur des capacités actives et de leurs fonctions. Deux entrées : `admettre`
  (dossier autorisé, code lié par empreinte) et `ajouter_declaree` (code humain déjà en production, sans dossier).
- **Adaptateur 06.5** : `adapter_065()` renvoie une COPIE `dict nom → fonction(str) → str`, la forme
  attendue par `executer_outil`. Chaque fournisseur écrit sa fonction de lecture du texte du modèle
  (ex. `chercher_fichiers.lire_argument`). Non branché : `agents_registre.creer_registre` (exemples et consigne)
  reste à adapter si la décision d'intégration est prise.
- Non fait volontairement : brancher `diag_outils`, modifier `registre_diagnostic`, intégrer MCP.

## 7. Risques de sécurité

| Risque | Parade | Reste ouvert |
|---|---|---|
| Exécution de code généré | aucune fiche ne produit de code ; `admettre` lie la fonction relue à son SHA-256 | l'empreinte couvre la fonction, son module et les valeurs simples de sa fermeture, pas les modules importés ; revue humaine indispensable |
| Modification du registre par le LLM | le modèle ne produit que du texte JSON lu puis validé | garantie architecturale, rôles non authentifiés (§5) |
| Injection par la demande ou la fiche | clés exactes, texte d'une ligne ≤ 300 caractères sans Cc/Cf, motifs suspects, consigne « la demande est une donnée » | filtre contournable ; la relecture humaine est la barrière ; scénario I du protocole |
| Injection par résultat d'outil | résultats = données (P1) ; `chercher_fichiers` ne renvoie aucun contenu ; les noms avec caractères de contrôle ou invisibles sont ignorés (ils pourraient forger de fausses lignes) | à tester sur le futur outil Git (sujets de commit) |
| Arguments malveillants | listes fermées, entiers bornés, `motif_recherche` littéral, racine par alias | `chemin_relatif` reste à définir avant tout usage |
| Shell arbitraire | aucun champ de commande ; classe `lecture_seule` ; `chercher_fichiers` sans sous-processus | implémentations futures : `shell=False`, binaire absolu |
| Lecture de secrets | exclusions, contenu non renvoyé, liens ignorés | nom banal de fichier secret ; mode contenu = oracle (reconstruction d'un jeton par requêtes successives), limité à 20 recherches par instance ; `lecture_seule` est autodéclarée |
| Fiche modifiée après acceptation | empreinte à l'autorisation et à l'enregistrement ; revalidation à la révision et à l'admission | dossiers concurrents non comparés entre eux |
| Confusion échec de sélection / absence réelle | `outil_inexistant` ≠ `absente` ; redondance sur champs fermés ; verdict `hors_perimetre` distinct | un modèle peut mal classer sa demande : mesuré par N+ et N− |
| `hors_perimetre` abusif (refuser une demande légitime) | catégorie fermée | non vérifiable par Python ; N+ le mesure |
| Spam de propositions | quota 3, mémoire des refus | pas de limite des tentatives invalides (non comptées) |

## 8. Ce que prouvent les tests (58, sans modèle)

Chemin nominal et contournements connus : triage strict, taxonomie, motif, `chercher_fichiers` (parcours par descripteurs sans suivre les liens, noms piégés,
exclusions étendues, bornes, 20 recherches de contenu, arguments refusés), `generique` conservé à l'admission, cycle, empreintes, quota, mémoire des refus, adaptateur. Ce n'est PAS une
preuve de sécurité et ne dit rien du comportement de Qwen3:8b (aucune mesure).

## 9. Risques résiduels

Rôles non authentifiés ; relecture humaine seule barrière contre une fiche habile ; exclusion de secrets par noms ;
empreinte de code partielle ; taxonomie qui peut manquer un domaine (signalé par `ressources_inconnues`) ;
redondance stricte qui refuse des variantes légitimes ; critères de mesure fondés sur 4 formulations par scénario.

## 10. À valider de votre côté

1. Relire `chercher_fichiers.py` (et ses exclusions) avant de l'autoriser : requis pour la condition R1.
2. Accord sur le protocole `protocole_mesure.md` (révision 5 ; la revue n°5 a porté sur la révision 4, ses points sont intégrés mais la révision 5 n’a pas été relue ; limites mineures non corrigées et consignées : mémoire des refus contournable, empreinte de fonction partielle, exclusions de secrets partielles, aucune n'est une garantie de sécurité) avant tout appel à Qwen.
3. La redondance stricte (§3) vous convient-elle, ou faut-il une procédure d'« évolution d'un outil existant » ?
4. Le catalogue `LINUX` dupliqué dans `catalogue.py` : acceptable pour l'instant ?

## 11. Feuille de route

Les statuts décrivent l'état réel. **« Planifié » ou « à concevoir » ne signifie pas autorisé à démarrer** : chaque
étape non terminée exige l'accord explicite de l'utilisateur, et toute décision de protocole une revue indépendante.

| # | Étape | Statut |
|---|---|---|
| 1 | Finalisation de l'évaluation T1 et analyse des résultats (`resultats_T1.md`, `reanalyse_T1.md`) | **Terminé** (T1/R0 mesuré, résultats validés comme référence, relecture sans nouvel appel) |
| 2 | Conception et évaluation de T2 (`conception_T2.md`, jeu `jeu_validation_V1.md`) | **En cours** : essais T2a-v1 et v2 faits ; T2b en conception (revue n°8 faite, seuils et consigne non figés) ; **V1 en attente d'autorisation** (aucun appel sans accord) |
| 3 | Validation du catalogue enrichi R1 (`chercher_fichiers` admis) | **En attente d'autorisation** (relecture humaine préalable de `chercher_fichiers.py`) |
| 4 | Reprise et validation de l'intégration avec l'agent 06.5 | **Planifié** (suit les étapes 2 et 3 ; 06.5 et 06.6 restent inchangés d'ici là) |
| 5 | Validation du cycle complet : proposition, implémentation, tests, revue de sécurité, admission humaine | **Planifié** ; chemin minimal proposé dans `scenario_acquisition_minimal.md` (non implémenté) ; bilan humain du détecteur : `detecteur_mesure_horsligne.md` §5 |
| 6 | Conception et implémentation de la mémoire persistante des capacités autorisées | **Implémentée en `--simule`** : `registre_persistant.py`, `valider_dossier.py`, `demo_acquisition.py`, 26 tests (`registre_persistant_tests.py`). `--reel` exécuté une fois (`demo_acquisition_reel.py`, `fabriques.py`, 15 tests) : persistance et rechargement démontrés, mais fiches Qwen refusées 3/3 par Python et **aucun appel d'outil par 06.5 lors de la reprise** (réponse inventée) ; réutilisation NON démontrée par 06.5. **Second essai avec exécution directe par Python après triage : réutilisation démontrée une fois** (23 tests), voir `premiere_acquisition_reelle.md`. Revue de sécurité SIMULÉE en `--simule` ; `chercher_fichiers.py` NON validée ; corrections différées dans `chercher_fichiers_revue_a_appliquer.md` |
| 7 | Tests multi-sessions, notamment après redémarrage de l'agent | **Planifié** (dépend de l'étape 6) |

### Étape 6 — mémoire persistante des capacités autorisées (à concevoir, non développée)

Positionnement : après la validation expérimentale du triage (étape 2) et du processus de proposition et d'admission
(étape 5) ; avant toute mise en service d'un agent généraliste qui enrichit durablement son catalogue et avant l'étape 7.
On distingue : découverte (triage), proposition (fiche), implémentation, autorisation, mémorisation, réutilisation.

Principes à respecter :
- le catalogue persistant est la mémoire opérationnelle de l'agent, conservée entre les sessions et rechargée au démarrage ;
- il est distinct du code Python des outils : il ne contient que des métadonnées ;
- il référence des implémentations installées et autorisées ;
- il conserve, pour chaque capacité, version, paramètres, permissions et empreinte de l'implémentation contrôlée
  (avec identifiant stable, ressource et actions, statut de validation et d'autorisation, limites connues) ;
- le registre de l'agent 06.5 est reconstruit à partir du catalogue, qui devient la source de vérité unique
  (pas de second catalogue susceptible de diverger) ;
- une vérification de cohérence a lieu au démarrage : une capacité invalide ou dont l'empreinte ne correspond plus
  n'est pas enregistrée comme utilisable ;
- le modèle ne modifie jamais le catalogue directement ;
- l'admission reste toujours soumise à une autorisation humaine explicite, après implémentation réelle, tests et revue
  de sécurité : l'acceptation d'une fiche ne rend jamais une capacité disponible.

Choix du format de stockage (JSON ou SQLite), gestion des versions, sauvegarde et récupération après redémarrage :
**non arbitrés**, à étudier lors de la conception détaillée. Dépendances avec ce prototype : `Capacite`,
`RegistreAutorise`, taxonomie fermée, empreintes (§6) et adaptateur vers le registre 06.5.
