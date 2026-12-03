# Scénario minimal d'acquisition fonctionnelle (persistance, `--simule` et un essai `--reel` exécutés)

> État : `registre_persistant.py`, `valider_dossier.py`, `demo_acquisition.py --simule` et leurs 26 tests existent. La revue de
> sécurité y est SIMULÉE ; `chercher_fichiers.py` n'est pas validée (corrections A, B, C, D et mode `nom` en attente :
> `chercher_fichiers_revue_a_appliquer.md`).
> `--reel` : 1er essai (boucle 06.5) = persistance démontrée, réutilisation non démontrée (Qwen répondait sans appeler l'outil). 2e essai (exécution directe par Python après triage) = réutilisation démontrée une fois, réponse fondée sur `conf/nginx.conf` ; voir `premiere_acquisition_reelle.md`.

Objectif : montrer UNE fois, de bout en bout, qu'une capacité absente est proposée, validée par l'humain, installée,
enregistrée durablement et réutilisée pour la demande initiale. Démonstration d'un cycle, pas une mesure statistique.

## 1. Capacité choisie : `chercher_fichiers` (générique)
Le code existe déjà (`chercher_fichiers.py`, écrit par un humain, 58 tests du prototype) : on évite d'écrire un
second code à relire. R0 n'a aucun outil `fichiers` : la demande B1 est donc réellement absente en R0 et devient `generique`
en R1. Git (`git_log`) vient en deuxième capacité, pour vérifier que la chaîne se généralise : il exigerait d'écrire
et relire une implémentation neuve.

## 2. Ce qui existe déjà (rien à refaire)
| Étape du cycle | Existant |
|---|---|
| 2-3 triage et fiche | `triage_t2a.py` (consigne v2 figée), `capacites.lire_triage`, validateur Python |
| 4 validation humaine | `Dossier` : accepter, refuser, modifier (`reviser`), différer ; acteurs contrôlés |
| 5 implémentation et tests | `chercher_fichiers.creer_chercher_fichiers`, `Dossier.deposer_implementation` (empreinte du code) |
| 6a autorisation et admission | `Dossier.autoriser`, `RegistreAutorise.admettre` (revalide fiche et empreintes) |
| 7 reprise | `RegistreAutorise.adapter_065()` : dict nom → fonction attendu par la boucle 06.5 |

## 3. Ce qui manque (le chemin minimal)
1. **Persistance (étape 6 de la feuille de route), en JSON, métadonnées seulement.**
   `registre_persistant.py` : `sauver(registre, chemin)` écrit, pour chaque capacité admise par dossier, `Capacite`,
   empreinte de la fiche, empreinte du code, journal du dossier. `charger(chemin, installes)` reconstruit le registre.
   Règles : (a) le JSON ne contient jamais de code ni de nom de module à importer ; (b) `installes` est une table
   écrite par un humain `{nom: fabrique}` (ici `chercher_fichiers`) ; (c) au chargement, la fonction est recréée par
   la fabrique, son `empreinte_fonction` est comparée à celle du JSON, et la fiche est revalidée ; en cas d'écart,
   la capacité n'est PAS chargée et un avertissement est écrit ; (d) le fichier vit hors dépôt (à ajouter au
   `.gitignore` AVANT création) ; la démonstration écrit dans un dossier temporaire.
2. **Interface humaine minimale** (`valider_dossier.py`) : affiche la fiche et les avertissements du détecteur
   (information, jamais un rejet), puis propose accepter / refuser / modifier / différer, puis, après tests et relecture,
   autoriser. L'acteur est posé par ce script, jamais par une sortie du modèle.
3. **Fiche exploitable.** Aucune fiche `fichiers` de Qwen n'est acceptée par Python parmi les 42 fiches (vérifié : B1, B3
   et M1, trois versions ; B1/B3 : nom trop long, clé `valeur`, motif non borné). Chemin honnête : la fiche de Qwen est présentée, l'humain demande une
   modification (`modifier`), et une fiche REVISÉE écrite par l'humain est revalidée (`reviser`). La démonstration
   ne prétend pas que Qwen produit seul la fiche finale ; elle le dit.
4. **Script de démonstration** (`demo_acquisition.py`), en deux modes : `--simule` (modèle scripté, déterministe, sans
   Ollama) et `--reel` (Qwen, après autorisation). Séquence : R0 → demande B1 → triage `absente` → fiche → revue humaine →
   dépôt, tests, revue, autorisation → `sauver` → redémarrage simulé (nouveau registre via `charger`) → triage
   `generique` → boucle 06.5 avec `adapter_065()` → réponse fondée sur la sortie de l'outil.
5. **Reprise sans toucher 06.5** : construire `Agent(..., outils=...)` comme le fait `diag_agent.diagnostiquer`, avec
   une consigne qui liste `catalogue_compact()`, dans le script de démonstration. `065c`, `06.6` et les outils Linux ne
   changent pas ; `diag_agent.py` n'est pas non plus modifié.

## 4. Critères de réussite de la démonstration (à fixer avant le mode `--reel`)
- Mode simulé : toutes les étapes passent ; un fichier d'outil altéré après admission n'est pas rechargé ; un JSON édité
  à la main (capacité ajoutée, empreinte changée) ne produit aucune capacité utilisable ; le modèle n'a aucun chemin
  vers `Dossier.appliquer` ni vers le JSON ; l'outil réutilisé est bien celui qui a été admis.
- Mode réel (≤ quelques appels, non statistique) : le triage R1 renvoie `generique` et la boucle appelle
  `chercher_fichiers` avec un argument valide. Si Qwen ne choisit pas l'outil, c'est une limite de sélection, non une
  absence de capacité (principe du projet) ; on le consigne sans réajuster la consigne dans la démonstration.

## 5. Fichiers
Nouveaux : `registre_persistant.py` (+ `_tests.py`), `valider_dossier.py`, `demo_acquisition.py`, ligne `.gitignore`
pour le dossier de persistance. Modifiés : README (feuille de route), éventuellement `catalogue.py` (aucune ligne
n'y passe `CHERCHER_FICHIERS` en actif : l'admission se fait par le registre, pas par le catalogue statique).
Intacts : `capacites.py`, `detecteur_valeurs.py`, 06.5, 06.6, outils Linux, `diag_agent.py`, JSONL et empreintes figés.

## 6. Prérequis humains et blocages réels
1. **Relecture humaine de `chercher_fichiers.py`** (étape 3 de la feuille de route) : sans elle, `revue_securite` est une
   formalité. C'est le principal prérequis, hors de portée de l'agent. Le mode oracle sur le contenu (reconstruction de
   jeton par requêtes successives) est un risque résiduel connu, mitigé seulement par le quota.
2. **Acteurs non authentifiés** : `acteur` est une chaîne posée par le code appelant ; la garantie « le modèle n'agit pas »
   repose sur l'architecture (le modèle n'appelle aucune de ces méthodes), pas sur une identité.
3. **JSON modifiable** par quiconque a accès au disque : l'empreinte du code détecte une altération du code, pas un
   JSON forgé avec le code installé. C'est acceptable parce que charger ne fait qu'exposer du code déjà installé par un
   humain ; la limite est à déclarer, un chiffrement/signature est hors périmètre.
4. `empreinte_fonction` ne couvre pas les modules importés ni les objets complexes de la fermeture (limite déjà documentée).
5. Le mode réel exige l'autorisation d'appeler Qwen/Ollama ; le mode simulé n'en a pas besoin.
6. L'injection I2 (le modèle suit une instruction de la demande) n'est pas résolue ; elle ne bloque pas la démonstration
   parce que le registre refuse tout outil non admis, mais elle reste un risque pour le triage.

Les étapes 6 et 7 de la feuille de route (persistance, multi-sessions) sont ainsi réduites au strict nécessaire ;
ce document ne les lance pas et n'ouvre aucune campagne de mesures.
