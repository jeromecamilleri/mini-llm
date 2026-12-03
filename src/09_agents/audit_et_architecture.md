# Audit et architecture — 09_agents

## L'essentiel en 30 secondes

**Mis à jour le 29 novembre 2026 après la revue multi-agents du plan et la leçon 00. Conception validée par l'utilisateur ; implémentation des leçons 02 à 09 non commencée.**

**Agent = modèle + harnais + outils + état + mécanismes de contrôle.** Qwen3 8B (Ollama) reste le modèle de référence, le mini-GPT n'est pas utilisé comme agent, et aucun framework d'agents n'est employé.

La leçon 01 offre une bonne base (boucle courte, protocole visible, traces) : on **extrait progressivement les responsabilités**, on ne réécrit pas la boucle. `tools/harnais.py` et la leçon 01 restent **sans modification**.

Ce qui a changé depuis le premier audit :
- une **leçon 00** mesure l'environnement Ollama (réalisée, résultats dans [sa fiche](fiches/00_mesures_ollama.md)) ;
- le chapitre vise un **laboratoire multi-agents** à trois agents spécialisés (Documentaliste, Analyste, Contrôleur) et un orchestrateur, sur un scénario photovoltaïque synthétique ;
- tous les modules vont dans `tools/`, avec des noms sans collision ;
- l'évaluation repose sur **20 dossiers de développement et 20 dossiers de confirmation**.

[Entrée du chapitre](README.md) · [Plan des leçons et évaluation](plan_lecons_02_08.md) · [Fiche 00](fiches/00_mesures_ollama.md)

## 1. Périmètre examiné


Lecture intégrale des quatre fichiers source et documentaires de `src/09_agents/` :

| Fichier | Responsabilité actuelle |
|---|---|
| `README.md` | Objectif, prérequis, statut et pistes |
| `fiches/01_boucle_minimale.md` | Explication et interprétation des quatre essais |
| `scripts/01_boucle_minimale.py` | Chargement des données, outil de recherche, consigne, lancement, contrôles et écriture des résultats |
| `tools/harnais.py` | Appel du modèle, lecture du protocole, calcul arithmétique et boucle |

Le fichier `tools/__pycache__/harnais.cpython-314.pyc` est un cache Python généré, pas une source à maintenir. Il n'existe pas d'autre leçon ni de script de vérification dans ce chapitre à cette date. *Mise à jour : la leçon 00 (mesures Ollama, son script de tests et sa fiche) a été ajoutée depuis ; elle n'a pas modifié la leçon 01.*

Les deux journaux ont été lus intégralement : [trace structurée](../../logs/09_agents/agents_01_trace.json) et [sortie console](../../logs/09_agents/agents_01_boucle_minimale.txt). Les « quatre expériences » sont **quatre questions d'une même exécution**, pas quatre protocoles indépendants.

La cohérence a été confrontée au README et au bilan de `08_rag_wikipedia`, au lecteur `lire_passages` de son module `tools/bm25.py`, à son script `11_bm25_contre_bge.py`, aux conventions du dépôt et à `logs/README.md`. Aucun chapitre précédent n'a été modifié.

Des sondes locales, sans modèle ni réseau, ont confirmé quelques comportements du harnais en remplaçant temporairement l'appel au modèle par des sorties prédéfinies en mémoire. **Aucune nouvelle exécution Qwen, aucun entraînement, aucun recalcul des vecteurs.** Ces sondes ne constituent pas une nouvelle évaluation du modèle.

## 2. Responsabilités concentrées dans le harnais

Références du harnais : lignes du code examiné, laissé inchangé par cet audit. Dans le script, seule la docstring pédagogique est mise à jour ; la logique exécutable reste inchangée.

| Zone | Ce qu'elle fait | Ce qu'il faut conserver |
|---|---|---|
| `tools/harnais.py:31–39`, `appeler_modele` | Transport HTTP vers Ollama, options de génération, extraction du texte | Adaptateur local simple ; température 0, graine 0, `think: false`, plafond de 200 tokens générés |
| `tools/harnais.py:42–57`, `lire_action` | Interprétation de la sortie en réponse, outil ou erreur | Protocole JSON manuel, facile à observer |
| `tools/harnais.py:60–71`, `calculer` | Analyse d'une expression et exécution d'opérations autorisées | Arithmétique par arbre syntaxique, sans `eval` ni exécution de code arbitraire |
| `tools/harnais.py:74–101`, `boucle` | État de conversation, appels au modèle, dispatch des outils, erreurs, traces, arrêt | Une boucle séquentielle et un retour explicite `(réponse, trace, raison)` |

Un **arbre syntaxique** représente les nombres et opérations d'une expression. Le **dispatch** est le choix de la fonction à appeler à partir de son nom.

Les responsabilités ne sont pas toutes dans ce fichier : `chercher` est défini dans le script `scripts/01_boucle_minimale.py` et dépend de variables globales chargées au lancement. La description des outils dans `CONSIGNE` et leur dictionnaire `OUTILS` sont séparés : ils pourraient diverger lors d'un ajout.

## 3. Mécanismes présents et manquants

| Mécanisme | État constaté | Évolution utile |
|---|---|---|
| Réponse finale / outil | Distinction présente ; toute clé `reponse` est prioritaire | Exiger une seule variante, avec les bons types |
| Format invalide | Erreur renvoyée au modèle, pas consommé | Vérifier l'objet entier et tracer une catégorie d'erreur |
| Enregistrement d'outils | Dictionnaire nom → fonction ; noms inconnus refusés | Ajouter description et contrat d'arguments dans un registre unique |
| Erreur d'exécution d'outil | `Exception` interceptée ; la boucle peut continuer | Résultat structuré, politique de reprise bornée |
| Arguments invalides | Conversion générale en chaînes ; erreurs parfois découvertes par l'outil | Validation avant toute exécution |
| Résultat vide | Accepté comme une observation ordinaire | Statut explicite ; ne pas confondre vide et hors sujet |
| Résultat volumineux | Recherche limitée à 3 extraits de 400 caractères ; aucune limite générique | Budget d'observation et de contexte, troncature signalée |
| Appels répétitifs | Aucun repérage ; répétition possible jusqu'à la limite | Compter les appels normalisés et les cycles courts |
| Limite d'étapes | 6 sorties du modèle au maximum ; erreurs comprises | Conserver ce contrôle, préciser qu'une réponse finale consomme aussi un pas |
| Limite de temps | Délais HTTP de 300 s pour Qwen, 120 s pour bge ; pas de budget global | Temps total, délais par appel et arrêt explicite |
| État | Listes locales `messages` et `trace`, réinitialisées par question | État explicite seulement quand reprise et sélection du contexte le nécessitent |
| Vérification | Fin immédiate dès qu'une réponse est reconnue | Vérifier unités, calculs et sources avant acceptation, de façon bornée |
| Clarification | Pas d'action dédiée | Suspendre la tâche avec une question à l'utilisateur, sans inventer sa réponse |
| Permissions | Liste des outils accessibles ; calcul limité à certaines opérations | Politique explicite et testable ; pas de permission donnée par le seul prompt |
| Évaluation | Affichage des pas, outils, formats invalides et trois contrôles simples | Séparer réussite de la tâche, respect du protocole et appui documentaire |

### Protocole : la consigne est plus stricte que le lecteur

`lire_action` cherche le premier `{` puis décode le premier objet sans vérifier la fin du texte (`tools/harnais.py:44–57`). Les sondes ont confirmé :

| Sortie donnée au lecteur | Comportement actuel |
|---|---|
| Préambule puis `{"reponse":"ok"}` puis texte | Réponse acceptée |
| `{"reponse":"ok"} {"outil":"calculer","argument":"2+2"}` | Premier objet accepté, second ignoré |
| Un objet contenant à la fois `reponse`, `outil` et `argument` | Réponse acceptée, outil ignoré |
| `{"outil":null,"argument":{"x":1}}` | Valeurs converties en chaînes ; pas de rejet de type au décodage |
| `{"reponse":null}` | Réponse égale à la chaîne `"None"` |

L'absence d'erreur de format dans les quatre traces ne prouve donc pas que le lecteur applique le contrat annoncé. Le durcissement sera une **modification de comportement distincte**, prévue en leçon 03, pas dissimulée dans la modularisation.

### Arrêts, erreurs et ressources

Une panne d'outil simulée a été renvoyée au modèle et suivie d'une réponse finale ; trois appels identiques renvoyant une chaîne vide ont été exécutés jusqu'à la limite de trois pas. Une panne simulée de `appeler_modele` s'est propagée hors de `boucle` : l'appel est hors du bloc de gestion des erreurs d'outil (`tools/harnais.py:79`, `:93–97`).

La limite de pas n'est **pas une limite de durée**. Les délais HTTP ne couvrent pas toute la tâche ; un calcul local n'a pas de limite de coût, notamment pour la puissance `**`. Prévoir des bornes sur la longueur d'expression, sa profondeur et ses opérandes avant de parler de robustesse. Il ne faut pas promettre qu'une vérification de l'heure entre deux pas peut interrompre une fonction déjà bloquée.

L'option `dernier` ne décharge Qwen que si le dernier cas atteint exactement le dernier pas autorisé (`tools/harnais.py:79`). Une fin anticipée n'envoie pas `keep_alive=0`. Ce détail compte pour la mémoire de la GTX 1070, mais ne justifie pas de gérer ou d'arrêter un serveur partagé pendant cet audit.

### Sources et contexte

La recherche réutilise bien le cache bge-m3 et les passages de `08_rag_wikipedia` ; la sortie enregistrée indique **28 377 passages et des vecteurs de forme (28 377, 1 024)**. Le code de recherche normalise les vecteurs puis classe les similarités avec NumPy.

Limites de l'adaptation actuelle (chargement des vecteurs et fonction `chercher` de `scripts/01_boucle_minimale.py`) :

- Le cache est chargé sans vérifier sa forme, ses valeurs finies ou son association à l'ordre des passages. La leçon 11 précédente contrôle au moins sa forme ; le chapitre 09 doit contrôler ses propres préconditions sans modifier le chapitre 08.
- Les repères `[1]`, `[2]`, `[3]` sont des rangs locaux réutilisés à chaque recherche, pas des identifiants de passage stables. Ni section, ni score, ni provenance stable ne sont rendus à l'agent.
- Une recherche renvoie les trois meilleurs résultats même s'ils sont hors sujet. Un score de similarité n'est pas une probabilité de pertinence ; ne pas inventer un seuil universel.
- Les extraits sont coupés à 400 caractères sans marque de troncature. Un passage retrouvé peut contenir une preuve qui n'a pas été transmise.
- Les observations sont ajoutées comme messages de rôle `user`, préfixés « Observation ». Elles ne sont pas distinguées structurellement d'une intervention humaine.
- Tout l'historique est renvoyé, sans comptage du budget de contexte ni stratégie de réduction.

### Traces et reproductibilité

Le JSON conserve question, réponse, arrêt, sorties brutes du modèle, appels et observations. C'est une base précieuse à préserver.

Il manque cependant : identifiant d'exécution, configuration complète, consigne exacte, versions et empreintes des modèles/données/code, durées, compteurs de tokens et statuts structurés des outils. Le script écrit à un **nom fixe** et ne sauvegarde qu'après les quatre questions (appel final à `write_text` dans `scripts/01_boucle_minimale.py`) : une relance remplace la trace, une panne avant la fin peut perdre les nouveaux résultats. Le fichier console ne remplace pas le JSON : il tronque l'affichage des observations à 260 caractères.

La température 0 et la graine 0 sont présentes, mais ne suffisent pas à promettre une reproduction bit à bit entre différentes versions d'Ollama ou différents matériels.

## 4. Relecture des quatre expériences

Source : [trace complète existante](../../logs/09_agents/agents_01_trace.json). Les interprétations ci-dessous ne viennent pas de nouvelles générations.

| Cas | Observation réelle | Conclusion permise et limite |
|---|---|---|
| Planète la plus proche du Soleil | 2 pas, une recherche, réponse « Mercure » ; les passages 2 et 3 donnent la preuve | Réponse correcte et compatible avec les observations. Le passage 1 hors sujet n'empêche pas cette réussite ; la trace seule ne prouve pas que le modèle dépend de l'outil |
| `17 × 23` | 2 pas, `calculer("17*23")`, observation et réponse `391` | Appel pertinent et résultat correctement restitué sur ce cas ; pas une preuve générale de maîtrise des outils |
| Diamètre de Mercure en mètres | 3 pas, deux recherches ; la seconde donne un rayon équatorial de `2 439,7 km` ; réponse finale d'environ `4 879 km` | Reformulation observée, mais unité demandée non respectée et absence d'appel au calculateur. Le rayon permettrait `2 × 2 439,7 × 1 000 = 4 879 400 m` ; le diamètre `4 878 km` anticipé dans le script n'est pas la valeur de cette observation |
| Inventeur du téléphone | 2 pas, recherche donnant des passages sur le télescope, puis réponse sur Bell | Réponse non étayée par les observations reçues et absence d'abstention. **On ne peut pas démontrer « de mémoire »** : connaissance interne ou génération non fondée ne sont pas départagées par cette trace |

Comptes descriptifs : **9 sorties de modèle, 5 appels d'outils (4 recherches, 1 calcul), 0 erreur de format selon le lecteur actuel, 4 fins par réponse**. Deux cas satisfont directement la demande ; le troisième échoue sur l'unité, le quatrième sur l'appui documentaire attendu. Ces comptes ne deviennent pas des taux de fiabilité généralisables.

Pour le téléphone, l'audit établit l'absence de preuve **dans les extraits reçus**. L'absence d'un article dans l'export, annoncée par la leçon, ne démontre pas à elle seule l'absence de toute mention dans les 28 377 passages.

Les contrôles imprimés ne couvrent que la fin par réponse et la présence de « Mercure » / « 391 » dans les deux premiers résultats. Ils ne contrôlent ni la conversion du troisième cas ni l'abstention du quatrième (`ÉTAPE 3` de `scripts/01_boucle_minimale.py`).

## 5. Cohérence pédagogique et documentaire

**À conserver :** français, script numéroté à étapes, fiche associée ouverte par « L'essentiel en 30 secondes », modules dans `tools/`, import explicite des outils du chapitre précédent, calculs visibles en Python/NumPy et journaux dans `logs/09_agents/`.

**À préciser :** l'état et les contrôles existent déjà sous une forme minimale ; les nouvelles leçons les rendent explicites et les éprouvent. Il serait inexact de présenter le chapitre comme dépourvu de toute validation ou de toute gestion d'erreur.

La fiche 01 précise la souplesse réelle du parseur, le caractère non démontrable de l'origine « mémoire » et le nouveau programme d'évaluation. À la suite de la question sur Mercure, la fiche et la docstring expliquent aussi pourquoi un outil disponible n'est pas obligatoire et pourquoi le harnais accepte ici une mauvaise unité. Le récit expérimental reste historique, et la logique exécutable est inchangée. L'ancienne annonce d'une évaluation sur 88 questions dès la leçon suivante est remplacée par le présent plan.

Il n'est pas nécessaire de créer une nouvelle arborescence sous `docs/`, ni des fiches vides ou un bilan de résultats non obtenus. Les présents documents restent à côté du README du chapitre. Les leçons et leurs bilans seront créés seulement après validation puis exécution.

## 6. Ce que la leçon 00 change à la conception (observé)

Mesures sur la GTX 1070, Ollama 0.40.16, `qwen3:8b`, `num_ctx` 4096 ([détail](fiches/00_mesures_ollama.md)) :

| Constat | Conséquence de conception |
|---|---|
| Au-delà d'environ 4 000 tokens, Ollama coupe le prompt avant lecture (`WARN truncating input prompt`, limite 2 050 tokens, repère de tête perdu) sans erreur ; `prompt_eval_count` et `truncated = 0` ne le signalent pas | Chaque contexte d'agent reste **nettement sous 4 096 tokens** (marge à fixer, avec un plafond côté client) ; le repère de tête reste un contrôle |
| `prompt_eval_count` ne mesure pas le cache de préfixe ; Ollama garde plusieurs prompts en cache | Les coûts se comptent avec les tokens recalculés lus dans le journal, pas avec ce seul compteur ; une requête « froide » se vérifie, une graine différente ne suffit pas |
| La réponse d'une requête servie par le cache a divergé d'une réponse à froid (température 0) | Les résultats ne sont pas strictement reproductibles quand le cache intervient : répétitions et alternance des configurations |
| Préremplissage ≈ 480-540 tok/s, décodage ≈ 31-32 tok/s | Un contexte d'agent de 3 000 tokens coûte ≈ 6 s avant de générer ; la taille des contextes domine la durée |
| Concurrence NP=3, N=3 : S ≈ 1,11 (lecture) et ≈ 1,28 (rédaction), 7 critères satisfaits ; VRAM pic ≈ 7 022 MiB sur 7 373 | Le parallélisme est **une option modeste**, à mesurer de bout en bout ; la base est séquentielle |
| La longueur des réponses varie beaucoup (CV 20-25 % en rédaction) | Les durées d'agents se comparent avec les tokens générés ; le temps total seul est bruité |

Le service Ollama tourne maintenant avec `OLLAMA_NUM_PARALLEL=3` (décision de l'utilisateur) : tout essai de durée du chapitre le précise dans son manifeste.

## 7. Architecture cible

### Principes

- Dossiers habituels : `scripts/`, `fiches/`, `tools/` (« code réutilisable » : pas de `tools/tools/`).
- Un module par responsabilité **enseignée**, créé au moment de la leçon qui l'enseigne, pas avant.
- Noms préfixés `agents_` pour éviter les collisions Python avec les autres chapitres (par exemple `evaluation.py` du RAG), car les leçons ajoutent plusieurs `tools/` à `sys.path`.
- Pas de classes d'agent, de plugins ni de framework ; un orchestrateur écrit à la main.

### Modules proposés (non créés ; noms à valider à chaque leçon)

| Module | Leçon | Responsabilité |
|---|---|---|
| `tools/harnais.py` | 01 | **Inchangé** : boucle minimale historique |
| `tools/mesures_ollama.py` | 00 | Mesures de l'environnement (existe) |
| `tools/agents_modele.py` | 02 | Appel d'Ollama, options, mesures de tokens et durées ; interface injectable pour un faux modèle |
| `tools/agents_protocole.py` | 02-03 | Lecture et validation de l'action du modèle (réponse, outil, clarification) |
| `tools/agents_registre.py` | 02 | Registre d'outils : nom, description, contrat, fonction |
| `tools/agents_recherche.py`, `tools/agents_calcul.py` | 02 | Outils extraits de la leçon 01 |
| `tools/agents_controles.py` | 03, 07 | Budgets, répétitions, validation, permissions |
| `tools/agents_etat.py` | 05 | État, historique et sélection du contexte |
| `tools/agents_roles.py` | 08 | Consignes et contrats des trois rôles |
| `tools/agents_orchestrateur.py` | 08 | Missions, rapports, ordre d'exécution, reprise |
| `tools/agents_dossiers_pv.py` | 09 | Générateur de dossiers photovoltaïques synthétiques et vérité terrain |
| `tools/agents_evaluation.py` | 09 | Métriques et tableaux |

L'ancien `harnais.py` n'est pas transformé en façade : il reste la référence de la leçon 01 ; les nouveaux modules sont à côté, et leur équivalence avec lui est vérifiée par relecture déterministe.

### Contrats

**Outil.** Nom, description française, paramètres, fonction. Le registre fournit la description au modèle et la résolution de l'appel : une seule source de vérité.

**Résultat d'outil.** Statut (`ok`, `vide`, `erreur`, `tronque`), contenu, métadonnées, identifiant stable de source.

**Mission et rapport (multi-agents).** Une *mission* est une demande structurée à un agent : objectif, entrées autorisées, budget, forme du rapport attendu. Un *rapport* est sa réponse structurée : conclusion, éléments de preuve avec identifiants, statut (`complet`, `partiel`, `échec`), tokens et durées. Un agent ne reçoit que sa mission et les rapports qui la concernent, jamais l'historique brut des autres.

**Journal.** Événements JSONL écrits au fil de l'eau ; le journal original n'est jamais remplacé par un résumé.

### Circulation (cible multi-agents)

```text
dossier -> orchestrateur -> mission -> Documentaliste -> rapport (passages + identifiants)
                         -> mission -> Analyste       -> rapport (calculs, conclusion candidate)
                         -> mission -> Contrôleur     -> verdict (accepté / rejeté + motif)
                         -> si rejeté : reprise bornée, sinon arrêt explicite
```

L'orchestrateur est un **programme ordinaire**, pas un quatrième agent LLM : il applique les budgets, l'ordre, les reprises et l'agrégation.

## 8. Multi-agents : ce que cela signifie ici

- Les trois agents partagent les **mêmes poids** (Qwen3 8B). Ce qui les rend distincts, c'est leur **contexte indépendant**, leur **mission** et leur **contrat de rapport**. Ce sont des appels séparés du même modèle, avec des rôles et des entrées différents. La différence avec « plusieurs appels successifs » est que les contextes ne se contaminent pas et que la communication passe uniquement par des rapports structurés.
- Conséquence importante : le Contrôleur n'est **pas un juge indépendant** : le même modèle peut répéter la même erreur. Son utilité est une hypothèse à mesurer, pas un acquis.
- Sur cette machine, l'exécution est **séquentielle par défaut** (mémoire, durée). La parallélisation du Documentaliste et de l'Analyste, quand ils sont indépendants, est une option mesurée avec les vrais agents (le micro-benchmark de la leçon 00 donne un gain modeste, pas une garantie).
- Risques à surveiller : dépendance d'un agent à un rapport erroné, contamination de contexte par un rapport trop long, blocage par reprise sans fin, contexte dépassant la limite de troncature.

## 9. Migration et critères d'acceptation

1. **02 : extraire sans durcir.** Rejouer les quatre dialogues enregistrés avec un faux modèle et les observations enregistrées, avant et après : mêmes outils et arguments, mêmes observations, même arrêt et même réponse. Si la consigne générée change, le déclarer comme une expérience distincte.
2. **03 : changer les contrats explicitement.** Les cas tolérés peuvent être refusés ; les mesurer par des scénarios dédiés, sans altérer les traces historiques.
3. **04 à 07 : un mécanisme à la fois.** Planification, état, vérification, permissions.
4. **08 : multi-agents.** Rôles, missions, rapports et orchestrateur, d'abord avec faux modèle (sans GPU), puis avec Qwen.
5. **09 : évaluation.** Sélection des configurations sur 20 dossiers de développement, confirmation sur 20 dossiers fermés ; voir le plan.

**Hors périmètre :** entraînement, changement de modèle, mémoire vectorielle persistante, navigateur, shell libre, modification des chapitres précédents.

## Ce qu'on en déduit

L'existant suffit pour enseigner une boucle d'agent ; il ne suffit pas pour conclure qu'une architecture multi-agents fait mieux. La conception retenue est conservatrice : extraction progressive, contextes bornés sous la limite de troncature mesurée, séquentiel par défaut, parallélisme évalué avec les vrais agents, et une évaluation qui sépare développement et confirmation. Le [plan 02–09](plan_lecons_02_08.md) en détaille les leçons.
