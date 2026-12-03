# Fiche 06.5 — L'agent assemblé

Leçon : `scripts/065_agent_assemble.py`. Plan : [`plan_06_5_agent_assemble.md`](../plan_06_5_agent_assemble.md) (relu par Claude Opus 5.5, réellement exécuté). Code : `tools/agents_assemble.py`. Exercice : `scripts/065c_exercice_agent.py` (squelette), `scripts/065d_tests_exercice.py` (tests), `tools/agents_reference_exercice.py` (solution). Tests de l'agent : `scripts/065b_tests_agent.py`.

**Statut : réalisée. Aucune mesure : 4 démonstrations, un essai chacune, aucune statistique. L'assemblage n'a jamais été évalué.**

## L'essentiel en 30 secondes

- Un **agent** est un programme qui fait tourner une boucle : il construit ce que le modèle voit, appelle le modèle, exécute l'outil demandé, mémorise, contrôle la réponse, puis s'arrête ou pose une question.
- Cette leçon **assemble** les briques des leçons 01 à 06 sans les recopier : `agents_assemble.py` n'est que de la colle.
- Tu peux **le reconstruire toi-même** : 8 étapes, chacune avec son contrat et ses tests.
- L'agent **refuse** une réponse douteuse (arrêt « rejet ») ; il ne la corrige pas (correction non retenue, leçon 06).
- Les démonstrations montrent aussi les **limites** : le vérificateur rejette une abstention honnête, et Qwen ne clarifie pas spontanément.

## Tests, démonstrations, mesures : ne pas confondre

| Nature | Ce que c'est | Ici | Ce que ça prouve |
|---|---|---|---|
| **Tests** | entrées et sorties écrites d'avance, faux modèle, sans GPU | `065b` (62 tests, dont les 49 de l'exercice contre la solution) ; `065d` | que le code fait ce qu'on a écrit, pas que Qwen s'en sert bien |
| **Démonstrations** | un essai par cas, trace lisible | `065_agent_assemble.py` : phase faux modèle (mécanique) et phase Qwen (4 cas) | que les pièces s'enchaînent, et ce que Qwen a fait **sur cet essai** |
| **Mesures** | protocole écrit avant, échantillon, critère de décision | **aucune dans cette leçon** | — ; les mesures citées (5/10, 15/15, 6 faux rejets…) viennent des leçons 05 et 06 |

## Les briques et leur statut

| Brique | Leçon | Justification | Statut |
|---|---|---|---|
| Boucle, budgets, arrêts | 01, 03 | tests déterministes | adoptée (tests) |
| État avec provenance, suspension/reprise | 05 | récent 2/10 contre structuré 7/10 | retenue, échantillon réduit |
| Contexte en **position C** | 05 | 15/15 contre 1/15 en position actuelle | retenue, échantillon réduit |
| Outils `chercher`, `calculer` (bornés) | 02, 03 | contrôles et tests | adoptée (tests) |
| Vérification **souple** de la réponse | 06 | choisie après coup sur 8 tâches | **exploratoire** |
| Vérification stricte | 06 | 6 faux rejets sur 6 réponses justes | non retenue |
| Clarification par Qwen | 05 | 1/9 | négative |
| Planification | 04 | plan non retenu | non retenue |
| Correction automatique | 06 | indécise | non retenue |

Attention : la boucle par défaut utilise la position A (1/15). `agents_assemble` passe explicitement la fabrique de la position C.

## Fonctionnement

`Agent(appeler, outils, consigne, verification="souple")` : `demarrer(demande)` renvoie `(état, résultat)` ; `reprendre(état, réponse)` renvoie le résultat. Un résultat est `("reponse", texte)`, `("clarification", question)` ou `("arret", raison)`. Le contrôle de la réponse est fait en **un seul point** (`_conclure`) : une réponse refusée n'est jamais présentée, l'état passe à `arretee` (raison `rejet`).

L'« abstention » est un **arrêt motivé décidé par le programme** (rejet, limite de pas, erreurs de format…), pas un jugement de Qwen.

## Démonstrations (un essai chacune)

Phase faux modèle : la **mécanique** est correcte (outil, réutilisation de deux observations, suspension sans appel au modèle puis reprise, rejet). Phase Qwen, rapportée telle quelle (`logs/09_agents/agents_065_demo_*_qwen.txt`) :

| Cas | Ce qu'a fait Qwen sur cet essai | Résultat |
|---|---|---|
| D1 rayon de Vandor **en mètres** | a cherché puis répondu en **km** | rejeté (`unite_absente`) : rejet justifié |
| D2 écart de rayons | a cherché Zorax, calculé 6100−2400, répondu « 3 700 kilomètres » | acceptée |
| D3 « Et son rayon ? » | **n'a posé aucune question**, a deviné Zorax | réponse présentée : devinée, non vérifiable par les règles |
| D4 Pluton (absent) | a cherché puis dit que l'information n'est pas mentionnée | **rejeté** (`unite_absente`) : limite du vérificateur |

Sur cet essai seulement, sans généralisation : la clarification n'est pas obtenue de Qwen (conforme à 1/9 en leçon 05). Elle est validée **techniquement** par le faux modèle, pas expérimentalement.

## L'exercice de reconstruction

8 étapes dans `scripts/065c_exercice_agent.py` ; chaque étape lève `NotImplementedError` tant qu'elle n'est pas faite. Tu ne dois **pas** importer `agents_*` : tu reconstruis les interfaces.

| # | Brique | Interface |
|---|---|---|
| 1 | lire l'action du modèle | `lire_action(texte) -> (genre, valeur)` ou `("erreur", code)` |
| 2 | exécuter un outil | `executer_outil(nom, argument, outils) -> (statut, observation)` |
| 3 | état | `Etat` : demande, statut, observations avec provenance, clarifications |
| 4 | contexte (position C) | `construire_contexte(etat, consigne, budget) -> messages` |
| 5 | boucle | `executer(etat, consigne, outils, appeler, max_pas)` |
| 6 | suspension et reprise | `reprendre(etat, réponse, …)` |
| 7 | vérification | `verifier_reponse(question, réponse, observations) -> codes` |
| 8 | assemblage | `Agent(appeler, outils, consigne, verifier=True)` |

Vérifier ton travail : `065d_tests_exercice.py` (tout), `… Etape3` (une étape). `--reference` lance les mêmes tests sur la solution.

## Limites restantes

- L'assemblage n'est pas mesuré : rien ne prouve qu'il fasse mieux que les briques isolées.
- La vérification souple est exploratoire ; le vérificateur ne détecte pas un nombre inventé sans calcul, et rejette une abstention.
- Corpus inventé (Vandor, Zorax…) : aucune généralisation.
- Un `Etat` ne sert qu'à une tâche ; la boucle d'état n'a pas de hook de vérification (la vérification est dans `Agent`).
- Les citations `[n]` des recherches sont renumérotées à chaque appel.

## Ce qu'on en déduit

Un agent minimal est assemblable à partir de briques modestes, et chaque brique reste testable seule. Mais « fonctionne sur 4 exemples » n'est pas « fonctionne » : le vérificateur peut punir l'honnêteté, et Qwen ne demande pas de précision de lui-même. Les leçons 07 (permissions), 08 (multi-agents) et 09 (évaluation) partent de ce socle.
