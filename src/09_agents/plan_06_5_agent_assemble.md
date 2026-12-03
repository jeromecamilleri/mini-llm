# Plan de la leçon 06.5 — L'agent assemblé

## L'essentiel en 30 secondes

**Statut au 1ᵉʳ décembre 2026 : plan relu par Claude Opus 5.5 (rubber-duck, réellement exécuté) et corrigé ; en attente de votre accord. Aucun code, aucune mesure.**

Jusqu'ici, chaque leçon a testé une pièce. La 06.5 **assemble ces pièces en un agent** que l'on lance, que l'on lit et que l'on **reconstruit soi-même**. Ce n'est **pas une expérience** : pas de score, pas de conclusion statistique.

Objectif d'apprentissage : dessiner l'architecture d'un agent, expliquer chaque brique, en écrire un à partir d'un squelette. Schéma de référence : [VUE_ENSEMBLE](VUE_ENSEMBLE.md).

## 1. Ce que l'inspection du code a révélé

1. **Deux boucles qui ne communiquent pas.** `agents_boucle_controlee` (leçons 03 et 06) a contrôles et vérificateur mais une conversation qui grossit. `agents_boucle_etat` (leçon 05) a état, mémoire et clarification mais aucun vérificateur.
2. **La « position C » n'est pas dans `agents_etat`.** `contexte_structure` (le défaut de la boucle) est en position A, celle qui a obtenu 1/15. La position C est `agents_experience_position.contexte_position_c`, un module d'expérience. L'agent la passe **explicitement** (`fabrique=`) ; le dire dans le code.
3. **Les noms d'outils diffèrent** : le vérificateur ne lit que `chercher` et `calculer`, la leçon 05 utilise `fiche`.
4. **`agents_recherche` dépend d'Ollama** (embeddings bge-m3) : pas de démonstration sans GPU avec lui. Le seul chercheur déterministe est `agents_taches.recherche_simulee`, sur le corpus inventé.
5. **Un `Etat` ne sert qu'à une tâche** : rien n'est conservé entre deux tâches.
6. **L'abstention n'existe pas comme action** (seulement `reponse`, `outil`, `clarification`) ; les arrêts sont décidés par le programme.

## 2. Choix de conception

- **Données de l'agent et de la démonstration** : corpus inventé de `agents_taches` ; outils `chercher` (= `recherche_simulee`) et `calculer` (= `calculer_borne`) ; boucle d'état ; contexte en position C. Tout est déterministe avec un faux modèle. Wikipédia et bge-m3 sont hors périmètre ici.
- **Vérification** : variante souple, appliquée **à la réponse finale par une fonction d'enrobage**, sans modifier la boucle. C'est équivalent à `max_corrections = 0` de la leçon 06 (un refus donne `rejet`) ; on ne perd que la possibilité d'activer la correction, non retenue. Particularités à traiter :
  - adaptateur `observations de l'état → trace` : `{"outil", "argument", "statut": "ok", "observation"}` (seules les observations réussies entrent dans l'état) ;
  - la **question** transmise au vérificateur est la demande **plus** les réponses de clarification obtenues ;
  - après un refus, l'état est marqué `arretee` avec un événement `arret` « rejet » (sinon il resterait `terminee` avec une hypothèse enregistrée) ;
  - le vérificateur voit toutes les observations, Qwen seulement celles que le contexte retient.
- **« Abstention » = arrêt motivé décidé par le programme** (rejet, limite de pas, budget…), jamais un jugement de Qwen : le mot est gardé dans le schéma, mais le plan le définit ainsi. Limite à montrer : si Qwen répond « je ne trouve pas » à une question « en mètres », la règle `unite_absente` le refuse : le vérificateur pénalise l'abstention spontanée.
- **Sorties de l'agent** : `reponse` (vérifiée), `clarification` (suspension), `arret` (avec motif).
- **Code nouveau** : `tools/agents_assemble.py`, de la colle uniquement, en fonctions courtes (une par brique) ; pas de limite artificielle de lignes. `_executer` privé est déjà importé par `agents_boucle_etat` : précédent assumé, à signaler.

## 3. Brique par brique

Le statut décrit **chaque brique seule** ; l'**assemblage lui-même n'a jamais été mesuré**.

| Brique | Module | Origine et preuve | Statut |
|---|---|---|---|
| Boucle | `agents_boucle_etat` | 03, 05 ; tests unitaires | adoptée (tests) |
| Registre et outils | `agents_registre`, `agents_taches`, `agents_controles` | 02, 03 ; tests unitaires | adoptée (tests) |
| Contrôles (format, budgets, répétitions) | `agents_controles` | 03 ; sondage sans erreur de format sur 14 questions | adoptée (tests) |
| État et mémoire | `agents_etat` | 05 ; 7/10 contre 2/10 (petit lot) | retenue, échantillon réduit |
| Contexte, position C | `agents_experience_position` | 05 ; 15/15 contre 1/15 (3 scénarios × 5 essais), 42/45 sur dix scénarios | retenue, échantillon réduit |
| Clarification | boucle d'état | 05 ; mécanisme testé ; Qwen seul : 1/9 | mécanisme adopté ; déclenchement par Qwen **négatif** |
| Vérification | `agents_verification` (souple) | 06 ; choisie après coup sur 8 tâches | **exploratoire** |
| Arrêt motivé (« abstention ») | programme | 03, 06 | adopté (tests) |
| Planification | — | 04 : 0 gain, 1 régression, +90 % | **non retenue**, absente |
| Correction automatique | — | 06 : indécise | **non retenue**, `max_corrections = 0` |

## 4. Démonstration (illustration, pas mesure)

D'abord **faux modèle** (sans GPU, reproductible), puis **une seule passe Qwen avec votre accord**. Trace commentée (orchestrateur ↔ Qwen ↔ outils) dans `logs/09_agents/`, sans écraser l'existant. Formulation : « sur cet essai ».

1. **Outil** : « Quel est le rayon de Vandor, en mètres ? » : `chercher`, `calculer`, réponse, vérification d'unité.
2. **Réutilisation d'une information, en une seule tâche** : une question à plusieurs recherches puis un calcul (par exemple la tâche B1), où une valeur observée tôt est nécessaire à la fin, avec une observation parasite.
3. **Clarification et arrêt motivé** : demande ambiguë. **Annoncé d'avance** : la consigne `chercher` + `clarification` n'a jamais été mesurée et Qwen clarifie rarement seul ; la suspension et la reprise sont donc **montrées avec le faux modèle**, et l'essai Qwen, s'il ne clarifie pas, est rapporté tel quel. Ajouter un cas de rejet par le vérificateur (abstention spontanée refusée).

## 5. Exercice de reconstruction (cœur de la leçon)

Emplacement : dans `scripts/`, comme les autres leçons (convention du chapitre) : `scripts/065c_exercice_agent.py` (squelette) et `scripts/065d_tests_exercice.py` (tests `unittest`). Le préfixe `065` évite les ordres de tri ambigus de `06_5`.

Règles :
- le squelette contient signatures, docstrings (rôle, entrée, sortie) et objectifs ; **pas de solution** ;
- l'apprenant écrit chaque brique **sans** importer les modules `agents_*` correspondants ; ceux-ci sont consultables comme références après coup ;
- les tests décrivent des comportements (entrée → sortie), avec un modèle scripté, sans GPU ;
- la solution de référence est vérifiée contre ces mêmes tests, via une fine couche de compatibilité si les signatures diffèrent (sinon, seul le test d'intégration lui est appliqué).

Ordre (chaque étape se teste seule) :

| Étape | À écrire | Objectif | Test |
|---|---|---|---|
| 1 | lecture stricte d'une action JSON | séparer ce que dit le modèle de ce qu'accepte le programme | réponse, outil, texte autour, JSON tronqué |
| 2 | exécution d'un outil borné | jamais d'outil inconnu ni d'argument vide | inconnu, vide, trop long |
| 3 | état : observations identifiées | garder la provenance | deux observations, une écartée |
| 4 | construction du contexte | mémoire en fin de message, plafond de taille | ordre, taille |
| 5 | boucle à état, budgets, arrêts | terminer toujours | limite de pas, répétition |
| 6 | suspension et reprise | aucun appel au modèle pendant l'attente | modèle scripté qui compte ses appels |
| 7 | vérification **réduite** : unité absente et nombre contradictoire | refuser sans connaître la bonne réponse | unité fausse refusée, juste acceptée |
| 8 | assemblage | tout enchaîner | test d'intégration : les trois scénarios scriptés de bout en bout |

L'étape 7 n'impose pas de réécrire tout le vérificateur de la leçon 06 (lecture des nombres, sources) : elle en réimplémente deux règles, le reste s'importe.

## 6. Limites à annoncer

- L'assemblage (boucle d'état + position C + `chercher` + vérification souple) n'a jamais tourné ensemble ; la démonstration ne prouve aucun gain.
- Citations `[n]` : chaque recherche renumérote à partir de 1, donc ambiguës entre plusieurs recherches.
- Pas de permissions : elles viennent en 07 et devront être branchées sans fausser les codes d'erreur (un refus de permission levé dans un outil deviendrait « L'outil a échoué »), décision à prendre à ce moment.
- Une seule tâche par état : pas de conversation à plusieurs tours.

## 7. Suite

- **07** : permissions de l'agent assemblé ; point d'insertion à décider (autour de l'exécution d'outil).
- **08** : trois rôles ; le Contrôleur reprend la vérification de la 06.5 ; l'exercice peut servir de base.
- **09** : comparaison ; la référence « agent unique » est celle de la 06.5.

## 8. Fichiers prévus (aucun n'existe encore)

`tools/agents_assemble.py` · `scripts/065_agent_assemble.py` (démonstration) · `scripts/065b_tests_agent.py` · `scripts/065c_exercice_agent.py` · `scripts/065d_tests_exercice.py` · `fiches/065_agent_assemble.md`. Aucun module existant n'est modifié.

## 9. Relecture indépendante

Relecture par **Claude Opus 5.5** (`rubber-duck`, `model: claude-opus-5.5`), réellement exécutée le 1ᵉʳ décembre 2026. Verdict : plan solide dans son diagnostic, trois objections bloquantes et plusieurs importantes, toutes acceptées sans désaccord de fond :
- B1 position C absente d'`agents_etat` → passée explicitement (§2) ;
- B2 `chercher` réel dépend d'Ollama → chercheur simulé (§1, §2) ;
- B3 démonstration 2 impossible avec un état par tâche → réécrite en une tâche (§4) ;
- I1 enrobage correct : état à marquer `arretee`, question complétée par les clarifications (§2) ;
- I2 « abstention » renommée en arrêt motivé, rejet des abstentions spontanées à montrer (§2, §4) ;
- I3 clarification Qwen non mesurée, échec annoncé d'avance (§4) ;
- I4 statuts reformulés : « adoptée (tests) » contre « retenue, échantillon réduit », assemblage jamais mesuré (§3, §6) ;
- I5 ordre de l'exercice corrigé (état et contexte avant la boucle), étape 7 réduite, emplacement dans `scripts/`, règle de non-import, couche de compatibilité (§5).

Mineures intégrées : précédent de `_executer` privé, permissions et codes d'erreur en 07, numérotation `065`, ambiguïté des citations `[n]`.
