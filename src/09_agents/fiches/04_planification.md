# Fiche 04 — Un plan court aide-t-il à enchaîner les outils ?

Leçon : `scripts/04_planification.py`. Tests : `scripts/04b_tests_planification.py` (21). Modules : `tools/agents_taches.py`, `tools/agents_planification.py`, `ModeleCompteur` dans `tools/agents_modele.py`. Journaux : `logs/09_agents/agents_04_planification.*`.

**Statut : réalisée. Verdict de la règle : négatif (0 gain, 1 régression, surcoût médian 90 %). Mesure sur 8 tâches, un tirage : indicatif seulement.**

## L'essentiel en 30 secondes

- Un **plan** est une courte liste d'étapes que le modèle écrit avant d'agir. Il n'est ni une preuve ni une exécution : on l'insère dans la question, la boucle reste la même.
- On compare, tâche par tâche, **sans plan** et **avec plan**, avec tout le reste constant (modèle, température, outils, budget). L'appel qui écrit le plan est compté dans le coût.
- Les tâches utilisent un corpus **inventé** (planètes imaginaires) : Qwen ne peut pas répondre de mémoire. La vérité est calculée par le programme ; la réussite exige le bon nombre ET la bonne unité.
- Règle écrite avant la mesure : **retenu** si au moins 2 gains, au plus 1 régression et surcoût médian en tokens inférieur à 50 % ; sinon « négatif » ou « indécis ».
- Huit tâches et un seul tirage : aucun taux généralisable, seulement des cas lisibles.

## Vocabulaire

- **Plan**, **boucle réactive** (pas de plan), **procédure fixe** (étapes écrites par le programmeur), **plan révisable** (non traité).
- **Dépendance** : le calcul utilise une valeur réellement observée. **Appel inutile** : appel au-delà du nécessaire.
- **Gain / régression** : réussi seulement avec / seulement sans plan.

## Exemple filé

« Dans quelle pièce dort le chat, en majuscules ? » : un plan « 1. chercher où dort le chat ; 2. écrire la pièce en majuscules » sépare deux sous-objectifs. Mais le modèle peut ne pas le suivre, ou calculer avec une valeur qu'il n'a jamais observée : c'est pourquoi les mesures sont recalculées depuis la trace.

## Ce qui est vérifié sans GPU (21 tests)

| Propriété | Vérification |
|---|---|
| Tâches | 8 questions distinctes, 2 familles, valeurs attendues retrouvées dans les passages ; chaque tâche résoluble par la recherche simulée |
| Correction | nombre ET unité (`4800 km` pour 4 800 000 m : faux ; `8` sans unité : faux) |
| Plan | format strict (2 à 4 étapes, types, longueur) ; refus → la boucle continue sans plan |
| Coût | l'appel du plan compte dans les tokens et les appels de la configuration « avec plan » |
| Mesures | dépendances et appels inutiles recalculés depuis la trace ; valeur non observée détectée |
| Règle de décision | retenu, indécis, négatif, deux régressions, surcoût exactement à la limite |

## Limites connues avant la mesure

- Les « sous-objectifs accomplis » ne sont pas mesurés : un plan en langage libre ne se vérifie pas automatiquement. On mesure leurs effets.
- La consigne de la leçon 01 parle encore de « Wikipédia » alors que la recherche est simulée sur un corpus inventé ; elle reste inchangée pour ne faire varier que le plan.
- La recherche simulée compare des mots : elle ne dit rien de la qualité de bge-m3.

## Résultats observés (qwen3:8b, température 0, 8 tâches, un essai par configuration)

| | Sans plan | Avec plan |
|---|---|---|
| Tâches réussies | 6/8 | 5/8 |
| Dépendances respectées (calcul sur valeur observée) | 0/8 | 4/8 |
| Tokens médians | 587 | 1 046 |
| Secondes médianes | 2,0 | 3,6 |

Règle : gains 0, régressions 1, surcoût médian 90 % → **négatif**.

| Tâche | Sans plan | Avec plan |
|---|---|---|
| A1 diamètre de Zorax en mètres | réussi (« 4 800 km, soit 4 800 000 mètres ») | **échoué** (« 4 800 km », conversion jugée inutile) |
| A2 minutes d'un jour sur Vandor | échoué (« 30 heures ») | échoué (« 30 heures ») |
| A3 profondeur de Nimra en mètres | réussi | réussi |
| A4 masse de Pim en kilogrammes | échoué (« 3,5 tonnes ») | échoué (« 3,5 tonnes ») |
| B1 à B4 (écarts) | réussis, 1 recherche, aucun calcul d'outil | réussis, 2 à 3 appels dont `calculer`, 2 à 3 fois plus de tokens |

Journaux : `logs/09_agents/agents_04_planification.json` et `.txt`.

## Défauts du protocole (à ne pas reproduire)

- L'annotation « 2 recherches minimum » pour les tâches « écart » était trop stricte : une requête contenant les deux noms renvoie les deux passages. La colonne « appels inutiles » (0 partout) n'apprend donc rien.
- Sur de petits nombres, Qwen soustrait de tête : les tâches « écart » ne mesurent pas l'intérêt de l'outil `calculer`, ni donc celui du plan.
- Un essai par tâche, 8 tâches : une différence d'un cas n'est pas significative.

## Ce qu'on en déduit

- Un plan écrit n'est pas un plan suivi : « convertir si nécessaire » a été ignoré, et dans A1 il a même coïncidé avec une réponse plus pauvre que sans plan.
- Le plan a changé le **comportement** (il a fait chercher deux fois et appeler `calculer`, 4 dépendances respectées sur 4) sans changer la **réussite** sur ces tâches faciles, pour un coût en tokens presque doublé.
- Le point faible observé est la **conversion d'unité** (A2, A4 échouent dans les deux configurations), pas l'enchaînement.
- Résultat négatif conservé : sur ces tâches, le plan n'est pas retenu. Une tâche où le calcul mental échoue serait nécessaire pour juger l'utilité du plan.
