# Fiche 03 — Quand ça ne se passe pas comme prévu

Leçon : `scripts/03_erreurs_et_robustesse.py`. Tests : `scripts/03b_tests_controles.py` (29). Modules : `tools/agents_controles.py`, `tools/agents_boucle_controlee.py`. Journal : `logs/09_agents/agents_03_robustesse.txt`. Aucun GPU, aucun appel à Qwen dans cette partie.

## L'essentiel en 30 secondes

- La boucle de la leçon 01 ne connaissait que le chemin heureux. Ici, chaque anomalie est injectée **seule**, avec un faux modèle, de faux outils et une fausse horloge, et on vérifie que la boucle s'arrête pour le **bon motif**.
- Lecture **stricte** : un seul objet JSON, sans texte autour, clés et types exacts ; chaque refus a un code stable (`json_invalide`, `texte_autour`, `mauvais_type`...).
- Budgets : pas, temps, taille d'observation, répétitions, erreurs de format consécutives. Motifs d'arrêt stables : `réponse`, `limite de pas`, `échéance`, `panne du modèle`, `répétition`, `erreurs de format`.
- Résultat des 14 scénarios : 14 motifs conformes à l'attendu (écrit avant l'exécution).
- Une **échéance** vérifiée entre deux appels n'interrompt pas une fonction bloquée : on borne le travail **avant** de le faire (`calculer_borne`).

## Vocabulaire

- **Erreur de format** : sortie du modèle qui n'est pas l'action attendue. **Panne transitoire / permanente** : l'outil échoue, et ça peut (ou non) passer tout seul.
- **Reprise** : nouvelle tentative explicite et limitée (une seule ici, seulement après `PanneTransitoire`).
- **Budget**, **échéance**, **motif d'arrêt** : plafonds, instant maximal, raison comptable de l'arrêt.
- **Trace au fil de l'eau** : chaque étape est transmise à `journal(etape)` dès qu'elle existe ; si le programme meurt, les étapes déjà faites sont conservées.

## Ce qu'on a vu (faux modèle ; exemple « le chat dort . »)

| Anomalie injectée | Comportement de la boucle | Arrêt |
|---|---|---|
| JSON tronqué, réponse+outil, mauvais type | rien n'est exécuté ; le modèle reçoit un retour d'erreur | `réponse` (au pas suivant) |
| Outil inconnu, argument vide ou trop long | observation d'erreur, outil non appelé | `réponse` |
| Panne transitoire | une reprise, puis succès | `réponse` |
| Panne permanente | observation d'échec, **pas** de reprise | `réponse` |
| Sortie vide / volumineuse | « rien renvoyé » / tronquée avec marque et taille totale | `réponse` |
| Même appel répété ; cycle A-B-A-B | l'outil n'est **pas** réexécuté ; 2 refus → arrêt | `répétition` (1 et 2 exécutions) |
| 3 erreurs de format de suite | arrêt | `erreurs de format` |
| Pas de réponse | arrêt au 6ᵉ pas | `limite de pas` |
| Fausse horloge dépassée | arrêt avant l'appel suivant | `échéance` |
| Modèle injoignable | arrêt, aucune réponse inventée | `panne du modèle` |

Le calcul borné refuse `9**9**9`, `2**101`, une expression de plus de 60 caractères ou un résultat démesuré **avant** d'évaluer, et donne les mêmes résultats que `calculer` sur les cas normaux. La lecture stricte refuse `Voici : {"reponse": "x"}` que la leçon 01 acceptait ; sur les 4 dialogues historiques rejoués, le chemin heureux est inchangé.

## Ce qu'on en déduit

- Arrêter proprement est parfois préférable à répondre : `panne du modèle` ou `répétition` valent mieux qu'une réponse inventée.
- Un résultat non vide peut rester inutile, et un JSON correct n'est pas une réponse juste : le format est contrôlé, pas les faits (leçon 06).
- Limites : l'échéance n'interrompt pas une fonction bloquée ; refuser tout appel identique suppose des outils sans état ; ces vérifications simulées ne disent rien du comportement réel de Qwen.
- **Comparaison Qwen abandonnée (résultat négatif)** : retour d'erreur « simple » contre « explicatif ». Un sondage (`scripts/03c_sondage_format.py`, 14 questions variées, première sortie seulement, température 0, lecture stricte) a trouvé **0 erreur de format** ; l'objectif de 3 erreurs n'est pas atteint (journal : `logs/09_agents/agents_03_sondage.*`). Sans erreur réelle, il n'y a rien à corriger ; provoquer l'erreur artificiellement changerait la variable testée. Le paramètre `retour` reste vérifié par les tests, pas mesuré sur Qwen. Limites : premier pas seulement, un tirage par question, 14 questions.
