# Fiche 01 — La boucle minimale d'un agent

Leçon : `scripts/01_boucle_minimale.py`. Module : `tools/harnais.py`. Journaux : `logs/09_agents/agents_01_boucle_minimale.txt`, `agents_01_trace.json`.

## L'essentiel en 30 secondes

- Un **agent** est une boucle : le modèle écrit une action, le **harnais** l'exécute, le résultat revient dans la conversation, et ainsi de suite jusqu'à une réponse ou une limite de pas (6 ici).
- Le protocole demandé est écrit à la main : à chaque pas, une ligne JSON, soit `{"outil": ..., "argument": ...}`, soit `{"reponse": ...}`. Le lecteur actuel est plus permissif : il extrait le premier objet JSON et tolère du texte autour ; les erreurs qu'il détecte sont renvoyées au modèle.
- Deux outils : `chercher` (3 passages parmi les 28 377, par bge-m3) et `calculer` (arithmétique sans exécuter de code).
- Sur 4 questions, le **format** a été respecté à chaque pas (0 erreur) et chaque boucle s'est terminée par une réponse. Mais deux réponses sur quatre sont mauvaises ou hors sujet : la boucle fonctionne, le jugement du modèle est le point faible.

## Vocabulaire

- **Outil** : fonction ordinaire que le modèle peut demander d'appeler. Le modèle n'exécute rien, il écrit la demande.
- **Observation** : résultat de l'outil, ajouté à la conversation comme un message.
- **Pas** : un tour de boucle (une sortie du modèle).
- **Harnais** : le code autour du modèle (boucle, outils, limites, gestion d'erreurs).

## Ce qu'on a vu (4 questions, température 0 ; démonstration, pas mesure)

| Question | Pas | Outils | Résultat |
|---|---|---|---|
| Planète la plus proche du Soleil | 2 | chercher | « Mercure » ; le 1er passage parlait de Vénus (voir plus bas) |
| 17 fois 23 | 2 | calculer | « 391 » : correct, sans Wikipédia |
| Diamètre de Mercure en **mètres** | 3 | chercher, chercher | 1re recherche hors sujet (« Télescope »), reformulée avec « planète » : bon réflexe. Réponse : « environ 4 879 km » : **pas d'appel à `calculer`**, unité non convertie |
| Qui a inventé le téléphone ? | 2 | chercher | Recherche hors sujet (« Télescope »), puis réponse « Alexander Graham Bell en 1876 » **non étayée par les observations**, sans dire que la source ne répond pas |

## Pourquoi pas d'appel à `calculer` pour convertir en mètres ?

**Un outil disponible n'est pas une étape obligatoire.** La consigne décrit `calculer`, mais n'impose pas de l'appeler pour chaque conversion. Après les deux recherches, Qwen a directement produit `{"reponse": "Le diamètre de Mercure est d'environ 4 879 km."}`.

Le harnais voit la clé `reponse` et arrête la boucle. Il ne contrôle ni l'unité demandée, ni l'utilisation du calculateur, ni la justification de la valeur. La trace permet de constater ce choix, **pas d'affirmer ce que le modèle a « pensé »**.

Le modèle pourrait convertir correctement sans outil : l'absence d'appel n'est donc pas, à elle seule, un échec. Ici, c'est bien **la réponse en kilomètres au lieu de mètres** qui ne satisfait pas la demande.

La seconde recherche fournit un **rayon équatorial de 2 439,7 km**. Une suite fondée sur cette observation serait `calculer("2*2439.7*1000")`, puis une réponse indiquant un diamètre équatorial de **4 879 400 m**, calculé à partir de ce rayon. Ce serait un parcours possible, pas ce qui s'est produit dans l'expérience.

Demander plus explicitement l'usage du calculateur pourrait aider, sans le garantir. Contrôler l'unité avant d'accepter la réponse et permettre une correction sont d'autres mécanismes : ils seront étudiés séparément dans les leçons proposées.

## Ce qu'on en déduit

1. **Le mécanisme est simple** : une boucle, un format d'appel, deux fonctions. L'intelligence est dans le modèle, la fiabilité dans le harnais.
2. **Un agent peut se corriger** : à la question 3, il a vu que la première recherche ne répondait pas et a reformulé. Le RAG fixe de ton chapitre 08 n'aurait pas pu.
3. **Un outil disponible n'est pas un outil utilisé** : le modèle n'a pas appelé `calculer` pour passer des km aux mètres. Il a aussi ignoré la consigne « si les extraits ne contiennent pas la réponse… je ne sais pas » à la question 4, comme à la leçon 09b. La trace ne permet pas de départager connaissance interne et invention. Le harnais ne vérifie rien de cela.
4. **Retrouver un passage n'est pas se servir de lui** : même observation qu'au chapitre 08, maintenant avec un modèle qui décide seul.
5. Qwen a probablement vu Wikipédia à l'entraînement (leçon 10) : la bonne réponse de la question 1 ne prouve pas qu'il a lu les passages, dont le premier parlait de Vénus.

## Limites

- Quatre questions, un modèle, un tirage : ce sont des exemples qui illustrent des comportements, pas des taux.
- Des contrôles minimaux existent : noms d'outils autorisés, erreurs renvoyées au modèle et limite de pas. Il n'y a pas encore de contrôle global du temps, des répétitions ou de la validité des réponses.
- Les 88 questions factuelles du chapitre précédent ne suffisent pas pour évaluer un agent. Le [plan 02–08](../plan_lecons_02_08.md), soumis à validation, prévoit des scénarios spécifiques ; les quatre traces restent une démonstration historique.
