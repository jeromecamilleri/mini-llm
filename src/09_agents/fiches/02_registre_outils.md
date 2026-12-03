# Fiche 02 — Un registre d'outils, sans changer le comportement

Leçon : `scripts/02_registre_outils.py`. Tests : `scripts/02b_tests_registre.py`. Modules : `tools/agents_*.py`. Journal : `logs/09_agents/agents_02_registre.txt`. Aucun GPU, aucun appel à Qwen.

## L'essentiel en 30 secondes

- Dans la leçon 01, le texte de la consigne et le dictionnaire des fonctions étaient écrits à deux endroits : ajouter un outil obligeait à modifier les deux, et à ne pas les désynchroniser.
- Un **registre** range chaque outil une seule fois (nom, description, exemple d'appel, fonction). La consigne **et** l'exécution en sont déduites.
- On a vérifié que ce rangement **ne change rien** : la consigne générée est identique au caractère près, et les 4 dialogues de la leçon 01, rejoués avec un faux modèle, donnent les mêmes messages, la même trace et le même arrêt dans l'ancienne et la nouvelle boucle.
- Exemple « le chat dort . » : l'outil fictif `localiser_chat` s'ajoute en une ligne ; la boucle n'est pas modifiée.

## Vocabulaire

- **Registre** : liste ordonnée des outils, source unique de vérité.
- **Contrat d'un outil** : un nom (identifiant), une description non vide, un exemple d'appel, une fonction appelable. `verifier_registre` contrôle ces points.
- **Extraction** : déplacer du code dans un module sans changer ce qu'il fait. `harnais.py` et la leçon 01 restent intacts ; on ne remplace pas, on compare.
- **Faux modèle** (`ModeleScripte`) : renvoie des sorties écrites à l'avance et garde les conversations reçues dans `.vus`. Il lève une erreur s'il n'a plus rien à dire.
- **Rejeu** : refaire un dialogue enregistré avec le faux modèle et les observations enregistrées.

## Ce qu'on a vérifié (15 tests, tous OK)

| Propriété | Comment |
|---|---|
| `lire_action`, `calculer` identiques à ceux du harnais | 12 textes et 10 expressions, erreurs comprises |
| Consigne identique à celle de 01 | comparaison à la constante lue par `ast` (sans exécuter le script) |
| 4 dialogues identiques | ancienne boucle (`harnais.boucle`, modèle remplacé) contre nouvelle |
| Cas limites de la boucle | outil inconnu, outil en panne, erreur de format, limite de pas |
| Registre | doublon, nom invalide, description vide, registre vide refusés |
| Outil ajouté | présent dans la consigne et appelé sans modifier la boucle |

Écart au plan : un module `agents_boucle.py` s'ajoute à la liste prévue, car la boucle doit recevoir le modèle en paramètre pour accepter le faux modèle ; `agents_rejeu.py` regroupe les outils de vérification.

## Ce qu'on en déduit

- Une refactorisation se prouve par comparaison, pas par confiance : mêmes entrées, mêmes sorties.
- Le rejeu prouve que les deux boucles réagissent pareil **aux mêmes sorties**. Il ne dit rien de ce que Qwen écrirait.
- Le comportement tolérant du lecteur d'action de la leçon 01 est conservé volontairement ; son durcissement est prévu en leçon 03.
