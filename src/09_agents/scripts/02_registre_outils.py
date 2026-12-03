"""
09_agents — leçon 02 : un registre d'outils, sans toucher à la boucle
======================================================================

    .venv/bin/python src/09_agents/scripts/02_registre_outils.py

Ni Ollama ni GPU : un faux modèle rejoue des sorties déjà enregistrées.

Vocabulaire (défini à sa première apparition)
---------------------------------------------
- Outil : une fonction Python que le modèle peut demander d'appeler (`chercher`, `calculer`).
- Registre : la liste ordonnée des outils, chacun avec son nom, sa description, un exemple d'appel
  et sa fonction. Une seule source de vérité : la consigne ET l'exécution en sont déduites.
- Faux modèle : un objet qui renvoie des sorties écrites à l'avance, comme un acteur qui lit son texte.
- Rejeu : refaire un dialogue avec le faux modèle pour vérifier que deux programmes se comportent pareil.

Exemple filé : « le chat dort . » devient un outil `localiser_chat` ajouté en une ligne.

Trois étapes
------------
ÉTAPE 1 — la consigne fabriquée depuis le registre égale, au caractère près, celle de la leçon 01.
ÉTAPE 2 — les 4 dialogues de la leçon 01 sont rejoués par l'ancienne boucle puis la nouvelle.
ÉTAPE 3 — un outil fictif est ajouté au registre ; la boucle n'est pas modifiée.

Limite : rejouer prouve que les deux boucles réagissent pareil aux MÊMES sorties ; cela ne prouve
rien sur ce que Qwen écrirait. Le comportement tolérant de la leçon 01 est conservé volontairement.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_boucle  # noqa: E402
import agents_rejeu as rejeu  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402
from agents_registre import Outil, fonctions, verifier_registre  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
SORTIE = RACINE / "logs/09_agents/agents_02_registre.txt"
lignes = []


def dire(texte=""):
    print(texte)
    lignes.append(texte)


dire("ÉTAPE 1 — la consigne générée depuis le registre")
registre = rejeu.registre_lecon_01(lambda requete: "")
consigne = rejeu.consigne_du_registre(registre)
dire(f"  outils : {list(registre)} ; problèmes détectés : {verifier_registre(registre) or 'aucun'}")
dire(f"  consigne générée == consigne de la leçon 01 : {consigne == rejeu.consigne_lecon_01()}")

dire("\nÉTAPE 2 — rejeu des 4 dialogues (ancienne boucle contre nouvelle)")
for cas in rejeu.trace_lecon_01():
    ancien, faux_a = rejeu.rejouer_ancienne(cas, rejeu.consigne_lecon_01(), list(registre))
    nouveau, faux_n = rejeu.rejouer_nouvelle(cas, consigne, list(registre))
    dire(f"  « {cas['question'][:48]} » : pas={len(nouveau[1])}, arrêt={nouveau[2]}, "
         f"résultat identique={nouveau == ancien}, messages identiques={faux_a.vus == faux_n.vus}, "
         f"égal à l'enregistré={nouveau[1] == cas['trace']}")

dire("\nÉTAPE 3 — ajouter un outil sans toucher la boucle")


def localiser_chat(argument):
    return "Le chat dort dans la cuisine."


etendu = dict(registre)
etendu["localiser_chat"] = Outil("localiser_chat", "dit où dort un animal.", "le chat", localiser_chat)
consigne_etendue = rejeu.consigne_du_registre(etendu)
dire("  lignes de la consigne qui mentionnent le nouvel outil :")
for ligne in consigne_etendue.splitlines():
    if "localiser_chat" in ligne:
        dire(f"    {ligne}")
faux = ModeleScripte(['{"outil": "localiser_chat", "argument": "le chat"}', '{"reponse": "dans la cuisine"}'])
reponse, trace, arret = agents_boucle.boucle("Où dort le chat ?", consigne_etendue, fonctions(etendu), faux)
dire(f"  réponse={reponse!r}, arrêt={arret}, observation={trace[0]['observation']!r}")

SORTIE.write_text("\n".join(lignes) + "\n", encoding="utf-8")
dire(f"\nRésumé écrit : {SORTIE}")
