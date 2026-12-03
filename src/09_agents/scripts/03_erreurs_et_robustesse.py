"""
09_agents — leçon 03 : quand ça ne se passe pas comme prévu
============================================================

    .venv/bin/python src/09_agents/scripts/03_erreurs_et_robustesse.py

Sans Ollama ni GPU : faux modèle, faux outils, fausse horloge. Les vérifications automatiques sont
dans `03b_tests_controles.py` ; ce script les MONTRE une par une.

Vocabulaire (défini à sa première apparition)
---------------------------------------------
- Erreur de format : la sortie du modèle n'est pas l'action attendue (JSON tronqué, texte autour...).
- Panne d'outil : l'outil lève une exception. TRANSITOIRE si elle peut passer toute seule (réseau),
  PERMANENTE sinon.
- Reprise : nouvelle tentative explicite et limitée (ici une seule).
- Budget : plafonds de pas, de temps, de taille d'observation, de répétitions.
- Échéance : instant maximal autorisé pour la tâche. Elle est vérifiée ENTRE deux appels : une
  fonction bloquée ne serait pas interrompue, d'où des outils locaux bornés d'avance.
- Motif d'arrêt : la raison, stable et comptable, pour laquelle la boucle s'arrête.

Exemple filé : le modèle devrait écrire {"reponse": "dans la cuisine"} pour « le chat dort . ».
Ici on lui fait écrire autre chose, à chaque fois UNE seule anomalie.

Ce qu'on retient : arrêter proprement vaut parfois mieux que répondre. Une observation non vide peut
rester inutile ; une correction de syntaxe n'est pas une correction factuelle.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agents_boucle_controlee import boucle_controlee  # noqa: E402
from agents_controles import Budget, PanneTransitoire, calculer_borne  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
SORTIE = RACINE / "logs/09_agents/agents_03_robustesse.txt"
lignes = []


def dire(texte=""):
    print(texte)
    lignes.append(texte)


APPEL = '{"outil": "t", "argument": "%s"}'
BONNE = '{"reponse": "dans la cuisine"}'


class Horloge:
    def __init__(self, pas):
        self.t, self.pas = 0.0, pas

    def __call__(self):
        self.t += self.pas
        return self.t


def outil_normal(argument):
    return "Le chat dort dans la cuisine."


def outil_transitoire():
    etat = {"n": 0}

    def outil(argument):
        etat["n"] += 1
        if etat["n"] == 1:
            raise PanneTransitoire("réseau coupé")
        return "Le chat dort dans la cuisine."
    return outil


def outil_casse(argument):
    raise RuntimeError("service hors service")


def modele_en_panne(messages, dernier=False):
    raise ConnectionError("Ollama injoignable")


# nom, sorties du faux modèle, outil, options de la boucle, motif d'arrêt attendu
SCENARIOS = [
    ("JSON tronqué puis correct", ['{"outil": "t", "argument": "chat"', BONNE], outil_normal, {}, "réponse"),
    ("réponse ET outil dans l'objet", ['{"reponse": "x", "outil": "t", "argument": "chat"}', BONNE], outil_normal, {}, "réponse"),
    ("argument de mauvais type", ['{"outil": "t", "argument": 17}', BONNE], outil_normal, {}, "réponse"),
    ("outil inconnu", ['{"outil": "z", "argument": "chat"}', BONNE], outil_normal, {}, "réponse"),
    ("panne transitoire (reprise)", [APPEL % "chat", BONNE], outil_transitoire(), {}, "réponse"),
    ("panne permanente", [APPEL % "chat", BONNE], outil_casse, {}, "réponse"),
    ("sortie d'outil vide", [APPEL % "chat", BONNE], lambda a: "", {}, "réponse"),
    ("sortie d'outil volumineuse", [APPEL % "chat", BONNE], lambda a: "chat " * 2000, {}, "réponse"),
    ("appel identique répété", [APPEL % "chat"] * 5, outil_normal, {}, "répétition"),
    ("cycle A-B-A-B", [APPEL % "A", APPEL % "B", APPEL % "A", APPEL % "B", BONNE], outil_normal, {}, "répétition"),
    ("trois erreurs de format", ["bonjour", "{", "re-bonjour", BONNE], outil_normal, {}, "erreurs de format"),
    ("jamais de réponse", [APPEL % str(i) for i in range(8)], outil_normal, {}, "limite de pas"),
    ("échéance dépassée", [APPEL % "a", APPEL % "b", APPEL % "c", BONNE], outil_normal,
     {"budget": Budget(max_secondes=25), "horloge": Horloge(10.0)}, "échéance"),
    ("panne du modèle", None, outil_normal, {}, "panne du modèle"),
]

dire("ÉTAPE 1 — une anomalie à la fois, faux modèle (le motif d'arrêt est-il celui qu'on a prévu ?)")
dire(f"  {'anomalie':32s} {'attendu':18s} {'obtenu':18s} pas  appels outil  statuts")
conformes = 0
for nom, sorties, outil, options, attendu in SCENARIOS:
    executes = []

    def suivi(argument, outil=outil, executes=executes):
        executes.append(argument)
        return outil(argument)
    modele = ModeleScripte(sorties) if sorties is not None else modele_en_panne
    reponse, trace, arret = boucle_controlee("Où dort le chat ?", "consigne", {"t": suivi}, modele, **options)
    statuts = ",".join(e.get("statut") or e.get("code") or e.get("arret") or e["genre"] for e in trace)
    conformes += arret == attendu
    dire(f"  {nom:32s} {attendu:18s} {arret:18s} {len(trace):3d}  {len(executes):12d}  {statuts}")
dire(f"  motifs conformes : {conformes}/{len(SCENARIOS)}")

dire("\nÉTAPE 2 — le calcul borné refuse AVANT de calculer")
for expression in ["17*23", "9**9**9", "2**101", "1/0", "(-8)**0.5", "1" * 80]:
    try:
        resultat = f"= {calculer_borne(expression)}"
    except Exception as erreur:
        resultat = f"refusé ({type(erreur).__name__} : {erreur})"
    dire(f"  {expression[:20]:20s} {resultat}")

dire("\nÉTAPE 3 — ce que ces contrôles ne font pas")
dire("  - Une observation non vide peut être hors sujet : seule la leçon 06 (vérification) s'en occupe.")
dire("  - Un JSON correct n'est pas une réponse juste : le format est vérifié, pas les faits.")
dire("  - L'échéance n'interrompt pas une fonction bloquée : seules les opérations locales sont bornées.")
dire("  - Un appel identique répété est toujours refusé : valable ici car les outils n'ont pas d'état.")

SORTIE.write_text("\n".join(lignes) + "\n", encoding="utf-8")
dire(f"\nRésumé écrit : {SORTIE}")
