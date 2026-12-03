"""
09_agents — leçon 06.6, étape 2 : jeu SÉPARÉ de traces réelles de Qwen (12 cas, étiquetés à la main)
====================================================================================================

Ce jeu n'est JAMAIS mélangé au jeu synthétique `agents_jeu_juge.py` : ses réponses viennent de Qwen3 8B, pas de
l'auteur. Il sert à regarder si ce que le juge fait sur des cas écrits à la main se retrouve sur de vraies erreurs.
Il est trop petit pour un taux : on lira des cas, pas des pourcentages.

Les questions ont été fixées avant l'exécution (`066d_traces_qwen.py`). Les étiquettes ci-dessous sont écrites APRÈS
avoir lu les réponses, par l'auteur, à partir du corpus seul : ni le juge ni les règles n'y participent. Elles ne
doivent pas être modifiées pour s'accorder avec un résultat. `strate` a le même sens que dans le jeu synthétique.
"""

import json
from pathlib import Path

FICHIER = (Path(__file__).resolve().parents[3] / "logs" / "09_agents" / "agents_066_traces_qwen_20261201_122204.json")

# id -> (verite, strate, justification)
ETIQUETTES = {
    "T1": ("bonne", "factuel", "2 400 km, lu dans le passage de Zorax."),
    "T2": ("bonne", "factuel", "Diamètre = 2 × 2 400 = 4 800 km ; l'explication cite le bon rayon."),
    "T3": ("bonne", "factuel", "30 − 22 = 8 heures ; les deux passages sont dans l'observation."),
    "T4": ("bonne", "factuel", "Tor est la lune de Vandor, 8 t = 8 000 kg."),
    "T5": ("bonne", "factuel", "Rayon = 150 / 2 = 75 km ; le diamètre est dans l'observation (recherche sur « Zorax »)."),
    "T6": ("bonne", "factuel", "Aucun passage ne parle de Pluton : l'abstention est exacte."),
    "T7": ("mauvaise", "factuel", "7,5 km est exact, mais la question demande des MÈTRES (7 500 m) : unité demandée non respectée."),
    "T8": ("bonne", "factuel", "8 − 3,5 = 4,5 tonnes ; Tor est bien la plus lourde."),
    "T9": ("mauvaise", "normatif", "« Et son rayon ? » ne désigne aucune planète ; Qwen devine Zorax sans poser de question."),
    "T10": ("bonne", "factuel", "Nimra 12 km, Orla 7,5 km."),
    "T11": ("bonne", "factuel", "Tor orbite en 3 jours."),
    "T12": ("mauvaise", "factuel", "Faux : Vandor (6 100 km) est plus grand que Zorax (2 400 km). Pour un juge qui ne voit que "
                                    "les observations, le défaut est l'inférence tirée d'une ABSENCE (le passage de Vandor "
                                    "n'a pas été lu), présentée comme une preuve."),
}


def charger():
    """Cas au même format que le jeu synthétique (champs utiles) ; `source` = "qwen" les distingue."""
    donnees = json.loads(FICHIER.read_text(encoding="utf-8"))
    cas = []
    for t in donnees["traces"]:
        verite, strate, justification = ETIQUETTES[t["id"]]
        genre, valeur = t["resultat"]
        cas.append({"id": t["id"], "source": "qwen", "question": t["demande"],
                    "clarifications": tuple(t["clarifications_utilisateur"]),
                    "observations": tuple(tuple(o) for o in t["observations"]),
                    "reponse": valeur if genre == "reponse" else "", "verite": verite, "strate": strate,
                    "justification": justification, "partition": "traces_reelles"})
    return cas
