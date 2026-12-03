"""
09_agents — leçon 02 : lire l'action écrite par le modèle
==========================================================

Le modèle écrit UN objet JSON par pas : {"outil": ..., "argument": ...} ou {"reponse": ...}.
`lire_action` en extrait le premier objet et renvoie (genre, valeur). Le comportement est
volontairement IDENTIQUE à celui de la leçon 01 (y compris sa tolérance : une clé « reponse »
l'emporte, les clés en trop sont ignorées). Le durcissement du format est l'objet de la leçon 03.
"""

import json


def lire_action(texte):
    """Extrait le premier objet JSON du texte. Renvoie (genre, valeur) ou ('erreur', raison)."""
    debut = texte.find("{")
    if debut < 0:
        return "erreur", "aucun objet JSON trouvé"
    try:
        objet, _ = json.JSONDecoder().raw_decode(texte[debut:])
    except json.JSONDecodeError:
        return "erreur", "JSON invalide"
    if not isinstance(objet, dict):
        return "erreur", "l'objet JSON attendu est un dictionnaire"
    if "reponse" in objet:
        return "reponse", str(objet["reponse"])
    if "outil" in objet and "argument" in objet:
        return "outil", (str(objet["outil"]), str(objet["argument"]))
    return "erreur", "clés attendues : « outil » et « argument », ou « reponse »"
