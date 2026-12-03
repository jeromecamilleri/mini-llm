"""
09_agents — leçon 04 : tâches annotées et recherche simulée
============================================================

Corpus INVENTÉ (planètes imaginaires) : Qwen ne peut pas répondre de mémoire, donc une bonne réponse
vient bien des observations. La recherche est une simple comparaison de mots : déterministe, sans GPU,
et sans rapport avec la qualité de bge-m3 (qu'on ne mesure pas ici).

Chaque tâche est annotée AVANT toute exécution : réponse attendue, tolérance, unité, nombre minimal de
recherches, calcul nécessaire ou non. La vérité est calculée par le programme à partir des passages.
"""

import re
import unicodedata

PASSAGES = [
    {"titre": "Zorax", "texte": "Zorax est une planète tellurique. Son rayon équatorial est de 2 400 km."},
    {"titre": "Pim", "texte": "Pim est la lune de Zorax. Elle mesure 150 km de diamètre et pèse 3,5 tonnes."},
    {"titre": "Vandor", "texte": "Le rayon de Vandor atteint 6 100 km. Un jour sur Vandor dure 30 heures."},
    {"titre": "Kelmis", "texte": "Kelmis est une planète gazeuse. Un jour sur Kelmis dure 22 heures."},
    {"titre": "Nimra", "texte": "Nimra est couverte d'un océan dont la profondeur maximale est de 12 km."},
    {"titre": "Orla", "texte": "Sur Orla, l'océan le plus profond atteint 7,5 km de profondeur."},
    {"titre": "Tor", "texte": "Tor est la lune de Vandor. Elle pèse 8 tonnes et orbite en 3 jours."},
    {"titre": "Galerie", "texte": "La galerie des planètes expose des maquettes de Zorax, Vandor et Kelmis."},
    {"titre": "Astronome", "texte": "L'astronome Lua a observé Nimra et Orla pendant douze ans."},
]


def sans_accents(texte):
    return "".join(c for c in unicodedata.normalize("NFD", texte.lower()) if unicodedata.category(c) != "Mn")


def mots(texte):
    return set(re.findall(r"[a-z0-9]+", sans_accents(texte)))


def recherche_simulee(requete, k=3):
    """Top-k des passages par nombre de mots communs avec la requête (égalité : ordre du corpus).
    Aucun mot commun -> chaîne vide (observation vide)."""
    voulus = mots(requete)
    notes = [(len(voulus & mots(p["titre"] + " " + p["texte"])), -i, p) for i, p in enumerate(PASSAGES)]
    retenus = [n for n in sorted(notes, key=lambda n: (n[0], n[1]), reverse=True)[:k] if n[0] > 0]
    return "\n".join(f"[{i}] {n[2]['titre']} : {n[2]['texte']}" for i, n in enumerate(retenus, 1))


def _tache(identifiant, famille, question, attendu, unite_regex, recherches, calcul=True, tolerance=1e-6):
    return {"id": identifiant, "famille": famille, "question": question, "attendu": attendu,
            "unite": unite_regex, "recherches_min": recherches, "calcul_necessaire": calcul,
            "tolerance": tolerance}


# Conversion : une grandeur trouvée, puis une transformation. Écart : deux grandeurs, puis une différence.
TACHES = [
    _tache("A1", "conversion", "Quel est le diamètre de la planète Zorax en mètres ?", 2 * 2400 * 1000, r"(?<![a-z])m(?![a-z])|metres?", 1),
    _tache("A2", "conversion", "Combien de minutes dure un jour sur Vandor ?", 30 * 60, r"min", 1),
    _tache("A3", "conversion", "Quelle est la profondeur maximale de l'océan de Nimra en mètres ?", 12 * 1000, r"(?<![a-z])m(?![a-z])|metres?", 1),
    _tache("A4", "conversion", "Combien pèse la lune Pim en kilogrammes ?", 3.5 * 1000, r"kg|kilogrammes?", 1),
    _tache("B1", "écart", "De combien de kilomètres le rayon de Vandor dépasse-t-il celui de Zorax ?", 6100 - 2400, r"km|kilom", 2),
    _tache("B2", "écart", "Combien d'heures de plus dure un jour sur Vandor que sur Kelmis ?", 30 - 22, r"(?<![a-z])h(?![a-z])|heures?", 2),
    _tache("B3", "écart", "De combien de kilomètres l'océan de Nimra est-il plus profond que celui d'Orla ?", 12 - 7.5, r"km|kilom", 2),
    _tache("B4", "écart", "De combien de tonnes la lune Tor est-elle plus lourde que la lune Pim ?", 8 - 3.5, r"tonnes?|(?<![a-z])t(?![a-z])", 2),
]


def nombres(texte):
    """Nombres écrits dans un texte (séparateurs de milliers espaces, virgule décimale tolérés)."""
    texte = re.sub(r"(?<=\d)[ \u202f\u00a0](?=\d{3}(?!\d))", "", texte)
    return [float(n.replace(",", ".")) for n in re.findall(r"-?\d+(?:[.,]\d+)?", texte)]


def reponse_correcte(tache, reponse):
    """Vrai si la réponse contient le nombre attendu (tolérance relative) ET l'unité attendue."""
    if reponse is None:
        return False
    a = tache["attendu"]
    bon_nombre = any(abs(n - a) <= tache["tolerance"] * max(1.0, abs(a)) for n in nombres(reponse))
    bonne_unite = re.search(tache["unite"], sans_accents(reponse)) is not None
    return bon_nombre and bonne_unite
