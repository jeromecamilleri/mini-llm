"""Leçon 04 (essai 1) — nettoyer la question avant de chercher.

Les mots interrogatifs (« quelle », « combien », « comment »…) servent à poser la
question, pas à décrire le passage cherché. Ils attirent pourtant des passages hors
sujet, car BM25 compare seulement des mots écrits. On les retire donc de la requête.

La liste est fixée AVANT la mesure, à partir de la grammaire du français, et n'a pas
été ajustée d'après les résultats : sinon on réglerait la recherche sur les
questions de développement.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bm25 import decouper_mots  # noqa: E402

# Formes sans accent, comme le fait la normalisation de BM25 (« où » devient « ou »).
MOTS_INTERROGATIFS = frozenset({
    "quel", "quelle", "quels", "quelles", "quand", "comment", "combien", "pourquoi",
    "qui", "que", "quoi", "ou", "lequel", "laquelle", "lesquels", "lesquelles",
})


def retirer_mots_interrogatifs(question):
    """Renvoie la question sans ses mots interrogatifs ; si rien ne reste, la question intacte."""
    mots = decouper_mots(question)
    restants = [m for m in mots if m not in MOTS_INTERROGATIFS]
    return " ".join(restants) if restants else question
