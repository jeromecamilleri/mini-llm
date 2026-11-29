"""Leçon 04 (essai 2) — réordonner les 10 premiers passages de BM25.

BM25 compte les mots d'un passage entier : un long passage qui contient les mots de la
question éparpillés peut passer devant le passage qui répond en une phrase. Le
réordonnancement regarde la MEILLEURE PHRASE de chaque passage : on compte combien de
mots distincts de la question elle contient. En cas d'égalité, l'ordre BM25 est gardé.

Les règles sont fixées AVANT la mesure : un mot de la question compte s'il a plus de
2 lettres (on ignore « le », « de », « la »…) ; une phrase se termine par « . », « ! »
ou « ? ». Rien n'est ajusté d'après les résultats.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bm25 import decouper_mots  # noqa: E402

COUPE_PHRASES = re.compile(r"[.!?]+\s+|\n+")


def mots_utiles(texte):
    """Mots distincts de plus de 2 lettres, sans accent ni majuscule (comme BM25)."""
    return {m for m in decouper_mots(texte) if len(m) > 2}


def meilleure_phrase(question_mots, texte):
    """Plus grand nombre de mots de la question présents dans une même phrase du texte."""
    meilleur = 0
    for phrase in COUPE_PHRASES.split(texte):
        meilleur = max(meilleur, len(question_mots & mots_utiles(phrase)))
    return meilleur


def reordonner(question, resultats, textes):
    """Trie les résultats BM25 (score, numéro) par meilleure phrase, puis par ordre BM25."""
    mots = mots_utiles(question)
    classes = sorted(enumerate(resultats),
                     key=lambda ir: (-meilleure_phrase(mots, textes[ir[1][1]]), ir[0]))
    return [r for _, r in classes]
