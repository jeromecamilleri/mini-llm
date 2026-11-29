"""Leçon 04 — évaluer une recherche documentaire, sans modèle de langage.

Une question répondable est justifiée par les passages de son article qui contiennent
une phrase de preuve ; une recherche réussit au rang k si l'un d'eux figure parmi
les k premiers résultats. On mesure aussi le bon article, pour distinguer « bon titre »
de « bonne preuve ». Le hasard sert de plancher : avec m passages justificatifs parmi
N, la probabilité qu'un tirage sans remise de k passages en contienne un est
1 - C(N - m, k) / C(N, k).
"""

import json
import math
import re
from pathlib import Path


def normaliser_preuve(texte):
    """Uniformise apostrophes, espaces insécables et casse avant comparaison."""
    return (texte.replace("’", "'").replace("\u00a0", " ").replace("\u202f", " ")).casefold()


def charger_questions(chemin):
    with Path(chemin).open(encoding="utf-8") as fichier:
        return json.load(fichier)["questions"]


def passages_justificatifs(question, passages_normalises, titres):
    """Numéros des passages de l'article qui contiennent une phrase de preuve."""
    preuves = [normaliser_preuve(p) for p in question["preuves"]]
    return {
        numero for numero, texte in enumerate(passages_normalises)
        if titres[numero] == question["article"] and any(p in texte for p in preuves)
    }


def termes_presents(question, passages_normalises):
    """Termes censés être absents de la base, cherchés comme mots entiers (« Oulan » ne doit pas viser « déroulant »)."""
    motifs = [(t, re.compile(r"(?<!\w)" + re.escape(normaliser_preuve(t)) + r"(?!\w)"))
              for t in question["termes_absents"]]
    return [t for t, motif in motifs if any(motif.search(texte) for texte in passages_normalises)]


def proba_hasard(nb_passages, nb_justificatifs, k):
    if nb_justificatifs == 0:
        return 0.0
    if nb_passages - nb_justificatifs < k:
        return 1.0
    return 1 - math.comb(nb_passages - nb_justificatifs, k) / math.comb(nb_passages, k)


def rang_premier(resultats, cibles):
    """Rang (à partir de 1) du premier résultat appartenant aux cibles, ou None."""
    for rang, (_, numero) in enumerate(resultats, 1):
        if numero in cibles:
            return rang
    return None


def intervalle_wilson(reussites, total, z=1.96):
    """Plage probable (95 %) de la vraie proportion, d'après `reussites` sur `total` questions."""
    p = reussites / total
    diviseur = 1 + z * z / total
    centre = p + z * z / (2 * total)
    ecart = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - ecart) / diviseur, (centre + ecart) / diviseur


def test_des_signes(gagnees, perdues):
    """Probabilité (bilatérale) d'un écart au moins aussi grand entre gagnées et perdues si la
    modification n'avait aucun effet : chaque question qui change d'état serait un tirage à pile ou face."""
    n = gagnees + perdues
    if n == 0:
        return 1.0
    plus_petit = min(gagnees, perdues)
    queue = sum(math.comb(n, i) for i in range(plus_petit + 1)) / 2**n
    return min(1.0, 2 * queue)
