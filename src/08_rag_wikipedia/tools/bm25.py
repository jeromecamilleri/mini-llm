"""Leçon 03 — recherche lexicale BM25, écrite à la main (sans bibliothèque de recherche).

Formule pour un passage d et une question q (somme sur les mots t de q) :

    score(d, q) = somme_t  idf(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / moyenne))

    idf(t) = ln(1 + (N - n(t) + 0,5) / (n(t) + 0,5))

f(t,d) : nombre d'occurrences du mot t dans le passage d ; |d| : sa longueur en mots ;
moyenne : longueur moyenne des passages ; N : nombre de passages ; n(t) : nombre
de passages contenant t. k1 règle la saturation des répétitions, b la pénalité des
passages longs. Ce score est lexical : il compare des mots écrits, pas des sens.
"""

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

K1 = 1.5
B = 0.75
MOT = re.compile(r"[^\W_]+", re.UNICODE)


def normaliser(mot):
    """Minuscules et accents retirés : « Électron » et « electron » deviennent identiques."""
    decompose = unicodedata.normalize("NFD", mot.lower())
    return "".join(c for c in decompose if not unicodedata.combining(c))


def decouper_mots(texte):
    return [normaliser(m) for m in MOT.findall(texte)]


def lire_passages(chemin):
    with Path(chemin).open(encoding="utf-8") as fichier:
        return [json.loads(ligne) for ligne in fichier if ligne.strip()]


class IndexBM25:
    """Index inversé : pour chaque mot, la liste des passages qui le contiennent."""

    def __init__(self, textes, k1=K1, b=B):
        self.k1, self.b = k1, b
        self.frequences = [Counter(decouper_mots(t)) for t in textes]
        self.longueurs = [sum(f.values()) for f in self.frequences]
        self.nb = len(textes)
        self.moyenne = sum(self.longueurs) / self.nb if self.nb else 0.0
        self.postings = defaultdict(list)
        for numero, frequences in enumerate(self.frequences):
            for mot in frequences:
                self.postings[mot].append(numero)

    def idf(self, mot):
        n = len(self.postings.get(mot, ()))
        return math.log(1 + (self.nb - n + 0.5) / (n + 0.5))

    def contribution(self, mot, numero):
        f = self.frequences[numero].get(mot, 0)
        if f == 0:
            return 0.0
        norme = 1 - self.b + self.b * self.longueurs[numero] / self.moyenne
        return self.idf(mot) * f * (self.k1 + 1) / (f + self.k1 * norme)

    def chercher(self, question, k=3):
        """Renvoie [(score, numero)], triés par score décroissant puis numéro croissant."""
        mots = set(decouper_mots(question))
        scores = defaultdict(float)
        for mot in mots:
            for numero in self.postings.get(mot, ()):
                scores[numero] += self.contribution(mot, numero)
        classement = sorted(scores.items(), key=lambda element: (-element[1], element[0]))
        return [(score, numero) for numero, score in classement[:k]]

    def expliquer(self, question, numero):
        """Contribution de chaque mot de la question au score d'un passage, la plus forte d'abord."""
        mots = sorted(set(decouper_mots(question)))
        details = [(mot, self.contribution(mot, numero)) for mot in mots]
        return sorted((d for d in details if d[1] > 0), key=lambda d: -d[1])
