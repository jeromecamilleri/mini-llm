"""Vérifications de la leçon 03 sur des passages inventés, sans corpus externe.

    .venv/bin/python src/08_rag_wikipedia/scripts/03b_tests_bm25.py
"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bm25 import IndexBM25, decouper_mots  # noqa: E402

TEXTES = [
    "Le chat dort dans la cuisine.",
    "Le chien court dans le jardin et le chien aboie.",
    "La photosynthèse absorbe le dioxyde de carbone.",
    "Le chat dort, le chat mange et le chat joue dans un très long passage "
    "qui parle aussi de beaucoup d'autres choses sans rapport avec la question.",
]


class TestBM25(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(decouper_mots("Électron, L'été !"), ["electron", "l", "ete"])

    def test_accents_ignores(self):
        index = IndexBM25(TEXTES)
        self.assertEqual(index.chercher("PHOTOSYNTHESE", k=1)[0][1], 2)

    def test_mot_rare_pese_plus(self):
        index = IndexBM25(TEXTES)
        self.assertGreater(index.idf("photosynthese"), index.idf("dans"))

    def test_formule_sur_un_cas_calcule_a_la_main(self):
        index = IndexBM25(["a b", "c d"], k1=1.5, b=0.75)
        idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
        attendu = idf * 1 * 2.5 / (1 + 1.5)  # longueur du passage = moyenne
        self.assertAlmostEqual(index.chercher("a", k=1)[0][0], attendu)

    def test_passage_long_penalise_a_frequence_egale(self):
        index = IndexBM25(["chat", "chat " + "x " * 30])
        scores = dict((n, s) for s, n in index.chercher("chat", k=2))
        self.assertGreater(scores[0], scores[1])

    def test_repetitions_saturent(self):
        index = IndexBM25(["chat " * 3 + "z", "chat " * 30 + "z", "autre"])
        scores = index.chercher("chat", k=2)
        self.assertLess(scores[0][0] / scores[1][0], 3)

    def test_mot_inconnu_et_ordre_deterministe(self):
        index = IndexBM25(["a", "a"])
        self.assertEqual(index.chercher("zzz"), [])
        self.assertEqual([n for _, n in index.chercher("a")], [0, 1])

    def test_explication_somme_au_score(self):
        index = IndexBM25(TEXTES)
        score, numero = index.chercher("chat dort cuisine", k=1)[0]
        total = sum(c for _, c in index.expliquer("chat dort cuisine", numero))
        self.assertAlmostEqual(score, total)


if __name__ == "__main__":
    unittest.main()
