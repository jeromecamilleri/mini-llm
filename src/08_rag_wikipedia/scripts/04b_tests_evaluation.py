"""Vérifications de la leçon 04 : outils de mesure et intégrité des questions.

    .venv/bin/python src/08_rag_wikipedia/scripts/04b_tests_evaluation.py

Les contrôles de structure n'ont pas besoin du corpus ; ceux qui relisent les
passages sont ignorés si la leçon 02 n'a pas été exécutée.
"""

import math
import sys
import unittest
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import lire_passages  # noqa: E402
from evaluation import (  # noqa: E402
    charger_questions, intervalle_wilson, normaliser_preuve, passages_justificatifs, proba_hasard, rang_premier, termes_presents, test_des_signes,
)

QUESTIONS = charger_questions(CHAPITRE / "questions_wikipedia.json")
PASSAGES = CHAPITRE.parents[1] / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"


class TestOutils(unittest.TestCase):
    def test_hasard_calcule_a_la_main(self):
        # 4 passages, 1 justificatif, tirage de 2 : 1 - C(3,2)/C(4,2) = 1 - 3/6
        self.assertAlmostEqual(proba_hasard(4, 1, 2), 0.5)
        self.assertEqual(proba_hasard(4, 0, 2), 0.0)
        self.assertEqual(proba_hasard(4, 3, 2), 1.0)
        self.assertAlmostEqual(proba_hasard(10, 2, 1), 0.2)
        self.assertTrue(math.isclose(proba_hasard(28377, 1, 1), 1 / 28377))

    def test_rang_premier(self):
        resultats = [(3.0, 7), (2.0, 4), (1.0, 9)]
        self.assertEqual(rang_premier(resultats, {4, 9}), 2)
        self.assertEqual(rang_premier(resultats[:1], {4}), None)

    def test_intervalle_wilson(self):
        bas, haut = intervalle_wilson(10, 30)
        self.assertAlmostEqual(bas, 0.19, places=2)
        self.assertAlmostEqual(haut, 0.51, places=2)
        self.assertLess(intervalle_wilson(100, 300)[1] - intervalle_wilson(100, 300)[0], haut - bas)

    def test_des_signes_calcule_a_la_main(self):
        # 6 gagnées pour 0 perdue : 2 * (1/2)^6 = 1/32
        self.assertAlmostEqual(test_des_signes(6, 0), 2 / 64)
        self.assertEqual(test_des_signes(3, 3), 1.0)
        self.assertEqual(test_des_signes(0, 0), 1.0)
        self.assertGreater(test_des_signes(5, 0), 0.05)

    def test_normalisation_preuve(self):
        self.assertEqual(normaliser_preuve("L’Arctique\u00a0!"), "l'arctique !")

    def test_justification_limitee_a_l_article(self):
        question = {"article": "A", "preuves": ["le chat dort"]}
        textes = [normaliser_preuve(t) for t in ["Le chat dort.", "Le chat dort.", "Le chien."]]
        self.assertEqual(passages_justificatifs(question, textes, ["A", "B", "A"]), {0})

    def test_terme_absent_en_mot_entier(self):
        question = {"termes_absents": ["Oulan"]}
        self.assertEqual(termes_presents(question, ["le déroulant"]), [])
        self.assertEqual(termes_presents(question, ["à oulan et ailleurs"]), ["Oulan"])


class TestQuestions(unittest.TestCase):
    def groupe(self, nom, repondable=None):
        return [q for q in QUESTIONS if q["groupe"] == nom and (repondable is None or q["repondable"] == repondable)]

    def test_effectifs_du_protocole(self):
        self.assertEqual((len(self.groupe("developpement")), len(self.groupe("developpement", False))), (78, 5))
        self.assertEqual((len(self.groupe("test")), len(self.groupe("test", False))), (40, 10))
        self.assertEqual((len(self.groupe("confirmation")), len(self.groupe("confirmation", False))), (20, 0))

    def test_identifiants_uniques_et_champs(self):
        self.assertEqual(len({q["id"] for q in QUESTIONS}), len(QUESTIONS))
        for q in QUESTIONS:
            self.assertTrue(q["question"].strip() and q["reponses_acceptees"])
            self.assertTrue(q["preuves"] and q["article"] if q["repondable"] else q["termes_absents"], q["id"])

    def test_articles_disjoints_entre_developpement_et_test(self):
        dev = {q["article"] for q in self.groupe("developpement", True)}
        test = {q["article"] for q in self.groupe("test", True)}
        self.assertFalse(dev & test)

    def test_articles_de_confirmation_jamais_utilises_ailleurs(self):
        confirmation = {q["article"] for q in self.groupe("confirmation", True)}
        autres = {q["article"] for q in QUESTIONS if q["groupe"] != "confirmation" and q["repondable"]}
        self.assertFalse(confirmation & autres)

    @unittest.skipUnless(PASSAGES.exists(), "passages de la leçon 02 absents")
    def test_annotation_coherente_avec_les_passages(self):
        passages = lire_passages(PASSAGES)
        normalises = [normaliser_preuve(p["texte"]) for p in passages]
        titres = [p["titre"] for p in passages]
        for q in QUESTIONS:
            if q["repondable"]:
                for preuve in q["preuves"]:
                    isolee = dict(q, preuves=[preuve])
                    self.assertTrue(passages_justificatifs(isolee, normalises, titres), (q["id"], preuve))
            else:
                self.assertEqual(termes_presents(q, normalises), [], q["id"])


if __name__ == "__main__":
    unittest.main()
