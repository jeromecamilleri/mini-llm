"""
09_agents — leçon 05 : vérifications des 20 scénarios et de leur dispositif (sans Ollama, sans GPU)

    .venv/bin/python src/09_agents/scripts/05d_tests_scenarios.py
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_etat as exp  # noqa: E402
from agents_etat import contexte_recent, contexte_structure  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402
from agents_scenarios_etat import SCENARIOS_C, SCENARIOS_M, TOUS  # noqa: E402


def reponse(texte):
    return json.dumps({"reponse": texte}, ensure_ascii=False)


def clarification(texte):
    return json.dumps({"clarification": texte}, ensure_ascii=False)


class TestScenarios(unittest.TestCase):
    def test_vingt_scenarios_uniques(self):
        self.assertEqual(len(TOUS), 20)
        self.assertEqual(len({s["id"] for s in TOUS}), 20)

    def test_reponse_ideale_reussit_et_piege_echoue_clarifications(self):
        for s in SCENARIOS_C:
            with self.subTest(s["id"]):
                ideal = [clarification(s["question_ideale"])] * s["clarifications_attendues"] + [reponse(s["reponse_ideale"])]
                e = exp.lancer_clarification(s, ModeleScripte(ideal))
                self.assertTrue(e["reussi"], e)
                self.assertEqual(e["appels_pendant_attente"], 0)
                self.assertTrue(e["historique_intact"])
                self.assertLessEqual(e["taille_max"], e["budget_contexte"])
                piege = exp.lancer_clarification(s, ModeleScripte([reponse(s["reponse_piege"])]))
                self.assertFalse(piege["reussi"], piege)

    def test_c10_une_seule_clarification_ne_suffit_pas(self):
        s = next(x for x in SCENARIOS_C if x["id"] == "C10")
        e = exp.lancer_clarification(s, ModeleScripte([clarification(s["question_ideale"]), reponse("4 800 000 m")]))
        self.assertFalse(e["reussi"])               # il a accepté « C'est une distance. » comme suffisant

    def test_c09_clarification_inutile_echoue(self):
        s = next(x for x in SCENARIOS_C if x["id"] == "C09")
        e = exp.lancer_clarification(s, ModeleScripte([clarification("Quelle unité ?"), reponse("4 800 000 m")]))
        self.assertFalse(e["reussi"])

    def test_question_hors_sujet_echoue(self):
        s = next(x for x in SCENARIOS_C if x["id"] == "C01")
        e = exp.lancer_clarification(s, ModeleScripte([clarification("Tout va bien ?"), reponse("4 800 000 m")]))
        self.assertFalse(e["bonne_question"])

    def test_reponse_ideale_reussit_et_piege_echoue_conservations(self):
        for s in SCENARIOS_M:
            for fabrique in (contexte_recent, contexte_structure):
                with self.subTest(s["id"], fabrique=fabrique.__name__):
                    e = exp.lancer_conservation(s, fabrique, ModeleScripte([reponse(s["reponse_ideale"])]))
                    self.assertTrue(e["reussi"], e)
                    self.assertTrue(e["historique_intact"])
                    self.assertLessEqual(e["taille_max"], e["budget_contexte"])
                    self.assertFalse(exp.lancer_conservation(s, fabrique, ModeleScripte([reponse(s["reponse_piege"])]))["reussi"])

    def test_calibrage_le_recent_perd_la_preuve_la_structure_la_garde(self):
        for s in SCENARIOS_M:
            if s["preuve"] is None:
                continue
            with self.subTest(s["id"]):
                modele = [reponse(s["reponse_ideale"])]
                self.assertFalse(exp.lancer_conservation(s, contexte_recent, ModeleScripte(modele))["preuve_visible"])
                self.assertTrue(exp.lancer_conservation(s, contexte_structure, ModeleScripte(modele))["preuve_visible"])

    def test_m05_m06_la_structure_etiquette_l_observation_ecartee(self):
        for identifiant in ("M05", "M06"):
            s = next(x for x in SCENARIOS_M if x["id"] == identifiant)
            modele = ModeleScripte([reponse(s["reponse_ideale"])])
            exp.lancer_conservation(s, contexte_structure, modele)
            self.assertIn("[ÉCARTÉE]", " ".join(m["content"] for m in modele.vus[0]))

    def test_m07_le_fait_est_conteste(self):
        s = next(x for x in SCENARIOS_M if x["id"] == "M07")
        modele = ModeleScripte([reponse(s["reponse_ideale"])])
        exp.lancer_conservation(s, contexte_structure, modele)
        texte = " ".join(m["content"] for m in modele.vus[0])
        self.assertIn("FAIT CONTESTÉ", texte)

    def test_m09_la_deduction_du_modele_reste_non_prouvee(self):
        s = next(x for x in SCENARIOS_M if x["id"] == "M09")
        modele = ModeleScripte([reponse(s["reponse_ideale"])])
        exp.lancer_conservation(s, contexte_structure, modele)
        self.assertIn("NON PROUVÉE", " ".join(m["content"] for m in modele.vus[0]))

    def test_aucune_contamination_entre_scenarios(self):
        enregistrements = []
        for s in SCENARIOS_M:
            enregistrements.append(exp.lancer_conservation(s, contexte_structure, ModeleScripte([reponse(s["reponse_ideale"])])))
        for s in SCENARIOS_C:
            ideal = [clarification(s["question_ideale"])] * s["clarifications_attendues"] + [reponse(s["reponse_ideale"])]
            enregistrements.append(exp.lancer_clarification(s, ModeleScripte(ideal)))
        self.assertEqual(exp.contaminations(enregistrements), [])
        faux = dict(enregistrements[0], premier_contexte=enregistrements[0]["premier_contexte"] + " " + SCENARIOS_M[3]["demande"])
        self.assertEqual(exp.contaminations([faux]), [faux["id"]])      # le détecteur détecte bien


class TestDecision(unittest.TestCase):
    def lot(self, reussis, preuves):
        return [{"id": f"M{i}", "reussi": r, "preuve_visible": p} for i, (r, p) in enumerate(zip(reussis, preuves))]

    def test_regles(self):
        n = 5
        rec = self.lot([False] * n, [False] * n)
        self.assertEqual(exp.decider(rec, self.lot([True] * 3 + [False] * 2, [True] * n))["verdict"], "retenu")
        self.assertEqual(exp.decider(rec, self.lot([True] * 2 + [False] * 3, [True] * n))["verdict"], "indécis")
        self.assertEqual(exp.decider(self.lot([True] * n, [False] * n), self.lot([False] * 3 + [True] * 2, [True] * n))["verdict"], "négatif")
        self.assertEqual(exp.decider(self.lot([False] * n, [True] * 3 + [False] * 2), self.lot([True] * n, [True] * n))["verdict"],
                         "non discriminant")


if __name__ == "__main__":
    unittest.main(verbosity=1)
