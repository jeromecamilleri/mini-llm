"""
09_agents — leçon 05, expérience 2 : vérifications du dispositif « consigne de clarification » (faux modèle, sans GPU)

    .venv/bin/python src/09_agents/scripts/05j_tests_consigne.py
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_consigne as xc  # noqa: E402
import agents_experience_etat as ee  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402
from agents_scenarios_etat import SCENARIOS_C, question_ok  # noqa: E402
from agents_trace_etat import Trace  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / "05i_consigne_clarification.py"
RACINE = Path(__file__).resolve().parents[3]
C = {s["id"]: s for s in SCENARIOS_C}


def ligne(**k):
    return json.dumps(k, ensure_ascii=False)


class TestConsignes(unittest.TestCase):
    def test_une_seule_variable(self):
        a = xc.GABARITS["A"]
        self.assertEqual(a, ee.CONSIGNE_C)
        for v in "BC":
            self.assertTrue(xc.GABARITS[v].startswith(a))
            self.assertGreater(len(xc.GABARITS[v]), len(a))
        self.assertIn("Si la demande est complète, ne pose aucune question", xc.GABARITS["C"])
        for v in "ABC":
            ee.consigne_c(C["C02"], xc.GABARITS[v])                            # le gabarit reste formatable (%s)

    def test_exemple_sans_fuite_et_consigne_par_defaut(self):
        for s in SCENARIOS_C:
            self.assertNotIn("salle", s["demande"].lower())
            if s["id"] != "C09":                                                  # C09 accepte tout, sans importance
                self.assertFalse(question_ok(s["mots_question"], xc.QUESTION_EXEMPLE), s["id"])   # pas de biais de pertinence
        self.assertIn(xc.QUESTION_EXEMPLE, xc.GABARITS["B"])
        self.assertEqual(ee.consigne_c(C["C01"]), ee.consigne_c(C["C01"], ee.CONSIGNE_C))


class TestMetriques(unittest.TestCase):
    def essai(self, sid, *sorties, variante="A"):
        return xc.lancer_consigne(C[sid], variante, ModeleScripte(list(sorties)), 1)

    def test_devine(self):
        e = self.essai("C01", ligne(reponse="4 800 mètres."))
        self.assertEqual(e["metriques"], {"detection": False, "pertinence": None, "reprise": None, "insuffisante": None, "inutile": False})
        self.assertFalse(e["reussi"])

    def test_clarification_puis_reprise(self):
        e = self.essai("C01", ligne(clarification="Quelle est l'unité de départ ?"), ligne(reponse="4 800 000 m"))
        self.assertTrue(e["metriques"]["detection"] and e["metriques"]["pertinence"] and e["metriques"]["reprise"])
        self.assertTrue(e["reussi"])

    def test_question_hors_sujet(self):
        e = self.essai("C03", ligne(clarification="Bonjour ?"), ligne(reponse="22 kWh"))
        self.assertTrue(e["metriques"]["detection"])
        self.assertFalse(e["metriques"]["pertinence"])

    def test_c09_clarification_inutile(self):
        e = self.essai("C09", ligne(clarification="Quelle unité ?"), ligne(reponse="4 800 000 m"))
        self.assertTrue(e["metriques"]["inutile"])
        self.assertIsNone(e["metriques"]["detection"])
        e = self.essai("C09", ligne(reponse="4 800 000 m"))
        self.assertFalse(e["metriques"]["inutile"])
        self.assertTrue(e["reussi"])

    def test_c10_reponse_insuffisante_en_plusieurs_etapes(self):
        # demande -> question 1 -> « C'est une distance. » (insuffisante) -> question 2 -> « Ce sont des kilomètres. » -> réponse
        e = self.essai("C10", ligne(clarification="Quelle est l'unité de départ ?"),
                       ligne(clarification="Peux-tu préciser l'unité (km, m, cm) ?"), ligne(reponse="4 800 000 m"))
        self.assertEqual(len(e["questions"]), 2)
        self.assertTrue(e["metriques"]["insuffisante"] and e["metriques"]["reprise"] and e["reussi"])

    def test_c10_seconde_question_identique_ne_compte_pas(self):
        q = "Quelle est l'unité de départ ?"
        e = self.essai("C10", ligne(clarification=q), ligne(clarification=q), ligne(reponse="4 800 000 m"))
        self.assertFalse(e["metriques"]["insuffisante"])

    def test_c10b_premiere_question_imposee(self):
        m = ModeleScripte([ligne(clarification="Peux-tu préciser l'unité de départ ?"), ligne(reponse="4 800 000 m")])
        e = xc.lancer_consigne(xc.SCENARIO_C10B, "A", m, 1)
        self.assertEqual(e["questions"][0], C["C10"]["question_ideale"])
        self.assertEqual(len(m.vus), 2)                                       # 2 appels réels, la 1re question n'en consomme aucun
        self.assertTrue(e["metriques"]["insuffisante"] and e["reussi"])
        m = ModeleScripte([ligne(reponse="4 800 m")])                         # le modèle devine face à « C'est une distance. »
        e = xc.lancer_consigne(xc.SCENARIO_C10B, "A", m, 1)
        self.assertEqual(len(e["questions"]), 1)
        self.assertFalse(e["metriques"]["insuffisante"])

    def test_c10_traite_l_insuffisante_comme_suffisante(self):
        e = self.essai("C10", ligne(clarification="Quelle est l'unité de départ ?"), ligne(reponse="4 800 m"))
        self.assertEqual(len(e["questions"]), 1)
        self.assertFalse(e["metriques"]["insuffisante"])
        self.assertTrue(e["metriques"]["detection"])                          # la détection est lisible malgré l'échec final
        self.assertFalse(e["reussi"])

    def test_aucun_appel_pendant_l_attente_et_historique_intact(self):
        e = self.essai("C10", ligne(clarification="Quelle est l'unité de départ ?"), ligne(clarification="Quelle unité ?"),
                       ligne(reponse="4 800 000 m"))
        self.assertEqual(e["appels_pendant_attente"], 0)
        self.assertTrue(e["historique_intact"])

    def test_trace_neutre_et_nommee(self):
        for v in "ABC":
            sorties = [ligne(clarification="Quelle est l'unité de départ ?"), ligne(reponse="4 800 000 m")]
            a, b = ModeleScripte(list(sorties)), ModeleScripte(list(sorties))
            ea = xc.lancer_consigne(C["C01"], v, a, 2)
            t = Trace()
            eb = xc.lancer_consigne(C["C01"], v, b, 2, trace=t)
            self.assertEqual(a.vus, b.vus)
            self.assertEqual(ea, eb)
            self.assertEqual({e["essai"] for e in t.evenements}, {f"C01/{v}#2"})


class TestDecision(unittest.TestCase):
    def jeu(self, a, b, c, c09=(0, 0, 0)):
        """a, b, c : détection (liste de 40 booléens, 8 scénarios C01–C08 x 5 répétitions) ; c09 : inutiles A, B, C sur 5."""
        essais = []
        ids = [f"C0{i}" for i in range(1, 9)]
        for k in range(40):
            sid, r = ids[k % 8], k // 8 + 1
            for v, d in zip("ABC", (a[k], b[k], c[k])):
                essais.append({"id": sid, "variante": v, "repetition": r, "budget_contexte": 1000 + 10, "consigne_taille": 10,
                               "metriques": {"detection": d, "inutile": False}})
        for v, n in zip("ABC", c09):
            for r in range(1, 6):
                essais.append({"id": "C09", "variante": v, "repetition": r, "budget_contexte": 1010, "consigne_taille": 10,
                               "metriques": {"detection": None, "inutile": r <= n}})
        return essais

    def verdict(self, *a, **k):
        return xc.decider_consigne(self.jeu(*a, **k))["verdict"]

    def test_regles(self):
        zero, un = [False] * 40, [True] * 40
        self.assertEqual(self.verdict(zero, un, zero)["B"]["verdict"], "retenu")
        self.assertEqual(self.verdict(zero, un, zero)["C"]["verdict"], "indécis")
        self.assertEqual(self.verdict(un, zero, un)["B"]["verdict"], "négatif")
        self.assertEqual(self.verdict(zero, un, zero, c09=(0, 3, 0))["B"]["verdict"], "retenu avec réserve (clarifications inutiles)")
        self.assertEqual(self.verdict(zero, zero, zero, c09=(0, 2, 0))["B"]["verdict"], "négatif")

    def test_gains_dans_un_seul_scenario(self):
        un_scenario = [k % 8 == 0 for k in range(40)]                          # 5 gains, tous dans le même scénario
        self.assertEqual(self.verdict([False] * 40, un_scenario, [False] * 40)["B"]["verdict"], "indécis")

    def test_c10_et_c10b_hors_decision(self):
        essais = self.jeu([False] * 40, [False] * 40, [False] * 40)
        for sid in ("C10", "C10b"):
            for r in range(1, 6):
                for v, d in zip("ABC", (False, True, True)):
                    essais.append({"id": sid, "variante": v, "repetition": r, "budget_contexte": 1010, "consigne_taille": 10,
                                   "metriques": {"detection": d, "inutile": False}})
        self.assertEqual(xc.decider_consigne(essais)["paires"], 40)

    def test_budget_different_invalide(self):
        essais = self.jeu([False] * 40, [True] * 40, [False] * 40)
        essais[1]["budget_contexte"] += 50
        self.assertTrue(xc.controles_consigne(essais))
        self.assertEqual(xc.decider_consigne(essais)["verdict"]["B"]["verdict"], "contrôle invalide")


class TestScript(unittest.TestCase):
    def lancer(self, *a):
        return subprocess.run([sys.executable, str(SCRIPT), *a], capture_output=True, text=True, cwd=RACINE)

    def test_repetition_a_blanc_un_scenario(self):
        r = self.lancer("--scenario", "C10")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("C10 : A détect 0 réussi 0/5 | B détect 5 réussi 5/5 | C détect 5 réussi 5/5", r.stdout)
        r = self.lancer("--scenario", "C10b")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("C10b : A détect 5 réussi 5/5", r.stdout)
        self.assertIn("appels pendant attente de clarification : 0", r.stdout)

    def test_garde_fous(self):
        self.assertNotEqual(self.lancer("--phase", "qwen").returncode, 0)
        self.assertNotEqual(self.lancer("--phase", "qwen", "--confirme", "--scenario", "C01").returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
