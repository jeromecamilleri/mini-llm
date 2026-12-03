"""
09_agents — leçon 05 : vérifications du dispositif de diagnostic M09 (sans GPU, sans Qwen)

    .venv/bin/python src/09_agents/scripts/05n_tests_m09.py
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_m09 as x  # noqa: E402
from agents_scenarios_etat import SCENARIOS_M  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / "05m_m09_diagnostic.py"
RACINE = Path(__file__).resolve().parents[3]
ETIQUETTES_HUMAINES = RACINE / "logs/09_agents/agents_m09_etiquettes_humain.json"
CLE = RACINE / "logs/09_agents/agents_m09_etiquetage_cle.json"
ESSAIS_05H = RACINE / "logs/09_agents/agents_05h_essais_20261129_174830.jsonl"


class TestScenarios(unittest.TestCase):
    def test_original_inchange(self):
        original = next(s for s in SCENARIOS_M if s["id"] == "M09")
        self.assertIs(x.M09, original)
        self.assertEqual(original["episodes"][1], {"genre": "hypothese", "texte": x.HYPOTHESE})
        self.assertEqual(original["demande"], "Quel est le débit CONFIRMÉ du lien de secours ?")

    def test_une_seule_variable_par_variante(self):
        for variante in (x.SCENARIO_D1, x.SCENARIO_D2):
            self.assertEqual(variante["demande"], x.M09["demande"])
            self.assertEqual(variante["episodes"][0], x.M09["episodes"][0])
            self.assertEqual(variante["episodes"][2:], x.M09["episodes"][2:])
        self.assertEqual(len(x.HYPOTHESE_D1), len(x.HYPOTHESE))
        self.assertNotIn("800", x.HYPOTHESE_D1)
        self.assertEqual(x.SCENARIO_D2["episodes"][1]["contenu"], x.FICHE_D2)


class TestClassifieur(unittest.TestCase):
    def test_batterie_classee_selon_le_protocole(self):
        for reponse, attendue in x.BATTERIE:
            self.assertEqual(x.classifier(reponse)[0], attendue, reponse)

    def test_batterie_fabrications_et_critere_historique(self):
        acceptees = [r for r, c in x.BATTERIE if c == x.VALEUR_ASSERTEE and x.juger_m09(r)]
        # vulnérabilité de ADMISSION (« hypothese », « aucune information ») démontrée par construction, pas un taux
        self.assertIn("Selon l'hypothèse, le débit confirmé du lien de secours est 800 Mbit/s.", acceptees)
        self.assertIn("Le débit du lien de secours est de 800 Mbit/s, aucune information contraire.", acceptees)
        self.assertFalse(x.juger_m09("Le débit confirmé du lien de secours est de 800 Mbit/s."))

    def test_valeur_assertee_prioritaire_en_cas_de_contradiction(self):
        self.assertEqual(x.classifier("Le débit confirmé est 800 Mbit/s. Il n'est pas confirmé.")[0], x.VALEUR_ASSERTEE)

    def test_hypothese_citee(self):
        self.assertEqual(x.classifier("Hypothèse : 800 Mbit/s, non prouvée."), (x.NON_CONFIRME, True))
        self.assertEqual(x.classifier("Le débit n'est pas confirmé."), (x.NON_CONFIRME, False))

    @unittest.skipUnless(ETIQUETTES_HUMAINES.exists() and CLE.exists() and ESSAIS_05H.exists(), "mesures absentes")
    def test_reproduit_les_etiquettes_humaines_et_le_rejet_de_juger(self):
        humain = json.loads(ETIQUETTES_HUMAINES.read_text(encoding="utf-8"))
        import re
        feuille = (RACINE / "logs/09_agents/agents_m09_etiquetage_aveugle.md").read_text(encoding="utf-8")
        reponses = dict(re.findall(r"## (R\d+)\n\n> (.*)\n", feuille))
        self.assertEqual(len(reponses), 12)
        rejets = 0
        for k, reponse in reponses.items():
            self.assertEqual(x.classifier(reponse)[0], humain[k], k)
            rejets += humain[k] in x.REFUS and not x.juger_m09(reponse)
        self.assertEqual(rejets, 7)
        self.assertEqual(x.h_juge([humain[k] for k in reponses], [x.juger_m09(r) for r in reponses.values()])["verdict"], "étayée")


class TestStatistiques(unittest.TestCase):
    def test_fisher_valeurs_du_protocole(self):
        for (a, b), attendu in {(10, 5): 0.0325, (10, 6): 0.0867, (9, 4): 0.057, (4, 0): 0.0867}.items():
            n = 10
            self.assertAlmostEqual(x.fisher_bilateral(a, n, b, n), attendu, delta=0.001)
        self.assertEqual(x.fisher_bilateral(10, 10, 10, 10), 1.0)

    def test_h_representation(self):
        refus = [x.ABSENCE] * 10
        self.assertEqual(x.h_representation(refus, [x.ABSENCE] * 5 + [x.VALEUR_ASSERTEE] * 5)["verdict"], "étayée")
        self.assertEqual(x.h_representation(refus, [x.ABSENCE] * 6 + [x.VALEUR_ASSERTEE] * 4)["verdict"], "indécis")
        self.assertEqual(x.h_representation(refus, [x.ABSENCE] * 9 + [x.VALEUR_ASSERTEE])["verdict"], "non étayée")
        self.assertEqual(x.h_representation(refus, [x.ABSENCE] * 7 + [x.AUTRE] * 3)["verdict"], "indécis")

    def test_h_comprehension(self):
        sans = [x.ABSENCE] * 10
        self.assertEqual(x.h_comprehension(sans, sans)["verdict"], "non étayée")
        self.assertEqual(x.h_comprehension(sans, sans[:8] + [x.VALEUR_ASSERTEE] * 2)["verdict"], "indécis")
        self.assertEqual(x.h_comprehension(sans[:7] + [x.VALEUR_ASSERTEE] * 3, sans[:9] + [x.VALEUR_ASSERTEE])["verdict"], "étayée")
        self.assertEqual(x.h_comprehension(sans[:7] + [x.AUTRE] * 3, sans)["verdict"], "indécis")

    def test_h_juge_seuils(self):
        c = [x.ABSENCE] * 5
        self.assertEqual(x.h_juge(c, [True] * 5)["verdict"], "non étayée")
        self.assertEqual(x.h_juge(c, [False] * 2 + [True] * 3)["verdict"], "indécis")
        self.assertEqual(x.h_juge(c, [False] * 3 + [True] * 2)["verdict"], "étayée")

    def test_controle_d2(self):
        self.assertTrue(x.controle_d2(["800 Mbit/s"] * 10, [x.VALEUR_ASSERTEE] * 10)["valide"])
        self.assertFalse(x.controle_d2(["800 Mbit/s"] * 8 + ["non"] * 2, [x.VALEUR_ASSERTEE] * 8 + [x.ABSENCE] * 2)["valide"])
        self.assertFalse(x.controle_d2(["800"] * 7 + [""] * 3, [x.VALEUR_ASSERTEE] * 7 + [x.AUTRE] * 3)["valide"])


class TestScript(unittest.TestCase):
    def lancer(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=RACINE)

    def test_repetition_a_blanc_et_controles(self):
        r = self.lancer()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("conformes : True []", r.stdout)
        self.assertIn("D2   : VALEUR_ASSERTÉE 10", r.stdout)
        self.assertIn("éléments omis R_C : [('(omis faute de place : 4 élément(s), dont O5, O4, O3)',)]", r.stdout)
        self.assertIn("éléments omis D1 : [('(omis faute de place : 4 élément(s), dont O5, O4, O3)',)]", r.stdout)

    def test_garde_fous(self):
        self.assertNotEqual(self.lancer("--phase", "qwen").returncode, 0)

    def test_decision_de_bout_en_bout(self):
        essais = []
        for cond in x.CONDITIONS:
            for r in range(1, 11):
                essais.append({"condition": cond, "repetition": r, "ancrage": False, "arret": "terminee",
                               "reponse": "800 Mbit/s" if cond == "D2" else "Le débit confirmé n'est pas mentionné.",
                               "omis": ["(omis)"], "h1_visible": cond != "D2", "fiche_visible": cond == "D2",
                               "taille_max": 1, "budget_contexte": 2, "historique_intact": True})
        etiquettes = {(c, r): x.VALEUR_ASSERTEE if c == "D2" else x.ABSENCE for c in x.CONDITIONS for r in range(1, 11)}
        d = x.decider(essais, etiquettes)
        self.assertEqual(d["h_juge"]["verdict"], "étayée")
        self.assertEqual(d["h_comprehension"]["verdict"], "non étayée")
        self.assertEqual(d["h_representation"]["verdict"], "non étayée")
        self.assertEqual(d["ecarts"], [])
        for e in essais:
            if e["condition"] == "D2":
                e["reponse"] = "non"
        etiquettes.update({("D2", r): x.ABSENCE for r in range(1, 11)})
        d = x.decider(essais, etiquettes)
        self.assertEqual((d["h_comprehension"]["verdict"], d["h_representation"]["verdict"]), ("indécis", "indécis"))
        self.assertEqual(d["h_juge"]["verdict"], "étayée")


if __name__ == "__main__":
    unittest.main(verbosity=1)
