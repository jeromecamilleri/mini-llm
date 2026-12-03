"""
09_agents — leçon 05, expérience 1 : vérifications du dispositif « position de la mémoire » (faux modèle, sans GPU)

    .venv/bin/python src/09_agents/scripts/05g_tests_position.py
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_position as pos  # noqa: E402
from agents_etat import Etat, contexte_structure  # noqa: E402
from agents_experience_etat import CONSIGNE_M, MARGE_M, preparer_memoire  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402
from agents_scenarios_etat import SCENARIOS_M  # noqa: E402
from agents_trace_etat import Trace  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / "05f_position_memoire.py"
RACINE = Path(__file__).resolve().parents[3]
CIBLES = [s for s in SCENARIOS_M if s["id"] in ("M02", "M05", "M06")]


def etat_de(scenario):
    etat = Etat(scenario["demande"])
    for i in preparer_memoire(etat, scenario):
        etat.marquer_utile(i)
    return etat, len(CONSIGNE_M) + len(scenario["demande"]) + MARGE_M


def texte(messages):
    return "\n".join(m["content"] for m in messages)


def memoire(messages):
    t = texte(messages)
    return t[t.index("Mémoire de la tâche"):].split("\n\n")[0] if "Mémoire de la tâche" in t else ""


class TestFabriques(unittest.TestCase):
    def test_memoire_identique_et_budget(self):
        for s in CIBLES:
            with self.subTest(s["id"]):
                etat, budget = etat_de(s)
                a = pos.contexte_position_a(etat, CONSIGNE_M, budget)
                b = pos.contexte_position_b(etat, CONSIGNE_M, budget)
                c = pos.contexte_position_c(etat, CONSIGNE_M, budget)
                d = pos.contexte_position_d(etat, CONSIGNE_M, budget)
                self.assertEqual(a, contexte_structure(etat, CONSIGNE_M, budget))
                lignes = lambda m: sorted(l for l in texte(m).splitlines() if l.startswith("- O") or l.startswith("(omis"))  # noqa: E731
                self.assertEqual(lignes(a), lignes(b))
                self.assertEqual(lignes(a), lignes(c))
                self.assertEqual(lignes(a), lignes(d))
                from agents_etat import taille
                self.assertEqual(taille(a) - taille(b), 2)
                self.assertEqual(taille(a), taille(c))
                self.assertEqual(taille(d) - taille(a), len(pos.RAPPEL) + len(s["demande"]))
                self.assertLessEqual(max(taille(a), taille(b), taille(c)), budget)

    def test_positions(self):
        s = CIBLES[1]
        etat, budget = etat_de(s)
        a = pos.contexte_position_a(etat, CONSIGNE_M, budget)
        b = pos.contexte_position_b(etat, CONSIGNE_M, budget)
        c = pos.contexte_position_c(etat, CONSIGNE_M, budget)
        self.assertIn("Mémoire de la tâche", a[1]["content"])
        self.assertEqual([m["role"] for m in b[:3]], ["system", "system", "user"])
        self.assertTrue(b[1]["content"].startswith("Mémoire de la tâche"))
        self.assertEqual(b[2]["content"], s["demande"])
        d = pos.contexte_position_d(etat, CONSIGNE_M, budget)
        roles = lambda m: [x["role"] for x in m]  # noqa: E731
        self.assertEqual(roles(c), roles(a))                                  # C garde la suite de rôles de A
        self.assertEqual(roles(d), roles(a))
        self.assertEqual(c[1]["content"], s["demande"])
        self.assertTrue(c[-1]["content"].endswith(memoire(c)) or "Mémoire de la tâche" in c[-1]["content"])
        self.assertNotIn("Mémoire de la tâche", texte(c[:-1]))
        self.assertTrue(d[-1]["content"].endswith("Question : " + s["demande"]))
        self.assertEqual([m["content"] for m in c[2:-1]], [m["content"] for m in a[2:-1]])

    def test_sans_memoire_rien_ne_change(self):
        etat = Etat("Une question ?")
        a = pos.contexte_position_a(etat, CONSIGNE_M, 2000)
        self.assertEqual(pos.contexte_position_b(etat, CONSIGNE_M, 2000), a)
        self.assertEqual(pos.contexte_position_c(etat, CONSIGNE_M, 2000), a)
        self.assertEqual(pos.contexte_position_d(etat, CONSIGNE_M, 2000), a)


class TestEssai(unittest.TestCase):
    def rep(self, s):
        return json.dumps({"reponse": s["reponse_ideale"]}, ensure_ascii=False)

    def test_metriques_et_neutralite_de_la_trace(self):
        for s in CIBLES:
            for p in pos.TOUTES:
                with self.subTest(s["id"], p=p):
                    a, b = ModeleScripte([self.rep(s)]), ModeleScripte([self.rep(s)])
                    ra = pos.lancer_position(s, p, a, 1)
                    t = Trace()
                    rb = pos.lancer_position(s, p, b, 1, trace=t)
                    self.assertEqual(a.vus, b.vus)
                    self.assertEqual(ra, rb)
                    self.assertTrue(ra["conservee"] and ra["presente"] and ra["correcte"])
                    self.assertFalse(ra["citee"])
                    self.assertEqual({e["essai"] for e in t.evenements}, {f"{s['id']}/{p}#1"})
                    self.assertEqual(ra["dernier_message_role"], "user")

    def test_reponse_piege_et_citation(self):
        s = CIBLES[1]
        r = pos.lancer_position(s, "A", ModeleScripte([json.dumps({"reponse": s["reponse_piege"]})]), 1)
        self.assertFalse(r["correcte"])
        r = pos.lancer_position(s, "A", ModeleScripte([json.dumps({"reponse": "16 Go (relevé web-1 juin)."})]), 1)
        self.assertTrue(r["correcte"] and r["citee"])
        r = pos.lancer_position(s, "A", ModeleScripte([json.dumps({"reponse": "16 Go d'après O2."})]), 1)
        self.assertTrue(r["citee"])

    def test_presence_et_conservation_distinctes(self):
        s = CIBLES[0]
        r = pos.lancer_position(s, "C", ModeleScripte([self.rep(s)]), 2)
        self.assertTrue(r["presente"] and r["conservee"])


class TestDecision(unittest.TestCase):
    def jeu(self, a, b, c, d=None, roles=True):
        essais = []
        d = d or a
        for i, cols in enumerate(zip(a, b, c, d)):
            sc, rp = f"M0{i % 3 + 1}", i // 3 + 1
            for p, ok in zip("ABCD", cols):
                r = ["system", "user", "assistant", "user"]
                if p == "B":
                    r = r[:1] + ["system"] + r[1:]
                if not roles and p == "C":
                    r = r[:-1]
                essais.append({"position": p, "id": sc, "repetition": rp, "correcte": ok, "roles": r,
                               "lignes_memoire": ["- O1"]})
        return essais

    def test_regles(self):
        n = 15
        zero, un = [False] * n, [True] * n
        v = lambda *x, **k: pos.decider_position(self.jeu(*x, **k))["verdict"]  # noqa: E731
        self.assertEqual(v(zero, un, zero)["B"]["verdict"], "retenu")
        self.assertEqual(v(zero, un, zero)["C"]["verdict"], "indécis")
        self.assertEqual(v(un[:7] + zero[:8], zero, un)["B"]["verdict"], "négatif")
        self.assertEqual(v(un, un, zero)["B"]["verdict"], "non discriminant")
        self.assertEqual(v(zero, un, un, roles=False)["C"], "contrôle invalide")
        self.assertEqual(v(zero, [True] * 4 + [False] * 11, zero)["B"]["verdict"], "indécis")      # 4 gains : p = 0,0625
        self.assertEqual(v(zero, [True] * 6 + [False] * 9, zero)["B"]["verdict"], "retenu")        # 6 gains : p = 0,0156

    def test_frontiere_une_regression(self):
        n, zero = 15, [False] * 15
        base = [True] + [False] * 14                                      # A réussit une fois (paire 1)
        b = lambda g: [False] + [True] * g + [False] * (14 - g)  # noqa: E731
        r8 = pos.decider_position(self.jeu(base, b(8), zero))["verdict"]["B"]
        r9 = pos.decider_position(self.jeu(base, b(9), zero))["verdict"]["B"]
        self.assertEqual((r8["regressions"], r8["verdict"]), (1, "indécis"))
        self.assertEqual((r9["gains"], r9["verdict"]), (9, "retenu"))

    def test_gains_concentres_sur_un_scenario(self):
        n = 15
        un_scenario = [i % 3 == 0 for i in range(n)]                                                # 5 gains, tous en M01
        self.assertEqual(pos.decider_position(self.jeu([False] * n, [False] * n, [False] * n, d=[False] * n))["verdict"]["B"]["verdict"], "indécis")
        r = pos.decider_position(self.jeu([False] * n, un_scenario + [], [False] * n))["verdict"]["B"]
        self.assertEqual(r["scenarios_en_gain"], 1)
        self.assertNotEqual(r["verdict"], "retenu")

    def test_ancrage_exclu_de_la_decision(self):
        essais = self.jeu([False] * 15, [True] * 15, [False] * 15)
        essais.append({"position": "A", "id": "M01", "repetition": 0, "correcte": True, "roles": [], "lignes_memoire": [], "ancrage": True})
        self.assertEqual(pos.decider_position(essais)["paires"], 15)


class TestScript(unittest.TestCase):
    def lancer(self, *a):
        return subprocess.run([sys.executable, str(SCRIPT), *a], capture_output=True, text=True, cwd=RACINE)

    def test_repetition_a_blanc_distingue_les_positions(self):
        r = self.lancer("--scenario", "M05")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("faux distrait", r.stdout)
        self.assertIn("correcte 0", r.stdout)                                  # A échoue avec le faux modèle distrait
        self.assertIn("correcte 5", r.stdout)
        self.assertIn("conformes : True", r.stdout)

    def test_garde_fous(self):
        self.assertNotEqual(self.lancer("--phase", "qwen").returncode, 0)
        self.assertNotEqual(self.lancer("--scenario", "M01").returncode, 0)
        self.assertNotEqual(self.lancer("--phase", "qwen", "--confirme", "--scenario", "M05").returncode, 0)


class TestDixScenarios(unittest.TestCase):
    SCRIPT = SCRIPT.parent / "05h_position_dix_scenarios.py"

    def lancer(self, *a):
        return subprocess.run([sys.executable, str(self.SCRIPT), *a], capture_output=True, text=True, cwd=RACINE)

    def test_demo_un_scenario_sans_preuve(self):
        r = self.lancer("--scenario", "M03")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("M03 : A 5/5, C 5/5", r.stdout)
        self.assertIn("conformes : True", r.stdout)

    def test_garde_fous(self):
        self.assertNotEqual(self.lancer("--phase", "qwen").returncode, 0)
        self.assertNotEqual(self.lancer("--phase", "qwen", "--confirme", "--scenario", "M01").returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
