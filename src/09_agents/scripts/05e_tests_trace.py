"""
09_agents — leçon 05 : vérifications de l'instrumentation `--debug` (faux modèle, sans Ollama, sans GPU)

    .venv/bin/python src/09_agents/scripts/05e_tests_trace.py
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_etat as exp  # noqa: E402
from agents_etat import contexte_recent, contexte_structure  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402
from agents_scenarios_etat import SCENARIOS_C, SCENARIOS_M  # noqa: E402
from agents_trace_etat import Trace, chemin_libre, comparer_ab, masquer, rendre_texte  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / "05c_mesure_etat_qwen.py"
RACINE = Path(__file__).resolve().parents[3]


def rep(texte):
    return json.dumps({"reponse": texte}, ensure_ascii=False)


def clar(texte):
    return json.dumps({"clarification": texte}, ensure_ascii=False)


def sorties_c(s):
    return [clar(s["question_ideale"])] * s["clarifications_attendues"] + [rep(s["reponse_ideale"])]


def sans_contexte(e):
    return {k: v for k, v in e.items() if k != "premier_contexte"}


class TestNeutralite(unittest.TestCase):
    def test_contextes_et_resultats_identiques_avec_et_sans_trace(self):
        for s in SCENARIOS_C:
            with self.subTest(s["id"]):
                a, b = ModeleScripte(sorties_c(s)), ModeleScripte(sorties_c(s))
                ra = exp.lancer_clarification(s, a)
                rb = exp.lancer_clarification(s, b, trace=Trace())
                self.assertEqual(a.vus, b.vus)                              # strictement les mêmes messages
                self.assertEqual(ra, rb)
        for s in SCENARIOS_M:
            for f in (contexte_recent, contexte_structure):
                with self.subTest(s["id"], f=f.__name__):
                    a, b = ModeleScripte([rep(s["reponse_ideale"])]), ModeleScripte([rep(s["reponse_ideale"])])
                    ra = exp.lancer_conservation(s, f, a)
                    rb = exp.lancer_conservation(s, f, b, trace=Trace())
                    self.assertEqual(a.vus, b.vus)
                    self.assertEqual(ra, rb)

    def test_neutralite_plusieurs_pas_outil_illisible_et_trace_defaillante(self):
        outil = json.dumps({"outil": "calculer", "argument": "1+1"})
        for s in (SCENARIOS_M[0], SCENARIOS_M[6]):
            sorties = [outil, "pas du json", rep(s["reponse_ideale"])]
            for f in (contexte_recent, contexte_structure):
                a, b, c = ModeleScripte(sorties), ModeleScripte(sorties), ModeleScripte(sorties)
                ra = exp.lancer_conservation(s, f, a)
                rb = exp.lancer_conservation(s, f, b, trace=Trace())
                with tempfile.TemporaryDirectory() as d:
                    casse = Trace(Path(d) / "t.jsonl")
                    casse.fichier = Path(d)                       # écrire dans un dossier échoue : panne de disque simulée
                    rc = exp.lancer_conservation(s, f, c, trace=casse)
                self.assertTrue(casse.incidents)
                self.assertEqual(a.vus, b.vus)
                self.assertEqual(a.vus, c.vus)
                self.assertEqual(ra, rb)
                self.assertEqual(ra, rc)
                self.assertGreaterEqual(len(a.vus), 3)

    def test_trace_qui_echoue_ne_change_rien_et_est_signalee(self):
        t = Trace()
        t.emettre("M01/A", "x", valeur=lambda: 1 / 0)
        self.assertEqual(len(t.incidents), 1)
        self.assertEqual(t.evenements, [])

    def test_aucun_diagnostic_dans_le_contexte(self):
        s = SCENARIOS_M[4]
        m = ModeleScripte([rep(s["reponse_ideale"])])
        exp.lancer_conservation(s, contexte_structure, m, trace=Trace())
        texte = json.dumps(m.vus)
        for mot in ("seq", "evenements", "trace", "debug"):
            self.assertNotIn(f'"{mot}"', texte)


class TestJournal(unittest.TestCase):
    def test_etapes_journalisees_clarification(self):
        s = next(x for x in SCENARIOS_C if x["id"] == "C10")
        t = Trace()
        exp.lancer_clarification(s, ModeleScripte(sorties_c(s)), trace=t)
        etapes = [e["etape"] for e in t.evenements]
        for attendu in ("initialisation", "demande", "contexte", "appel_modele", "decision", "attente", "clarification",
                        "reprise", "presence", "memoire", "evaluation"):
            self.assertIn(attendu, etapes)
        self.assertEqual(etapes.count("clarification"), 2)
        self.assertEqual({e["essai"] for e in t.evenements}, {"C10/B"})
        self.assertEqual([e["seq"] for e in t.evenements], list(range(1, len(t.evenements) + 1)))
        attente = [e for e in t.evenements if e["etape"] == "attente"]
        self.assertTrue(all(e["appels_modele_pendant_attente"] == 0 for e in attente))

    def test_etapes_journalisees_conservation_et_identifiants(self):
        s = next(x for x in SCENARIOS_M if x["id"] == "M05")
        t = Trace()
        for f in (contexte_recent, contexte_structure):
            exp.lancer_conservation(s, f, ModeleScripte([rep(s["reponse_ideale"])]), trace=t)
        self.assertEqual({e["essai"] for e in t.evenements}, {"M05/A", "M05/B"})
        for e in t.evenements:
            self.assertEqual(e["essai"], f"{e['scenario']}/{e['config']}")
        evals = {e["config"]: e for e in t.evenements if e["etape"] == "evaluation"}
        self.assertTrue(evals["B"]["preuve_visible"] and not evals["A"]["preuve_visible"])
        self.assertIn("preuve absente du dernier contexte", evals["A"]["erreurs"])
        obs = next(e for e in t.evenements if e["etape"] == "observations")
        self.assertTrue(any(o["statut"] == "écartée" for o in obs["etat"]["observations"]))

    def test_contexte_trace_est_le_contexte_envoye(self):
        s = next(x for x in SCENARIOS_M if x["id"] == "M01")
        t, m = Trace(), ModeleScripte([rep(s["reponse_ideale"])])
        exp.lancer_conservation(s, contexte_structure, m, trace=t)
        tracé = [e["messages"] for e in t.evenements if e["etape"] == "contexte"]
        self.assertEqual(tracé, m.vus)

    def test_presence_correcte_en_A_et_B_et_historique(self):
        s = next(x for x in SCENARIOS_M if x["id"] == "M01")
        t = Trace()
        for f in (contexte_recent, contexte_structure):
            exp.lancer_conservation(s, f, ModeleScripte([rep(s["reponse_ideale"])]), trace=t)
        pre = {e["config"]: e for e in t.evenements if e["etape"] == "presence"}
        self.assertTrue(pre["A"]["presents"], "le récent garde au moins la dernière observation")
        self.assertTrue(set(pre["A"]["presents"]).isdisjoint(pre["A"]["absents"]))
        self.assertGreater(len(pre["B"]["presents"]), len(pre["A"]["presents"]))
        hist = [e for e in t.evenements if e["etape"] == "historique" and e["config"] == "A"]
        self.assertTrue(hist[0]["nouveaux"] and hist[0]["absents_du_contexte"])
        self.assertTrue(any(not n["dans_contexte"] for n in hist[0]["nouveaux"]))

    def test_comparaison_ab(self):
        s = next(x for x in SCENARIOS_M if x["id"] == "M02")
        t = Trace()
        for f in (contexte_recent, contexte_structure):
            exp.lancer_conservation(s, f, ModeleScripte([rep(s["reponse_ideale"])]), trace=t)
        texte = comparer_ab(t.evenements, "M02")
        self.assertIn("--- A (dernier", texte)
        self.assertIn("--- B (dernier", texte)
        self.assertIn("preuve visible : False", texte)
        self.assertIn("preuve visible : True", texte)
        self.assertIn("indisponible", comparer_ab(t.evenements, "M09"))
        self.assertIn("M02/A — contexte", rendre_texte(t.evenements))

    def test_erreur_du_modele_tracee_sans_changer_le_comportement(self):
        s = SCENARIOS_M[0]
        t = Trace()
        sans = exp.lancer_conservation(s, contexte_structure, ModeleScripte([]))      # la boucle absorbe l'erreur
        avec = exp.lancer_conservation(s, contexte_structure, ModeleScripte([]), trace=t)
        self.assertEqual(sans, avec)
        erreur = [e for e in t.evenements if e["etape"] == "erreur"]
        self.assertEqual(len(erreur), 1)
        self.assertEqual(erreur[0]["type"], "RuntimeError")
        with self.assertRaises(RuntimeError):                                      # le enveloppeur, lui, propage
            Trace().envelopper(ModeleScripte([]), "M01/A")([{"role": "user", "content": "x"}])

    def test_tokens_traces_quand_disponibles(self):
        class Compte(ModeleScripte):
            tokens_lus = tokens_ecrits = 0
            modele = "faux:compteur"

            def __call__(self, messages, dernier=False):
                self.tokens_lus += 100
                self.tokens_ecrits += 7
                return super().__call__(messages)
        s = SCENARIOS_M[0]
        t = Trace()
        exp.lancer_conservation(s, contexte_recent, Compte([rep(s["reponse_ideale"])]), trace=t)
        appel = next(e for e in t.evenements if e["etape"] == "appel_modele")
        self.assertEqual(appel["tokens"], {"lus": 100, "ecrits": 7})
        self.assertEqual(appel["modele"], "faux:compteur")


class TestFichiers(unittest.TestCase):
    def test_jsonl_ecrit_et_jamais_ecrase(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.jsonl"
            t = Trace(f)
            t.emettre("M01/A", "demande", texte="bonjour")
            lignes = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(lignes, t.evenements)
            with self.assertRaises(FileExistsError):
                Trace(f)
            (Path(d) / "y_run.txt").write_text("")
            self.assertEqual(chemin_libre(d, "y", ".jsonl", "run", aussi=(".txt",)).name, "y_run-2.jsonl")
            self.assertEqual(len(f.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(chemin_libre(d, "x", ".jsonl", "run").name, "x_run.jsonl")
            (Path(d) / "x_run.jsonl").write_text("")
            self.assertEqual(chemin_libre(d, "x", ".jsonl", "run").name, "x_run-2.jsonl")

    def test_secrets_masques(self):
        brut = {"a": "clé sk-abcdef1234567890 et Bearer abcdefgh12345678", "b": ["api_key=SECRET123", {"c": "password: hunter2"}],
                "d": "ghp_abcdefghijklmnop1234", "e": "texte normal",
                "f": '{"api_key": "xyz98765"}', "g": "Authorization: Basic dXNlcjpwYXNzd29yZA==", "h": "AKIAABCDEFGHIJKLMNOP",
                "password": "dansUneCle"}
        sortie = json.dumps(masquer(brut))
        for secret in ("sk-abcdef", "abcdefgh12345678", "SECRET123", "hunter2", "ghp_abcdef", "xyz98765", "dXNlcjpw", "AKIAABCDEF", "dansUneCle"):
            self.assertNotIn(secret, sortie)
        self.assertIn("texte normal", sortie)
        with tempfile.TemporaryDirectory() as d:
            t = Trace(Path(d) / "t.jsonl")
            t.emettre("M01/A", "demande", texte="mon token=abc123xyz")
            self.assertNotIn("abc123xyz", (Path(d) / "t.jsonl").read_text(encoding="utf-8"))


class TestScript(unittest.TestCase):
    def lancer(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=RACINE)

    def test_rejeu_isole_debug_et_mode_normal_inchange(self):
        avant = set((RACINE / "logs/09_agents").glob("agents_05_trace_*"))
        standard = RACINE / "logs/09_agents/agents_05_mesure_qwen.txt"
        contenu = standard.read_bytes() if standard.exists() else None
        r = self.lancer("--debug", "--scenario", "M05")
        self.assertEqual(r.returncode, 0, r.stderr)
        nouveaux = set((RACINE / "logs/09_agents").glob("agents_05_trace_*")) - avant
        try:
            self.assertEqual(len(nouveaux), 2)
            jsonl = next(p for p in nouveaux if p.suffix == ".jsonl")
            essais = {json.loads(l)["essai"] for l in jsonl.read_text(encoding="utf-8").splitlines()}
            self.assertEqual(essais, {"M05/A", "M05/B"})
            self.assertIn("--- B (dernier", next(p for p in nouveaux if p.suffix == ".txt").read_text(encoding="utf-8"))
            self.assertEqual(standard.read_bytes() if standard.exists() else None, contenu)   # rejeu partiel : rien d'écrasé
        finally:
            for p in nouveaux:
                p.unlink()
        sans = self.lancer()
        self.assertEqual(sans.returncode, 0, sans.stderr)
        self.assertNotIn("Trace debug", sans.stdout)
        self.assertFalse(set((RACINE / "logs/09_agents").glob("agents_05_trace_*")) - avant)

    def test_scenario_inconnu_refuse(self):
        r = self.lancer("--scenario", "Z99")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("scénario inconnu", r.stderr)

    def test_qwen_sans_confirme_refuse_avant_tout_appel(self):
        r = self.lancer("--phase", "qwen", "--debug")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--confirme", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
