"""
09_agents — leçon 04 : vérifications déterministes (sans Ollama, sans GPU)

    .venv/bin/python src/09_agents/scripts/04b_tests_planification.py
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_modele  # noqa: E402
import agents_rejeu as rejeu  # noqa: E402
from agents_modele import ModeleCompteur, ModeleScripte  # noqa: E402
from agents_planification import (decider, executer_tache, lire_plan, mesurer,  # noqa: E402
                                  question_avec_plan)
from agents_taches import PASSAGES, TACHES, nombres, recherche_simulee, reponse_correcte  # noqa: E402

T = {t["id"]: t for t in TACHES}
CONSIGNE = rejeu.consigne_lecon_01()
PLAN = '{"plan": ["chercher le rayon", "calculer le diamètre en mètres"]}'


class FauxCompteur(ModeleScripte):
    """Faux modèle avec les compteurs du vrai : 10 tokens par appel."""
    def __init__(self, sorties):
        super().__init__(sorties)
        self.secondes, self.appels, self.tokens = 0.0, 0, 0

    def __call__(self, messages, dernier=False):
        sortie = super().__call__(messages, dernier)
        self.appels, self.tokens = self.appels + 1, self.tokens + 10
        return sortie


class TestTaches(unittest.TestCase):
    def test_verite_calculee_depuis_les_passages(self):
        # Les valeurs attendues se retrouvent bien dans les passages inventés.
        texte = " ".join(p["texte"] for p in PASSAGES)
        self.assertIn("2 400 km", texte)
        self.assertEqual(T["A1"]["attendu"], 4_800_000)
        self.assertEqual((T["B1"]["attendu"], T["B3"]["attendu"], T["B4"]["attendu"]), (3700, 4.5, 4.5))

    def test_huit_taches_deux_familles(self):
        self.assertEqual(len(TACHES), 8)
        self.assertEqual({t["famille"] for t in TACHES}, {"conversion", "écart"})
        self.assertEqual(len({t["question"] for t in TACHES}), 8)

    def test_recherche_simulee(self):
        premier = recherche_simulee("rayon Zorax").splitlines()[0]
        self.assertTrue(premier.startswith("[1] Zorax"))
        self.assertEqual(recherche_simulee("xyz inconnu"), "")
        self.assertEqual(len(recherche_simulee("km").splitlines()), 3)

    def test_chaque_tache_est_resolvable_par_la_recherche(self):
        requetes = {"A1": ["rayon Zorax"], "A2": ["jour Vandor"], "A3": ["océan Nimra"], "A4": ["lune Pim"],
                    "B1": ["rayon Vandor", "rayon Zorax"], "B2": ["jour Vandor", "jour Kelmis"],
                    "B3": ["océan Nimra", "océan Orla"], "B4": ["lune Tor", "lune Pim"]}
        for identifiant, qs in requetes.items():
            with self.subTest(tache=identifiant):
                self.assertTrue(all(recherche_simulee(q) for q in qs))

    def test_nombres(self):
        self.assertEqual(nombres("4 800 000 m et 3,5 t, 12 000"), [4800000.0, 3.5, 12000.0])
        self.assertEqual(nombres("rien"), [])

    def test_correction_exige_nombre_et_unite(self):
        for tache, texte, attendu in [("A1", "4 800 000 mètres", True), ("A1", "4800000 m", True),
                                      ("A1", "4800 km", False), ("A1", "4 800 000", False),
                                      ("A4", "3 500 kg", True), ("A4", "3,5 kg", False),
                                      ("B2", "8 heures", True), ("B2", "8", False),
                                      ("B3", "4,5 km", True), ("B4", "4,5 tonnes", True), ("B4", "4 kilomètres", False)]:
            with self.subTest(tache=tache, texte=texte):
                self.assertEqual(reponse_correcte(T[tache], texte), attendu)
        self.assertFalse(reponse_correcte(T["A1"], None))


class TestPlan(unittest.TestCase):
    def test_plans_acceptes_et_refuses(self):
        self.assertEqual(lire_plan(PLAN)[0], "plan")
        for texte, code in [("blabla", "json_invalide"), ('{"plan": ["a"]}', "nombre_d_etapes"),
                            ('{"plan": ["a","b","c","d","e"]}', "nombre_d_etapes"),
                            ('{"plan": ["a", 2]}', "etapes_invalides"), ('{"plan": ["a", " "]}', "etapes_invalides"),
                            ('{"plan": "a"}', "etapes_invalides"), ('{"plan": ["a","b"], "x": 1}', "cles_inattendues"),
                            ('{"plan": ["a","' + "x" * 151 + '"]}', "etape_trop_longue"), ('["a","b"]', "cles_inattendues")]:
            with self.subTest(texte=texte[:30]):
                self.assertEqual(lire_plan(texte), ("erreur", code))

    def test_plan_insere_dans_la_question(self):
        self.assertEqual(question_avec_plan("Q ?", ["a", "b"]),
                         "Q ?\n\nPlan prévu (un guide, pas une obligation) :\n1. a\n2. b")


class TestEssais(unittest.TestCase):
    A1_SANS = ['{"outil": "chercher", "argument": "rayon Zorax"}',
               '{"outil": "calculer", "argument": "2400*2*1000"}', '{"reponse": "4 800 000 m"}']

    def test_sans_plan_une_seule_conversation(self):
        faux = FauxCompteur(self.A1_SANS)
        r = executer_tache(T["A1"], False, faux, CONSIGNE)
        self.assertEqual((r["reussi"], r["appels_modele"], r["tokens"], r["etat_plan"]), (True, 3, 30, "sans plan"))
        self.assertTrue(r["calcul_depend_des_observations"])
        self.assertEqual(r["appels_inutiles"], 0)
        self.assertNotIn("Plan prévu", faux.vus[0][1]["content"])

    def test_avec_plan_le_cout_du_plan_est_compte(self):
        faux = FauxCompteur([PLAN] + self.A1_SANS)
        r = executer_tache(T["A1"], True, faux, CONSIGNE)
        self.assertEqual((r["reussi"], r["appels_modele"], r["tokens"], r["etat_plan"]), (True, 4, 40, "plan valide"))
        self.assertIn("Plan prévu", faux.vus[1][1]["content"])          # le plan est dans la question de la boucle
        self.assertEqual(faux.vus[0][0]["role"], "system")

    def test_plan_refuse_la_boucle_continue_sans_plan(self):
        faux = FauxCompteur(["pas de plan"] + self.A1_SANS)
        r = executer_tache(T["A1"], True, faux, CONSIGNE)
        self.assertEqual((r["plan"], r["etat_plan"], r["reussi"]), (None, "plan refusé (json_invalide)", True))
        self.assertNotIn("Plan prévu", faux.vus[1][1]["content"])

    def test_mesures_recalculees_depuis_la_trace(self):
        # Le modèle « annonce » 391 sans jamais chercher : réponse fausse, aucune dépendance.
        faux = FauxCompteur(['{"outil": "calculer", "argument": "1+1"}', '{"outil": "chercher", "argument": "rayon Zorax"}',
                             '{"outil": "chercher", "argument": "jour Kelmis"}', '{"reponse": "4800 km"}'])
        r = executer_tache(T["A1"], False, faux, CONSIGNE)
        self.assertFalse(r["reussi"])
        self.assertFalse(r["calcul_depend_des_observations"])
        self.assertEqual((r["appels_outils"], r["appels_inutiles"]), (3, 1))   # 2 nécessaires pour A1

    def test_calcul_correct_mais_valeur_non_observee(self):
        faux = FauxCompteur(['{"outil": "calculer", "argument": "9999*2*1000"}', '{"reponse": "19 998 000 m"}'])
        r = executer_tache(T["A1"], False, faux, CONSIGNE)
        self.assertFalse(r["calcul_depend_des_observations"])
        self.assertFalse(r["reussi"])

    def test_arret_sans_reponse_est_un_echec(self):
        faux = FauxCompteur(['{"outil": "chercher", "argument": "rayon Zorax"}'] * 6)
        r = executer_tache(T["A1"], False, faux, CONSIGNE)
        self.assertEqual((r["reussi"], r["arret"]), (False, "répétition"))


def fiche(identifiant, reussi, tokens):
    return {"id": identifiant, "reussi": reussi, "tokens": tokens}


class TestRegleDeDecision(unittest.TestCase):
    ids = [f"t{i}" for i in range(8)]

    def cas(self, avant, apres, tokens_apres=100):
        sans = [fiche(i, r, 100) for i, r in zip(self.ids, avant)]
        avec = [fiche(i, r, tokens_apres) for i, r in zip(self.ids, apres)]
        return decider(sans, avec)

    def test_retenu(self):
        d = self.cas([0, 0, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0], 130)
        self.assertEqual((d["verdict"], d["gains"], d["regressions"]), ("retenu", 2, 0))

    def test_un_seul_gain_est_indecis(self):
        self.assertEqual(self.cas([0] * 8, [1] + [0] * 7)["verdict"], "indécis")

    def test_regression_dominante_est_negative(self):
        self.assertEqual(self.cas([1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0])["verdict"], "négatif")

    def test_deux_regressions_empechent_le_retenu(self):
        d = self.cas([1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0, 0])
        self.assertEqual((d["gains"], d["regressions"], d["verdict"]), (3, 2, "indécis"))

    def test_surcout_trop_eleve(self):
        d = self.cas([0, 0, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0], 150)
        self.assertEqual(d["verdict"], "indécis")           # surcoût médian 50 % : pas < 50 %
        self.assertAlmostEqual(d["surcout_median"], 0.5)

    def test_exactement_la_limite_des_gains(self):
        d = self.cas([0] * 8, [1, 1] + [0] * 6, 149)
        self.assertEqual(d["verdict"], "retenu")


class TestCompteur(unittest.TestCase):
    def test_cumule_tokens_et_appels(self):
        reponse = mock.MagicMock()
        reponse.__enter__.return_value = reponse
        corps = iter(['{"message": {"content": "a"}, "prompt_eval_count": 50, "eval_count": 7}',
                      '{"message": {"content": "b"}, "prompt_eval_count": 60, "eval_count": 3}'])
        reponse.read.side_effect = lambda *a: next(corps).encode()
        with mock.patch.object(agents_modele.urllib.request, "urlopen", return_value=reponse):
            m = ModeleCompteur("qwen3:8b")
            self.assertEqual((m([{"role": "user", "content": "x"}]), m([], dernier=True)), ("a", "b"))
        self.assertEqual((m.appels, m.tokens_lus, m.tokens_ecrits, m.tokens), (2, 110, 10, 120))


if __name__ == "__main__":
    unittest.main(verbosity=1)
