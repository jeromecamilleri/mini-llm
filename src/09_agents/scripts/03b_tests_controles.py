"""
09_agents — leçon 03 : vérifications déterministes (sans Ollama, sans GPU)

    .venv/bin/python src/09_agents/scripts/03b_tests_controles.py

Chaque panne de la leçon est injectée SÉPARÉMENT, avec un faux modèle, de faux outils et une fausse
horloge. On vérifie la catégorie d'arrêt, le nombre d'appels réellement exécutés et les pas consommés.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_rejeu as rejeu  # noqa: E402
from agents_calcul import calculer  # noqa: E402
from agents_boucle_controlee import boucle_controlee  # noqa: E402
from agents_controles import (Budget, PanneTransitoire, borner_observation, calculer_borne,  # noqa: E402
                              lire_action_stricte, verifier_cache)
from agents_modele import ModeleScripte  # noqa: E402

APPEL = '{"outil": "t", "argument": "%s"}'
REPONSE = '{"reponse": "fin"}'


class Horloge:
    def __init__(self, pas=0.0):
        self.t, self.pas = 0.0, pas

    def __call__(self):
        self.t += self.pas
        return self.t


def lancer(sorties, outils=None, **options):
    faux = ModeleScripte(sorties)
    resultat = boucle_controlee("q", "consigne", outils if outils is not None else {"t": lambda a: "ok " + a},
                                faux, **options)
    return resultat, faux


class TestLectureStricte(unittest.TestCase):
    def test_cas_acceptes(self):
        self.assertEqual(lire_action_stricte(' {"reponse": "Mercure"} \n'), ("reponse", "Mercure"))
        self.assertEqual(lire_action_stricte('{"outil": "chercher", "argument": "chat"}'),
                         ("outil", ("chercher", "chat")))

    def test_codes_de_refus(self):
        attendus = {
            "": "aucun_json", "bonjour": "aucun_json",
            '{"outil": "chercher", "argument": "chat"': "json_invalide",       # tronqué
            '{"reponse": "x"} merci': "texte_autour",
            'Voici : {"reponse": "x"}': "texte_autour",
            "[1, 2]": "aucun_json", '{"a": 1} {': "texte_autour",
            '{"reponse": "x", "outil": "t", "argument": "y"}': "reponse_et_outil",
            '{"outil": "t", "argument": 17}': "mauvais_type", '{"reponse": 391}': "mauvais_type",
            '{"outil": "t"}': "cles_inattendues", '{"outil": "t", "argument": "a", "plus": 1}': "cles_inattendues",
        }
        for texte, code in attendus.items():
            with self.subTest(texte=texte):
                self.assertEqual(lire_action_stricte(texte), ("erreur", code))

    def test_stricte_refuse_ce_que_01_tolere(self):
        import harnais
        texte = 'Voici : {"reponse": "x"}'
        self.assertEqual(harnais.lire_action(texte)[0], "reponse")
        self.assertEqual(lire_action_stricte(texte)[0], "erreur")


class TestCalculBorne(unittest.TestCase):
    def test_meme_resultat_que_calculer_sur_les_cas_normaux(self):
        for expression in ["17*23", "2 ** 10", "-3 + 5", "1 / 4", "2,5*2", "(1+2)*3"]:
            self.assertEqual(calculer_borne(expression), calculer(expression))

    def test_refus_avant_calcul(self):
        for expression, motif in [("9**9**9", "exposant"), ("2**101", "exposant"), ("1" * 61, "trop longue"),
                                  ("1+1+1+1+1+1+1+1+1", "complexe"), ("", "vide"), ("10**100", "hors limites"),
                                  ("10**30*10", "hors limites"), ("1/0", "division"), ("abc", "permises"),
                                  ("(-8)**0.5", "hors limites")]:
            with self.subTest(expression=expression), self.assertRaises((ValueError, ZeroDivisionError, SyntaxError)) as c:
                calculer_borne(expression)
            if not isinstance(c.exception, SyntaxError):
                self.assertIn(motif, str(c.exception))

    def test_tour_de_puissances_jamais_evalue(self):
        # 9**9**9 serait évalué sans fin par un calcul non borné : il doit être refusé avant.
        with self.assertRaises(ValueError):
            calculer_borne("9**9**9")


class TestBoucleControlee(unittest.TestCase):
    def test_chemin_heureux_des_4_dialogues(self):
        registre = rejeu.registre_lecon_01(lambda q: "")
        consigne = rejeu.consigne_du_registre(registre)
        for cas in rejeu.trace_lecon_01():
            with self.subTest(question=cas["question"]):
                faux = ModeleScripte([e["sortie"] for e in cas["trace"]])
                reponse, trace, arret = boucle_controlee(cas["question"], consigne,
                                                         rejeu.faux_outils(cas, list(registre)), faux)
                self.assertEqual((reponse, arret), (cas["reponse"], "réponse"))
                self.assertEqual(len(trace), len(cas["trace"]))

    def test_json_tronque_puis_reprise_du_modele(self):
        (reponse, trace, arret), faux = lancer(['{"outil": "t", "argument": "x"', REPONSE])
        self.assertEqual((reponse, arret, len(trace)), ("fin", "réponse", 2))
        self.assertEqual(trace[0]["code"], "json_invalide")
        self.assertIn("tronqué", faux.vus[1][-1]["content"])

    def test_retour_simple_contre_explicatif(self):
        _, faux_s = lancer(['{"reponse": 1}', REPONSE], retour="simple")
        _, faux_e = lancer(['{"reponse": 1}', REPONSE], retour="explicatif")
        self.assertEqual(faux_s.vus[1][-1]["content"], "Observation : Erreur de format.")
        self.assertIn("chaînes", faux_e.vus[1][-1]["content"])

    def test_erreurs_de_format_consecutives(self):
        (reponse, trace, arret), _ = lancer(["a", "b", "c", REPONSE])
        self.assertEqual((reponse, arret, len(trace)), (None, "erreurs de format", 3))

    def test_erreurs_non_consecutives_ne_comptent_pas(self):
        sorties = ["a", "b", APPEL % "x", "c", "d", REPONSE]
        (reponse, _, arret), _ = lancer(sorties, budget=Budget(max_pas=8))
        self.assertEqual((reponse, arret), ("fin", "réponse"))

    def test_objet_reponse_plus_outil_pas_execute(self):
        appels = []
        outils = {"t": lambda a: appels.append(a) or "ok"}
        lancer(['{"reponse": "x", "outil": "t", "argument": "y"}', REPONSE], outils)
        self.assertEqual(appels, [])

    def test_outil_inconnu(self):
        (_, trace, arret), _ = lancer(['{"outil": "z", "argument": "x"}', REPONSE])
        self.assertEqual((trace[0]["statut"], arret), ("inconnu", "réponse"))

    def test_arguments_refuses_avant_execution(self):
        appels = []
        outils = {"t": lambda a: appels.append(a) or "ok"}
        (_, trace, _), _ = lancer([APPEL % "  ", APPEL % ("x" * 301), REPONSE], outils)
        self.assertEqual([e["statut"] for e in trace[:2]], ["argument_invalide"] * 2)
        self.assertEqual(appels, [])

    def test_division_par_zero_devient_observation(self):
        (reponse, trace, _), _ = lancer(['{"outil": "calculer", "argument": "1/0"}', REPONSE],
                                        {"calculer": calculer_borne})
        self.assertEqual(trace[0]["statut"], "panne")
        self.assertIn("division", trace[0]["observation"])
        self.assertEqual(reponse, "fin")

    def test_panne_transitoire_reprise_une_fois(self):
        etat = {"n": 0}

        def instable(a):
            etat["n"] += 1
            if etat["n"] == 1:
                raise PanneTransitoire("réseau")
            return "ok"
        (_, trace, _), _ = lancer([APPEL % "x", REPONSE], {"t": instable})
        self.assertEqual((trace[0]["statut"], trace[0]["reprises"], etat["n"]), ("ok", 1, 2))

    def test_panne_transitoire_persistante_limitee(self):
        etat = {"n": 0}

        def toujours(a):
            etat["n"] += 1
            raise PanneTransitoire("réseau")
        (_, trace, _), _ = lancer([APPEL % "x", REPONSE], {"t": toujours})
        self.assertEqual((trace[0]["statut"], etat["n"]), ("panne", 2))      # 1 essai + 1 reprise

    def test_panne_permanente_pas_de_reprise(self):
        etat = {"n": 0}

        def casse(a):
            etat["n"] += 1
            raise RuntimeError("cassé")
        (_, trace, _), _ = lancer([APPEL % "x", REPONSE], {"t": casse})
        self.assertEqual((trace[0]["statut"], trace[0]["reprises"], etat["n"]), ("panne", 0, 1))

    def test_sortie_vide_signalee(self):
        (_, trace, _), faux = lancer([APPEL % "x", REPONSE], {"t": lambda a: "  "})
        self.assertEqual(trace[0]["statut"], "vide")
        self.assertIn("rien renvoyé", faux.vus[1][-1]["content"])

    def test_sortie_volumineuse_tronquee_avec_marque(self):
        (_, trace, _), faux = lancer([APPEL % "x", REPONSE], {"t": lambda a: "z" * 5000})
        self.assertTrue(trace[0]["tronquee"])
        message = faux.vus[1][-1]["content"]
        self.assertIn("tronqué : 5000 caractères", message)
        self.assertLess(len(message), 1700)
        self.assertEqual(borner_observation("court", Budget()), ("court", False))

    def test_appel_identique_non_reexecute(self):
        appels = []
        outils = {"t": lambda a: appels.append(a) or "ok"}
        (reponse, trace, _), _ = lancer([APPEL % "x", APPEL % "x", REPONSE], outils)
        self.assertEqual((appels, trace[1]["statut"], reponse), (["x"], "répété", "fin"))

    def test_appels_identiques_en_boucle_arretes(self):
        appels = []
        outils = {"t": lambda a: appels.append(a) or "ok"}
        (reponse, trace, arret), _ = lancer([APPEL % "x"] * 6, outils, budget=Budget(max_pas=10))
        self.assertEqual((reponse, arret, len(appels), len(trace)), (None, "répétition", 1, 3))

    def test_cycle_A_B_A_B(self):
        appels = []
        outils = {"t": lambda a: appels.append(a) or "ok"}
        sorties = [APPEL % "A", APPEL % "B", APPEL % "A", APPEL % "B", APPEL % "A"]
        (_, trace, arret), faux = lancer(sorties, outils, budget=Budget(max_pas=10))
        self.assertEqual((arret, appels, len(trace), len(faux.vus)), ("répétition", ["A", "B"], 4, 4))

    def test_limite_de_pas(self):
        sorties = [APPEL % str(i) for i in range(10)]
        (_, trace, arret), faux = lancer(sorties, budget=Budget(max_pas=4))
        self.assertEqual((arret, len(trace), len(faux.vus)), ("limite de pas", 4, 4))

    def test_panne_du_modele(self):
        def modele(messages, dernier=False):
            raise ConnectionError("Ollama injoignable")
        reponse, trace, arret = boucle_controlee("q", "c", {}, modele)
        self.assertEqual((reponse, arret, trace[-1]["arret"]), (None, "panne du modèle", "panne du modèle"))

    def test_echeance_avec_horloge_controlee(self):
        horloge = Horloge(pas=10.0)
        (reponse, trace, arret), faux = lancer([APPEL % "a", APPEL % "b", APPEL % "c", REPONSE],
                                               budget=Budget(max_secondes=25), horloge=horloge)
        self.assertEqual((reponse, arret, trace[-1]["arret"]), (None, "échéance", "échéance"))
        self.assertLess(len(faux.vus), 4)

    def test_trace_ecrite_au_fil_des_etapes(self):
        notes = []
        sorties = [APPEL % "x", "mauvais"]

        def modele(messages, dernier=False):
            if len(notes) == 1:
                raise ConnectionError("coupure")
            return sorties[len(notes)]
        boucle_controlee("q", "c", {"t": lambda a: "ok"}, modele, journal=notes.append)
        self.assertEqual([e["pas"] for e in notes], [1, 2])       # étape 1 déjà écrite avant la panne


class TestCache(unittest.TestCase):
    def test_cache_coherent(self):
        v = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        self.assertEqual(verifier_cache([1, 2], v), [])

    def test_incoherences(self):
        v = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        self.assertIn("3 passages", " ".join(verifier_cache([1, 2, 3], v)))
        self.assertIn("non normés", " ".join(verifier_cache([1, 2], v * 2)))
        self.assertIn("non finies", " ".join(verifier_cache([1, 2], np.array([[np.nan, 0], [0, 1]]))))
        self.assertIn("matrice", " ".join(verifier_cache([1], np.array([1.0, 0.0]))))


if __name__ == "__main__":
    unittest.main(verbosity=1)
