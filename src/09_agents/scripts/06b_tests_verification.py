"""
09_agents — leçon 06 : vérifications déterministes du vérificateur (sans Ollama, sans GPU)

    .venv/bin/python src/09_agents/scripts/06b_tests_verification.py

Les candidats sont écrits à la main, les observations viennent des outils simulés, le modèle est un faux
modèle. On vérifie les codes de refus, le comportement de la boucle (rejet, correction bornée, budget)
et le calcul des compteurs de la comparaison.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agents_boucle_controlee import boucle_controlee  # noqa: E402
from agents_controles import Budget  # noqa: E402
from agents_experience_verification import (CAS, OUTILS, TRACES, appliquer_rejet, bilan, decider,  # noqa: E402
                                            executer_tache, etat)
from agents_modele import ModeleScripte  # noqa: E402
from agents_taches import TACHES  # noqa: E402
from agents_verification import creer_verificateur, unite_demandee, verifier  # noqa: E402

T = {t["id"]: t for t in TACHES}
CHERCHE = '{"outil": "chercher", "argument": "rayon Zorax"}'
CALCUL = '{"outil": "calculer", "argument": "2400*2*1000"}'


def rep(texte):
    return '{"reponse": "%s"}' % texte


class TestUnite(unittest.TestCase):
    def test_unite_lue_dans_la_question(self):
        attendus = {"A1": "mètre", "A2": "minute", "A3": "mètre", "A4": "kilogramme",
                    "B1": "kilomètre", "B2": "heure", "B3": "kilomètre", "B4": "tonne"}
        for identifiant, unite in attendus.items():
            with self.subTest(tache=identifiant):
                self.assertEqual(unite_demandee(T[identifiant]["question"]), unite)

    def test_aucune_ou_plusieurs_unites(self):
        self.assertIsNone(unite_demandee("Où dort le chat ?"))
        self.assertIsNone(unite_demandee("Convertis 3 tonnes en kilogrammes ?"))
        self.assertIsNone(unite_demandee("Quel est le diamètre de Zorax ?"))      # « diamètre » n'est pas « mètre »


class TestRegles(unittest.TestCase):
    def test_cas_deterministes(self):
        for nom, identifiant, trace, reponse, codes in CAS:
            with self.subTest(cas=nom):
                verdict = verifier(T[identifiant]["question"], reponse, TRACES[trace])
                self.assertEqual(verdict.codes, codes)
                self.assertEqual(verdict.ok, not codes)
                self.assertEqual(bool(verdict.retour), bool(codes))

    def test_sans_calcul_les_nombres_observes_passent(self):
        verdict = verifier("Quelle est la durée d'un jour sur Vandor, en heures ?", "30 heures", TRACES["conversion_zorax"][:1]
                           + [{"outil": "chercher", "statut": "ok", "argument": "x",
                               "observation": "[1] Vandor : Un jour sur Vandor dure 30 heures."}])
        self.assertTrue(verdict.ok)

    def test_pas_de_citation_pas_de_controle_de_source(self):
        self.assertTrue(verifier(T["A1"]["question"], "4 800 000 m", TRACES["conversion_zorax"]).ok)

    def test_recherche_en_echec_ne_fournit_pas_de_source(self):
        trace = [{"outil": "chercher", "statut": "vide", "argument": "x", "observation": "L'outil n'a rien renvoyé."}]
        self.assertEqual(verifier("Question ?", "2400 [1]", trace).codes, ["nombre_non_observe", "source_inexistante"])

    def test_la_reponse_attendue_n_est_pas_un_parametre(self):
        import inspect
        self.assertEqual(list(inspect.signature(verifier).parameters), ["question", "reponse", "trace", "controle_observe"])

    def test_variante_souple_ne_retire_que_la_regle_des_nombres_observes(self):
        q, trace = T["A4"]["question"], TRACES["sans_calcul_pim"]
        self.assertEqual(verifier(q, "3 500 kg", trace, controle_observe=False).codes, [])
        self.assertEqual(verifier(q, "3,5 tonnes", trace, controle_observe=False).codes, ["unite_absente"])
        self.assertEqual(verifier(T["A1"]["question"], "4 800 m", TRACES["conversion_zorax"], False).codes,
                         ["nombre_contradictoire"])


class TestBoucle(unittest.TestCase):
    def lancer(self, sorties, corrections, tache="A1", **options):
        faux = ModeleScripte(sorties)
        resultat = boucle_controlee(T[tache]["question"], "consigne", OUTILS, faux,
                                    verificateur=creer_verificateur(T[tache]["question"]),
                                    max_corrections=corrections, **options)
        return resultat, faux

    def test_bonne_reponse_non_touchee(self):
        (reponse, trace, arret), faux = self.lancer([CHERCHE, CALCUL, rep("4 800 000 m")], 1)
        self.assertEqual((reponse, arret, len(faux.vus)), ("4 800 000 m", "réponse", 3))
        self.assertEqual(trace[-1]["verdict"], [])

    def test_rejet_sans_correction(self):
        (reponse, trace, arret), faux = self.lancer([CHERCHE, CALCUL, rep("4 800 000 km")], 0)
        self.assertEqual((reponse, arret, len(faux.vus)), (None, "rejet", 3))
        self.assertEqual((trace[-1]["statut"], trace[-1]["verdict"]), ("refusée", ["unite_absente"]))

    def test_correction_reussie_une_seule_fois(self):
        (reponse, trace, arret), faux = self.lancer([CHERCHE, CALCUL, rep("4 800 000 km"), rep("4 800 000 m")], 1)
        self.assertEqual((reponse, arret, len(faux.vus)), ("4 800 000 m", "réponse", 4))
        message = faux.vus[3][-1]
        self.assertEqual(message["role"], "user")
        self.assertIn("Réponse refusée par le contrôle", message["content"])
        self.assertIn("mètres", message["content"])
        self.assertNotIn("4800000", message["content"].replace(" ", "").replace("4800000km", ""))

    def test_correction_bornee_a_une(self):
        (reponse, _, arret), faux = self.lancer([CHERCHE, CALCUL, rep("4 800 000 km"), rep("4 800 000 km"), rep("4 800 000 m")], 1)
        self.assertEqual((reponse, arret, len(faux.vus)), (None, "rejet", 4))

    def test_la_correction_consomme_le_budget(self):
        (reponse, _, arret), _ = self.lancer([CHERCHE, CALCUL, rep("4 800 000 km"), rep("4 800 000 m")], 1,
                                             budget=Budget(max_pas=3))
        self.assertEqual((reponse, arret), (None, "limite de pas"))

    def test_sans_verificateur_comportement_inchange(self):
        faux = ModeleScripte([rep("4 800 000 km")])
        reponse, _, arret = boucle_controlee("q", "c", OUTILS, faux)
        self.assertEqual((reponse, arret), ("4 800 000 km", "réponse"))

    def test_le_verificateur_voit_les_observations_recues(self):
        vus = []

        def espion(reponse, trace):
            vus.append([e.get("outil") for e in trace])
            return verifier("q", reponse, trace)
        boucle_controlee("q", "c", OUTILS, ModeleScripte([CHERCHE, rep("2400")]), verificateur=espion)
        self.assertEqual(vus, [["chercher"]])


class FauxCompteur(ModeleScripte):
    appels = tokens = 0
    secondes = 0.0

    def __call__(self, messages, dernier=False):
        sortie = super().__call__(messages, dernier)
        self.appels += 1
        self.tokens += 10
        self.secondes += 1.0
        return sortie


class TestComparaison(unittest.TestCase):
    def essais(self, sorties_sans, sorties_corrigees, tache="A1"):
        sans = executer_tache(T[tache], FauxCompteur(sorties_sans), "c")
        correction = executer_tache(T[tache], FauxCompteur(sorties_corrigees), "c", corrections=1)
        return sans, appliquer_rejet(T[tache], sans), correction

    def test_etat(self):
        self.assertEqual([etat(T["A1"], None), etat(T["A1"], "4 800 000 km"), etat(T["A1"], "4 800 000 m")],
                         ["aucune", "fausse", "juste"])

    def test_erreur_detectee_et_corrigee(self):
        sans, rejet, correction = self.essais([CHERCHE, CALCUL, rep("4 800 000 km")],
                                              [CHERCHE, CALCUL, rep("4 800 000 km"), rep("4 800 000 m")])
        self.assertEqual((sans["etat"], rejet["etat"], rejet["arret"], correction["etat"]), ("fausse", "aucune", "rejet", "juste"))
        self.assertEqual((correction["candidat"], correction["codes_premier_candidat"]), ("4 800 000 km", ["unite_absente"]))
        b = bilan([sans], [rejet], [correction])
        self.assertEqual((b["erreurs_detectees"], b["erreurs_manquees"], b["faux_rejets"]), (1, 0, 0))
        self.assertEqual((b["corrections_reussies"], b["reponses_degradees"], b["premier_candidat_identique"]), (1, 0, 1))
        self.assertEqual(b["tokens"], {"sans": 30, "rejet": 30, "correction": 40})

    def test_faux_rejet_et_degradation(self):
        sorties = [CHERCHE, rep("4 800 000 m")]                       # juste mais sans calcul : « de tête »
        sans, rejet, correction = self.essais(sorties, sorties + [rep("4 800 000 m")])
        self.assertEqual((sans["etat"], rejet["etat"], correction["etat"]), ("juste", "aucune", "aucune"))
        b = bilan([sans], [rejet], [correction])
        self.assertEqual((b["faux_rejets"], b["reponses_degradees"], b["corrections_reussies"]), (1, 1, 0))

    def test_erreur_manquee(self):
        sorties = ['{"outil": "chercher", "argument": "rayon Vandor"}', '{"outil": "calculer", "argument": "6100*2*1000"}',
                   rep("12 200 000 m")]
        sans, rejet, correction = self.essais(sorties, sorties)
        self.assertEqual((sans["etat"], rejet["etat"]), ("fausse", "fausse"))
        self.assertEqual(bilan([sans], [rejet], [correction])["erreurs_manquees"], 1)

    def test_regle_de_decision(self):
        def b(**v):
            base = {"sans": {"juste": 4, "fausse": 4, "aucune": 0}, "rejet": {"juste": 4, "fausse": 2, "aucune": 2},
                    "correction": {"juste": 6, "fausse": 2, "aucune": 0}, "corrections_reussies": 2,
                    "reponses_degradees": 0, "tokens": {"sans": 100, "rejet": 100, "correction": 120}}
            base.update(v)
            return base
        d = decider(b())
        self.assertEqual((d["rejet"], d["correction"]), ("retenu", "retenu"))
        self.assertEqual(decider(b(tokens={"sans": 100, "rejet": 100, "correction": 150}))["correction"], "indécis")
        self.assertEqual(decider(b(corrections_reussies=0, reponses_degradees=2))["correction"], "négatif")
        d = decider(b(rejet={"juste": 2, "fausse": 4, "aucune": 2}))
        self.assertEqual(d["rejet"], "négatif")
        self.assertEqual(decider(b(rejet={"juste": 4, "fausse": 3, "aucune": 1}))["rejet"], "indécis")


if __name__ == "__main__":
    unittest.main(verbosity=1)
