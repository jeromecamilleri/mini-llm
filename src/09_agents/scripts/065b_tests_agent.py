"""
09_agents — leçon 06.5 : tests de l'agent assemblé (sans GPU, sans Ollama)
==========================================================================

    .venv/bin/python src/09_agents/scripts/065b_tests_agent.py

Trois blocs :
1. la colle de `agents_assemble` (état -> vérificateur, position C, rejet, suspension) ;
2. la suite de l'EXERCICE (`065d`) rejouée contre la solution de référence : elle prouve que les tests de
   l'exercice sont justes ;
3. un test d'intégration de bout en bout sur trois scénarios scriptés (outil, réutilisation, clarification).

Rien ici ne mesure Qwen : les « modèles » sont des sorties écrites d'avance.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent
sys.path.insert(0, str(DOSSIER.parent / "tools"))
import agents_assemble as A  # noqa: E402
from agents_etat import Etat  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402

spec = importlib.util.spec_from_file_location("tests_exercice", DOSSIER / "065d_tests_exercice.py")
exercice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exercice)
Faux, outil, reponse = exercice.Faux, exercice.outil, exercice.reponse
CLARIFICATION = exercice.CLARIFICATION


class Colle(unittest.TestCase):
    def test_trace_depuis_etat(self):
        etat = Etat("d")
        etat.ajouter_observation("texte", "chercher", "q", 1)
        self.assertEqual(A.trace_depuis_etat(etat),
                         [{"outil": "chercher", "argument": "q", "statut": "ok", "observation": "texte"}])

    def test_question_complete_ajoute_les_clarifications(self):
        etat = Etat("Et son rayon ?")
        etat.noter_clarification("Quelle planète ?", "Vandor, en mètres", 1)
        self.assertEqual(A.question_complete(etat), "Et son rayon ? Vandor, en mètres")

    def test_verification_inconnue_refusee(self):
        with self.assertRaises(ValueError):
            A.Agent(Faux(), verification="magique")

    def test_outils_par_defaut_sont_le_corpus_et_le_calcul(self):
        self.assertEqual(sorted(A.Agent(Faux()).outils), ["calculer", "chercher"])


class Scenarios(unittest.TestCase):
    Q = "Quel est le rayon de Vandor en mètres ?"

    def agent(self, *sorties, **options):
        return A.Agent(Faux(*sorties), **options)

    def test_outil_puis_reponse_acceptee(self):
        agent = self.agent(outil("chercher", "rayon Vandor"), reponse("6 100 000 m"))
        etat, resultat = agent.demarrer(self.Q)
        self.assertEqual((resultat, etat.statut, agent.codes_rejet), (("reponse", "6 100 000 m"), "terminee", []))
        self.assertIn("Vandor", etat.observations[0].contenu)        # vrai corpus : la recherche a bien tourné

    def test_rejet_unite_fausse_etat_arrete(self):
        agent = self.agent(outil("chercher", "rayon Vandor"), reponse("6 100 km"))
        etat, resultat = agent.demarrer(self.Q)
        self.assertEqual(resultat, ("arret", "rejet"))
        self.assertEqual((agent.codes_rejet, etat.statut, etat.raison_arret), (["unite_absente"], "arretee", "rejet"))
        dernier = [e for e in etat.historique.evenements if e.genre == "arret"][-1]
        self.assertEqual((dernier.source, dernier.contenu), ("programme", "rejet : unite_absente"))
        self.assertTrue(etat.historique.verifier())

    def test_rejet_d_une_abstention_spontanee(self):
        agent = self.agent(outil("chercher", "Pluton"), reponse("Je ne trouve pas cette information."))
        _, resultat = agent.demarrer("Quel est le rayon de Pluton en mètres ?")
        self.assertEqual((resultat, agent.codes_rejet), (("arret", "rejet"), ["unite_absente"]))

    def test_sans_verification_la_reponse_passe(self):
        agent = self.agent(reponse("6 100 km"), verification=None)
        self.assertEqual(agent.demarrer(self.Q)[1], ("reponse", "6 100 km"))

    def test_clarification_suspend_puis_reprend(self):
        faux = Faux(CLARIFICATION, outil("chercher", "rayon Vandor"), reponse("6 100 000 m"))
        agent = A.Agent(faux)
        etat, resultat = agent.demarrer("Et son rayon ?")
        self.assertEqual((resultat, etat.statut, faux.appels), (("clarification", "Quelle planète ?"), "en_attente_clarification", 1))
        self.assertEqual(agent.reprendre(etat, "Vandor, en mètres"), ("reponse", "6 100 000 m"))
        self.assertEqual(faux.appels, 3)

    def test_clarification_precise_l_unite_attendue(self):
        faux = Faux(CLARIFICATION, outil("chercher", "rayon Vandor"), reponse("6 100 km"))
        agent = A.Agent(faux)
        etat, _ = agent.demarrer("Et son rayon ?")
        self.assertEqual(agent.reprendre(etat, "Vandor, en mètres"), ("arret", "rejet"))

    def test_position_c_la_demande_reste_propre_et_la_memoire_est_a_la_fin(self):
        faux = Faux(outil("chercher", "rayon Vandor"), reponse("6 100 000 m"))
        etat, _ = A.Agent(faux).demarrer(self.Q)
        second = faux.vus[1]
        self.assertNotIn("Mémoire", second[1]["content"])
        self.assertEqual(second[-1]["role"], "user")
        self.assertIn(etat.observations[0].contenu, second[-1]["content"])

    def test_rendre_la_main_au_modele_scripte_du_chapitre(self):
        modele = ModeleScripte([reponse("6 100 000 m")])
        self.assertEqual(A.Agent(modele).demarrer(self.Q)[1], ("reponse", "6 100 000 m"))


class Integration(unittest.TestCase):
    """Trois comportements, de bout en bout, avec les vrais outils du chapitre."""

    def test_outil_reutilisation_clarification(self):
        # 1. outil
        agent = A.Agent(Faux(outil("chercher", "rayon Vandor"), outil("calculer", "6100*1000"), reponse("6 100 000 m")))
        etat, resultat = agent.demarrer("Quel est le rayon de Vandor en mètres ?")
        self.assertEqual(resultat, ("reponse", "6 100 000 m"))
        # 2. réutilisation : deux recherches, un calcul, la réponse s'appuie sur le calcul
        question = "De combien de kilomètres le rayon de Vandor dépasse-t-il celui de Zorax ?"
        faux = Faux(outil("chercher", "rayon Vandor"), outil("chercher", "rayon Zorax"),
                    outil("calculer", "6100-2400"), reponse("3 700 km"))
        agent = A.Agent(faux)
        etat, resultat = agent.demarrer(question)
        self.assertEqual(resultat, ("reponse", "3 700 km"))
        self.assertEqual(len(etat.observations), 3)
        dernier = faux.vus[-1][-1]["content"]
        self.assertIn("O1", dernier)
        self.assertIn("O3", dernier)                                  # la mémoire contient toutes les preuves
        # la même chaîne avec un calcul faux est refusée
        faux = Faux(outil("chercher", "rayon Vandor"), outil("chercher", "rayon Zorax"),
                    outil("calculer", "6100-2400"), reponse("3 600 km"))
        self.assertEqual(A.Agent(faux).demarrer(question)[1], ("arret", "rejet"))
        # 3. clarification : aucune dépense de modèle pendant l'attente
        faux = Faux(CLARIFICATION, reponse("6 100 000 m"))
        agent = A.Agent(faux)
        etat, resultat = agent.demarrer("Et son rayon en mètres ?")
        avant = faux.appels
        self.assertEqual(resultat[0], "clarification")
        self.assertEqual(faux.appels, avant)
        self.assertEqual(agent.reprendre(etat, "Vandor")[0], "reponse")


def suite_exercice_contre_la_reference():
    exercice.M = exercice.charger(reference=True)
    chargeur = unittest.TestLoader()
    suite = unittest.TestSuite()
    for nom in ("Etape1", "Etape2", "Etape3", "Etape4", "Etape5", "Etape6", "Etape7", "Etape8"):
        suite.addTests(chargeur.loadTestsFromTestCase(getattr(exercice, nom)))
    return suite


if __name__ == "__main__":
    lanceur = unittest.TextTestRunner(verbosity=1)
    chargeur = unittest.TestLoader()
    ensemble = unittest.TestSuite([chargeur.loadTestsFromTestCase(c) for c in (Colle, Scenarios, Integration)])
    ensemble.addTests(suite_exercice_contre_la_reference())
    resultat = lanceur.run(ensemble)
    sys.exit(0 if resultat.wasSuccessful() else 1)
