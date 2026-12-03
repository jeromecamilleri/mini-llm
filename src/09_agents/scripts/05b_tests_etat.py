"""
09_agents — leçon 05 : vérifications déterministes (sans Ollama, sans GPU)

    .venv/bin/python src/09_agents/scripts/05b_tests_etat.py
"""

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_controles as ac  # noqa: E402
import agents_etat as ae  # noqa: E402
from agents_boucle_etat import executer, lire_action_etat, reprendre  # noqa: E402
from agents_controles import Budget  # noqa: E402
from agents_etat import (BudgetInsuffisant, Etat, Historique, contexte_recent, contexte_structure,  # noqa: E402
                         taille, verifier_chaine)
from agents_modele import ModeleScripte  # noqa: E402

CONSIGNE = "Consigne courte."
CHERCHER = '{"outil": "chercher", "argument": "%s"}'
REPONSE = '{"reponse": "fin"}'
CLARIF = '{"clarification": "De quel objet parles-tu ?"}'


def outils(trace=None):
    def chercher(argument):
        if trace is not None:
            trace.append(argument)
        return f"résultat pour {argument}"
    return {"chercher": chercher}


class TestHistorique(unittest.TestCase):
    def test_evenements_figes_et_chaines(self):
        h = Historique()
        e = h.ajouter("demande", "q", "utilisateur")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            e.contenu = "autre"
        self.assertTrue(h.verifier())
        h.ajouter("sortie_modele", "x", "modèle", 1)
        self.assertEqual([x.numero for x in h.evenements], [1, 2])
        self.assertIsInstance(h.evenements, tuple)

    def test_falsification_detectee(self):
        h = Historique()
        for i in range(4):
            h.ajouter("sortie_modele", f"t{i}", "modèle", i)
        evenements = list(h.evenements)
        self.assertTrue(verifier_chaine(evenements))
        evenements[1] = dataclasses.replace(evenements[1], contenu="falsifié")
        self.assertFalse(verifier_chaine(evenements))
        self.assertFalse(verifier_chaine(evenements[:1] + evenements[2:]))      # suppression
        self.assertFalse(verifier_chaine(list(reversed(h.evenements))))          # réordonnancement

    def test_genre_inconnu_refuse(self):
        with self.assertRaises(ValueError):
            Historique().ajouter("inconnu", "x", "y")

    def test_historique_intact_apres_une_tache_complete(self):
        etat = Etat("Q ?")
        executer(etat, CONSIGNE, outils(), ModeleScripte([CHERCHER % "a", REPONSE]))
        avant = etat.historique.evenements
        contexte_structure(etat, CONSIGNE, 3000)
        contexte_recent(etat, CONSIGNE, 3000)
        self.assertEqual(etat.historique.evenements, avant)             # fabriquer un contexte ne modifie rien
        self.assertTrue(etat.historique.verifier())


class TestProvenanceEtFaits(unittest.TestCase):
    def setUp(self):
        self.etat = Etat("Quel est le rayon de Zorax ?")
        self.obs = self.etat.ajouter_observation("Zorax : rayon 2 400 km", "chercher", "rayon Zorax", 2)

    def test_provenance_conservee(self):
        self.assertEqual((self.obs.identifiant, self.obs.outil, self.obs.argument, self.obs.pas),
                         ("O1", "chercher", "rayon Zorax", 2))
        evenement = self.etat.historique.evenements[self.obs.evenement - 1]
        self.assertEqual((evenement.genre, evenement.source, evenement.contenu),
                         ("observation", "outil:chercher", self.obs.contenu))
        self.assertIn("événement 2", self.obs.provenance)

    def test_observation_figee(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.obs.contenu = "autre"

    def test_une_affirmation_du_modele_n_est_pas_un_fait(self):
        h = self.etat.noter_hypothese("Zorax mesure 5 000 km", pas=3)
        self.assertEqual((h.identifiant, h.source), ("H1", "modèle"))
        self.assertEqual(self.etat.faits, ())
        with self.assertRaises(ValueError):                              # on ne peut pas citer une hypothèse comme preuve
            self.etat.etablir_fait("Zorax mesure 5 000 km", ["H1"], "5000")
        with self.assertRaises(ValueError):                              # ni établir un fait sans preuve
            self.etat.etablir_fait("Zorax mesure 5 000 km", [], "5000")
        with self.assertRaises(ValueError):                              # valeur absente de la preuve citée
            self.etat.etablir_fait("Zorax mesure 5 000 km", ["O1"], "5000")
        with self.assertRaises(TypeError):                               # la valeur est obligatoire
            self.etat.etablir_fait("Zorax mesure 5 000 km", ["O1"])

    def test_fait_exige_la_valeur_dans_l_observation(self):
        with self.assertRaises(ValueError):
            self.etat.etablir_fait("rayon 5 000", ["O1"], valeur="5000")
        fait = self.etat.etablir_fait("rayon de Zorax : 2 400 km", ["O1"], valeur="2400")
        self.assertEqual((fait.identifiant, fait.preuves), ("F1", ("O1",)))

    def test_hypotheses_et_faits_etiquetes_dans_le_contexte(self):
        self.etat.noter_hypothese("Zorax mesure 5 000 km")
        self.etat.etablir_fait("rayon de Zorax : 2 400 km", ["O1"], valeur="2400")
        texte = contexte_structure(self.etat, CONSIGNE, 3000)[1]["content"]
        self.assertIn("H1 NON PROUVÉE", texte)
        self.assertIn("F1 FAIT établi par O1", texte)
        self.assertIn("source : chercher('rayon Zorax')", texte)
        self.assertLess(texte.index("F1 FAIT"), texte.index("H1 NON PROUVÉE"))     # preuves avant hypothèses


class TestContradictions(unittest.TestCase):
    def setUp(self):
        self.etat = Etat("Rayon de Zorax ?")
        self.a = self.etat.ajouter_observation("rayon 2 400 km", "chercher", "rayon Zorax", 1, "rayon Zorax", "2400")
        self.b = self.etat.ajouter_observation("rayon 2 000 km", "chercher", "Zorax mesures", 2, "rayon Zorax", "2000")

    def test_contradiction_signalee_sans_rien_supprimer(self):
        self.assertEqual(self.etat.contradictions, (("O1", "O2", None),))
        self.assertEqual(len(self.etat.observations), 2)
        self.assertIn("contradiction", [e.genre for e in self.etat.historique.evenements])
        texte = contexte_structure(self.etat, CONSIGNE, 3000)[1]["content"]
        self.assertEqual(texte.count("CONTRADICTION OUVERTE"), 2)

    def test_pas_de_contradiction_si_meme_valeur_ou_autre_grandeur(self):
        etat = Etat("q")
        etat.ajouter_observation("a", "chercher", "x", 1, "g", "1")
        etat.ajouter_observation("a bis", "chercher", "x", 2, "g", "1")
        etat.ajouter_observation("autre", "chercher", "y", 3, "h", "9")
        self.assertEqual(etat.contradictions, ())

    def test_fait_refuse_tant_que_non_tranche(self):
        for preuve in ("O1", "O2"):
            with self.assertRaises(ValueError):
                self.etat.etablir_fait("rayon", [preuve], valeur="2400" if preuve == "O1" else "2000")

    def test_arbitrage_explicite_puis_fait_possible(self):
        with self.assertRaises(ValueError):
            self.etat.trancher("O1", "O2", "O3", "inconnue")
        self.etat.trancher("O2", "O1", "O1", "source plus fiable")
        self.assertEqual(self.etat.contradictions, (("O1", "O2", "O1"),))
        self.assertEqual(len(self.etat.observations), 2)                 # rien supprimé
        self.assertEqual(self.etat.etablir_fait("rayon", ["O1"], valeur="2400").preuves, ("O1",))
        with self.assertRaises(ValueError):                              # déjà tranchée
            self.etat.trancher("O1", "O2", "O1", "encore")


class TestGarantiesRenforcees(unittest.TestCase):
    def test_observation_ecartee_ne_prouve_plus(self):
        etat = Etat("q")
        etat.ajouter_observation("rayon 2 400 km", "chercher", "a", 1, "r", "2400")
        etat.ajouter_observation("rayon 2 000 km", "chercher", "b", 2, "r", "2000")
        etat.trancher("O1", "O2", "O1", "source fiable")
        with self.assertRaises(ValueError):
            etat.etablir_fait("rayon 2000", ["O2"], "2000")
        self.assertIn("[ÉCARTÉE]", contexte_structure(etat, CONSIGNE, 3000)[1]["content"])

    def test_fait_devient_conteste_si_sa_preuve_est_contredite(self):
        etat = Etat("q")
        etat.ajouter_observation("rayon 2 400 km", "chercher", "a", 1, "r", "2400")
        etat.etablir_fait("rayon", ["O1"], "2400")
        etat.ajouter_observation("rayon 2 000 km", "chercher", "b", 2, "r", "2000")
        self.assertTrue(etat.fait_conteste("F1"))
        self.assertIn("F1 FAIT CONTESTÉ", contexte_structure(etat, CONSIGNE, 3000)[1]["content"])
        self.assertIn("contestation", [e.genre for e in etat.historique.evenements])

    def test_echo_de_l_argument_n_est_pas_une_preuve(self):
        etat = Etat("q")
        etat.ajouter_observation("Aucun résultat pour rayon 5000 km", "chercher", "rayon 5000 km", 1)
        with self.assertRaises(ValueError):
            etat.etablir_fait("rayon 5000", ["O1"], "5000")

    def test_valeurs_normalisees(self):
        etat = Etat("q")
        etat.ajouter_observation("a", "chercher", "x", 1, "r", "2400")
        etat.ajouter_observation("b", "chercher", "y", 2, "r", "2 400")
        self.assertEqual(etat.contradictions, ())
        with self.assertRaises(ValueError):
            etat.ajouter_observation("c", "chercher", "z", 3, "r", "")

    def test_statut_et_reponse_en_lecture_seule(self):
        etat = Etat("q")
        with self.assertRaises(AttributeError):
            etat.statut = "terminee"
        with self.assertRaises(AttributeError):
            etat.reponse = "faux"

    def test_reponse_finale_est_une_hypothese(self):
        etat = Etat("q")
        executer(etat, CONSIGNE, outils(), ModeleScripte(['{"reponse": "42"}']))
        self.assertEqual((etat.faits, [h.texte for h in etat.hypotheses]), ((), ["réponse finale : 42"]))

    def test_clarification_reste_visible_longtemps_apres_la_reprise(self):
        etat = Etat("Et son diamètre ?")
        faux = ModeleScripte([CLARIF] + [CHERCHER % str(i) for i in range(4)] + [REPONSE])
        executer(etat, CONSIGNE, outils(), faux, budget=Budget(max_pas=8))
        reprendre(etat, "La planète Zorax", CONSIGNE, outils(), faux)
        for vu in faux.vus[1:]:
            self.assertIn("La planète Zorax", " ".join(m["content"] for m in vu))

    def test_reglages_fixes_a_la_premiere_execution(self):
        etat = Etat("q")
        faux = ModeleScripte([CLARIF] + [CHERCHER % str(i) for i in range(10)])
        executer(etat, CONSIGNE, outils(), faux, budget=Budget(max_pas=3))
        self.assertEqual(reprendre(etat, "ok", CONSIGNE, outils(), faux), ("arret", "limite de pas"))   # sans repasser le budget
        self.assertEqual(etat.pas, 3)
        autre = Etat("q")
        executer(autre, CONSIGNE, outils(), ModeleScripte([CLARIF]), budget=Budget(max_pas=3))
        with self.assertRaises(ValueError):
            reprendre(autre, "ok", CONSIGNE, outils(), ModeleScripte([]), budget=Budget(max_pas=9))

    def test_echeance_hors_attente(self):
        temps = iter([0, 0, 500, 500, 500, 500])
        etat = Etat("q")
        faux = ModeleScripte([CHERCHER % "a", CHERCHER % "b"])
        self.assertEqual(executer(etat, CONSIGNE, outils(), faux, horloge=lambda: next(temps)), ("arret", "échéance"))

    def test_budget_de_contexte_n_est_pas_une_panne_du_modele(self):
        etat = Etat("q")
        self.assertEqual(executer(etat, CONSIGNE, outils(), ModeleScripte([REPONSE]), budget_contexte=10),
                         ("arret", "budget de contexte"))

    def test_clarification_au_dernier_pas_refusee(self):
        etat = Etat("q")
        faux = ModeleScripte([CHERCHER % "a", CLARIF])
        self.assertEqual(executer(etat, CONSIGNE, outils(), faux, budget=Budget(max_pas=2)), ("arret", "limite de pas"))
        self.assertEqual(etat.clarifications, 0)

    def test_extracteur_en_echec_ne_casse_pas_la_tache(self):
        def extracteur(nom, argument, observation):
            raise RuntimeError("boum")
        etat = Etat("q")
        executer(etat, CONSIGNE, outils(), ModeleScripte([CHERCHER % "a", REPONSE]), extracteur=extracteur)
        self.assertEqual((etat.statut, len(etat.observations)), ("terminee", 1))

    def test_preuve_ancienne_conservee_dans_une_execution_reelle(self):
        etat = Etat("Q ?")
        modele = ModeleScripte([CHERCHER % "rayon Zorax"] + [CHERCHER % f"bruit {i}" for i in range(20)] + [REPONSE])
        executer(etat, CONSIGNE, outils(), modele, budget=Budget(max_pas=25), budget_contexte=500,
                 utile=lambda nom, arg, obs: "Zorax" in arg)
        self.assertIn("rayon Zorax", " ".join(m["content"] for m in modele.vus[-1]))
        recent = ModeleScripte([CHERCHER % "rayon Zorax"] + [CHERCHER % f"bruit {i}" for i in range(20)] + [REPONSE])
        executer(Etat("Q ?"), CONSIGNE, outils(), recent, budget=Budget(max_pas=25), budget_contexte=500, fabrique=contexte_recent)
        self.assertNotIn("rayon Zorax", " ".join(m["content"] for m in recent.vus[-1]))


class TestContextes(unittest.TestCase):
    def etat_charge(self, n=12):
        etat = Etat("Quel est le rayon de Zorax ?")
        etat.ajouter_observation("Zorax : rayon 2 400 km", "chercher", "rayon Zorax", 1)
        etat.etablir_fait("rayon de Zorax", ["O1"], valeur="2400")
        for i in range(n):
            etat.historique.ajouter("sortie_modele", CHERCHER % f"bruit {i}", "modèle", i + 2)
            etat.ajouter_observation(f"résultat sans intérêt numéro {i} " + "x" * 80, "chercher", f"bruit {i}", i + 2)
        return etat

    def test_preuve_ancienne_conservee_seulement_par_la_memoire_structuree(self):
        etat = self.etat_charge()
        recent = " ".join(m["content"] for m in contexte_recent(etat, CONSIGNE, 700))
        structure = " ".join(m["content"] for m in contexte_structure(etat, CONSIGNE, 700))
        self.assertNotIn("2 400 km", recent)
        self.assertIn("2 400 km", structure)
        self.assertIn("O1", structure)

    def test_budget_toujours_respecte(self):
        etat = self.etat_charge()
        etat.noter_hypothese("une hypothèse " * 10)
        for budget in (120, 200, 300, 500, 700, 1000, 3000, 10000):
            for fabrique in (contexte_recent, contexte_structure):
                with self.subTest(budget=budget, fabrique=fabrique.__name__):
                    try:
                        self.assertLessEqual(taille(fabrique(etat, CONSIGNE, budget)), budget)
                    except BudgetInsuffisant:
                        self.assertLess(budget, 300)                    # refus explicite, jamais de dépassement

    def test_omission_signalee(self):
        etat = self.etat_charge()
        texte = contexte_structure(etat, CONSIGNE, 600)[1]["content"]
        self.assertIn("omis faute de place", texte)
        self.assertIn("O1", texte.split("omis faute de place")[0])        # la preuve est gardée, pas omise

    def test_beaucoup_d_observations_et_budget_serre_gardent_preuve_et_marqueur(self):
        etat = Etat("Q ?")
        etat.ajouter_observation("Zorax : rayon 2 400 km", "chercher", "rayon Zorax", 1)
        etat.etablir_fait("rayon", ["O1"], "2400")
        for i in range(300):
            etat.ajouter_observation(f"bruit {i}", "chercher", f"b{i}", i + 2)
        for budget in (400, 700, 1500):
            texte = contexte_structure(etat, CONSIGNE, budget)[1]["content"]
            self.assertIn("2 400 km", texte)
            self.assertIn("omis faute de place", texte)
            self.assertIn("élément(s)", texte)
            self.assertLessEqual(taille(contexte_structure(etat, CONSIGNE, budget)), budget)
        with self.assertRaises(BudgetInsuffisant):                       # jamais de perte silencieuse
            contexte_structure(etat, CONSIGNE, 60)

    def test_budget_trop_petit_pour_la_consigne(self):
        with self.assertRaises(BudgetInsuffisant):
            contexte_recent(Etat("une demande"), CONSIGNE, 10)
        with self.assertRaises(BudgetInsuffisant):
            contexte_structure(Etat("une demande"), CONSIGNE, 10)

    def test_contexte_recent_ne_garde_que_des_messages_entiers_dans_l_ordre(self):
        etat = Etat("Q ?")
        executer(etat, CONSIGNE, outils(), ModeleScripte([CHERCHER % "a", CHERCHER % "b", REPONSE]))
        messages = contexte_recent(etat, CONSIGNE, 10000)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user", "assistant", "user", "assistant"])
        self.assertEqual(messages[3]["content"], "Observation : résultat pour a")


class TestBoucleEtClarification(unittest.TestCase):
    def test_clarification_suspend_sans_appeler_le_modele(self):
        etat = Etat("Et son diamètre ?")
        faux = ModeleScripte([CLARIF])
        self.assertEqual(executer(etat, CONSIGNE, outils(), faux), ("clarification", "De quel objet parles-tu ?"))
        self.assertEqual((etat.statut, etat.question_en_attente, len(faux.vus)), ("en_attente_clarification", "De quel objet parles-tu ?", 1))
        for _ in range(3):                                               # attente : on peut insister, rien ne part
            self.assertEqual(executer(etat, CONSIGNE, outils(), faux)[0], "clarification")
        self.assertEqual(len(faux.vus), 1)

    def test_reprise_reelle_sur_le_meme_etat(self):
        etat = Etat("Et son diamètre ?")
        appels = []
        faux = ModeleScripte([CLARIF, CHERCHER % "diamètre Zorax", REPONSE])
        executer(etat, CONSIGNE, outils(appels), faux)
        historique_avant = etat.historique.evenements
        resultat = reprendre(etat, "De la planète Zorax.", CONSIGNE, outils(appels), faux)
        self.assertEqual(resultat, ("reponse", "fin"))
        self.assertEqual(etat.historique.evenements[:len(historique_avant)], historique_avant)   # passé intact
        self.assertEqual((etat.statut, appels, etat.pas), ("terminee", ["diamètre Zorax"], 3))
        genres = [e.genre for e in etat.historique.evenements]
        self.assertLess(genres.index("clarification_demandee"), genres.index("clarification_recue"))
        # la réponse de l'utilisateur est bien dans ce que le modèle voit à la reprise
        self.assertIn("Réponse de l'utilisateur : De la planète Zorax.",
                      " ".join(m["content"] for m in faux.vus[1]))
        self.assertTrue(etat.historique.verifier())

    def test_reprise_refusee_hors_attente_ou_reponse_vide(self):
        etat = Etat("q")
        with self.assertRaises(ValueError):
            reprendre(etat, "x", CONSIGNE, outils(), ModeleScripte([]))
        executer(etat, CONSIGNE, outils(), ModeleScripte([CLARIF]))
        with self.assertRaises(ValueError):
            reprendre(etat, "   ", CONSIGNE, outils(), ModeleScripte([]))
        self.assertEqual(etat.statut, "en_attente_clarification")

    def test_deuxieme_clarification_refusee(self):
        etat = Etat("q")
        faux = ModeleScripte([CLARIF, CLARIF, REPONSE])
        executer(etat, CONSIGNE, outils(), faux)
        resultat = reprendre(etat, "ma réponse", CONSIGNE, outils(), faux)
        self.assertEqual(resultat, ("reponse", "fin"))
        self.assertIn("déjà été demandée", " ".join(m["content"] for m in faux.vus[2]))

    def test_budget_de_pas_conserve_entre_suspension_et_reprise(self):
        etat = Etat("q")
        faux = ModeleScripte([CLARIF] + [CHERCHER % str(i) for i in range(10)])
        executer(etat, CONSIGNE, outils(), faux, budget=Budget(max_pas=3))
        self.assertEqual(reprendre(etat, "ok", CONSIGNE, outils(), faux, budget=Budget(max_pas=3)), ("arret", "limite de pas"))
        self.assertEqual((etat.pas, len(faux.vus)), (3, 3))

    def test_etat_termine_ou_arrete_ne_rappelle_pas_le_modele(self):
        etat = Etat("q")
        faux = ModeleScripte([REPONSE])
        executer(etat, CONSIGNE, outils(), faux)
        self.assertEqual(executer(etat, CONSIGNE, outils(), faux), ("reponse", "fin"))
        self.assertEqual(len(faux.vus), 1)

    def test_lecture_de_la_clarification(self):
        self.assertEqual(lire_action_etat(CLARIF), ("clarification", "De quel objet parles-tu ?"))
        for texte in ['{"clarification": ""}', '{"clarification": 3}']:
            self.assertEqual(lire_action_etat(texte), ("erreur", "mauvais_type"))
        self.assertEqual(lire_action_etat('{"clarification": "q", "reponse": "x"}'), ("erreur", "cles_inattendues"))
        self.assertEqual(lire_action_etat(REPONSE), ("reponse", "fin"))

    def test_panne_du_modele_arrete_proprement(self):
        def modele(messages):
            raise ConnectionError("hors ligne")
        etat = Etat("q")
        self.assertEqual(executer(etat, CONSIGNE, outils(), modele), ("arret", "panne du modèle"))
        self.assertEqual(etat.statut, "arretee")

    def test_extracteur_alimente_les_contradictions(self):
        etat = Etat("q")
        valeurs = iter(["2400", "2000"])
        executer(etat, CONSIGNE, outils(), ModeleScripte([CHERCHER % "a", CHERCHER % "b", REPONSE]),
                 extracteur=lambda nom, arg, obs: ("rayon", next(valeurs)))
        self.assertEqual(etat.contradictions, (("O1", "O2", None),))

    def test_les_modeles_ne_creent_ni_fait_ni_observation_par_leurs_affirmations(self):
        etat = Etat("q")
        executer(etat, CONSIGNE, outils(), ModeleScripte(['{"reponse": "Zorax mesure 5 000 km"}']))
        self.assertEqual((etat.observations, etat.faits), ((), ()))


class TestIsolation(unittest.TestCase):
    def test_deux_taches_independantes_sans_contamination(self):
        a, b = Etat("tâche A"), Etat("tâche B")
        executer(a, CONSIGNE, outils(), ModeleScripte([CHERCHER % "secret-A", REPONSE]))
        self.assertEqual((b.observations, b.hypotheses, b.faits, b.deja_faits, len(b.historique)), ((), (), (), {}, 1))
        executer(b, CONSIGNE, outils(), faux_b := ModeleScripte([CHERCHER % "secret-A", REPONSE]))   # même appel : pas « déjà fait » chez B
        self.assertEqual(b.observations[0].identifiant, "O1")
        for message in faux_b.vus[0]:
            self.assertNotIn("tâche A", message["content"])
        self.assertIsNot(a.historique, b.historique)
        self.assertIsNot(a.deja_faits, b.deja_faits)

    def test_aucun_etat_global_dans_le_module(self):
        import agents_boucle_etat as be
        for module in (ae, be):
            for nom, valeur in vars(module).items():
                if not nom.startswith("_") and isinstance(valeur, (list, dict, set)) and not hasattr(ac, nom):
                    self.fail(f"état global mutable : {module.__name__}.{nom}")


if __name__ == "__main__":
    unittest.main(verbosity=1)
