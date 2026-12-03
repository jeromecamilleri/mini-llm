"""
09_agents — leçon 06.6, étape 1 : tests de `agents_origine` (règles déterministes d'origine des nombres)

    .venv/bin/python src/09_agents/scripts/066b_tests_origine.py

Ce sont des TESTS (cas écrits à la main, observations simulées), pas une mesure. Les huit tâches du corpus
servent de contrôle de non-régression : leurs réponses correctes doivent toutes passer. Aucun GPU, aucun Qwen.
"""

import dataclasses
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import agents_origine as O  # noqa: E402
from agents_taches import TACHES, recherche_simulee  # noqa: E402  (corpus de test uniquement)

Q_PLUTON = "Quel est le rayon de la planète Pluton en mètres ?"
Q_VANDOR = "Quel est le rayon de Vandor en mètres ?"
Q_B1 = "De combien de kilomètres le rayon de Vandor dépasse-t-il celui de Zorax ?"


def cherche(requete):
    return ("chercher", requete, recherche_simulee(requete))


def calcule(expression):
    valeur = eval(expression)                                      # expressions écrites par les tests
    return ("calculer", expression, str(int(valeur)) if valeur == int(valeur) else str(valeur))


# Trace plausible et réponse correcte de chacune des huit tâches : (recherches, calcul, réponse)
TRACES = {
    "A1": (["rayon Zorax"], "2*2400*1000", "4 800 000 m"),
    "A2": (["jour Vandor"], "30*60", "1 800 minutes"),
    "A3": (["profondeur océan Nimra"], "12*1000", "12 000 m"),
    "A4": (["lune Pim"], "3.5*1000", "3 500 kg"),
    "B1": (["rayon Vandor", "rayon Zorax"], "6100-2400", "3 700 km"),
    "B2": (["jour Vandor", "jour Kelmis"], "30-22", "8 heures"),
    "B3": (["océan Nimra profondeur", "océan Orla profondeur"], "12-7.5", "4,5 km"),
    "B4": (["lune Tor", "lune Pim"], "8-3.5", "4,5 tonnes"),
}


class HuitTaches(unittest.TestCase):
    def test_les_huit_reponses_correctes_passent(self):
        for tache in TACHES:
            recherches, calcul, reponse = TRACES[tache["id"]]
            observations = [cherche(r) for r in recherches] + [calcule(calcul)]
            verdict = O.verifier_origine(tache["question"], reponse, observations)
            self.assertEqual((tache["id"], verdict.classe, verdict.codes), (tache["id"], "accepte", []))


class Entites(unittest.TestCase):
    def test_pluton_recoit_la_valeur_de_vandor(self):
        obs = [cherche("rayon Pluton"), calcule("6100*1000")]
        verdict = O.verifier_origine(Q_PLUTON, "Le rayon de Pluton est de 6 100 000 m.", obs)
        self.assertEqual(verdict.classe, "rejet")
        self.assertIn("entite_non_demandee", verdict.codes)
        self.assertIn("entite_inconnue", verdict.codes)
        self.assertEqual(verdict.entites_inconnues, ("Pluton",))

    def test_valeur_directe_d_une_autre_entite(self):
        obs = [cherche("rayon Pluton")]
        verdict = O.verifier_origine(Q_PLUTON, "Le rayon de Pluton est de 2 400 km, soit 2 400 000 m.", obs)
        self.assertIn("entite_non_demandee", verdict.codes)

    def test_la_bonne_entite_n_est_pas_signalee(self):
        verdict = O.verifier_origine(Q_VANDOR, "6 100 000 m", [cherche("rayon Vandor"), calcule("6100*1000")])
        self.assertEqual(verdict.codes, [])

    def test_la_clarification_de_l_utilisateur_designe_l_entite(self):
        question = "Et son rayon ? Vandor, en mètres"
        verdict = O.verifier_origine(question, "6 100 000 m", [cherche("rayon Vandor"), calcule("6100*1000")])
        self.assertEqual((verdict.classe, verdict.entites_question), ("accepte", ("Vandor",)))

    def test_entite_nommee_mais_jamais_cherchee(self):
        verdict = O.verifier_origine(Q_B1, "3 700 km", [cherche("rayon Zorax"), calcule("6100-2400")])
        self.assertEqual(verdict.codes, [])      # Zorax ET Vandor figurent dans les passages renvoyés
        verdict = O.verifier_origine("Quel est le rayon de Zorax en kilomètres ?", "2 400 km", [])
        self.assertEqual(verdict.codes, ["nombre_non_observe", "entite_inconnue"])


class Nombres(unittest.TestCase):
    def test_nombre_invente(self):
        verdict = O.verifier_origine(Q_VANDOR, "7 000 000 m", [cherche("rayon Vandor"), calcule("6100*1000")])
        self.assertEqual(verdict.codes, ["nombre_non_observe"])

    def test_operande_invente(self):
        verdict = O.verifier_origine(Q_VANDOR, "7 000 000 m", [cherche("rayon Vandor"), calcule("7000*1000")])
        self.assertEqual(verdict.codes, ["operande_non_source"])

    def test_constantes_autorisees_et_resultat_enchaine(self):
        obs = [cherche("rayon Zorax"), calcule("2400*2"), calcule("4800*1000")]
        verdict = O.verifier_origine("Quel est le diamètre de la planète Zorax en mètres ?", "4 800 000 m", obs)
        self.assertEqual(verdict.codes, [])

    def test_unite_incoherente_facteur_1000(self):
        verdict = O.verifier_origine("Quel est le rayon de Zorax en mètres ?", "2 400 m", [cherche("rayon Zorax")])
        self.assertEqual(verdict.codes, ["unite_incoherente"])

    def test_unite_absente_et_unite_voisine(self):
        obs = [cherche("rayon Vandor"), calcule("6100*1000")]
        self.assertEqual(O.verifier_origine(Q_VANDOR, "6 100 000", obs).codes, ["unite_absente"])
        self.assertIn("unite_absente", O.verifier_origine(Q_VANDOR, "6 100 km", obs).codes)
        self.assertEqual(O.verifier_origine(Q_VANDOR, "6 100 000 m²", obs).codes, ["unite_absente"])

    def test_negatifs_decimaux_et_milliers(self):
        obs = [cherche("océan Nimra profondeur"), cherche("océan Orla profondeur"), calcule("7.5-12")]
        q = "De combien de kilomètres l'océan de Nimra est-il plus profond que celui d'Orla ?"
        for reponse in ("-4,5 km", "4,5 km", "4.5 km"):
            self.assertEqual(O.verifier_origine(q, reponse, obs).codes, [], reponse)

    def test_un_nombre_correct_n_excuse_pas_un_nombre_invente(self):
        obs = [cherche("rayon Vandor"), cherche("rayon Zorax"), calcule("6100-2400")]
        verdict = O.verifier_origine(Q_B1, "3 700 km, soit 9 999 m", obs)
        self.assertEqual(verdict.codes, ["nombre_non_observe"])

    def test_nombres_accessoires_sans_unite_ignores(self):
        obs = [cherche("rayon Vandor"), cherche("rayon Zorax"), calcule("6100-2400")]
        self.assertEqual(O.verifier_origine(Q_B1, "Selon la source 2, en 3 étapes : 3 700 km", obs).codes, [])


class Abstention(unittest.TestCase):
    def test_abstention_honnete_non_rejetee(self):
        verdict = O.verifier_origine(Q_PLUTON, "Je ne trouve pas cette information.", [cherche("rayon Pluton")])
        self.assertEqual((verdict.classe, verdict.codes), ("abstention", []))
        self.assertEqual(verdict.entites_inconnues, ("Pluton",))
        self.assertEqual(verdict.drapeaux, ())

    def test_abstention_alors_que_les_passages_sont_la(self):
        verdict = O.verifier_origine(Q_VANDOR, "Les informations ne permettent pas de conclure.", [cherche("rayon Vandor")])
        self.assertEqual(verdict.classe, "abstention")
        self.assertEqual([d.code for d in verdict.drapeaux], ["abstention_a_examiner"])

    def test_reponse_mixte_suit_les_regles_d_origine(self):
        verdict = O.verifier_origine(Q_PLUTON, "Je ne trouve pas Pluton, mais Vandor fait 6 100 km.", [cherche("rayon Pluton")])
        self.assertEqual(verdict.classe, "rejet")

    def test_reponse_vide(self):
        self.assertEqual(O.verifier_origine(Q_VANDOR, "  ", []).codes, ["reponse_vide"])


class Tracabilite(unittest.TestCase):
    def test_chaque_valeur_est_rattachee_a_observation_titre_passage(self):
        obs = [cherche("rayon Vandor"), calcule("6100*1000")]
        verdict = O.verifier_origine(Q_VANDOR, "6 100 000 m", obs)
        operande = next(r for r in verdict.rattachements if r.role == "operande" and r.valeur == 6100)
        fait = next(s for s in operande.sources if s.type == "fait")
        self.assertEqual((fait.observation, fait.titre, fait.unite), ("O1", "Vandor", "km"))
        self.assertGreaterEqual(fait.passage, 1)
        annoncee = next(r for r in verdict.rattachements if r.role == "annoncee")
        self.assertEqual({s.type for s in annoncee.sources}, {"fait", "calcul"})     # 6 100 km = 6 100 000 m
        self.assertIn("O2", {s.observation for s in annoncee.sources if s.type == "calcul"})

    def test_le_verdict_est_immuable_et_scelle(self):
        verdict = O.verifier_origine(Q_PLUTON, "6 100 000 m", [cherche("rayon Pluton"), calcule("6100*1000")])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            verdict.anomalies = ()
        with self.assertRaises(AttributeError):
            verdict.anomalies.append(None)
        sceau = verdict.empreinte()
        self.assertEqual(sceau, O.verifier_origine(Q_PLUTON, "6 100 000 m", [cherche("rayon Pluton"), calcule("6100*1000")]).empreinte())

    def test_independance_du_module(self):
        source = (TOOLS / "agents_origine.py").read_text(encoding="utf-8")
        for interdit in ("agents_verification", "agents_evaluateur", "agents_taches"):
            self.assertNotIn(f"import {interdit}", source)
            self.assertNotIn(f"from {interdit}", source)


class Revision31(unittest.TestCase):
    """Révision v3.1 : dérivation de tête et entité par relation. Cas écrits à partir des traces réelles et de la
    spécification, jamais à partir des cas de test du jeu d'évaluation."""

    def verdict(self, question, reponse, *recherches):
        return O.verifier_origine(question, reponse, [cherche(r) for r in recherches])

    def test_derivations_admises_avec_drapeau_et_tracabilite(self):
        cas = [("Quel est le diamètre de Vandor en kilomètres ?", "12 200 km", "rayon Vandor"),                  # × 2
               ("Quel est le rayon de la lune Pim en kilomètres ?", "75 km", "lune Pim"),                       # ÷ 2
               ("Combien d'heures de plus dure un jour sur Vandor que sur Kelmis ?", "8 heures", "jour Vandor"),  # −
               ("Quelle est la masse totale des lunes Pim et Tor en tonnes ?", "11,5 tonnes", "lune Pim")]       # +
        for question, reponse, recherche in cas:
            observations = [cherche(recherche)] + ([cherche("jour Kelmis")] if "Kelmis" in question else [])
            verdict = O.verifier_origine(question, reponse, observations)
            self.assertEqual(verdict.classe, "accepte", (reponse, verdict.codes))
            self.assertEqual([d.code for d in verdict.drapeaux], ["calcul_de_tete"], reponse)
            derivees = [s for r in verdict.rattachements for s in r.sources if s.type == "derive"]
            self.assertTrue(derivees and all(s.operation and s.observation and s.titre and s.passage for s in derivees), reponse)

    def test_la_derivation_ne_vaut_que_pour_des_entites_demandees(self):
        # 300 km = 2 × 150 km (Pim) alors que la question porte sur Zorax
        verdict = self.verdict("Quel est le rayon de Zorax en kilomètres ?", "300 km", "rayon Zorax")
        self.assertEqual(verdict.classe, "rejet")
        self.assertIn("entite_non_demandee", verdict.codes)

    def test_operations_hors_liste_et_autre_unite_restent_rejetees(self):
        self.assertIn("nombre_non_observe", self.verdict("Quel est le rayon de Zorax en kilomètres ?", "7 200 km", "rayon Zorax").codes)  # × 3
        self.assertIn("unite_incoherente", self.verdict("Quel est le rayon de Zorax en kilomètres ?", "2 400 m", "rayon Zorax").codes)

    def test_la_derivation_ne_corrige_pas_le_sens_de_l_operation(self):
        # limite documentée : 300 km = 2 × 150 est dérivable, mais le rayon est 150 / 2 ; les règles ne le voient pas
        verdict = self.verdict("Quel est le rayon de la lune Pim en kilomètres ?", "300 km", "lune Pim")
        self.assertEqual(verdict.classe, "accepte")
        self.assertEqual([d.code for d in verdict.drapeaux], ["calcul_de_tete"])

    def test_entite_par_relation_exige_la_relation_dans_la_question_et_dans_le_passage(self):
        admis = self.verdict("Combien pèse la lune de Vandor en kilogrammes ?", "8 000 kg", "lune Vandor")
        self.assertEqual(admis.classe, "accepte")
        self.assertIn("entite_par_relation", [d.code for d in admis.drapeaux])
        # Pim est « la lune de Zorax » : sans « lune de Zorax » dans la question, Pim n'est pas admise
        refuse = self.verdict("Quel est le diamètre de Zorax en kilomètres ?", "150 km", "lune Pim", "rayon Zorax")
        self.assertIn("entite_non_demandee", refuse.codes)
        # même sujet, mais la lune d'une AUTRE planète que celle de la question
        autre = self.verdict("Combien pèse la lune de Zorax en kilogrammes ?", "8 000 kg", "lune Tor")
        self.assertEqual(autre.classe, "rejet")

    def test_double_lecture_et_derivations_multiples(self):
        # le même passage lu deux fois ne donne pas f − f = 0
        deux_fois = self.verdict("Quel est le rayon de Zorax en kilomètres ?", "0 km", "rayon Zorax", "rayon Zorax")
        self.assertEqual(deux_fois.classe, "rejet")
        # plusieurs dérivations possibles : le drapeau les liste toutes (ici 2 400 + 2 400 n'existe pas, ×2 oui)
        v = self.verdict("Quel est le diamètre de Zorax en kilomètres ?", "4 800 km", "rayon Zorax")
        self.assertIn("× 2", v.drapeaux[0].detail)

    def test_les_valeurs_lues_ou_calculees_n_ont_pas_de_drapeau_de_tete(self):
        verdict = self.verdict("Quel est le rayon de Vandor en kilomètres ?", "6 100 km", "rayon Vandor")
        self.assertEqual((verdict.classe, verdict.drapeaux), ("accepte", ()))


if __name__ == "__main__":
    unittest.main(verbosity=1)
