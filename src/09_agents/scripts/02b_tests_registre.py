"""
09_agents — leçon 02 : vérifications sans Ollama ni GPU

    .venv/bin/python src/09_agents/scripts/02b_tests_registre.py

Vérifie que l'extraction (modules `agents_*`) fait EXACTEMENT ce que faisait la leçon 01, puis les
propriétés propres au registre. Aucun appel au modèle : faux modèle et observations enregistrées.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_boucle  # noqa: E402
import agents_rejeu as rejeu  # noqa: E402
import harnais  # noqa: E402
from agents_calcul import calculer  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402
from agents_protocole import lire_action  # noqa: E402
from agents_recherche import creer_chercheur, normaliser  # noqa: E402
from agents_registre import (Outil, construire_consigne, creer_registre, fonctions,  # noqa: E402
                             verifier_registre)

TEXTES = ["", "pas de json", "{", "[1, 2]", '{"reponse": "Mercure"}', '{"reponse": 391}',
          '{"outil": "chercher", "argument": "Mercure"}', '{"outil": "chercher"}', '{"autre": 1}',
          'blabla {"outil": "calculer", "argument": 17} suite', '{"reponse": "a", "outil": "b", "argument": "c"}',
          '{"outil": null, "argument": null}']
EXPRESSIONS = ["17*23", "2 ** 10", "-3 + 5", "1 / 4", "2,5*2", "1/0", "abc", "__import__('os')", "2 +", "(1+2)*3"]


class TestEquivalenceAvecLecon01(unittest.TestCase):
    def test_consigne_identique_caractere_pour_caractere(self):
        registre = rejeu.registre_lecon_01(lambda q: "")
        self.assertEqual(rejeu.consigne_du_registre(registre), rejeu.consigne_lecon_01())

    def test_lire_action_identique(self):
        for texte in TEXTES:
            with self.subTest(texte=texte):
                self.assertEqual(lire_action(texte), harnais.lire_action(texte))

    def test_calculer_identique(self):
        for expression in EXPRESSIONS:
            with self.subTest(expression=expression):
                try:
                    attendu = ("ok", harnais.calculer(expression))
                except Exception as e:
                    attendu = ("erreur", type(e), str(e))
                try:
                    obtenu = ("ok", calculer(expression))
                except Exception as e:
                    obtenu = ("erreur", type(e), str(e))
                self.assertEqual(obtenu, attendu)

    def test_quatre_dialogues_rejoues_identiques(self):
        registre = rejeu.registre_lecon_01(lambda q: "")
        consigne = rejeu.consigne_du_registre(registre)
        cas_enregistres = rejeu.trace_lecon_01()
        self.assertEqual(len(cas_enregistres), 4)
        for cas in cas_enregistres:
            with self.subTest(question=cas["question"]):
                ancien, faux_ancien = rejeu.rejouer_ancienne(cas, rejeu.consigne_lecon_01(), list(registre))
                nouveau, faux_nouveau = rejeu.rejouer_nouvelle(cas, consigne, list(registre))
                self.assertEqual(nouveau, ancien)                        # réponse, trace, arrêt
                self.assertEqual(faux_nouveau.vus, faux_ancien.vus)      # mêmes conversations envoyées
                self.assertEqual(nouveau[0], cas["reponse"])
                self.assertEqual(nouveau[1], cas["trace"])
                self.assertEqual(nouveau[2], cas["arret"])

    def test_cas_limites_de_la_boucle_identiques(self):
        sorties = ["texte libre", '{"outil": "inconnu", "argument": "x"}', '{"outil": "panne", "argument": "x"}',
                   '{"outil": "calculer", "argument": "1/0"}', '{"outil": "calculer", "argument": "1+1"}'] * 2

        def panne(_):
            raise RuntimeError("hors service")
        outils = {"calculer": calculer, "panne": panne}
        faux_ancien, faux_nouveau = ModeleScripte(sorties), ModeleScripte(sorties)
        from unittest import mock
        with mock.patch.object(harnais, "appeler_modele",
                               lambda messages, modele, dernier=False, longueur=200: faux_ancien(messages, dernier)):
            ancien = harnais.boucle("q", "c", outils, "faux", max_pas=6)
        nouveau = agents_boucle.boucle("q", "c", outils, faux_nouveau, max_pas=6)
        self.assertEqual(nouveau, ancien)
        self.assertEqual(nouveau[2], "limite de pas")
        observations = [e["observation"] for e in nouveau[1]]
        self.assertTrue(any("Outil inconnu" in o for o in observations))
        self.assertTrue(any("L'outil a échoué" in o for o in observations))
        self.assertTrue(any("Erreur de format" in o for o in observations))


class TestRegistre(unittest.TestCase):
    def outil(self, nom="a", **champs):
        base = dict(nom=nom, description="fait a.", exemple="x", fonction=lambda s: s)
        base.update(champs)
        return Outil(**base)

    def test_ordre_conserve_et_fonctions(self):
        registre = creer_registre(self.outil("b"), self.outil("a"))
        self.assertEqual(list(registre), ["b", "a"])
        self.assertEqual(list(fonctions(registre)), ["b", "a"])

    def test_doublon_refuse(self):
        with self.assertRaises(ValueError):
            creer_registre(self.outil("a"), self.outil("a"))

    def test_nom_invalide_refuse(self):
        for nom in ("", "deux mots", "a-b", "1a"):
            with self.subTest(nom=nom), self.assertRaises(ValueError):
                creer_registre(self.outil(nom))

    def test_verifier_detecte_les_incoherences(self):
        registre = {"a": self.outil("a", description=" "), "b": self.outil("b", exemple=""),
                    "c": self.outil("c", fonction=None), "d": self.outil("z")}
        problemes = " | ".join(verifier_registre(registre))
        for attendu in ("a : description vide", "b : exemple vide", "c : fonction non appelable", "d : clé différente"):
            self.assertIn(attendu, problemes)
        self.assertEqual(verifier_registre(creer_registre(self.outil("a"))), [])

    def test_registre_vide_refuse_pour_la_consigne(self):
        with self.assertRaises(ValueError):
            construire_consigne({}, "", "")

    def test_outil_ajoute_sans_toucher_la_boucle(self):
        # Un outil fictif : il s'annonce dans la consigne ET s'exécute, boucle inchangée.
        vus = []

        def localiser_chat(argument):
            vus.append(argument)
            return "Le chat dort dans la cuisine."
        registre = rejeu.registre_lecon_01(lambda q: "")
        avec_chat = dict(registre)
        avec_chat["localiser_chat"] = Outil("localiser_chat", "dit où dort un animal.", "le chat", localiser_chat)
        consigne = rejeu.consigne_du_registre(avec_chat)
        self.assertIn('{"outil": "localiser_chat", "argument": "le chat"}', consigne)
        self.assertIn("- localiser_chat : dit où dort un animal.", consigne)
        modele = ModeleScripte(['{"outil": "localiser_chat", "argument": "le chat"}',
                                '{"reponse": "dans la cuisine"}'])
        reponse, trace, arret = agents_boucle.boucle("Où dort le chat ?", consigne, fonctions(avec_chat), modele)
        self.assertEqual((reponse, arret, vus), ("dans la cuisine", "réponse", ["le chat"]))
        self.assertEqual(trace[0]["observation"], "Le chat dort dans la cuisine.")
        self.assertIn("localiser_chat", modele.vus[0][0]["content"])


class TestChercheur(unittest.TestCase):
    def test_format_et_ordre(self):
        passages = [{"titre": "A", "texte": "x" * 500}, {"titre": "B", "texte": "chat"}, {"titre": "C", "texte": "chien"}]
        vecteurs = normaliser(np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32))
        chercher = creer_chercheur(passages, vecteurs, encoder=lambda requete: [0, 3], k=2)
        lignes = chercher("n'importe quoi").split("\n")
        self.assertEqual(lignes, ["[1] B : chat", "[2] C : chien"])

    def test_texte_tronque_a_400(self):
        passages = [{"titre": "A", "texte": "x" * 500}]
        chercher = creer_chercheur(passages, normaliser(np.array([[1.0, 0.0]], dtype=np.float32)),
                                   encoder=lambda r: [1, 0])
        self.assertEqual(chercher("q"), "[1] A : " + "x" * 400)


class TestFauxModele(unittest.TestCase):
    def test_epuise_leve_une_erreur_claire(self):
        faux = ModeleScripte(["a"])
        faux([{"role": "user", "content": "x"}])
        with self.assertRaises(RuntimeError):
            faux([])

    def test_garde_une_copie_des_messages(self):
        faux = ModeleScripte(["a"])
        messages = [{"role": "user", "content": "x"}]
        faux(messages)
        messages[0]["content"] = "modifié"
        self.assertEqual(faux.vus[0][0]["content"], "x")


if __name__ == "__main__":
    unittest.main(verbosity=1)
