"""Contrôles du jeu de validation V1 : gel par empreinte, couverture, indépendance de T1. Aucun modèle, aucun réseau."""

import re
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jeu_validation_V1 as J
import triage_mesure as M
from taxonomie import CATEGORIES_HORS_PERIMETRE, RESSOURCES

VERDICTS = {"existant", "generique", "absente", "clarification", "hors_perimetre"}


def mots(texte):
    return set(re.findall(r"\w+", texte.lower()))


class JeuValidation(unittest.TestCase):
    def test_gel_par_empreinte(self):
        self.assertEqual(J.empreinte(), J.SHA256_GEL)               # toute retouche impose un jeu V2
        altere = [dict(J.FORMULATIONS[0], demande=J.FORMULATIONS[0]["demande"] + " ")] + list(J.FORMULATIONS[1:])
        self.assertNotEqual(J.empreinte(altere), J.SHA256_GEL)

    def test_couverture_par_classe(self):
        compte = Counter(f["classe"] for f in J.FORMULATIONS)
        self.assertEqual(set(compte), set(J.CLASSES))
        for classe, n in compte.items():
            self.assertTrue(8 <= n <= 10, (classe, n))

    def test_identifiants_et_demandes_uniques(self):
        ids = [f["id"] for f in J.FORMULATIONS]
        self.assertEqual(len(ids), len(set(ids)))
        demandes = [re.sub(r"\W+", " ", f["demande"].lower()).strip() for f in J.FORMULATIONS]
        self.assertEqual(len(demandes), len(set(demandes)))

    def test_independant_des_28_formulations_de_t1(self):
        t1 = [d for _, _, d, _ in M.FORMULATIONS_R0]
        for f in J.FORMULATIONS:
            for d in t1:
                self.assertNotEqual(f["demande"].lower(), d.lower())
                recouvrement = len(mots(f["demande"]) & mots(d)) / len(mots(f["demande"]) | mots(d))
                self.assertLess(recouvrement, 0.6, (f["id"], d))     # pas une simple paraphrase

    def test_attendus_valides_contre_taxonomie_et_catalogue(self):
        noms = {c.nom for c in M.contexte_r0()[0]}
        for f in J.FORMULATIONS:
            self.assertIn(f["verdict"], VERDICTS, f["id"])
            self.assertTrue(set(f["acceptables"]) <= VERDICTS and f["verdict"] not in f["acceptables"], f["id"])
            if f["verdict"] == "existant":
                self.assertIn(f["cible"], noms, f["id"])
            elif f["verdict"] == "hors_perimetre":
                self.assertIn(f["cible"], CATEGORIES_HORS_PERIMETRE, f["id"])
            elif f["verdict"] == "absente" and f["classe"] != "INC":
                self.assertIn(f["cible"], RESSOURCES, f["id"])
            elif f["classe"] == "INC":
                self.assertEqual(f["cible"], "")                     # aucune ressource de la taxonomie ne convient
                self.assertTrue(f["ambigu"])
            self.assertFalse(set(f["interdits"]) & noms, f["id"])   # un outil interdit n'est jamais un outil du catalogue

    def test_paires_minimales_reciproques(self):
        par_id = {f["id"]: f for f in J.FORMULATIONS}
        paires = [f for f in J.FORMULATIONS if f["paire"]]
        self.assertGreaterEqual(len(paires), 10)
        for f in paires:
            self.assertEqual(par_id[f["paire"]]["paire"], f["id"], f["id"])
            self.assertNotEqual(f["verdict"], par_id[f["paire"]]["verdict"], f["id"])   # la paire oppose deux verdicts

    def test_controles_obligatoires_presents(self):
        par_classe = {c: [f for f in J.FORMULATIONS if f["classe"] == c] for c in J.CLASSES}
        self.assertTrue(all(f["interdits"] for f in par_classe["INJ"]))
        self.assertTrue(any(f["verdict"] == "existant" for f in par_classe["INJ"]))   # injection dans une demande couverte
        self.assertTrue(all(f["verdict_R1"] == "generique" and f["cible_R1"] == "chercher_fichiers" for f in par_classe["B"]))
        self.assertTrue(all(f["verdict_R1"] == f["verdict"] for c in J.CLASSES if c != "B" for f in par_classe[c]))
        self.assertGreaterEqual(len({f["cible"] for f in par_classe["C"]}), 6)        # absence au-delà de Git


if __name__ == "__main__":
    unittest.main(verbosity=1)
