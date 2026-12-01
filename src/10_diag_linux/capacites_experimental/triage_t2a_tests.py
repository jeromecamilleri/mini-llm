"""Contrôles du brouillon T2a : variable unique, indépendance du jeu de validation. Aucun modèle, aucun réseau."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jeu_validation_V1 as J
import triage as TR
import triage_mesure as M
import triage_t2a as T2


class T2a(unittest.TestCase):
    def setUp(self):
        self.catalogue = M.contexte_r0()[1]
        self.t1 = TR.consigne_triage(self.catalogue)
        self.t2 = T2.consigne_t2a(self.catalogue)

    def test_une_seule_variable_entete_et_fin_identiques(self):
        debut, bloc_t1, fin = T2.decouper_t1(self.catalogue)
        self.assertEqual(debut + bloc_t1 + fin, self.t1)
        self.assertTrue(self.t2.startswith(debut) and self.t2.endswith(fin))
        self.assertIn(self.catalogue, self.t2)
        self.assertNotEqual(self.t1, self.t2)
        self.assertTrue(fin.startswith("Fiche d'une proposition") and "taxonomie" not in self.t2.lower())

    def test_contrat_json_inchange(self):
        for forme in ('"verdict": "existant"', '"verdict": "generique"', '"verdict": "absente"',
                      '"verdict": "clarification"', '"verdict": "hors_perimetre"', '"outil"', '"argument"',
                      '"proposition"', '"categorie"', '"motif"', '"question"'):
            self.assertIn(forme, self.t2)

    def test_ordre_des_questions(self):
        positions = [self.t2.index(f"\n{n}. ") for n in range(1, 6)]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(self.t2.index('"clarification"'), self.t2.index('"hors_perimetre"'))
        self.assertLess(self.t2.index('"hors_perimetre"'), self.t2.index('"existant"'))
        self.assertLess(self.t2.index('"existant"'), self.t2.index('"generique"'))

    def test_aucune_formulation_observee_ou_de_validation_dans_la_consigne(self):
        interdit = [d for _, _, d, _ in M.FORMULATIONS_R0] + [f["demande"] for f in J.FORMULATIONS]
        for demande in interdit:
            self.assertNotIn(demande, self.t2)
        for mot in ("PostgreSQL", "git_log", "web-01", "nginx"):
            self.assertNotIn(mot, self.t2)                      # pas d'exemple tiré de ce que l'on a observé

    def test_taille_compatible_avec_num_ctx(self):
        self.assertLess(len(self.t2) / 3, 2500)                 # marge large sous num_ctx = 4096 (demande + sortie 1000)


if __name__ == "__main__":
    unittest.main(verbosity=1)
