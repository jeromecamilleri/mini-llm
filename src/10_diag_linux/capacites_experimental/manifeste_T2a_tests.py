"""Contrôles du manifeste T2a. Aucun modèle, aucun réseau."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jeu_validation_V1 as J
import manifeste_T2a as MF
import triage_mesure as M


class Manifeste(unittest.TestCase):
    def test_comptes_exacts(self):
        m = MF.manifeste()
        self.assertEqual((m["formulations_V1"], m["ambiguës_descriptives"], m["comptées_dans_les_seuils"]), (92, 20, 72))
        self.assertEqual((m["appels_V1"], m["appels_V1_seuils"], m["appels_V1_descriptifs"]), (552, 432, 120))
        self.assertEqual((m["appels_essai_fonctionnel"], m["appels_total"]), (30, 582))

    def test_trois_graines_distinctes(self):
        graines = [g for g, _ in MF.REPETITIONS_V1]
        self.assertEqual(len(graines), 3)
        self.assertEqual(len(set(graines)), 3)

    def test_essai_fonctionnel_choisi_dans_le_developpement_et_hors_v1(self):
        ids = [i for i, _ in MF.ESSAI_FONCTIONNEL]
        dev = {fid: d for fid, _, d, _ in M.FORMULATIONS_R0}
        self.assertEqual(len(ids), 10)
        self.assertEqual(len(set(ids)), 10)
        self.assertTrue(set(ids) <= set(dev))
        v1 = {f["demande"] for f in J.FORMULATIONS}
        self.assertFalse(v1 & {dev[i] for i in ids})

    def test_v1_toujours_gele(self):
        self.assertEqual(J.empreinte(), J.SHA256_GEL)


if __name__ == "__main__":
    unittest.main(verbosity=1)
