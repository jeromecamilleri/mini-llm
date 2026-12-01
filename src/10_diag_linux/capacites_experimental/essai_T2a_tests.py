"""Essai fonctionnel T2a : contrôles avec un FAUX modèle. Aucun appel Ollama (le réseau est bloqué dans les tests)."""

import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import essai_T2a as E
import triage as TR
import triage_mesure as M
import triage_t2a as T2


class Essai(unittest.TestCase):
    def setUp(self):
        def interdit(*a, **k):
            raise AssertionError("accès réseau interdit")
        self._connect, socket.socket.connect = socket.socket.connect, interdit

    def tearDown(self):
        socket.socket.connect = self._connect

    def test_statique_30_entrees_et_consigne_figee(self):
        liste = E.liste_essai()
        self.assertEqual(len(liste), 30)
        self.assertEqual(E.controler(liste), [])
        self.assertEqual({e["graine"] for e in liste}, {1, 2, 3})

    def test_t1_inchangee_et_distincte(self):
        _, catalogue, consigne_t1 = M.contexte_r0()
        self.assertEqual(consigne_t1, TR.consigne_triage(catalogue))
        self.assertNotEqual(consigne_t1, T2.consigne_t2a(catalogue))

    def test_faux_modele_ecrit_jsonl_hashes_et_consigne_t2a(self):
        corps_vus = []

        def faux(corps):
            corps_vus.append(corps)
            return {"message": {"content": json.dumps({"verdict": "existant", "outil": "ps", "argument": "memoire"})},
                    "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1}

        with tempfile.TemporaryDirectory() as d:
            sortie = Path(d) / "essai.jsonl"
            M.executer(E.liste_essai(), faux, sortie, {}, False, fabrique_consigne=T2.consigne_t2a, version=T2.VERSION)
            lignes = [json.loads(x) for x in sortie.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(corps_vus), 30)
        self.assertEqual(lignes[0]["triage_version"], "T2a-v1")
        self.assertEqual(lignes[0]["consigne_sha256"], T2.SHA256_CONSIGNE)
        self.assertEqual(lignes[0]["executions"], 30)
        self.assertEqual(sum(l["type"] == "execution" for l in lignes), 30)
        self.assertIn("DANS CET ORDRE", corps_vus[0]["messages"][0]["content"])
        self.assertTrue(all(c["options"]["temperature"] == 0.7 for c in corps_vus))

    def test_sortie_distincte_de_t1(self):
        self.assertNotEqual(E.SORTIE, M.SORTIE)


if __name__ == "__main__":
    unittest.main(verbosity=1)
