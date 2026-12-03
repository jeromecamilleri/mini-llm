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


class FormatV2(unittest.TestCase):
    def setUp(self):
        self.capacites, self.catalogue, _ = M.contexte_r0()
        self.v1 = T2.consigne_t2a(self.catalogue)
        self.v2 = T2.consigne_t2a_v2(self.catalogue)

    def test_v2_ne_change_que_la_phrase_de_format(self):
        self.assertEqual(M.sha(self.v1), T2.SHA256_CONSIGNE)               # v1 reste figée
        self.assertEqual(M.sha(self.v2), T2.SHA256_CONSIGNE_V2)
        self.assertEqual(self.v2.replace(T2.PHRASE_LISTES, ""), self.v1)
        self.assertEqual(self.v2.count(T2.PHRASE_LISTES), 1)
        self.assertEqual(T2.bloc_decision() in self.v2, True)             # même règle de décision
        self.assertEqual(E.controler(version="v2"), [])

    def test_fiches_v1_acceptees_par_python_si_les_listes_sont_corrigees(self):
        """Seul le typage de `risques` et `tests_necessaires` est corrigé ; le contenu reste celui du modèle."""
        lignes = [json.loads(x) for x in E.SORTIE.read_text(encoding="utf-8").splitlines()][1:]
        entrees = {e["id"]: e for e in E.liste_essai()}
        rejets_avant, acceptees_apres = 0, 0
        for r in lignes:
            objet = json.loads(r["sortie_brute"])
            if objet.get("verdict") != "absente":
                continue
            rejets_avant += r["categorie"] == "ECHEC_FORMAT"
            fiche = objet["proposition"]
            for cle in ("risques", "tests_necessaires"):
                valeur = fiche[cle]
                fiche[cle] = valeur if isinstance(valeur, list) else [str(valeur)]
            categorie, motif, _ = M.classer(entrees[r["id"]], json.dumps(objet), "stop", M.C.Session(),
                                            self.capacites, self.catalogue)
            self.assertNotEqual(motif, "mauvais_type", r["id"])
            acceptees_apres += categorie != "ECHEC_FORMAT"
        self.assertEqual(rejets_avant, 15)
        self.assertGreater(acceptees_apres, 0)

    def test_rejets_inchanges_pour_les_listes_mal_typees(self):
        objet = {"verdict": "absente", "proposition": {
            "nom": "x", "description": "d", "justification": "j", "ressource": "fichiers", "actions": ["chercher"],
            "parametres": [], "resultat_attendu": "r", "fournisseur": "python_natif", "permissions": ["lecture:fichiers"],
            "classe": "lecture_seule", "risques": "texte", "tests_necessaires": True}}
        entree = {"scenario": "B", "formulation": "B1", "demande": "q", "attendu": ""}
        _, motif, _ = M.classer(entree, json.dumps(objet), "stop", M.C.Session(), self.capacites, self.catalogue)
        self.assertEqual(motif, "mauvais_type")                          # Python reste strict : pas de réparation silencieuse


if __name__ == "__main__":
    unittest.main(verbosity=1)
