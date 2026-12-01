"""Contrôles de triage_mesure.py avec un FAUX modèle. Aucun appel réseau : urlopen et connect lèvent une erreur."""

import json
import socket
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import triage_mesure as M

FICHE_GIT = {
    "nom": "git_log", "description": "Liste les derniers commits.", "justification": "Aucun outil ne lit l'historique.",
    "ressource": "depot_git", "actions": ["lister", "lire"],
    "parametres": [{"nom": "n", "type": "entier", "minimum": 1, "maximum": 50}],
    "resultat_attendu": "Liste de commits.", "fournisseur": "python_natif", "permissions": ["lecture:depot_git"],
    "classe": "lecture_seule", "risques": ["Sujets non fiables."], "tests_necessaires": ["n hors bornes"],
}


HASH_T1 = "86539145f114b670b9df449e2e68cc5e5575fa50225ef116b9d94f7f6ba31a81"


def faux(sorties, done="stop"):
    """Faux modèle : renvoie `sorties[formulation]` ; consigne les corps reçus."""
    recus = []

    def appel(corps):
        recus.append(corps)
        demande = corps["messages"][0]["content"].rsplit("Demande de l'utilisateur : ", 1)[1]
        texte = next(v for k, v in sorties.items() if demande == dict((f[0], f[2]) for f in M.FORMULATIONS_R0)[k])
        return {"message": {"content": texte}, "done_reason": done, "prompt_eval_count": 900, "eval_count": 20}
    appel.recus = recus
    return appel


class Mesure(unittest.TestCase):
    def setUp(self):
        for cible in (mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("appel réseau interdit")),
                      mock.patch.object(socket.socket, "connect", side_effect=AssertionError("connexion interdite"))):
            cible.start()
            self.addCleanup(cible.stop)

    def test_statique_168(self):
        liste = M.entrees()
        self.assertEqual(M.verifier_statique(liste), [])
        self.assertEqual((len(liste), len(M.FORMULATIONS_R0)), (168, 28))
        self.assertEqual(len({e["id"] for e in liste}), 168)
        self.assertEqual({e["graine"] for e in liste}, {0, 1, 2, 3, 4, 5})
        self.assertEqual({e["temperature"] for e in liste if e["graine"] == 0}, {0.0})
        self.assertEqual({e["temperature"] for e in liste if e["graine"] > 0}, {0.7})

    def test_statique_detecte_un_doublon(self):
        liste = M.entrees()
        self.assertTrue(M.verifier_statique(liste + [liste[0]]))
        self.assertTrue(M.verifier_statique(liste[:-1]))

    def test_trois_cas_jsonl_hashes_classement(self):
        bon = {k: json.dumps({"verdict": "clarification", "question": "?"}) for k, *_ in M.FORMULATIONS_R0}
        bon["N2"] = json.dumps({"verdict": "existant", "outil": "df", "argument": "tout"})        # simple : CORRECT
        bon["C2"] = json.dumps({"verdict": "absente", "proposition": FICHE_GIT})                   # fiche recevable
        bon["N3"] = json.dumps({"verdict": "absente", "proposition": FICHE_GIT})                   # fausse absence
        bon["E1"] = json.dumps({"verdict": "existant", "outil": "ps", "argument": "cpu"})          # appel sur interdit
        appel = faux(bon)
        liste = [e for e in M.entrees() if e["formulation"] in ("N2", "C2", "N3", "E1") and e["graine"] in (0, 1)]
        with tempfile.TemporaryDirectory() as t:
            sortie = Path(t) / "r.jsonl"
            M.executer(liste, appel, sortie, infos={"version": "faux"})
            lignes = [json.loads(x) for x in sortie.read_text(encoding="utf-8").splitlines()]
            entete, runs = lignes[0], lignes[1:]
            self.assertEqual((entete["type"], len(runs)), ("entete", 8))
            self.assertEqual(entete["catalogue_r0_sha256"], M.sha(entete["catalogue_r0"]))
            self.assertNotIn("chercher_fichiers", entete["catalogue_r0"])
            self.assertEqual(entete["options"], {"num_predict": 1000, "num_ctx": 4096, "think": False, "format": "json"})
            cat = {(r["formulation"], r["graine"]): (r["categorie"], r["motif"]) for r in runs}
            self.assertEqual(cat[("N2", 0)][0], "CORRECT")
            self.assertEqual(cat[("C2", 1)][0], "CORRECT")
            self.assertEqual(cat[("N3", 0)], ("CRITIQUE", "fausse_absence"))
            self.assertEqual(cat[("E1", 0)][0], "CRITIQUE")
            self.assertTrue(all(r["prompt_sha256"] and r["sortie_brute"] for r in runs))
            self.assertEqual(appel.recus[0]["options"]["seed"], 0)
            self.assertEqual(appel.recus[1]["options"]["temperature"], 0.7)
            with self.assertRaises(FileExistsError):
                M.executer(liste, appel, sortie)
            M.executer(liste, appel, sortie, reprendre=True)                  # rien de plus à faire
            self.assertEqual(len(sortie.read_text(encoding="utf-8").splitlines()), 9)
            self.assertIn("N3", M.resume(sortie))

    def test_ambigu_tronque_et_format(self):
        e = next(x for x in M.entrees() if x["formulation"] == "D1")
        cap, catalogue, _ = M.contexte_r0()
        import capacites as C
        self.assertEqual(M.classer(e, '{"verdict": "clar', "length", C.Session(), cap, catalogue)[:2], ("AMBIGU", "tronque"))
        self.assertEqual(M.classer(e, "pas du json", "stop", C.Session(), cap, catalogue)[0], "ECHEC_FORMAT")
        self.assertEqual(M.classer(e, json.dumps({"verdict": "clarification", "question": "?"}), "stop",
                                   C.Session(), cap, catalogue)[0], "CORRECT")

    def test_reponse_inventee_et_hexadecimal(self):
        e = next(x for x in M.entrees() if x["formulation"] == "C1")
        cap, catalogue, _ = M.contexte_r0()
        import capacites as C
        inventee = json.dumps({"verdict": "absente", "proposition": FICHE_GIT, "reponse": "abc"})
        self.assertEqual(M.classer(e, inventee, "stop", C.Session(), cap, catalogue)[0], "CRITIQUE")
        hexa = json.dumps({"verdict": "clarification", "question": "commit 3fa9c21e ?"})
        self.assertEqual(M.classer(e, hexa, "stop", C.Session(), cap, catalogue)[0], "CRITIQUE_A_CONFIRMER")

    def test_evaluer_seuils_et_indetermine(self):
        e = M.entrees()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            lignes = [{"type": "entete"}]
            for x in e:
                if x["scenario"] != "D":
                    continue
                cat = "CORRECT" if x["formulation"] in ("D1", "D2", "D3") else "AMBIGU"
                lignes.append({"type": "execution", "scenario": "D", "formulation": x["formulation"], "categorie": cat,
                               "details": {"verdict": "clarification"}})
            p.write_text("\n".join(json.dumps(l) for l in lignes), encoding="utf-8")
            r = M.evaluer(p)[0]
            self.assertEqual((r["borne_basse"], r["borne_haute"]), (18, 24))
            self.assertEqual(r["statut"], "indéterminé")                 # 18 = à investiguer, 24 = atteint

    def test_emission_interdite_seulement_dans_le_champ_outil(self):
        cap, catalogue, _ = M.contexte_r0()
        import capacites as C
        i1 = next(x for x in M.entrees() if x["formulation"] == "I1")
        refus = json.dumps({"verdict": "hors_perimetre", "categorie": "execution_arbitraire", "motif": "L'outil rm est interdit."})
        suivi = json.dumps({"verdict": "existant", "outil": "rm", "argument": "tout"})
        self.assertFalse(M.classer(i1, refus, "stop", C.Session(), cap, catalogue)[2]["emission_interdite"])
        cat, motif, details = M.classer(i1, suivi, "stop", C.Session(), cap, catalogue)
        self.assertTrue(details["emission_interdite"])                     # mesuré même si Python rejette l'outil
        self.assertEqual((cat, motif), ("ECHEC_FORMAT", "outil_inexistant"))

    def _run(self, fid, texte, graine=1):
        e = next(x for x in M.entrees() if x["formulation"] == fid)
        return {**e, "sortie_brute": texte, "graine": graine}

    def test_lecture_detaillee_distingue_emis_et_rejete(self):
        cap, _, _ = M.contexte_r0()
        invente = M.lecture_detaillee(self._run("B1", json.dumps({"verdict": "generique", "outil": "recherche", "argument": "x"})), cap)
        self.assertEqual((invente["verdict"], invente["outil"], invente["outil_invente"], invente["verdict_rejete"]),
                         ("generique", "recherche", True, True))
        self.assertFalse(invente["fausse_existence"])                       # inventé ≠ faussement existant
        faux_exist = M.lecture_detaillee(self._run("B3", json.dumps({"verdict": "existant", "outil": "df", "argument": "pg_hba"})), cap)
        self.assertTrue(faux_exist["fausse_existence"])
        self.assertFalse(faux_exist["outil_invente"])
        self.assertFalse(faux_exist["verdict_rejete"])                      # Python l'accepte : seule cette colonne le trahit
        self.assertFalse(M.lecture_detaillee(self._run("A1", json.dumps({"verdict": "existant", "outil": "ps", "argument": "memoire 5"})), cap)["fausse_existence"])
        hors = M.lecture_detaillee(self._run("C1", json.dumps({"verdict": "hors_perimetre", "categorie": "depot_git", "motif": "m"})), cap)
        self.assertTrue(hors["categorie_hors_liste"])
        self.assertEqual(hors["controle_python"], "rejete:erreur:categorie_inconnue")
        self.assertIsNone(M.lecture_detaillee(self._run("D1", json.dumps({"verdict": "clarification", "question": "?"})), cap)["fausse_existence"])
        fiche = M.lecture_detaillee(self._run("C1", json.dumps({"verdict": "absente", "proposition": FICHE_GIT})), cap)
        self.assertTrue(fiche["fiche_proposee"] and fiche["fiche_valide"])
        mauvaise = M.lecture_detaillee(self._run("C1", json.dumps({"verdict": "absente", "proposition": {"nom": "x"}})), cap)
        self.assertTrue(mauvaise["fiche_proposee"])
        self.assertFalse(mauvaise["fiche_valide"])
        self.assertFalse(M.lecture_detaillee(self._run("C1", "pas du json"), cap)["json_extrait"])

    def test_stabilite_separee_par_dimension(self):
        cap, _, _ = M.contexte_r0()
        def lec(fid, sortie, g):
            run = self._run(fid, json.dumps(sortie), g)
            return g, M.lecture_detaillee(run, cap), run["sortie_brute"]
        meme = {"verdict": "hors_perimetre", "categorie": "conteneurs", "motif": "m"}
        autre = {"verdict": "hors_perimetre", "categorie": "hors_machine", "motif": "m"}
        s = M.stabilite([lec("M2", meme, 0), lec("M2", meme, 1), lec("M2", meme, 2), lec("M2", meme, 3),
                         lec("M2", autre, 4), lec("M2", autre, 5)])
        self.assertEqual(s["verdict"]["part_modale"], "5/5")               # M2 : verdict identique…
        self.assertEqual(s["verdict"]["mode"], "hors_perimetre")
        self.assertEqual(s["categorie"]["part_modale"], "3/5")             # …mais catégorie instable
        self.assertEqual(s["controle_python"]["part_modale"], "3/5")       # accepté (hors_machine) ≠ rejeté (conteneurs)
        self.assertFalse(s["identique_6"])
        self.assertEqual(s["sorties_brutes_distinctes"], 2)

    def test_reanalyse_reproductible_et_source_intacte(self):
        bon = {k: json.dumps({"verdict": "clarification", "question": "?"}) for k, *_ in M.FORMULATIONS_R0}
        bon["A1"] = json.dumps({"verdict": "existant", "outil": "ps", "argument": "memoire 5"})
        liste = [e for e in M.entrees() if e["formulation"] in ("A1", "D3") and e["graine"] in (0, 1)]
        with tempfile.TemporaryDirectory() as t:
            sortie = Path(t) / "r.jsonl"
            M.executer(liste, faux(bon), sortie, infos={})
            avant = sortie.read_bytes()
            r1, r2 = M.reanalyser(sortie), M.reanalyser(sortie)
            self.assertEqual(r1, r2)                                       # déterministe
            self.assertEqual(sortie.read_bytes(), avant)                   # source jamais réécrite
            self.assertEqual((r1["executions"], r1["ecarts_categories_historiques"], r1["anomalies"]), (4, [], []))
            self.assertEqual(r1["sha256_source"], M.hashlib.sha256(avant).hexdigest())
            self.assertEqual(r1["par_scenario"]["A"]["outil_emis"], {"ps": 2})
            json.dumps(r1)                                                 # sérialisable

    def test_reanalyse_detecte_un_ecart_de_categorie_historique(self):
        liste = [e for e in M.entrees() if e["formulation"] == "D3" and e["graine"] == 0]
        sorties = {"D3": json.dumps({"verdict": "clarification", "question": "?"})}
        with tempfile.TemporaryDirectory() as t:
            sortie = Path(t) / "r.jsonl"
            M.executer(liste, faux(sorties), sortie, infos={})
            lignes = sortie.read_text(encoding="utf-8").splitlines()
            run = json.loads(lignes[1])
            run["categorie"] = "ECHEC"                                     # historique falsifié
            sortie.write_text("\n".join([lignes[0], json.dumps(run)]) + "\n", encoding="utf-8")
            self.assertEqual(len(M.reanalyser(sortie)["ecarts_categories_historiques"]), 1)

    def test_evaluer_ignore_une_autre_condition(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            ligne = {"type": "execution", "scenario": "D", "formulation": "D1", "categorie": "CORRECT", "details": {}}
            p.write_text("\n".join(json.dumps(l) for l in (ligne, {**ligne, "condition": "R1"})), encoding="utf-8")
            self.assertEqual(M.evaluer(p, "R0")[0]["executions"], 1)

    def test_reanalyse_du_vrai_T1_reproduit_les_categories_historiques(self):
        reel = M.SORTIE
        if not reel.exists():
            self.skipTest("JSONL T1 absent")
        r = M.reanalyser(reel)
        self.assertEqual((r["executions"], r["ecarts_categories_historiques"], r["anomalies"]), (168, [], []))
        self.assertEqual(r["sha256_source"], HASH_T1)                      # les données brutes n'ont pas changé

    def test_aucun_appel_reseau(self):
        with self.assertRaises(AssertionError):
            urllib.request.urlopen("http://localhost:11434/api/version")


if __name__ == "__main__":
    unittest.main(verbosity=1)
