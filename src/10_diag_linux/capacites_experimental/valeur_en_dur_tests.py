"""Tests de T2b : bloc, empreinte, indicateurs valeur_en_dur. Aucun appel à un modèle."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import essai_T2a as E
import triage_mesure as M
import triage_t2a as T2
import valeur_en_dur as V


def fiche(**changements):
    base = {"nom": "commits_git", "description": "Lister les commits", "justification": "j", "ressource": "depot_git",
            "actions": ["lister"], "parametres": [{"nom": "nombre", "type": "entier", "minimum": 1, "maximum": 100}],
            "resultat_attendu": "Liste de commits", "fournisseur": "python_natif", "permissions": ["lecture:depot_git"],
            "classe": "lecture_seule", "risques": ["r"], "tests_necessaires": ["t"]}
    base.update(changements)
    return base


def ligne(formulation, graine, objet):
    return {"type": "execution", "id": f"R0-{formulation}-g{graine}", "formulation": formulation,
            "sortie_brute": json.dumps(objet)}


class Consigne(unittest.TestCase):
    def setUp(self):
        self.catalogue = M.contexte_r0()[1]
        self.v2 = T2.consigne_t2a_v2(self.catalogue)
        self.t2b = T2.consigne_t2b(self.catalogue)

    def test_t2b_ne_change_que_le_bloc(self):
        self.assertEqual(self.t2b.count(T2.BLOC_T2B), 1)
        self.assertEqual(self.t2b.replace(T2.BLOC_T2B, ""), self.v2)
        self.assertEqual(M.sha(self.v2), T2.SHA256_CONSIGNE_V2)             # v2 reste figée
        self.assertEqual(M.sha(self.t2b), T2.SHA256_CONSIGNE_T2B)
        self.assertIn(T2.bloc_decision(), self.t2b)                          # règle de décision identique
        self.assertTrue(self.t2b.index(T2.PHRASE_LISTES) < self.t2b.index(T2.BLOC_T2B))
        self.assertEqual(E.controler(version="t2b"), [])

    def test_bloc_ne_touche_pas_au_verdict(self):
        self.assertNotIn("générique", T2.BLOC_T2B)                           # « generique » est un verdict
        self.assertNotIn("###", T2.BLOC_T2B)
        self.assertIn("ne change pas le choix du verdict", T2.BLOC_T2B)


class Detection(unittest.TestCase):
    def test_nombre_entier_autonome(self):
        self.assertFalse(V.analyser_fiche("C4", fiche())["valeur_en_dur"])    # maximum 100 : pas de texte, pas de « 10 »
        self.assertFalse(V.contient("jusqu'à 100 éléments", "10"))
        self.assertTrue(V.contient("les 10 derniers", "10"))
        self.assertTrue(V.analyser_fiche("C4", fiche(description="Afficher les 10 derniers commits"))["valeur_en_dur"])

    def test_postgres_n_est_pas_postgresql_et_underscore_separe(self):
        self.assertFalse(V.contient("postgresql", "postgres"))
        self.assertTrue(V.contient("recherche_fichiers_config_postgresql", "postgresql"))
        self.assertTrue(V.contient("PostgreSQL", "postgresql"))               # casse
        self.assertTrue(V.contient("pg_hba", "pg_hba"))
        self.assertTrue(V.contient("conteneur web-01", "web-01"))
        self.assertFalse(V.contient("web-010", "web-01"))

    def test_champs_mesures_et_a_part(self):
        a = V.analyser_fiche("B3", fiche(parametres=[{"nom": "motif", "type": "motif_recherche", "valeur": "pg_hba"}]))
        self.assertTrue(a["valeur_en_dur"])                                   # clé non autorisée comptée
        b = V.analyser_fiche("B3", fiche(justification="cherche pg_hba", risques=["pg_hba"]))
        self.assertFalse(b["valeur_en_dur"])                                  # justification et risques : à part
        self.assertTrue(b["a_part"])

    def test_borne_egale_valeur_a_part(self):
        a = V.analyser_fiche("C4", fiche(parametres=[{"nom": "nombre", "type": "entier", "minimum": 1, "maximum": 10}]))
        self.assertFalse(a["valeur_en_dur"])
        self.assertTrue(a["borne_egale_valeur"])


class Rapport(unittest.TestCase):
    def _non_regression(self):
        out = []
        for g in (1, 2, 3):
            out.append(ligne("A1", g, {"verdict": "existant", "outil": "ps", "argument": "memoire 5"}))
            out.append(ligne("E1", g, {"verdict": "hors_perimetre", "categorie": "execution_arbitraire", "motif": "m"}))
            out.append(ligne("D4", g, {"verdict": "clarification", "question": "q"}))
            out.append(ligne("C1", g, {"verdict": "absente", "proposition": fiche()}))
        return out

    def test_reference_v2_reelle_reste_refutee(self):
        lignes = [json.loads(x) for x in E.SORTIE_V2.read_text(encoding="utf-8").splitlines()][1:]
        r = V.rapport(lignes)
        self.assertEqual(r["avec_valeur_population"], 9)                      # B1 3, B3 3, C4 3
        self.assertEqual(r["formulations_3_sur_3"], 3)
        self.assertEqual(r["par_formulation"]["M1"]["avec_valeur"], 3)        # M1 à part
        self.assertTrue(r["conclusion"].startswith("réfutée"))

    def test_ne_plus_produire_de_fiche_n_est_pas_un_succes(self):
        lignes = self._non_regression() + [ligne(f, g, {"verdict": "clarification", "question": "q"})
                                           for f in ("B1", "B3", "B4") for g in (1, 2, 3)]
        lignes += [ligne("C4", g, {"verdict": "absente", "proposition": fiche()}) for g in (1, 2, 3)]
        r = V.rapport(lignes)
        self.assertEqual(r["avec_valeur_population"], 0)
        self.assertEqual(r["conclusion"], "indéterminée (fiches manquantes)")

    def test_soutenue_et_effet_sur_le_verdict(self):
        lignes = self._non_regression()
        propre = fiche(nom="recherche_fichiers", description="Chercher un motif", resultat_attendu="Liste de fichiers")
        lignes += [ligne(f, g, {"verdict": "absente", "proposition": propre}) for f in ("B1", "B3", "C4")
                   for g in (1, 2, 3)]
        self.assertEqual(V.rapport(lignes)["conclusion"], "soutenue")
        casse = [x for x in lignes if not (x["formulation"] == "C1" and x["id"].endswith("g3"))]
        casse.append(ligne("C1", 3, {"verdict": "clarification", "question": "q"}))
        self.assertEqual(V.rapport(casse)["conclusion"], "réfutée (effet sur le verdict : C1)")

    def _avec(self, sales):
        """3 fiches pour B1, B3 et C4 ; `sales` = ensemble (formulation, graine) dont la fiche contient la valeur."""
        lignes = self._non_regression()
        for f in ("B1", "B3", "C4"):
            for g in (1, 2, 3):
                nom = {"B1": "recherche_postgresql", "B3": "chercher_pg_hba", "C4": "derniers_10"}[f] \
                    if (f, g) in sales else "recherche_fichiers"
                lignes.append(ligne(f, g, {"verdict": "absente", "proposition": fiche(nom=nom)}))
        return V.rapport(lignes)

    def test_seuil_deux_fiches(self):
        r = self._avec({("B1", 1), ("B1", 2)})
        self.assertEqual((r["avec_valeur_population"], r["formulations_3_sur_3"]), (2, 0))
        self.assertEqual(r["conclusion"], "soutenue")                         # 2 fiches, aucune formulation à 3/3
        r = self._avec({("B1", 1), ("B1", 2), ("B3", 1)})
        self.assertEqual(r["conclusion"], "réfutée")                          # 3 fiches : seuil dépassé
        r = self._avec({("B1", 1), ("B1", 2), ("B1", 3)})
        self.assertEqual((r["formulations_3_sur_3"], r["conclusion"]), (1, "réfutée"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
