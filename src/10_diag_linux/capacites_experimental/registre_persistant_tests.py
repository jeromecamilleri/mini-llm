"""Tests de la persistance, de l'interface humaine et de la démonstration --simule. Aucun appel à un modèle."""

import copy
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capacites as C
import catalogue as CAT
import chercher_fichiers as CF
import demo_acquisition as D
import registre_persistant as RP
import valider_dossier as VD


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.racine = Path(self.tmp.name) / "projet"
        D.preparer_projet(self.racine)
        self.chemin = Path(self.tmp.name) / "m" / "capacites.json"
        self.memoire = RP.MemoireCapacites(self.chemin)
        self.installes = {"chercher_fichiers": lambda: CF.creer_chercher_fichiers({"projet": str(self.racine)})[1]}

    def dossier_enregistre(self):
        registre = C.RegistreAutorise(CAT.LINUX)
        genre, dossier = C.Session().traiter_triage(D._triage_json("absente", proposition=D.FICHE_GENERIQUE),
                                               registre.capacites())
        self.assertEqual(genre, "proposition")
        dossier.appliquer("accepter", "utilisateur")
        fonction = self.installes["chercher_fichiers"]()
        dossier.deposer_implementation(fonction)
        dossier.appliquer("tests_reussis", "systeme")
        dossier.appliquer("revue_securite", "relecteur")
        dossier.appliquer("autoriser", "utilisateur")
        registre.admettre(dossier, fonction, generique=True, syntaxe_argument=D.SYNTAXE)
        return dossier, registre

    def conserver(self):
        dossier, registre = self.dossier_enregistre()
        self.memoire.enregistrer(dossier, registre)
        return dossier

    def modifier_fichier(self, f):
        objet = json.loads(self.chemin.read_text())
        f(objet["capacites"][0])
        self.chemin.write_text(json.dumps(objet))

    def raison(self, installes=None):
        rapport = self.memoire.charger(C.RegistreAutorise(CAT.LINUX), self.installes if installes is None else installes)
        return rapport[0]["raison"] if rapport else None


class Persistance(Base):
    def test_aller_retour(self):
        self.conserver()
        registre = C.RegistreAutorise(CAT.LINUX)
        rapport = self.memoire.charger(registre, self.installes)
        self.assertEqual([(r["nom"], r["statut"]) for r in rapport], [("chercher_fichiers", "chargee")])
        self.assertTrue(callable(registre.fonction("chercher_fichiers")))

    def test_fichier_absent_rapport_vide(self):
        self.assertEqual(self.memoire.charger(C.RegistreAutorise(CAT.LINUX), self.installes), [])

    def test_json_invalide_et_version_inconnue(self):
        self.chemin.parent.mkdir()
        self.chemin.write_text("{pas du json")
        self.assertEqual(self.memoire.charger(C.RegistreAutorise(CAT.LINUX), self.installes)[0]["statut"],
                         "fichier_invalide")
        self.chemin.write_text(json.dumps({"version": 99, "capacites": []}))
        self.assertEqual(self.memoire.charger(C.RegistreAutorise(CAT.LINUX), self.installes)[0]["statut"],
                         "fichier_invalide")

    def test_fiche_alteree(self):
        self.conserver()
        self.modifier_fichier(lambda e: e["fiche"].update(description="autre description"))
        self.assertEqual(self.raison(), "empreinte_fiche_differente")

    def test_fiche_forgee_en_modification_malgre_empreinte_recalculee(self):
        self.conserver()
        self.modifier_fichier(lambda e: e["fiche"].update(classe="modification", actions=["ecrire"]))
        self.assertIn(self.raison(), ("fiche_invalide", "empreinte_fiche_differente", "fiche_irrecevable"))
        self.assertEqual(self.memoire.charger(registre := C.RegistreAutorise(CAT.LINUX), self.installes)[0]["statut"],
                         "refusee")
        self.assertEqual([c.nom for c in registre.capacites() if c.nom == "chercher_fichiers"], [])

    def test_empreinte_code_alteree(self):
        self.conserver()
        def forger(e):
            e["empreinte_code"] = "0" * 64
            e["journal"][-1]["empreinte_code"] = "0" * 12
        self.modifier_fichier(forger)
        self.assertEqual(self.raison(), "empreinte_code_differente")

    def test_empreinte_code_alteree_seule_detectee_par_le_journal(self):
        self.conserver()
        self.modifier_fichier(lambda e: e.update(empreinte_code="0" * 64))
        self.assertEqual(self.raison(), "journal_incomplet")

    def test_fonction_inconnue(self):
        self.conserver()
        self.assertEqual(self.raison({}), "fonction_inconnue")

    def test_fonction_installee_differente(self):
        self.conserver()
        self.assertEqual(self.raison({"chercher_fichiers": lambda: (lambda t: "x")}), "empreinte_code_differente")

    def test_fabrique_en_echec(self):
        self.conserver()
        def casse():
            raise RuntimeError("boum")
        self.assertEqual(self.raison({"chercher_fichiers": casse}), "fabrique_en_echec")

    def test_racine_differente_refusee(self):
        self.conserver()
        autre = Path(self.tmp.name) / "autre"
        D.preparer_projet(autre)
        installes = {"chercher_fichiers": lambda: CF.creer_chercher_fichiers({"projet": str(autre)})[1]}
        self.assertEqual(self.raison(installes), "empreinte_code_differente")

    def test_journal_incomplet(self):
        self.conserver()
        self.modifier_fichier(lambda e: e.update(journal=[j for j in e["journal"] if j["action"] != "revue_securite"]))
        self.assertEqual(self.raison(), "journal_incomplet")

    def test_cle_inattendue(self):
        self.conserver()
        self.modifier_fichier(lambda e: e.update(code="print(1)"))
        self.assertEqual(self.raison(), "structure_invalide")

    def test_permissions_et_aucun_residu(self):
        self.conserver()
        self.assertEqual(stat.S_IMODE(os.stat(self.chemin).st_mode), 0o600)
        self.assertEqual([p.name for p in self.chemin.parent.iterdir()], ["capacites.json"])

    def test_enregistrer_refuse_dossier_non_enregistre(self):
        dossier, registre = self.dossier_enregistre()
        genre, autre = C.Session().traiter_triage(D._triage_json("absente", proposition=D.FICHE_GENERIQUE),
                                             C.RegistreAutorise(CAT.LINUX).capacites())
        with self.assertRaises(PermissionError):
            self.memoire.enregistrer(autre, registre)
        self.assertFalse(self.chemin.exists())

    def test_doublon_refuse(self):
        dossier, registre = self.dossier_enregistre()
        self.memoire.enregistrer(dossier, registre)
        with self.assertRaises(ValueError):
            self.memoire.enregistrer(dossier, registre)

    def test_entree_refusee_ne_supprime_rien(self):
        self.conserver()
        avant = self.chemin.read_text()
        self.raison({})
        self.assertEqual(self.chemin.read_text(), avant)

    def test_fichier_corrompu_non_ecrase(self):
        dossier, registre = self.dossier_enregistre()
        self.chemin.parent.mkdir()
        self.chemin.write_text("{abime")
        with self.assertRaises(RP.ErreurPersistance):
            self.memoire.enregistrer(dossier, registre)
        self.assertEqual(self.chemin.read_text(), "{abime")


class Interface(unittest.TestCase):
    def dossier(self):
        _, d = C.Session().traiter_triage(D._triage_json("absente", proposition=D.FICHE_SPECIALISEE),
                                     C.RegistreAutorise(CAT.LINUX).capacites())
        return d

    def test_decisions(self):
        for saisie, etat in (("a", "specification_validee"), ("r", "refusee"), ("m", "modification_demandee"),
                             ("d", "differee")):
            d = self.dossier()
            self.assertEqual(VD.decider(d, saisie, "n"), etat)

    def test_decision_inconnue(self):
        with self.assertRaises(ValueError):
            VD.decider(self.dossier(), "peut-être")

    def test_eof_ne_decide_rien(self):
        d = self.dossier()
        def eof(_):
            raise EOFError
        self.assertIsNone(VD.revue_interactive(d, "", eof, lambda *_: None))
        self.assertEqual(d.etat, "proposee")

    def test_saisies_invalides_ne_decident_rien(self):
        d = self.dossier()
        saisies = iter(["oui", "ok", "go"])
        self.assertIsNone(VD.revue_interactive(d, "", lambda _: next(saisies), lambda *_: None))
        self.assertEqual(d.etat, "proposee")

    def test_autorisation_exige_la_phrase_exacte(self):
        d = self.dossier()
        d.appliquer("accepter", "utilisateur")
        d.deposer_implementation(lambda t: "x")
        d.appliquer("tests_reussis", "systeme")
        d.appliquer("revue_securite", "relecteur")
        for mauvaise in ("oui", "AUTORISER", "AUTORISER recherche_config_postgresql 000000000000", ""):
            self.assertFalse(VD.autoriser(d, mauvaise))
        self.assertNotEqual(d.etat, "autorisee")
        self.assertTrue(VD.autoriser(d, VD.phrase_autorisation(d)))

    def test_avertissement_affiche_sans_modifier_la_fiche(self):
        d = self.dossier()
        avant = d.proposition.empreinte()
        texte = VD.presenter(d, D.DEMANDE)
        self.assertIn("PostgreSQL", texte)
        self.assertIn("PAS un rejet", texte)
        self.assertEqual(d.proposition.empreinte(), avant)


class Demonstration(unittest.TestCase):
    def test_cycle_complet(self):
        sortie = io.StringIO()
        res = D.executer_simulation(lambda *a: sortie.write(" ".join(map(str, a)) + "\n"))
        self.assertEqual(res["avant"], "proposition")
        self.assertEqual(res["etat_final"], "enregistree")
        self.assertEqual(res["rapport"][0]["statut"], "chargee")
        self.assertEqual(res["rapport_altere"][0]["raison"], "empreinte_code_differente")
        self.assertEqual(res["rapport_inconnu"][0]["raison"], "fonction_inconnue")
        self.assertEqual(res["apres"][0], "outil")
        self.assertEqual(res["issue"], "reponse")
        self.assertIn("conf/postgresql.conf", res["reponse"])
        self.assertNotIn(".env", res["reponse"])
        self.assertIn("SIMULATION", sortie.getvalue())

    def test_reel_refuse(self):
        sys.argv = ["demo", "--reel"]
        self.assertEqual(D.main(), 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
