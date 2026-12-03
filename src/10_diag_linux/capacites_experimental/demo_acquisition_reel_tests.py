"""Tests de l'acquisition réelle (modèle, saisies et Ollama SIMULÉS) et de l'adaptateur `nom`. Aucun appel réseau."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capacites as C
import demo_acquisition as D
import demo_acquisition_reel as R
import catalogue as CAT
import fabriques as F
import registre_persistant as RP

DEMANDE = D.DEMANDE
AUTRE_DEMANDE = "Y a-t-il des fichiers dont le nom contient nginx ?"


def reponse(texte):
    return {"message": {"content": texte}, "done_reason": "stop"}


def faux_ollama(appels):
    """Triage : graine 1 = fiche spécialisée, 2 = texte invalide, 3 = fiche générique ; si le catalogue contient
    déjà `chercher_fichiers`, renvoie l'outil."""
    def appeler(corps):
        appels.append(corps["options"]["seed"])
        if "chercher_fichiers" in corps["messages"][0]["content"].split("Demande de l'utilisateur")[0]:
            return reponse(D._triage_json("generique", outil="chercher_fichiers", argument="nom nginx"))
        graine = corps["options"]["seed"]
        if graine == 1:
            return reponse(D._triage_json("absente", proposition=D.FICHE_SPECIALISEE))
        if graine == 2:
            return reponse("pas du json")
        return reponse(D._triage_json("absente", proposition=D.FICHE_GENERIQUE))
    return appeler


def scripte(*reponses):
    suite = iter(reponses)
    def entree(invite):
        r = next(suite)
        return r(invite) if callable(r) else r
    return entree


def phrase(invite):
    return invite.split("exactement : ")[1].split("\n")[0]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.racine = self.dir / "projet"
        D.preparer_projet(self.racine)
        self.installes = {"chercher_fichiers": lambda: F.creer_chercher_fichiers_nom(self.racine)}
        self.memoire = self.dir / "m" / "capacites.json"
        self.logs = self.dir / "logs"
        self.appels = []

    def acquerir(self, *saisies):
        return R.acquerir(DEMANDE, faux_ollama(self.appels), scripte(*saisies), lambda *a: None, self.memoire,
                          self.installes, self.logs, horodatage="t")

    def cycle_complet(self):
        return self.acquerir("3", "a", "", "REVUE FAITE chercher_fichiers", phrase)


class Acquisition(Base):
    def test_cycle_complet_et_reprise_dans_un_processus_neuf(self):
        res = self.cycle_complet()
        self.assertEqual(res["statut"], "enregistree")
        lignes = [json.loads(x) for x in (self.logs / "capacites_acquisition_t.jsonl").read_text().splitlines()]
        triages = [x for x in lignes if x["type"] == "triage"]
        self.assertEqual([(x["graine"], x["genre"]) for x in triages],
                         [(1, "proposition"), (2, "erreur"), (3, "proposition")])
        self.assertEqual(self.appels, [1, 2, 3])
        self.assertTrue(any(x["type"] == "choix_humain" and "graine 3" in x["provenance"] for x in lignes))
        # redémarrage : registre et fabriques neufs, seule la mémoire persiste
        sortie = []
        suite = R.reprendre(AUTRE_DEMANDE, faux_ollama([]), D.modele_agent_scripte, sortie.append, self.memoire,
                            self.installes, self.logs, horodatage="t", mode="agent")
        self.assertEqual((suite["statut"], suite["issue"]), ("terminee", "reponse"))
        self.assertIn("conf/postgresql.conf", suite["reponse"])
        self.assertEqual(suite["rapport"][0]["statut"], "chargee")

    def test_reprise_sans_capacite_ne_fait_aucun_appel(self):
        faux = mock.Mock()
        res = R.reprendre(AUTRE_DEMANDE, faux, D.modele_agent_scripte, lambda *a: None, self.memoire, self.installes,
                          self.logs)
        self.assertEqual(res["statut"], "aucune_capacite_chargee")
        faux.assert_not_called()

    def test_revue_non_declaree_arrete_avant_admission(self):
        res = self.acquerir("3", "a", "", "oui")
        self.assertEqual(res["statut"], "revue_non_declaree")
        self.assertFalse(self.memoire.exists())

    def test_mauvaise_autorisation(self):
        res = self.acquerir("3", "a", "", "REVUE FAITE chercher_fichiers", "AUTORISER")
        self.assertEqual(res["statut"], "autorisation_refusee")
        self.assertFalse(self.memoire.exists())

    def test_refus_humain(self):
        res = self.acquerir("3", "r", "")
        self.assertEqual(res["statut"], "refusee")
        self.assertFalse(self.memoire.exists())

    def test_proposition_refusee_par_python_non_selectionnable(self):
        res = self.acquerir("2", "2", "2", )
        self.assertEqual(res["statut"], "aucun_choix")

    def test_aucun_choix_automatique_a_la_fin_de_saisie(self):
        def eof(_):
            raise EOFError
        res = R.acquerir(DEMANDE, faux_ollama(self.appels), eof, lambda *a: None, self.memoire, self.installes,
                         self.logs)
        self.assertEqual(res["statut"], "aucun_choix")

    def test_fiche_specialisee_sans_implementation_ne_passe_pas(self):
        res = self.acquerir("1", "a", "")
        self.assertEqual(res["statut"], "implementation_absente")
        self.assertFalse(self.memoire.exists())

    def test_fiche_humaine_depuis_le_modele(self):
        modele = json.loads((Path(R.HERE) / "modele_fiche_a_modifier.json").read_text(encoding="utf-8"))
        modele["justification"] = "La recherche de fichiers est absente du catalogue ; un motif paramétré couvre d'autres demandes."
        fichier = self.dir / "fiche.json"
        fichier.write_text(json.dumps(modele), encoding="utf-8")
        res = self.acquerir("f", str(fichier), "a", "", "REVUE FAITE chercher_fichiers", phrase)
        self.assertEqual(res["statut"], "enregistree")

    def test_modifier_puis_accepter(self):
        modele = D.FICHE_GENERIQUE
        fichier = self.dir / "fiche.json"
        fichier.write_text(json.dumps(modele), encoding="utf-8")
        res = self.acquerir("1", "m", "figée sur PostgreSQL", str(fichier), "a", "", "REVUE FAITE chercher_fichiers",
                            phrase)
        self.assertEqual(res["statut"], "enregistree")

    def test_sans_reel_rien_n_est_lance(self):
        with mock.patch.object(R, "acquerir") as a, mock.patch.object(R, "reprendre") as b:
            self.assertEqual(R.main(["acquerir", "x"]), 2)
        a.assert_not_called()
        b.assert_not_called()


class Adaptateur(Base):
    def test_refus_avant_appel_a_l_implementation(self):
        spy = mock.Mock(return_value="APPELÉ")
        with mock.patch.object(F.CF, "creer_chercher_fichiers", return_value=(None, spy)):
            f = F.creer_chercher_fichiers_nom(self.racine)
        for entree in ("contenu postgresql", "Nom postgresql", "", "   ", None, 5, "contenu"):
            self.assertTrue(f(entree).startswith("REFUSÉ"), entree)
        spy.assert_not_called()
        self.assertEqual(f("nom postgresql"), "APPELÉ")
        spy.assert_called_once()

    def test_mode_nom_fonctionne_et_contenu_est_refuse(self):
        f = F.creer_chercher_fichiers_nom(self.racine)
        self.assertIn("conf/postgresql.conf", f("nom postgresql"))
        self.assertTrue(f("contenu postgresql").startswith("REFUSÉ"))

    def test_empreinte_depend_de_la_racine(self):
        autre = self.dir / "autre"
        D.preparer_projet(autre)
        self.assertNotEqual(C.empreinte_fonction(F.creer_chercher_fichiers_nom(self.racine)),
                            C.empreinte_fonction(F.creer_chercher_fichiers_nom(autre)))
        self.assertEqual(C.empreinte_fonction(F.creer_chercher_fichiers_nom(self.racine)),
                         C.empreinte_fonction(F.creer_chercher_fichiers_nom(self.racine)))

    def test_empreinte_depend_du_source_de_chercher_fichiers(self):
        copie = self.dir / "chercher_fichiers.py"
        shutil.copy(F.CF.__file__, copie)
        copie.write_text(copie.read_text() + "\n# modifié\n")
        avant = C.empreinte_fonction(F.creer_chercher_fichiers_nom(self.racine))
        with mock.patch.object(F.CF, "__file__", str(copie)):
            apres = C.empreinte_fonction(F.creer_chercher_fichiers_nom(self.racine))
        self.assertNotEqual(avant, apres)


class ExecutionDirecte(Base):
    """choisir → exécuter → observer → répondre ; Ollama et modèle de formulation simulés."""

    def setUp(self):
        super().setUp()
        self.assertEqual(self.cycle_complet()["statut"], "enregistree")

    def reprendre(self, modele, triage=None, installes=None):
        self.prompts = []

        def mod(messages):
            self.prompts.append(messages[0]["content"])
            return modele(messages)
        return R.reprendre(AUTRE_DEMANDE, triage or faux_ollama([]), mod, lambda *a: None, self.memoire,
                           installes or self.installes, self.logs, horodatage="d")

    def bon_modele(self, messages):
        return json.dumps({"interpretation": "Le fichier conf/postgresql.conf correspond.", "non_verifie": ""})

    def test_python_execute_et_le_modele_recoit_l_observation(self):
        res = self.reprendre(self.bon_modele)
        self.assertEqual(res["statut"], "terminee")
        self.assertIn("résultat(s) pour", res["observation"])          # sortie réelle de l'outil
        self.assertEqual(len(self.prompts), 1)
        self.assertIn(res["observation"], self.prompts[0])
        self.assertEqual(res["reponse"]["confirme_par_l_outil"], res["observation"])

    def test_trace_complete_et_ordonnee(self):
        res = self.reprendre(self.bon_modele)
        etapes = [t["etape"] for t in res["trace"]]
        self.assertEqual(etapes, ["selection_triage", "autorisation", "validation_arguments", "appel_outil",
                                  "resultat_brut", "transmission_observation", "reponse_finale"])
        lignes = [json.loads(x) for x in (self.logs / "capacites_reprise_d.jsonl").read_text().splitlines()]
        self.assertEqual(lignes[-1]["type"], "reprise_directe")
        self.assertEqual([t["etape"] for t in lignes[-1]["trace"]], etapes)

    def test_argument_invalide_outil_non_appele(self):
        appels = []
        faux = type("R", (), {"capacites": lambda s: [mock.Mock(nom="x")],
                              "fonction": lambda s, n: (lambda a: appels.append(a) or "ok")})()
        for argument in ("", "   ", "a" * 500, "a\x00b", 12):
            statut, obs, _ = R.executer_capacite(faux, "x", argument)
            self.assertEqual((statut, obs), ("arguments_invalides", None))
        self.assertEqual(R.executer_capacite(faux, "inconnu", "a")[0], "capacite_non_autorisee")
        self.assertEqual(appels, [])

    def test_outil_en_echec_ou_refus_n_est_pas_une_observation(self):
        def casse(a):
            raise OSError("boum")
        for fonction, attendu in ((casse, "outil_en_echec"), (lambda a: "REFUSÉ : non", "outil_refuse"),
                                  (lambda a: 3, "outil_en_echec")):
            faux = type("R", (), {"capacites": lambda s: [mock.Mock(nom="x")], "fonction": lambda s, n: fonction})()
            statut, obs, _ = R.executer_capacite(faux, "x", "a")
            self.assertEqual(statut, attendu)
            if attendu != "outil_refuse":
                self.assertIsNone(obs)

    def test_refus_de_l_outil_n_appelle_pas_le_modele(self):
        sortie = []
        res = R.reprendre(AUTRE_DEMANDE, lambda c: reponse(D._triage_json("generique", outil="chercher_fichiers",
                          argument="contenu nginx")), self.bon_modele, sortie.append, self.memoire, self.installes,
                          self.logs, horodatage="r")
        self.assertEqual(res["statut"], "outil_refuse")
        self.assertIsNone(res["reponse"])
        self.assertTrue(any("Aucune observation exploitable" in x for x in sortie))

    def test_chemin_invente_signale(self):
        invente = lambda m: json.dumps({"interpretation": "Voir /etc/nginx/nginx.conf", "non_verifie": ""})
        res = self.reprendre(invente)
        self.assertEqual(res["reponse"]["cite_par_le_modele_absent_du_resultat"], ["/etc/nginx/nginx.conf"])

    def test_formulation_invalide(self):
        res = self.reprendre(lambda m: "texte libre")
        self.assertEqual((res["statut"], res["reponse"]), ("formulation_invalide", None))

    def test_sans_outil_comportement_conserve(self):
        res = R.reprendre(AUTRE_DEMANDE, lambda c: reponse(D._triage_json("clarification", question="Quoi ?")),
                          mock.Mock(side_effect=AssertionError), lambda *a: None, self.memoire, self.installes,
                          self.logs, horodatage="s")
        self.assertEqual(res["statut"], "triage_clarification")


class PresentationParametres(Base):
    """Les valeurs permises montrées au triage viennent des fiches ; les options facultatives s'omettent."""

    def setUp(self):
        super().setUp()
        self.cycle_complet()
        self.registre = C.RegistreAutorise(CAT.LINUX)
        R._charger(RP.MemoireCapacites(self.memoire), self.registre, self.installes, lambda *a: None)
        self.cap = next(c for c in self.registre.capacites() if c.nom == "chercher_fichiers")

    def test_resume_reflete_les_specs_de_la_fiche(self):
        ligne = self.cap.resume()
        for p in self.cap.parametres:
            self.assertIn(p.resume(), ligne)
            for choix in p.choix:
                self.assertIn(str(choix), p.resume())
            if p.minimum is not None and p.maximum is not None:
                self.assertIn(f"{p.minimum}..{p.maximum}", p.resume())
        self.assertIn("racine ∈ {projet}", ligne)
        self.assertIn("profondeur 1..5", ligne)
        self.assertIn("mode ∈ {nom}", ligne)

    def test_resume_sans_contrainte_inchange(self):
        self.assertEqual(C.ParametreSpec("x", "entier").resume(), "x")
        for c in CAT.LINUX:
            self.assertNotIn("∈", c.resume())

    def test_options_facultatives_omises(self):
        fonction = self.registre.fonction("chercher_fichiers")
        omises = fonction("nom nginx")
        avec = fonction("nom nginx profondeur=3")
        self.assertIn("conf/nginx.conf", omises)
        self.assertEqual(omises, avec)
        self.assertTrue(fonction("nom nginx [racine=.]").startswith("REFUSÉ"))


class SyntaxeNom(Base):
    """Le texte de syntaxe montré au triage : sans crochets, options réellement acceptées, bornes de la fiche."""

    def test_texte_sain_sans_crochets(self):
        self.assertTrue(C._texte_sain(F.SYNTAXE_NOM))
        self.assertNotIn("[", F.SYNTAXE_NOM)
        self.assertNotIn("]", F.SYNTAXE_NOM)

    def test_exemples_et_bornes_acceptes_par_l_outil(self):
        import chercher_fichiers as CF
        (racine,) = [self.racine]
        _, fonction = CF.creer_chercher_fichiers({"projet": str(racine)})
        for exemple in ("nom postgresql", "nom postgresql profondeur=3", "nom postgresql max=50",
                        "nom postgresql profondeur=5 max=1", "nom postgresql racine=projet"):
            self.assertFalse(fonction(exemple).startswith("REFUSÉ"), exemple)
        par_nom = {p.nom: p for p in CF.PARAMETRES}
        self.assertEqual((par_nom["profondeur"].minimum, par_nom["profondeur"].maximum), (1, 5))
        self.assertEqual((par_nom["max_resultats"].minimum, par_nom["max_resultats"].maximum), (1, 50))
        self.assertIn("profondeur=N (1 à 5)", F.SYNTAXE_NOM)
        self.assertIn("max=N (1 à 50)", F.SYNTAXE_NOM)
        self.assertTrue(fonction("nom postgresql profondeur=6").startswith("REFUSÉ"))
        self.assertTrue(fonction("nom postgresql max=51").startswith("REFUSÉ"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
