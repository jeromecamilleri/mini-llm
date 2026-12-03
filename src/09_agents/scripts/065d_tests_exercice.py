"""
09_agents — leçon 06.5 : tests de l'EXERCICE de reconstruction (sans GPU, sans Ollama)
=======================================================================================

    .venv/bin/python src/09_agents/scripts/065d_tests_exercice.py              # tests de TON fichier 065c
    .venv/bin/python src/09_agents/scripts/065d_tests_exercice.py Etape3       # une seule étape
    .venv/bin/python src/09_agents/scripts/065d_tests_exercice.py --reference  # solution du chapitre

Un test = un comportement attendu, décrit par une entrée et une sortie. Le faux modèle rejoue des sorties écrites
d'avance et garde chaque conversation reçue (`vus`) : c'est ainsi qu'on vérifie CE QUE LE MODÈLE A VU.
`--reference` sert à prouver que ces tests sont justes (la solution du chapitre doit tous les passer).
"""

import importlib.util
import sys
import unittest
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent
TOOLS = DOSSIER.parent / "tools"
M = None            # module testé : fichier de l'exercice ou solution de référence


def charger(reference=False):
    if reference:
        sys.path.insert(0, str(TOOLS))
        import agents_reference_exercice
        return agents_reference_exercice
    spec = importlib.util.spec_from_file_location("exercice_agent", DOSSIER / "065c_exercice_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Faux:
    """Faux modèle : rejoue les sorties ; `appels` les compte ; une sortie qui est une exception est levée."""

    def __init__(self, *sorties):
        self.sorties, self.vus = list(sorties), []

    def __call__(self, messages, dernier=False):
        self.vus.append([dict(m) for m in messages])
        if len(self.vus) > len(self.sorties):
            raise RuntimeError("faux modèle à court de sorties")
        sortie = self.sorties[len(self.vus) - 1]
        if isinstance(sortie, Exception):
            raise sortie
        return sortie

    @property
    def appels(self):
        return len(self.vus)


def outil(nom, argument):
    return f'{{"outil": "{nom}", "argument": "{argument}"}}'


def reponse(texte):
    return f'{{"reponse": "{texte}"}}'


CLARIFICATION = '{"clarification": "Quelle planète ?"}'
CONSIGNE = "Tu es un agent. Écris une ligne JSON."
PASSAGE = "[1] Vandor : Le rayon de Vandor atteint 6 100 km."


def outils_de_test(compteur=None):
    def chercher(requete):
        if compteur is not None:
            compteur.append(requete)
        return "" if "Pluton" in requete else PASSAGE

    return {"chercher": chercher, "calculer": lambda e: str(eval(e, {"__builtins__": {}}))}


class Etape1(unittest.TestCase):
    """lire_action : ce que dit le modèle, ce qu'accepte le programme."""

    def test_trois_actions_valides(self):
        self.assertEqual(M.lire_action('{"reponse": "42"}'), ("reponse", "42"))
        self.assertEqual(M.lire_action('{"outil": "chercher", "argument": "x"}'), ("outil", ("chercher", "x")))
        self.assertEqual(M.lire_action(CLARIFICATION), ("clarification", "Quelle planète ?"))

    def test_espaces_autour_acceptes(self):
        self.assertEqual(M.lire_action('  {"reponse": "42"}\n'), ("reponse", "42"))

    def test_refus_avec_code(self):
        cas = {"bonjour": "aucun_json", '{"reponse": "42': "json_invalide", 'Voici : {"reponse": "42"}': "texte_autour",
               '{"reponse": 42}': "mauvais_type", '{"clarification": "  "}': "mauvais_type",
               '{"reponse": "a", "outil": "b", "argument": "c"}': "reponse_et_outil", '{"truc": "a"}': "cles_inattendues"}
        for texte, code in cas.items():
            with self.subTest(texte=texte):
                self.assertEqual(M.lire_action(texte), ("erreur", code))


class Etape2(unittest.TestCase):
    """executer_outil : le modèle propose, le programme dispose."""

    def test_ok(self):
        self.assertEqual(M.executer_outil("chercher", "x", {"chercher": lambda a: "résultat " + a}), ("ok", "résultat x"))

    def test_outil_inconnu(self):
        self.assertEqual(M.executer_outil("shell", "ls", {"chercher": lambda a: "x"})[0], "inconnu")

    def test_argument_invalide(self):
        outils = {"chercher": lambda a: "x"}
        self.assertEqual(M.executer_outil("chercher", "   ", outils)[0], "argument_invalide")
        self.assertEqual(M.executer_outil("chercher", "a" * 301, outils)[0], "argument_invalide")
        self.assertEqual(M.executer_outil("chercher", "a" * 301, outils, max_argument=500)[0], "ok")

    def test_vide(self):
        self.assertEqual(M.executer_outil("chercher", "x", {"chercher": lambda a: "  "})[0], "vide")

    def test_panne_sans_exception(self):
        def casse(argument):
            raise ValueError("boum")
        statut, texte = M.executer_outil("chercher", "x", {"chercher": casse})
        self.assertEqual(statut, "panne")
        self.assertTrue(texte.startswith("L'outil a échoué"))

    def test_panne_passagere_reessayee_une_fois(self):
        class PanneTransitoire(Exception):
            pass
        essais = []

        def capricieux(argument):
            essais.append(argument)
            if len(essais) == 1:
                raise PanneTransitoire("réseau")
            return "ok enfin"
        self.assertEqual(M.executer_outil("chercher", "x", {"chercher": capricieux}), ("ok", "ok enfin"))

    def test_observation_tronquee(self):
        statut, texte = M.executer_outil("chercher", "x", {"chercher": lambda a: "m" * 5000})
        self.assertEqual(statut, "ok")
        self.assertLess(len(texte), 2500)


class Etape3(unittest.TestCase):
    """Etat : mémoire de travail d'une tâche, avec provenance."""

    def test_demande_vide_refusee(self):
        with self.assertRaises(ValueError):
            M.Etat("   ")

    def test_depart(self):
        etat = M.Etat("Quel est le rayon de Vandor ?")
        self.assertEqual((etat.demande, etat.statut, etat.reponse, etat.raison_arret, etat.pas),
                         ("Quel est le rayon de Vandor ?", "en_cours", None, None, 0))
        self.assertEqual((etat.observations, etat.clarifications_obtenues), ((), ()))

    def test_observations_identifiees_dans_l_ordre(self):
        etat = M.Etat("d")
        o1 = etat.ajouter_observation("texte un", "chercher", "a", 1)
        o2 = etat.ajouter_observation("texte deux", "calculer", "1+1", 2)
        self.assertEqual((o1.identifiant, o2.identifiant), ("O1", "O2"))
        self.assertEqual([(o.contenu, o.outil, o.argument, o.pas) for o in etat.observations],
                         [("texte un", "chercher", "a", 1), ("texte deux", "calculer", "1+1", 2)])

    def test_clarifications_conservees(self):
        etat = M.Etat("d")
        etat.noter_clarification("Quelle planète ?", "Vandor", 1)
        self.assertEqual(etat.clarifications_obtenues, (("Quelle planète ?", "Vandor"),))

    def test_statuts(self):
        etat = M.Etat("d")
        etat.changer_statut("en_attente_clarification", 1)
        self.assertEqual(etat.statut, "en_attente_clarification")
        with self.assertRaises(ValueError):
            etat.changer_statut("n_importe_quoi", 1)

    def test_terminer(self):
        etat = M.Etat("d")
        etat.terminer("6 100 km", 2)
        self.assertEqual((etat.statut, etat.reponse), ("terminee", "6 100 km"))

    def test_deux_etats_sont_independants(self):
        a, b = M.Etat("a"), M.Etat("b")
        a.ajouter_observation("x", "chercher", "q", 1)
        self.assertEqual(b.observations, ())


class Etape4(unittest.TestCase):
    """construire_contexte : ce que le modèle voit."""

    def test_sans_observation_deux_messages(self):
        messages = M.construire_contexte(M.Etat("Quel est le rayon ?"), CONSIGNE, 2000)
        self.assertEqual(messages, [{"role": "system", "content": CONSIGNE},
                                    {"role": "user", "content": "Quel est le rayon ?"}])

    def test_la_memoire_est_dans_le_dernier_message_utilisateur(self):
        etat = M.Etat("Quel est le rayon ?")
        etat.ajouter_observation(PASSAGE, "chercher", "rayon Vandor", 1)
        messages = M.construire_contexte(etat, CONSIGNE, 4000)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Quel est le rayon ?", messages[1]["content"])
        self.assertEqual(messages[-1]["role"], "user")
        for attendu in ("O1", "chercher", "rayon Vandor", PASSAGE):
            self.assertIn(attendu, messages[-1]["content"])

    def test_les_clarifications_ne_sortent_jamais(self):
        etat = M.Etat("Et son rayon ?")
        etat.noter_clarification("Quelle planète ?", "Vandor", 1)
        messages = M.construire_contexte(etat, CONSIGNE, 2000)
        texte = " ".join(m["content"] for m in messages[1:])
        self.assertIn("Vandor", texte)
        self.assertIn("Quelle planète ?", texte)

    def test_taille_bornee_et_omission_signalee(self):
        etat = M.Etat("Quel est le rayon ?")
        for i in range(6):
            etat.ajouter_observation(f"passage numéro {i} " + "x" * 300, "chercher", f"q{i}", i + 1)
        messages = M.construire_contexte(etat, CONSIGNE, 900)
        self.assertLessEqual(sum(len(m["content"]) for m in messages), 900)
        self.assertIn("omis", " ".join(m["content"] for m in messages))

    def test_budget_trop_petit(self):
        with self.assertRaises(ValueError):
            M.construire_contexte(M.Etat("Quel est le rayon ?"), CONSIGNE, 10)


class Etape5(unittest.TestCase):
    """executer : la boucle termine toujours."""

    def test_outil_puis_reponse(self):
        etat, faux = M.Etat("Quel est le rayon de Vandor ?"), Faux(outil("chercher", "rayon Vandor"), reponse("6 100 km"))
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("reponse", "6 100 km"))
        self.assertEqual((etat.statut, etat.reponse, [o.outil for o in etat.observations]), ("terminee", "6 100 km", ["chercher"]))

    def test_position_c_la_memoire_est_a_la_fin(self):
        etat, faux = M.Etat("Quel est le rayon de Vandor ?"), Faux(outil("chercher", "rayon Vandor"), reponse("6 100 km"))
        M.executer(etat, CONSIGNE, outils_de_test(), faux)
        second = faux.vus[1]
        self.assertEqual(second[0]["content"], CONSIGNE)
        self.assertNotIn("Mémoire", second[1]["content"])            # la demande reste propre
        self.assertEqual(second[-1]["role"], "user")
        self.assertIn(PASSAGE, second[-1]["content"])                 # la preuve est la dernière chose lue

    def test_outil_inconnu_est_signale_au_modele(self):
        etat, faux = M.Etat("d"), Faux(outil("shell", "ls"), reponse("ok"))
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("reponse", "ok"))
        self.assertTrue(any("inconnu" in m["content"].lower() for m in faux.vus[1]))

    def test_trois_erreurs_de_format_consecutives(self):
        etat, faux = M.Etat("d"), Faux("bonjour", "bonjour", "bonjour", reponse("jamais lu"))
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("arret", "erreurs de format"))
        self.assertEqual((faux.appels, etat.statut, etat.raison_arret), (3, "arretee", "erreurs de format"))

    def test_erreurs_non_consecutives_tolerees(self):
        etat, faux = M.Etat("d"), Faux("bonjour", "bonjour", reponse("ok"))
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("reponse", "ok"))

    def test_appel_identique_non_reexecute_puis_arret(self):
        vus = []
        etat, faux = M.Etat("d"), Faux(*[outil("chercher", "rayon Vandor")] * 4, reponse("jamais lu"))
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(vus), faux), ("arret", "répétition"))
        self.assertEqual(vus, ["rayon Vandor"])                       # l'outil n'a tourné qu'une fois

    def test_limite_de_pas(self):
        etat = M.Etat("d")
        faux = Faux(*[outil("chercher", f"q{i}") for i in range(10)])
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux, max_pas=3), ("arret", "limite de pas"))
        self.assertEqual(faux.appels, 3)

    def test_panne_du_modele(self):
        etat, faux = M.Etat("d"), Faux(RuntimeError("hors ligne"))
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("arret", "panne du modèle"))

    def test_clarification_suspend_sans_rappeler_le_modele(self):
        etat, faux = M.Etat("Et son rayon ?"), Faux(CLARIFICATION, reponse("jamais lu"))
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("clarification", "Quelle planète ?"))
        self.assertEqual(etat.statut, "en_attente_clarification")
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("clarification", "Quelle planète ?"))
        self.assertEqual(faux.appels, 1)

    def test_tache_terminee_ne_rappelle_pas_le_modele(self):
        etat, faux = M.Etat("d"), Faux(reponse("ok"), reponse("jamais lu"))
        M.executer(etat, CONSIGNE, outils_de_test(), faux)
        self.assertEqual(M.executer(etat, CONSIGNE, outils_de_test(), faux), ("reponse", "ok"))
        self.assertEqual(faux.appels, 1)


class Etape6(unittest.TestCase):
    """reprendre : suspendre, puis repartir du même état."""

    def suspendue(self, *suite, **options):
        etat, faux = M.Etat("Et son rayon ?"), Faux(CLARIFICATION, *suite)
        M.executer(etat, CONSIGNE, outils_de_test(), faux, **options)
        return etat, faux

    def test_reprise_apres_clarification(self):
        etat, faux = self.suspendue(outil("chercher", "rayon Vandor"), reponse("6 100 km"))
        self.assertEqual(M.reprendre(etat, "Vandor", CONSIGNE, outils_de_test(), faux), ("reponse", "6 100 km"))
        self.assertEqual(etat.clarifications_obtenues, (("Quelle planète ?", "Vandor"),))
        self.assertIn("Vandor", faux.vus[1][1]["content"])             # la réponse de l'utilisateur est dans la demande
        self.assertEqual(faux.appels, 3)

    def test_les_pas_consommes_restent_consommes(self):
        etat, faux = self.suspendue(outil("chercher", "a"), outil("chercher", "b"), outil("chercher", "c"), max_pas=3)
        self.assertEqual(M.reprendre(etat, "Vandor", CONSIGNE, outils_de_test(), faux, max_pas=3), ("arret", "limite de pas"))
        self.assertEqual(faux.appels, 3)                                # 1 avant la suspension, 2 après : pas 3 de plus

    def test_une_seule_clarification_par_tache(self):
        etat, faux = self.suspendue(CLARIFICATION, reponse("6 100 km"))
        self.assertEqual(M.reprendre(etat, "Vandor", CONSIGNE, outils_de_test(), faux), ("reponse", "6 100 km"))
        self.assertEqual(faux.appels, 3)

    def test_reprise_refusee(self):
        etat, faux = M.Etat("d"), Faux(reponse("ok"))
        with self.assertRaises(ValueError):
            M.reprendre(etat, "Vandor", CONSIGNE, outils_de_test(), faux)       # rien à reprendre
        suspendue, faux = self.suspendue()
        with self.assertRaises(ValueError):
            M.reprendre(suspendue, "   ", CONSIGNE, outils_de_test(), faux)     # réponse vide


class Etape7(unittest.TestCase):
    """verifier_reponse : refuser sans connaître la bonne réponse."""

    M_QUESTION = "Quel est le rayon de Vandor en mètres ?"

    def test_unite_demandee_presente(self):
        for texte in ("6 100 000 m", "6 100 000 mètres", "6100000m", "6 100 000 METRES"):
            with self.subTest(texte=texte):
                self.assertEqual(M.verifier_reponse(self.M_QUESTION, texte, []), [])

    def test_unite_absente_ou_differente(self):
        for texte in ("6 100 km", "6 100 kilomètres", "6 100 000", "6 100 000 m²", "elle m'a semblé grande 6 100 000"):
            with self.subTest(texte=texte):
                self.assertEqual(M.verifier_reponse(self.M_QUESTION, texte, []), ["unite_absente"])

    def test_pas_d_unite_demandee_pas_de_controle_d_unite(self):
        self.assertEqual(M.verifier_reponse("Quelle planète est tellurique ?", "Zorax", []), [])

    def test_reponse_vide(self):
        self.assertEqual(M.verifier_reponse(self.M_QUESTION, "  ", []), ["reponse_vide"])

    def test_nombre_contradictoire(self):
        observations = [("chercher", "rayon", PASSAGE), ("calculer", "6100-2400", "3700")]
        question = "De combien de kilomètres le rayon de Vandor dépasse-t-il celui de Zorax ?"
        self.assertEqual(M.verifier_reponse(question, "3 600 km", observations), ["nombre_contradictoire"])
        for bonne in ("3 700 km", "3700 km", "3 700,0 km"):
            with self.subTest(bonne=bonne):
                self.assertEqual(M.verifier_reponse(question, bonne, observations), [])

    def test_les_deux_refus_se_cumulent(self):
        observations = [("calculer", "6100*1000", "6100000")]
        self.assertEqual(M.verifier_reponse(self.M_QUESTION, "6 100 km", observations),
                         ["unite_absente", "nombre_contradictoire"])

    def test_limite_assumee_nombre_invente_non_detecte(self):
        # Variante « souple » : sans calcul, un nombre sorti de nulle part est accepté. Ce n'est pas un bug.
        self.assertEqual(M.verifier_reponse(self.M_QUESTION, "5 m", []), [])


class Etape8(unittest.TestCase):
    """Agent : l'assemblage, avec un seul point de contrôle."""

    QUESTION = "Quel est le rayon de Vandor en mètres ?"

    def test_scenario_outil_et_verification(self):
        faux = Faux(outil("chercher", "rayon Vandor"), outil("calculer", "6100*1000"), reponse("6 100 000 m"))
        agent = M.Agent(faux, outils_de_test(), CONSIGNE)
        etat, resultat = agent.demarrer(self.QUESTION)
        self.assertEqual((resultat, agent.codes_rejet, etat.statut), (("reponse", "6 100 000 m"), [], "terminee"))
        self.assertEqual([o.outil for o in etat.observations], ["chercher", "calculer"])

    def test_scenario_clarification_puis_reponse_verifiee(self):
        faux = Faux(CLARIFICATION, outil("chercher", "rayon Vandor"), outil("calculer", "6100*1000"), reponse("6 100 000 m"))
        agent = M.Agent(faux, outils_de_test(), CONSIGNE)
        etat, resultat = agent.demarrer("Et son rayon ?")
        self.assertEqual(resultat, ("clarification", "Quelle planète ?"))
        self.assertEqual(agent.reprendre(etat, "Vandor, en mètres"), ("reponse", "6 100 000 m"))

    def test_l_unite_precisee_par_la_clarification_compte(self):
        faux = Faux(CLARIFICATION, outil("chercher", "rayon Vandor"), reponse("6 100 km"))
        agent = M.Agent(faux, outils_de_test(), CONSIGNE)
        etat, _ = agent.demarrer("Et son rayon ?")
        self.assertEqual(agent.reprendre(etat, "Vandor, en mètres"), ("arret", "rejet"))
        self.assertEqual((agent.codes_rejet, etat.statut, etat.raison_arret), (["unite_absente"], "arretee", "rejet"))

    def test_une_reponse_refusee_n_est_pas_presentee(self):
        faux = Faux(outil("calculer", "6100*1000"), reponse("6 100 km"))
        agent = M.Agent(faux, outils_de_test(), CONSIGNE)
        etat, resultat = agent.demarrer(self.QUESTION)
        self.assertEqual(resultat, ("arret", "rejet"))
        self.assertEqual(agent.codes_rejet, ["unite_absente", "nombre_contradictoire"])

    def test_limite_le_verificateur_refuse_une_abstention_honnete(self):
        abstention = reponse("Je ne trouve pas cette information.")
        question = "Quel est le rayon de la planète Pluton en mètres ?"
        controle = M.Agent(Faux(outil("chercher", "rayon Pluton"), abstention), outils_de_test(), CONSIGNE)
        _, resultat = controle.demarrer(question)
        self.assertEqual((resultat, controle.codes_rejet), (("arret", "rejet"), ["unite_absente"]))
        libre = M.Agent(Faux(outil("chercher", "rayon Pluton"), abstention), outils_de_test(), CONSIGNE, verifier=False)
        self.assertEqual(libre.demarrer(question)[1], ("reponse", "Je ne trouve pas cette information."))

    def test_les_arrets_de_la_boucle_traversent_l_agent(self):
        agent = M.Agent(Faux("bonjour", "bonjour", "bonjour"), outils_de_test(), CONSIGNE)
        self.assertEqual(agent.demarrer("d")[1], ("arret", "erreurs de format"))
        self.assertEqual(agent.codes_rejet, [])


def lancer(reference=False, arguments=()):
    global M
    M = charger(reference)
    return unittest.main(module=sys.modules[__name__], argv=["tests", *arguments], verbosity=1, exit=False)


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--reference"]
    lancer("--reference" in sys.argv, arguments)
