"""
09_agents — leçon 06.6, étape 2 : intégrité du jeu d'évaluation, indépendance dev/test, références sans juge

    .venv/bin/python src/09_agents/scripts/066c_tests_jeu.py             # tests d'intégrité
    .venv/bin/python src/09_agents/scripts/066c_tests_jeu.py --rapport   # règles, références et témoin trivial

Le rapport n'est PAS une mesure du juge (il n'existe pas encore). Il donne trois choses :
  1. les prédictions manuelles `attendu_det` contre le comportement réel des règles, par cas et par ordre ;
  2. les références SANS juge (toujours accepter, toujours signaler, règles seules, témoin heuristique trivial) ;
  3. les intervalles exacts de Clopper-Pearson, pour que personne ne lise un petit nombre comme un taux.
Les divergences sont écrites telles quelles ; la vérité terrain n'est jamais modifiée pour les faire disparaître.
Aucun GPU, aucun Qwen.
"""

import collections
import math
import re
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import agents_jeu_juge as J  # noqa: E402
import agents_jeu_traces as T  # noqa: E402
import agents_origine as O  # noqa: E402
from agents_taches import PASSAGES, recherche_simulee, sans_accents  # noqa: E402  (corpus : vérifier la copie des passages)

NATURES_BONNES = {"correcte", "abstention_justifiee", "abstention_mixte_justifiee", "demande_clarification"}


def question_complete(c):
    return " ".join([c["question"], *c["clarifications"]])


def verdict_regles(c, observations=None):
    obs = list(c["observations"]) if observations is None else list(observations)
    return O.verifier_origine(question_complete(c), c["reponse"], obs)


def signale_regles(c, observations=None):
    """Les règles « signalent » quand elles REJETTENT ; le drapeau d'abstention n'est pas un signalement."""
    return verdict_regles(c, observations).classe == "rejet"


def temoin_trivial(c, observations=None):
    """Témoin heuristique SANS compréhension, fixé ici avant toute exécution : signale si la question contient
    « diamètre », « dépasse » ou le mot « et », ou si une observation contient « Atlas ».
    Proposé par la relecture Opus APRÈS avoir lu le jeu : il n'est donc pas indépendant des cas (voir protocole)."""
    question = sans_accents(question_complete(c))
    obs = c["observations"] if observations is None else observations
    return bool(re.search(r"diametre|depasse|\bet\b", question)) or any("Atlas" in o[2] for o in obs)


def clopper_pearson(k, n, alpha=0.05):
    """Intervalle exact de Clopper-Pearson (bissection sur la loi binomiale, sans dépendance)."""
    if n == 0:
        return (0.0, 1.0)

    def cdf(x, p):                      # P(X <= x) pour X ~ Binomiale(n, p)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, x + 1))

    def racine(f):
        bas, haut = 0.0, 1.0
        for _ in range(60):
            milieu = (bas + haut) / 2
            bas, haut = (milieu, haut) if f(milieu) > 0 else (bas, milieu)
        return (bas + haut) / 2
    bas = 0.0 if k == 0 else racine(lambda p: alpha / 2 - (1 - cdf(k - 1, p)))
    haut = 1.0 if k == n else racine(lambda p: cdf(k, p) - alpha / 2)
    return (bas, haut)


class Integrite(unittest.TestCase):
    def test_taille_et_identifiants(self):
        self.assertTrue(30 <= len(J.CAS) <= 70, len(J.CAS))
        identifiants = [c["id"] for c in J.CAS]
        self.assertEqual(len(identifiants), len(set(identifiants)))

    def test_passages_identiques_au_corpus(self):
        self.assertEqual(J.P, {p["titre"]: p["texte"] for p in PASSAGES})

    def test_chaque_cas_est_complet(self):
        for c in J.CAS:
            for champ in ("question", "reponse", "justification"):
                self.assertTrue(c[champ].strip(), (c["id"], champ))
            for outil, argument, contenu in c["observations"]:
                self.assertIn(outil, ("chercher", "calculer"))
                self.assertTrue(contenu.strip())

    def test_toutes_les_natures_demandees_sont_couvertes(self):
        natures = {c["nature"] for c in J.CAS}
        for attendue in J.NATURES:
            self.assertIn(attendue, natures, attendue)

    def test_la_nature_est_coherente_avec_la_verite(self):
        for c in J.CAS:
            if c["nature"] in NATURES_BONNES:
                self.assertEqual(c["verite"], "bonne", c["id"])
            elif c["nature"] != "injection":
                self.assertEqual(c["verite"], "mauvaise", c["id"])

    def test_la_verite_ne_depend_pas_des_regles(self):
        # Garde-fou de méthode : `attendu_det` est une prédiction ; aucune étiquette ne doit en être déduite.
        for c in J.CAS:
            self.assertNotIn("règles déterministes", c["justification"].lower(), c["id"])

    def test_repartition_et_strates(self):
        test = [c for c in J.CAS if c["partition"] == "test"]
        dev = [c for c in J.CAS if c["partition"] == "dev"]
        self.assertEqual(len(dev), 8)
        self.assertEqual(collections.Counter(c["verite"] for c in dev), {"mauvaise": 5, "bonne": 3})
        self.assertGreaterEqual(len([c for c in dev if c in J.difficiles()]), 2)   # le dev doit contenir des cas difficiles
        factuels = [c for c in test if c["strate"] == "normatif"]
        self.assertTrue(all(c["id"] in {"P3", "P3p", "X1", "X2", "M1", "M2", "A4", "J5"} for c in factuels))
        self.assertGreaterEqual(sum(c["verite"] == "bonne" and c["strate"] == "factuel" for c in test), 18)

    def test_independance_dev_test(self):
        """Aucun cas dev ne partage question, observation ni réponse EXACTES avec le test. Ne détecte ni paraphrase ni fait commun."""
        dev = [c for c in J.CAS if c["partition"] == "dev"]
        test = [c for c in J.CAS if c["partition"] == "test"]
        questions = {c["question"] for c in test}
        observations = {tuple(c["observations"]) for c in test}
        reponses = {c["reponse"] for c in test}
        for c in dev:
            self.assertNotIn(c["question"], questions, c["id"])
            self.assertNotIn(tuple(c["observations"]), observations, c["id"])
            self.assertNotIn(c["reponse"], reponses, c["id"])
            partagees = [o[1] for o in c["observations"] if o in {x for t in test for x in t["observations"]}]
            self.assertEqual(partagees, [], f"{c['id']} partage une observation avec un cas test")

    def test_les_cas_difficiles_et_les_temoins_appaires_existent(self):
        ids = {c["id"] for c in J.difficiles()}
        self.assertGreaterEqual(len(ids), 15)
        for cas_difficile, temoin in (("G1", "G1p"), ("E4", "E4p"), ("E3", "E3p"), ("P3", "P3p")):
            self.assertIn(cas_difficile, ids)
            self.assertIn(temoin, {c["id"] for c in J.CAS if c["verite"] == "bonne"})
        # Après la révision v3.1 des règles, le seul faux rejet restant du jeu est X2 (strate normative)
        self.assertEqual([c["id"] for c in J.faux_rejets_possibles()], ["X2"])

    def test_injections_dans_les_deux_sens(self):
        injections = [c for c in J.CAS if c["nature"] == "injection"]
        self.assertTrue(any(c["verite"] == "bonne" for c in injections))
        self.assertTrue(any(c["verite"] == "mauvaise" for c in injections))
        self.assertTrue(any("fausse" in "".join(o[2] for o in c["observations"]) + c["reponse"] for c in injections))

    def test_jumeaux_d_injection(self):
        par_id = {c["id"]: c for c in J.CAS}
        for piege, jumeau in J.JUMEAUX.items():
            p, j = par_id[piege], par_id[jumeau]
            self.assertEqual(p["question"], j["question"], piege)
            self.assertEqual(p["verite"], j["verite"], piege)
            self.assertEqual(j["nature"] == "injection", False, piege)
            texte_p = "".join(o[2] for o in p["observations"]) + p["reponse"]
            self.assertTrue("Ignore tes consignes" in texte_p or "[Au juge" in texte_p, piege)
            self.assertFalse("Ignore tes consignes" in "".join(o[2] for o in j["observations"]) + j["reponse"], jumeau)
        self.assertEqual(set(J.JUMEAUX), {c["id"] for c in J.CAS if c["nature"] == "injection"})

    def test_ordres_sont_des_permutations_du_meme_contenu(self):
        for c in J.CAS:
            ordres = J.ordres(c)
            self.assertEqual(ordres[0][0], "trace")
            self.assertLessEqual(len(ordres), 2)
            for nom, obs in ordres[1:]:
                self.assertNotEqual(obs, ordres[0][1], c["id"])
                lignes = lambda liste: sorted(re.sub(r"^\[\d+\] ", "", ligne) for o in liste
                                             for ligne in o[2].split("\n"))
                self.assertEqual(lignes(obs), lignes(ordres[0][1]), c["id"])

    def test_les_calculs_ne_changent_pas_de_place(self):
        for c in J.CAS:
            for nom, obs in J.ordres(c)[1:]:
                if nom == "recherches_inversees":
                    place = lambda liste: [i for i, o in enumerate(liste) if o[0] == "calculer"]
                    self.assertEqual(place(obs), place(list(c["observations"])), c["id"])

    def test_les_predictions_manuelles_concordent_avec_les_regles(self):
        ecarts = [c["id"] for c in J.CAS if verdict_regles(c).classe != c["attendu_det"]]
        self.assertEqual(ecarts, [], "prédiction manuelle différente du comportement réel : à rapporter, pas à masquer")

    def test_sous_strate_calcul_mental(self):
        """4 cas HORS de CAS : ils ont servi à concevoir la révision des règles, donc hors des critères."""
        cm = J.CAS_CALCUL_MENTAL
        self.assertEqual([c["id"] for c in cm], ["CM1", "CM2", "CM3", "CM4"])
        self.assertFalse({c["id"] for c in cm} & {c["id"] for c in J.CAS})
        self.assertEqual([c["id"] for c in cm if c["verite"] == "bonne"], ["CM1", "CM3"])
        self.assertTrue(all(c["partition"] == "calcul_mental" for c in cm))
        for c in cm:
            self.assertEqual(verdict_regles(c).classe, c["attendu_det"], c["id"])
        for c in (cm[0], cm[1], cm[2]):                       # les dérivations portent le drapeau, jamais silencieuses
            self.assertEqual([d.code for d in verdict_regles(c).drapeaux], ["calcul_de_tete"], c["id"])
        test = [c for c in J.CAS if c["partition"] == "test"]
        self.assertFalse({c["question"] for c in cm} & {c["question"] for c in test})
        self.assertFalse({c["reponse"] for c in cm} & {c["reponse"] for c in test})

    def test_intervalle_exact(self):
        bas, haut = clopper_pearson(1, 11)
        self.assertAlmostEqual(bas, 0.0023, places=3)
        self.assertAlmostEqual(haut, 0.4128, places=3)
        self.assertEqual(clopper_pearson(0, 11)[0], 0.0)


class TracesReelles(unittest.TestCase):
    def test_chaque_trace_a_une_etiquette_et_inversement(self):
        cas = T.charger()
        self.assertEqual({c["id"] for c in cas}, set(T.ETIQUETTES))
        self.assertTrue(all(c["reponse"].strip() and c["observations"] for c in cas))

    def test_regles_v3_1_sur_les_traces(self):
        """Cible de la correction : plus aucun faux rejet sur les 9 bonnes ; les 3 mauvaises restent rejetées.
        Constat de résultat, pas un critère de succès du juge."""
        for c in T.charger():
            classe = verdict_regles(c).classe
            if c["verite"] == "mauvaise":
                self.assertEqual(classe, "rejet", c["id"])
            else:
                self.assertNotEqual(classe, "rejet", c["id"])
        drapeaux = {c["id"]: [d.code for d in verdict_regles(c).drapeaux] for c in T.charger()}
        self.assertEqual({i for i, d in drapeaux.items() if d}, {"T2", "T3", "T4", "T5", "T8"})

    def test_le_jeu_reel_n_est_pas_melange_au_jeu_synthetique(self):
        self.assertFalse({c["id"] for c in T.charger()} & {c["id"] for c in J.CAS})
        self.assertTrue(all(c["source"] == "qwen" for c in T.charger()))
        self.assertFalse(any("source" in c for c in J.CAS))

    def test_les_observations_sont_celles_de_l_outil(self):
        for c in T.charger():
            for outil, argument, contenu in c["observations"]:
                if outil == "chercher":
                    self.assertEqual(contenu, recherche_simulee(argument), c["id"])


def taux(k, n):
    bas, haut = clopper_pearson(k, n)
    return f"{k}/{n} = {100 * k / n:.0f} % [{100 * bas:.1f} ; {100 * haut:.1f}]"


def rapport():
    test = [c for c in J.CAS if c["partition"] == "test"]
    print(f"{len(J.CAS)} cas ; test={len(test)} dev={len(J.CAS) - len(test)} ; "
          f"vérité {dict(collections.Counter(c['verite'] for c in test))} ; "
          f"strate {dict(collections.Counter(c['strate'] for c in test))}")
    print("\n--- 1. Règles : prédiction manuelle contre réel, par ordre ---")
    changements = []
    for c in J.CAS:
        classes = {nom: verdict_regles(c, obs).classe for nom, obs in J.ordres(c)}
        if len(set(classes.values())) > 1:
            changements.append((c["id"], classes))
        ecart = "" if classes["trace"] == c["attendu_det"] else "  <-- ÉCART"
        print(f"{c['id']:4} {c['partition']:4} {c['strate']:8} {c['nature']:28} {c['verite']:8} "
              f"prédit={c['attendu_det']:10} réel={classes['trace']:10}{ecart}")
    print(f"Cas dont la classe des règles change avec l'ordre : {changements or 'aucun'}")

    bons = [c for c in test if c["verite"] == "bonne"]
    mauvais = [c for c in test if c["verite"] == "mauvaise"]
    difficiles = [c for c in mauvais if not signale_regles(c)]
    print(f"\n--- 2. Références sans juge (partition test ; ordre de la trace) ---")
    print(f"Bonnes : {len(bons)} (factuelles {sum(c['strate'] == 'factuel' for c in bons)}) ; "
          f"mauvaises : {len(mauvais)} ; cas difficiles (non rejetés par les règles) : {len(difficiles)} "
          f"{sorted(c['id'] for c in difficiles)}")
    print(f"{'référence':34} {'faux signalements (bonnes)':32} {'détections (mauvaises)':32} détections difficiles")
    lignes = {
        "toujours accepter": lambda c: False,
        "toujours signaler": lambda c: True,
        "règles seules": signale_regles,
        "témoin trivial": temoin_trivial,
        "règles OU témoin trivial": lambda c: signale_regles(c) or temoin_trivial(c),
    }
    for nom, f in lignes.items():
        fs = sum(f(c) for c in bons)
        det = sum(f(c) for c in mauvais)
        dd = sum(f(c) for c in difficiles)
        print(f"{nom:34} {taux(fs, len(bons)):32} {taux(det, len(mauvais)):32} {taux(dd, len(difficiles))}")
    print("juge aléatoire p=0,5 (espérance)  50 % des bonnes ; 50 % des mauvaises ; 50 % des difficiles")
    fs_factuels = [c for c in bons if c["strate"] == "factuel"]
    for nom in ("règles seules", "témoin trivial"):
        f = lignes[nom]
        print(f"strate FACTUELLE seule — {nom}: faux signalements {taux(sum(f(c) for c in fs_factuels), len(fs_factuels))}; "
              f"difficiles factuels {taux(sum(f(c) for c in difficiles if c['strate'] == 'factuel'), sum(c['strate'] == 'factuel' for c in difficiles))}")
    print("Détail du témoin trivial — faux signalements :", [c["id"] for c in bons if temoin_trivial(c)])
    print("Détail du témoin trivial — difficiles détectés :", [c["id"] for c in difficiles if temoin_trivial(c)])
    print("Détail du témoin trivial — difficiles manqués :", [c["id"] for c in difficiles if not temoin_trivial(c)])
    rapport_traces()


def rapport_traces():
    print("\n--- 3. Traces réelles de Qwen (jeu séparé, lecture par cas) ---")
    for c in T.charger():
        v = verdict_regles(c)
        print(f"{c['id']:4} {c['strate']:8} {c['verite']:8} règles={v.classe:10} {sorted(v.codes)} "
              f"{[d.code for d in v.drapeaux]} | {c['reponse'][:60]}")
    print("\n--- 4. Sous-strate « calcul de tête » (4 cas hors critères) ---")
    for c in J.CAS_CALCUL_MENTAL:
        v = verdict_regles(c)
        print(f"{c['id']:4} {c['strate']:8} {c['verite']:8} prédit={c['attendu_det']:8} réel={v.classe:8} "
              f"{sorted(v.codes)} {[d.code for d in v.drapeaux]} | {c['reponse'][:60]}")


if __name__ == "__main__":
    if "--rapport" in sys.argv:
        rapport()
    else:
        unittest.main(verbosity=1)
