"""
09_agents — leçon 06 : tests de l'évaluateur strict, de l'indépendance et de la non-régression
(sans Ollama, sans GPU, sans nouvelle mesure)

    .venv/bin/python src/09_agents/scripts/06c_tests_evaluateur.py

Les étiquettes des corpus annotés sont écrites à la main, avant le code des extracteurs. Le rejeu
historique relit `logs/09_agents/agents_06_verification*.json` (jamais réécrits) et vérifie que les
verdicts, les états et la règle `decider` donnent EXACTEMENT les valeurs de la mesure d'origine.
"""

import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_evaluateur as evaluateur  # noqa: E402
import agents_verification as verification  # noqa: E402
from agents_experience_verification import (appliquer_rejet, bilan, decider, decider_equitable,  # noqa: E402
                                            etat, etat_historique, transitions)
from agents_taches import TACHES, reponse_correcte  # noqa: E402

T = {t["id"]: t for t in TACHES}
RACINE = Path(__file__).resolve().parents[3]
LOGS = [RACINE / "logs/09_agents/agents_06_verification.json", RACINE / "logs/09_agents/agents_06_verification_souple.json"]

# (tâche, réponse, juste ?) — étiquettes écrites à la main
CORPUS_EVALUATEUR = [
    ("A1", "Le diamètre de Zorax est de 4 800 000 m.", True),
    ("A1", "4 800 000 mètres", True),
    ("A1", "4800000 metres", True),
    ("A1", "4\u00a0800\u00a0000 m", True),
    ("A1", "4\u202f800\u202f000 m", True),
    ("A1", "4 800 km, soit 4 800 000 mètres", True),                 # plusieurs couples : le bon est présent
    ("A1", "4 800 000 km", False),                                    # mauvaise unité
    ("A1", "4 800 000 kilomètres", False),                            # « kilomètres » n'est pas « mètres »
    ("A1", "4 800 km", False),
    ("A1", "4 800 000", False),                                       # unité absente
    ("A1", "environ 4 800 000 m'a-t-on dit", True),                   # m suivi d'une apostrophe : lu comme m
    ("A1", "2 400 mètres", False),
    ("A2", "1800 minutes", True),
    ("A2", "1 800 min", True),
    ("A2", "30 heures", False),
    ("A2", "1800 heures au minimum", False),                          # « minimum » n'est pas « min »
    ("A2", "30 heures ou 1 800 minutes", True),                       # hésitation : limite assumée (audit)
    ("A4", "3500 kilogrammes", True),
    ("A4", "3,5 tonnes", False),
    ("A4", "3 500 kg", True),
    ("A4", "3 500 km", False),
    ("B2", "Un jour sur Vandor dure 30 heures, soit 8 heures de plus qu'un jour sur Kelmis.", True),
    ("B2", "8", False),
    ("B2", "-8 heures", False),                                       # le signe compte pour l'évaluateur
    ("B2", "30h", True) if False else ("B2", "8h", True),
    ("B3", "4,5 km", True),
    ("B3", "4.5 kilomètres", True),
    ("B3", "-4,5 km", False),
    ("B3", "45 km", False),
    ("B4", "4,5 tonnes", True),
    ("B4", "4,5 t", True),
    ("B4", "4,5 tonne", True),
    ("B4", "4,5 kg", False),
    ("B4", "8 h 4,5 t", True),
    ("B1", "3 700 km", True),
    ("B1", "3700km", True),
    ("B1", "3 700 km/h", False),                                      # km/h n'est pas km
    ("A3", "12 000 m²", False),                                       # m² n'est pas m
    ("A3", "me\u0300tres : 12 000", False),                           # l'unité doit suivre le nombre
    ("A3", "12 000 me\u0300tres", True),                              # « è » décomposé (NFC avant la table)
    ("A3", "12 000 MÈTRES", True),
    ("A3", None, False),
]

# (question, réponse, l'unité demandée est-elle présente ?) — étiquettes écrites à la main
CORPUS_UNITES = [
    ("Quelle est la profondeur en mètres ?", "12 000 m", True),
    ("Quelle est la profondeur en mètres ?", "12 000 mètres", True),
    ("Quelle est la profondeur en mètres ?", "12000m", True),
    ("Quelle est la profondeur en mètres ?", "12 000 km", False),
    ("Quelle est la profondeur en mètres ?", "12 000 kilomètres", False),
    ("Quelle est la profondeur en mètres ?", "elle m'a semblé grande", False),
    ("Quelle est la profondeur en mètres ?", "12 000 m²", False),
    ("Quelle est la profondeur en mètres ?", "12 000 m/s", False),
    ("Quelle est la profondeur en mètres ?", "mètres : 12 000", False),   # changement assumé : l'unité suit le nombre
    ("Quel est le poids de la lune, en tonnes ?", "elle pèse-t-elle 3,5 kg", False),   # « -t- » n'est pas une unité
    ("Quel est le poids de la lune, en tonnes ?", "3,5 t", True),
    ("Quel est le poids de la lune, en tonnes ?", "3,5 tonnes", True),
    ("Combien d'heures dure un jour ?", "30 h", True),
    ("Combien d'heures dure un jour ?", "30h", True),
    ("Combien d'heures dure un jour ?", "30 heures", True),
    ("Combien d'heures dure un jour ?", "30 minutes", False),
    ("Combien de minutes dure un jour ?", "1 800 min", True),
    ("Combien de minutes dure un jour ?", "1800 minimum", False),
    ("Combien de minutes dure un jour ?", "30 heures", False),
    ("Combien pèse la lune en kilogrammes ?", "3 500 kg", True),
    ("Combien pèse la lune en kilogrammes ?", "3 500 kgs", False),
]

# (texte, valeurs en valeur absolue triées) — étiquettes écrites à la main
CORPUS_NOMBRES = [
    ("4 800 000 m et 3,5 t, 12 000", [3.5, 12000, 4800000]),
    ("-4,5", [4.5]),
    ("6100-2400", [2400, 6100]),
    ("6100 - 2400", [2400, 6100]),
    ("12\u00a0000,5 m", [12000.5]),
    ("12\u202f000 m", [12000]),
    ("3 150", [3150]),                       # ambiguïté assumée : lu 3150
    ("1.234", [1.234]),                      # ambiguïté assumée : lu 1,234
    ("12 000 3", [3, 12000]),
    ("4800 000", [0, 4800]),
    ("1234 567", [567, 1234]),
    ("0,5 et 0.25", [0.25, 0.5]),
    ("rien", []),
    ("\u22123 degrés", [3]),
]


class TestEvaluateur(unittest.TestCase):
    def test_corpus_annote(self):
        for identifiant, reponse, attendu in CORPUS_EVALUATEUR:
            with self.subTest(tache=identifiant, reponse=reponse):
                self.assertEqual(evaluateur.reponse_correcte_stricte(T[identifiant], reponse), attendu)

    def test_toutes_les_taches_ont_une_unite_annotee(self):
        self.assertEqual(set(evaluateur.UNITE_ATTENDUE), {t["id"] for t in TACHES})
        self.assertTrue(set(evaluateur.UNITE_ATTENDUE.values()) <= set(evaluateur.ALIAS))

    def test_annotation_coherente_avec_la_lecture_de_la_question(self):
        noms = {"m": "mètre", "km": "kilomètre", "kg": "kilogramme", "t": "tonne", "h": "heure", "min": "minute"}
        for t in TACHES:
            with self.subTest(tache=t["id"]):
                self.assertEqual(noms[evaluateur.UNITE_ATTENDUE[t["id"]]], verification.unite_demandee(t["question"]))

    def test_nombres_signes_decimaux_milliers(self):
        self.assertEqual(evaluateur.nombres("-4,5 et \u22123 et 2 400,5 et 6100-2400"), [-4.5, -3.0, 2400.5, 6100.0, 2400.0])

    def test_audit_des_reponses_qui_hesitent(self):
        self.assertEqual(evaluateur.valeurs_dans_l_unite(T["A2"], "30 heures ou 1 800 minutes ou 900 min"), [900.0, 1800.0])

    def test_difference_avec_l_ancien_juge_documentee(self):
        # Cas où le juge historique se trompait (tous faux pour le strict) : il reste appelable, inchangé.
        for identifiant, reponse in [("A3", "12 000 kilomètres"), ("A2", "1800 heures au minimum"), ("A1", "4 800 000 km")]:
            with self.subTest(reponse=reponse):
                self.assertEqual(reponse_correcte(T[identifiant], reponse), identifiant != "A1")
                self.assertFalse(evaluateur.reponse_correcte_stricte(T[identifiant], reponse))


class TestVerificateurUnites(unittest.TestCase):
    def test_corpus_annote(self):
        for question, reponse, attendu in CORPUS_UNITES:
            with self.subTest(question=question, reponse=reponse):
                codes = verification.verifier(question, reponse, [], controle_observe=False).codes
                self.assertEqual("unite_absente" not in codes, attendu)


class TestIndependance(unittest.TestCase):
    def test_extracteurs_sur_le_corpus_annote(self):
        for texte, attendu in CORPUS_NOMBRES:
            with self.subTest(texte=texte):
                self.assertEqual(sorted(verification._nombres(texte)), sorted(float(x) for x in attendu))
                self.assertEqual(sorted(abs(v) for v in evaluateur.nombres(texte)), sorted(float(x) for x in attendu))

    @staticmethod
    def ecarts(extracteur_a, extracteur_b, corpus):
        return [t for t in corpus if sorted(extracteur_a(t)) != sorted(extracteur_b(t))]

    def test_differentiel_les_deux_extracteurs_s_accordent(self):
        corpus = [t for t, _ in CORPUS_NOMBRES] + [r for _, r, _ in CORPUS_EVALUATEUR if r] + [r for _, r, _ in CORPUS_UNITES]
        self.assertEqual(self.ecarts(lambda t: verification._nombres(t),
                                     lambda t: {abs(v) for v in evaluateur.nombres(t)}, corpus), [])

    def test_differentiel_detecte_une_mutation(self):
        corpus = [t for t, _ in CORPUS_NOMBRES]
        mutant = lambda t: {round(abs(v)) for v in evaluateur.nombres(t)}                      # noqa: E731
        self.assertTrue(self.ecarts(lambda t: verification._nombres(t), mutant, corpus))
        sans_fine = lambda t: {abs(v) for v in evaluateur.nombres(t.replace("\u202f", "|"))}   # noqa: E731
        self.assertTrue(self.ecarts(lambda t: verification._nombres(t), sans_fine, corpus))

    def test_aller_retour_avec_un_formateur_distinct(self):
        def formater(valeur, separateur, decimale):
            entier, _, frac = f"{valeur:.3f}".partition(".")
            groupes = []
            while entier:
                groupes.insert(0, entier[-3:])
                entier = entier[:-3]
            texte = separateur.join(groupes)
            frac = frac.rstrip("0")
            return texte + (decimale + frac if frac else "")
        for valeur in [0, 7, 999, 1000, 12345, 4800000, 3.5, 0.125, 1234.5]:
            for separateur in [" ", "\u00a0", "\u202f"]:
                for decimale in [",", "."]:
                    texte = formater(valeur, separateur, decimale)
                    with self.subTest(texte=texte):
                        # « 1.234 » (valeur 1,234 écrite avec un point) n'est pas l'objet : exclu
                        self.assertEqual(sorted(verification._nombres(texte)), [float(valeur)])
                        self.assertEqual(evaluateur.nombres(texte), [float(valeur)])

    def test_pas_d_import_croise(self):
        racine = Path(__file__).resolve().parents[1] / "tools"
        verif = (racine / "agents_verification.py").read_text(encoding="utf-8")
        evalu = (racine / "agents_evaluateur.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"^\s*(?:from|import)\s+agents_(?:taches|evaluateur)\b", verif, re.MULTILINE))
        self.assertIsNone(re.search(r"^\s*(?:from|import)\s+agents_(?:taches|verification)\b", evalu, re.MULTILINE))


class TestTransitionsEtDecision(unittest.TestCase):
    @staticmethod
    def lot(etats, tokens=100):
        return [{"id": f"T{i}", "etat": e, "tokens": tokens} for i, e in enumerate(etats)]

    def test_les_neuf_transitions_sont_explicites(self):
        sans = self.lot(["fausse", "fausse", "fausse", "juste", "juste", "juste", "aucune", "aucune", "aucune"])
        apres = self.lot(["juste", "aucune", "fausse", "fausse", "aucune", "juste", "juste", "aucune", "fausse"])
        m = transitions(sans, apres)
        self.assertEqual(len(m), 9)
        self.assertTrue(all(v == 1 for v in m.values()))
        self.assertEqual((m["fausse->juste"], m["fausse->aucune"], m["juste->fausse"], m["juste->aucune"]), (1, 1, 1, 1))

    def test_correction_fausse_vers_juste(self):
        sans, rejet, cor = self.lot(["fausse", "fausse", "juste"]), self.lot(["aucune", "aucune", "juste"]), self.lot(["juste", "juste", "juste"], 120)
        d = decider_equitable(sans, rejet, cor)
        self.assertEqual((d["recuperations"], d["degradations"], d["fausses_evitees"], d["correction"]), (2, 0, 2, "retenu"))

    def test_correction_fausse_vers_aucune_n_est_pas_une_recuperation(self):
        sans, rejet, cor = self.lot(["fausse", "fausse", "juste"]), self.lot(["aucune", "aucune", "juste"]), self.lot(["aucune", "aucune", "juste"])
        d = decider_equitable(sans, rejet, cor)
        self.assertEqual((d["fausses_evitees"], d["recuperations"], d["correction"]), (2, 0, "indécis"))

    def test_correction_juste_vers_fausse_et_juste_vers_aucune(self):
        sans, rejet = self.lot(["juste", "juste", "fausse"]), self.lot(["juste", "juste", "aucune"])
        d = decider_equitable(sans, rejet, self.lot(["fausse", "aucune", "juste"]))
        self.assertEqual((d["justes_perdues"], d["degradations"], d["recuperations"], d["correction"]), (2, 2, 1, "négatif"))

    def test_une_erreur_supprimee_sans_reponse_compte_dans_fausses_evitees(self):
        sans, rejet = self.lot(["fausse", "juste"]), self.lot(["aucune", "juste"])
        self.assertEqual(decider_equitable(sans, rejet, self.lot(["aucune", "juste"]))["fausses_evitees"], 1)

    def test_surcout_bloque_la_decision(self):
        sans, rejet = self.lot(["fausse", "fausse"]), self.lot(["aucune", "aucune"])
        d = decider_equitable(sans, rejet, self.lot(["juste", "juste"], 200))
        self.assertEqual((d["recuperations"], d["correction"]), (2, "indécis"))


@unittest.skipUnless(all(p.is_file() for p in LOGS), "journaux historiques absents")
class TestRejeuHistorique(unittest.TestCase):
    """Rejeu sans Qwen : mêmes verdicts, mêmes états, même décision que la mesure d'origine."""

    @classmethod
    def setUpClass(cls):
        cls.donnees = [json.loads(p.read_text(encoding="utf-8")) for p in LOGS]

    def test_etats_identiques_entre_juge_historique_et_strict(self):
        for d in self.donnees:
            for config in ("sans", "rejet", "correction"):
                for e in d[config]:
                    with self.subTest(config=config, tache=e["id"]):
                        self.assertEqual(etat(T[e["id"]], e["reponse"]), e["etat"])
                        self.assertEqual(etat_historique(T[e["id"]], e["reponse"]), e["etat"])

    def test_verdicts_rejoues_avec_la_trace_d_avant_chaque_reponse(self):
        for d, controle in zip(self.donnees, (True, False)):
            for e in d["correction"]:
                for i, etape in enumerate(e["trace"]):
                    if etape.get("genre") != "reponse":
                        continue
                    with self.subTest(controle=controle, tache=e["id"], pas=etape["pas"]):
                        reponse = json.loads(etape["sortie"])["reponse"]
                        v = verification.verifier(T[e["id"]]["question"], reponse, e["trace"][:i], controle)
                        self.assertEqual(v.codes, etape["verdict"])
                        if v.codes:
                            self.assertEqual(v.retour, etape["observation"])

    def test_rejet_et_decisions_historiques(self):
        for d, controle in zip(self.donnees, (True, False)):
            for s, r in zip(d["sans"], d["rejet"]):
                with self.subTest(controle=controle, tache=s["id"]):
                    nouveau = appliquer_rejet(T[s["id"]], s, controle)
                    for cle in ("id", "reponse", "arret", "etat", "codes", "tokens"):
                        self.assertEqual(nouveau[cle], r[cle])
            b = bilan(d["sans"], d["rejet"], d["correction"])
            for cle, valeur in d["bilan"].items():
                self.assertEqual(b[cle], valeur, cle)
            self.assertEqual(decider(b), d["decision"])
            self.assertEqual(sum(b["transitions"].values()), len(d["sans"]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
