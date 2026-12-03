"""Vérifications de la leçon 00 sans Ollama ni GPU : tout l'accès réseau et système est simulé.

    .venv/bin/python src/09_agents/scripts/00b_tests_mesures.py
"""

import copy
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mesures_ollama as m  # noqa: E402


class TestTextes(unittest.TestCase):
    def test_texte_deterministe_et_graines_distinctes(self):
        self.assertEqual(m.fabriquer_texte(50, 1), m.fabriquer_texte(50, 1))
        self.assertEqual(len(m.fabriquer_texte(50, 1).split()), 50)
        premier_a = m.fabriquer_texte(50, 1).split()[0]
        premier_b = m.fabriquer_texte(50, 2).split()[0]
        self.assertNotEqual(premier_a, premier_b)

    def test_requete_repere_en_tete_et_num_predict(self):
        for profil in ("lecture", "redaction"):
            r = m.fabriquer_requete("r1", profil, 7, "ZX-41", 30)
            contenu = r["messages"][0]["content"]
            self.assertTrue(contenu.startswith("Le code secret est ZX-41."))
            self.assertEqual(r["num_predict"], m.PROFILS[profil]["num_predict"])
            self.assertEqual(r["repere"], "ZX-41")
            self.assertEqual(r["graine"], 7)
            self.assertEqual(r["num_ctx"], m.NUM_CTX)

    def test_calibration_converge(self):
        resultat = m.calibrer_mots(3000, lambda n: int(n * 1.4) + 20)
        self.assertTrue(resultat["dans_la_tolerance"])
        self.assertLessEqual(abs(resultat["tokens"] - 3000) / 3000, 0.03)
        self.assertLessEqual(resultat["essais"], 4)

    def test_calibration_hors_tolerance_signalee(self):
        resultat = m.calibrer_mots(3000, lambda n: 500)
        self.assertFalse(resultat["dans_la_tolerance"])

    def test_repere_retrouve(self):
        self.assertTrue(m.repere_retrouve("  le code est zx-41 ok", "ZX-41"))
        self.assertTrue(m.repere_retrouve("ZX-41", "ZX-41"))
        self.assertFalse(m.repere_retrouve("aucun code ici", "ZX-41"))


def _requete():
    return m.fabriquer_requete("r1", "redaction", 3, "AB-12", 20)


class TestAppel(unittest.TestCase):
    def test_succes(self):
        vus = {}

        def faux_post(url, corps, timeout):
            vus["url"], vus["corps"] = url, corps
            return {
                "message": {"content": "Le code secret est ab-12."},
                "done_reason": "stop",
                "prompt_eval_count": 90,
                "prompt_eval_duration": 2_000_000_000,
                "eval_count": 40,
                "eval_duration": 1_000_000_000,
                "load_duration": 5_000_000,
                "total_duration": 3_100_000_000,
            }

        e = m.appeler_chat(_requete(), _post=faux_post)
        self.assertTrue(vus["url"].endswith("/api/chat"))
        self.assertIs(vus["corps"]["stream"], False)
        self.assertTrue(e["http_ok"])
        self.assertIsNone(e["erreur"])
        self.assertTrue(e["repere_retrouve"])
        self.assertEqual(e["done_reason"], "stop")
        self.assertEqual(e["prompt_eval_count"], 90)
        self.assertEqual(e["prompt_eval_duration_ns"], 2_000_000_000)
        self.assertEqual(e["eval_count"], 40)
        self.assertEqual(e["eval_duration_ns"], 1_000_000_000)
        self.assertEqual(e["load_duration_ns"], 5_000_000)
        self.assertEqual(e["total_duration_ns"], 3_100_000_000)
        self.assertGreaterEqual(e["fin_s"], e["debut_s"])
        self.assertAlmostEqual(e["duree_mur_s"], e["fin_s"] - e["debut_s"], places=6)
        self.assertEqual(e["id"], "r1")

    def test_erreurs_sans_exception(self):
        def reseau(url, corps, timeout):
            raise ConnectionError("connexion refusée")

        def http(url, corps, timeout):
            raise OSError("HTTP Error 500: Internal Server Error")

        for faux in (reseau, http):
            e = m.appeler_chat(_requete(), _post=faux)
            self.assertFalse(e["http_ok"])
            self.assertTrue(e["erreur"])
            self.assertFalse(e["repere_retrouve"])
            self.assertIsNone(e["eval_count"])


class TestEtat(unittest.TestCase):
    def test_lire_ps_residence(self):
        faux = {"models": [
            {"name": "qwen3:8b", "size": 100, "size_vram": 100, "context_length": 4096,
             "expires_at": "2026-01-01T00:00:00Z"},
            {"name": "autre", "size": 100, "size_vram": 60, "expires_at": "x"},
        ]}
        ps = m.lire_ps(_get=lambda url: faux)["modeles"]
        self.assertTrue(ps[0]["residence_complete"])
        self.assertEqual(ps[0]["context_length"], 4096)
        self.assertFalse(ps[1]["residence_complete"])
        self.assertIsNone(ps[1]["context_length"])

    def test_lire_gpu(self):
        gpu = m.lire_gpu(_run=lambda args: "6000, 2000, 8192, 37\n")
        self.assertEqual(gpu, {"memoire_utilisee_mib": 6000, "memoire_libre_mib": 2000,
                               "memoire_totale_mib": 8192, "utilisation_pct": 37})

    def test_memoire_suffisante_aux_bornes(self):
        self.assertTrue(m.memoire_suffisante(7168))
        self.assertFalse(m.memoire_suffisante(7167))
        self.assertTrue(m.memoire_suffisante(7000, minimum_mib=7000))

    def test_echantillonneur(self):
        valeurs = iter(range(1000, 100000, 100))

        def lecture():
            v = next(valeurs)
            return {"memoire_utilisee_mib": v, "memoire_libre_mib": 0,
                    "memoire_totale_mib": 8192, "utilisation_pct": v % 100 + 5}

        ech = m.EchantillonneurGPU(0.01, _lire=lecture)
        self.assertIsNone(ech.pic_vram_mib)
        ech.start()
        time.sleep(0.15)
        echantillons = ech.stop()
        self.assertGreaterEqual(len(echantillons), 2)
        self.assertIn("t_s", echantillons[0])
        self.assertEqual(ech.pic_vram_mib, max(e["memoire_utilisee_mib"] for e in echantillons))
        self.assertEqual(ech.pic_utilisation_pct, max(e["utilisation_pct"] for e in echantillons))


class TestSeries(unittest.TestCase):
    def test_concurrent_ordre_thread_et_gain(self):
        requetes = [{"id": f"r{i}"} for i in range(3)]

        def appel(requete):
            time.sleep(0.2)
            return {"id": requete["id"]}

        t_conc, enr = m.lancer_concurrent(requetes, appel)
        self.assertEqual([e["id"] for e in enr], ["r0", "r1", "r2"])
        self.assertEqual([e["thread"] for e in enr], [0, 1, 2])
        self.assertLess(t_conc, 0.45)

        t_seq, enr_seq = m.lancer_sequentiel(requetes, appel)
        self.assertEqual([e["id"] for e in enr_seq], ["r0", "r1", "r2"])
        self.assertGreaterEqual(t_seq, 0.58)


class TestStatistiques(unittest.TestCase):
    def test_mediane(self):
        self.assertEqual(m.mediane([3, 1, 2]), 2)
        self.assertEqual(m.mediane([4, 1, 2, 3]), 2.5)

    def test_coefficient_variation(self):
        self.assertAlmostEqual(m.coefficient_variation([9, 10, 11]), 1 / 10)
        self.assertEqual(m.coefficient_variation([5]), 0.0)
        self.assertEqual(m.coefficient_variation([]), 0.0)
        with self.assertRaises(ValueError):
            m.coefficient_variation([-1, 1])

    def test_acceleration(self):
        self.assertAlmostEqual(m.acceleration(30, 20), 1.5)
        for t_conc in (0, -1):
            with self.assertRaises(ValueError):
                m.acceleration(30, t_conc)

    def test_debits(self):
        d = m.debits({"prompt_eval_count": 100, "prompt_eval_duration_ns": 2_000_000_000,
                      "eval_count": 30, "eval_duration_ns": 1_000_000_000})
        self.assertAlmostEqual(d["prefill_tok_s"], 50.0)
        self.assertAlmostEqual(d["decodage_tok_s"], 30.0)
        d = m.debits({"prompt_eval_count": 100, "prompt_eval_duration_ns": 0,
                      "eval_count": None, "eval_duration_ns": 5})
        self.assertIsNone(d["prefill_tok_s"])
        self.assertIsNone(d["decodage_tok_s"])
        self.assertIsNone(m.debits({"eval_count": 3})["decodage_tok_s"])


def _enregistrement():
    return {"http_ok": True, "erreur": None, "repere_retrouve": True,
            "load_duration_ns": 100_000_000}


def _ps(residence=True):
    return {"modeles": [{"name": "qwen3:8b", "size": 10, "size_vram": 10 if residence else 5,
                         "residence_complete": residence, "context_length": 4096,
                         "expires_at": "x"}]}


def _serie(t_seq, t_conc):
    return [{"t_seq": s, "t_conc": c,
             "enregistrements": [_enregistrement() for _ in range(6)],
             "ps_avant": _ps(), "ps_apres": _ps(), "pic_vram_mib": 7000}
            for s, c in zip(t_seq, t_conc)]


def _series_retenues():
    bon = _serie([130, 131, 129, 130, 132], [100, 101, 99, 100, 100])
    return {"lecture": copy.deepcopy(bon), "redaction": copy.deepcopy(bon)}


class TestResumeGeneration(unittest.TestCase):
    def test_longueur_et_debit(self):
        enr = [{"eval_count": 60, "eval_duration_ns": 2_000_000_000},   # 30 tok/s
               {"eval_count": 90, "eval_duration_ns": 3_000_000_000},   # 30 tok/s
               {"eval_count": 120, "eval_duration_ns": 4_000_000_000}]  # 30 tok/s
        g = m.resume_generation(enr)
        self.assertEqual(g["nb"], 3)
        self.assertEqual(g["eval_count_median"], 90)
        self.assertGreater(g["cv_eval_count"], 0.25)       # la longueur varie
        self.assertAlmostEqual(g["decodage_tok_s_median"], 30.0)
        self.assertAlmostEqual(g["cv_decodage"], 0.0)      # le débit est stable

    def test_champs_manquants_ignores(self):
        g = m.resume_generation([{"eval_count": None, "eval_duration_ns": 5}, {"eval_count": 10}])
        self.assertEqual(g["nb"], 0)
        self.assertIsNone(g["decodage_tok_s_median"])


class TestDecision(unittest.TestCase):
    def verifier(self, series, critere):
        r = m.evaluer_decision(series, np_confirme=True)
        invalides = [k for k, v in r["criteres"].items() if not v]
        self.assertEqual(invalides, [critere])
        self.assertEqual(r["verdict"], "non retenu")

    def test_retenu(self):
        r = m.evaluer_decision(_series_retenues(), np_confirme=True)
        self.assertEqual(set(r["criteres"]), set(range(1, 8)))
        self.assertTrue(all(r["criteres"].values()))
        self.assertEqual(r["verdict"], "retenu")

    def test_np_non_confirme(self):
        r = m.evaluer_decision(_series_retenues(), np_confirme=False)
        self.assertEqual(r["verdict"], "non concluant")

    def test_critere_1_seuil_propre_a_chaque_profil(self):
        s = _series_retenues()
        s["lecture"] = _serie([106] * 5, [100] * 5)  # S = 1,06 : suffisant en lecture (≥ 1,05)
        r = m.evaluer_decision(s, np_confirme=True)
        self.assertTrue(r["criteres"][1])
        self.assertEqual(r["verdict"], "retenu")
        s["redaction"] = _serie([106] * 5, [100] * 5)  # 1,06 < 1,25 : insuffisant en rédaction
        self.verifier(s, 1)

    def test_critere_1_lecture_sous_son_seuil(self):
        s = _series_retenues()
        s["lecture"] = _serie([104] * 5, [100] * 5)  # S = 1,04 < 1,05
        self.verifier(s, 1)
        self.assertEqual(m.SEUILS["s_median_min"], {"redaction": 1.25, "lecture": 1.05})

    def test_critere_2_lecture(self):
        s = _series_retenues()
        # médiane 1,10 (≥ 1,05) mais seulement 3 répétitions sur 5 avec S > 1
        s["lecture"] = _serie([110, 110, 110, 99, 99], [100, 100, 100, 100, 100])
        self.verifier(s, 2)

    def test_critere_2_pas_assez_de_repetitions_gagnantes(self):
        s = _series_retenues()
        # S = 1,25 trois fois (médiane acceptée) et 0,998 deux fois ; CV restent < 0,10
        s["redaction"] = _serie([125, 125, 125, 105.8, 105.8], [100, 100, 100, 106, 106])
        self.verifier(s, 2)

    def test_critere_3_dispersion(self):
        s = _series_retenues()
        s["lecture"] = _serie([200] * 5, [60, 100, 100, 100, 140])
        self.verifier(s, 3)

    def test_critere_4_repere_perdu(self):
        s = _series_retenues()
        s["lecture"][0]["enregistrements"][2]["repere_retrouve"] = False
        self.verifier(s, 4)

    def test_critere_4_erreur_http(self):
        s = _series_retenues()
        s["redaction"][1]["enregistrements"][0]["http_ok"] = False
        self.verifier(s, 4)

    def test_critere_5_modele_non_residant(self):
        for cle in ("ps_avant", "ps_apres"):
            s = _series_retenues()
            s["lecture"][3][cle] = _ps(residence=False)
            self.verifier(s, 5)

    def test_critere_6_pic_vram(self):
        s = _series_retenues()
        s["redaction"][0]["pic_vram_mib"] = m.SEUILS["pic_vram_max_mib"] + 1
        self.verifier(s, 6)
        s["redaction"][0]["pic_vram_mib"] = m.SEUILS["pic_vram_max_mib"]
        r = m.evaluer_decision(s, np_confirme=True)
        self.assertEqual(r["verdict"], "retenu")

    def test_critere_7_rechargement(self):
        s = _series_retenues()
        s["lecture"][0]["enregistrements"][4]["load_duration_ns"] = 1_500_000_000
        self.verifier(s, 7)


class TestPrefill(unittest.TestCase):
    JOURNAL = (
        "slot print_timing: id  0 | task 22 | prompt eval time =    1875.40 ms /  1007 tokens (x)\n"
        "slot print_timing: id  0 | task 71 | prompt eval time =      32.62 ms /     1 tokens (x)\n"
        "slot print_timing: id  0 | task 71 | prompt eval time =      32.62 ms /     1 tokens (x)\n"
        "slot print_timing: id  0 | task 119 | prompt eval time =     471.02 ms /   203 tokens (x)\n"
    )

    def test_lecture_sans_doublon(self):
        lignes = m.lire_lignes_prefill(self.JOURNAL)
        self.assertEqual([l["tokens"] for l in lignes], [1007, 1, 203])
        self.assertEqual(m.lire_lignes_prefill("format inconnu"), [])
        self.assertEqual(m.lire_lignes_prefill(None), [])

    def test_association_par_duree(self):
        lignes = m.lire_lignes_prefill(self.JOURNAL)
        enr = [{"prompt_eval_duration_ns": 1_875_399_000}, {"prompt_eval_duration_ns": 32_621_000},
               {"prompt_eval_duration_ns": 471_020_000}, {"prompt_eval_duration_ns": 99_000_000},
               {"prompt_eval_duration_ns": None}]
        r = m.associer_prefill(enr, lignes)
        self.assertEqual([a["statut"] for a in r], ["mesure", "mesure", "mesure", "absent", "absent"])
        self.assertEqual([a["tokens_journal"] for a in r[:3]], [1007, 1, 203])

    def test_association_ambigue_jamais_devinee(self):
        # deux requêtes de même durée pour une seule ligne, puis deux lignes pour une requête
        une_ligne = m.lire_lignes_prefill("task 5 | prompt eval time =    10.00 ms /   4 tokens")
        r = m.associer_prefill([{"prompt_eval_duration_ns": 10_000_000}] * 2, une_ligne)
        self.assertEqual([a["statut"] for a in r], ["ambigu", "ambigu"])
        deux = m.lire_lignes_prefill("task 5 | prompt eval time =    10.00 ms /   4 tokens\n"
                                     "task 6 | prompt eval time =    10.00 ms /   9 tokens")
        r = m.associer_prefill([{"prompt_eval_duration_ns": 10_000_000}], deux)
        self.assertEqual(r[0]["statut"], "ambigu")
        self.assertIsNone(r[0]["tokens_journal"])

    def test_estimation_et_debit_depuis_le_journal(self):
        # valeurs du journal : A 210 tokens / 453,76 ms ; B 203 tokens / 454,89 ms ; chaud 1 token / 33 ms
        paires = [(453_760_000, 210), (454_890_000, 203), (33_000_000, 1), (32_000_000, 1)]
        debit = m.debit_prefill(paires)
        self.assertAlmostEqual(debit, (210 + 203) / (0.45376 + 0.45489), places=6)
        self.assertAlmostEqual(debit, 454.6, delta=0.1)
        # les requêtes chaudes ne comptent pas, et le débit unitaire reste cohérent avec le journal
        self.assertAlmostEqual(m.debit_prefill([paires[0]]), 462.8, delta=0.1)
        self.assertAlmostEqual(m.debit_prefill([paires[1]]), 446.3, delta=0.1)
        self.assertIsNone(m.debit_prefill([paires[2], paires[3]]))
        self.assertIsNone(m.debit_prefill([(None, 500), (400_000_000, None)]))
        self.assertEqual(m.estimer_recalcules(453_760_000, debit), 206)
        self.assertEqual(m.estimer_recalcules(33_000_000, debit), 15)  # le journal dit 1 : estimation faussée
        self.assertEqual(m.estimer_recalcules(1_000_000, debit), 1)  # plancher
        self.assertIsNone(m.estimer_recalcules(None, debit))
        self.assertIsNone(m.estimer_recalcules(453_760_000, None))

    def test_debit_n_utilise_pas_prompt_eval_count(self):
        # 1 018 annoncés en 454 ms donnerait ≈ 2 240 tok/s : c'est le piège à ne pas retomber dedans
        self.assertLess(m.debit_prefill([(453_760_000, 210)]), 500)

    def test_etat_du_cache(self):
        self.assertEqual(m.etat_cache(1018, 1007), "froid")   # 11 tokens de début commun : toujours froid
        self.assertEqual(m.etat_cache(1018, 210), "partiel")
        self.assertEqual(m.etat_cache(1011, 203), "partiel")
        self.assertEqual(m.etat_cache(1011, 1), "chaud")
        self.assertIsNone(m.etat_cache(1011, None))
        self.assertIsNone(m.etat_cache(None, 5))


class TestJournal(unittest.TestCase):
    def test_ecrire_jsonl(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as dossier:
            chemin = Path(dossier) / "a" / "b" / "journal.jsonl"
            m.ecrire_jsonl(chemin, {"texte": "été à Noël", "n": 1})
            m.ecrire_jsonl(chemin, {"texte": "deuxième", "n": 2})
            brut = chemin.read_text(encoding="utf-8")
            self.assertIn("été à Noël", brut)
            lignes = brut.splitlines()
            self.assertEqual(len(lignes), 2)
            self.assertEqual(json.loads(lignes[1]), {"texte": "deuxième", "n": 2})


if __name__ == "__main__":
    unittest.main()
