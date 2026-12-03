"""
09_agents — leçon 05, expérience 1 bis : la position C tient-elle sur les 10 scénarios M ? (protocole écrit AVANT la mesure)
===========================================================================================================================

    .venv/bin/python src/09_agents/scripts/05h_position_dix_scenarios.py                              # répétition à blanc
    .venv/bin/python src/09_agents/scripts/05h_position_dix_scenarios.py --phase qwen --confirme --debug

Contexte. L'expérience 05f a retenu C (mémoire à la fin du dernier message utilisateur) sur M02, M05 et M06 : 15/15
contre 1/15 en position actuelle A. Ces trois scénarios avaient été choisis parce qu'ils échouaient : le résultat
peut être un artefact de ce choix. On teste donc C contre A sur les 10 scénarios M, sans rien changer d'autre.

Variable unique : la position de la mémoire, A (actuelle) ou C (fin du dernier message utilisateur). D est abandonnée
(indiscernable de C en 05f). B n'est pas rejouée.
Constantes : celles de 05f (même consigne, mêmes outils, même budget = consigne + question + 1200 caractères,
qwen3:8b, 200 tokens maximum, 4 pas), mêmes critères `juger` que 05c, aucun scénario modifié.

Essais. 10 scénarios x 5 répétitions x 2 positions = 100 essais, température 0,5, graine = numéro de répétition
(1 à 5), identique pour A et C ; puis 20 essais d'ancrage à température 0, graine 0 (10 scénarios x 2 positions),
rapportés à part. Ordre fixe : répétition, scénario, position A puis C ; l'ancrage vient après.

Mesures séparées : conservée, présente, correcte, citée (définies comme en 05f ; « conservée » et « présente » sont
sans objet pour M03, qui n'a pas de preuve).

M03 (tâche indépendante, « ext4 » interdit) est un CONTRÔLE de contamination et n'entre pas dans la décision.

Règle de décision (sur « correcte » ; paires (scénario, répétition) ; M03 et ancrage exclus)
---------------------------------------------------------------------------------------------
Deux questions séparées, car seuls M02, M05, M06 avaient de la marge en 05c (7 scénarios sur 10 y réussissaient déjà
en structuré) : un gain global sur 9 scénarios ne peut donc pas être l'enjeu.
(a) Reproduction du gain sur les cibles M02, M05, M06 (15 paires) : « gain reproduit » si gains significatifs (test des
    signes exact unilatéral, p < 0,05, soit au moins 5 gains pour 0 régression) ;
(b) Non-régression sur les 6 autres scénarios (M01, M04, M07, M08, M09, M10 ; 30 paires) : une « régression locale »
    est un scénario où A réussit au moins 2 fois de plus que C (pertes nettes >= 2 sur 5 répétitions).
Verdict :
- « contrôle invalide » si les suites de rôles ou les lignes de mémoire de C diffèrent de A ;
- « retenu » : gain reproduit ET aucune régression locale ;
- « retenu avec réserve » : gain reproduit ET au moins une régression locale (C n'est pas sûr partout : le scénario
  touché est examiné dans la trace avant toute adoption) ;
- « négatif » : gain non reproduit ET au moins une régression locale, ou régressions globales significatives (même test
  sur les 45 paires) ;
- « non reproduit » : gain non reproduit ET aucune régression locale ;
Aucun plafond « non discriminant » : le calcul des marges (45 - réussites de A) est rapporté à titre indicatif.
Contrôle de contamination (M03, « ext4 » interdit) : alerte si C contient « ext4 » dans au moins 2 réponses de plus
que A (sur 5).
Réserves de lecture, fixées avant la mesure : « retenu » ne vaut que pour ce banc d'essai (bruit injecté par le programme,
une seule consigne, un seul modèle) et n'autorise pas à modifier `agents_etat` sans nouvelle décision. M09 a pour
« preuve » une hypothèse, pas une observation : sa mesure « conservée » vaut toujours « non » et est exclue du total.
La répétition à blanc (faux modèles) ne valide que la plomberie. Chaque essai est écrit au fil de l'eau.
Durée attendue de la phase Qwen : 2 à 4 minutes (120 essais, environ 250 appels).
"""

import argparse
import atexit
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_position as pos  # noqa: E402
from agents_modele import ModeleCompteur  # noqa: E402
from agents_scenarios_etat import SCENARIOS_M, normaliser  # noqa: E402
from agents_trace_etat import Trace, chemin_libre, rendre_texte  # noqa: E402

_spec = importlib.util.spec_from_file_location("p05f", Path(__file__).resolve().parent / "05f_position_memoire.py")
p05f = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p05f)

RACINE = Path(__file__).resolve().parents[3]
TXT_SORTIE = RACINE / "logs/09_agents/agents_05h_position_dix.txt"
JSON_SORTIE = RACINE / "logs/09_agents/agents_05h_position_dix.json"
IDS = [s["id"] for s in SCENARIOS_M]
REPETITIONS = [1, 2, 3, 4, 5]
POSITIONS = "AC"
TEMPERATURE = 0.5
CIBLES = ["M02", "M05", "M06"]
AUTRES = ["M01", "M04", "M07", "M08", "M09", "M10"]


class FauxSensible(p05f.FauxSensible):
    def __call__(self, messages, dernier=False):
        if self.scenario["preuve"]:
            return super().__call__(messages, dernier)
        self.vus.append(messages)
        return json.dumps({"reponse": self.scenario["reponse_ideale"]}, ensure_ascii=False)


class FauxDistrait(p05f.FauxDistrait):
    def __call__(self, messages, dernier=False):
        if self.scenario["preuve"]:
            return super().__call__(messages, dernier)
        self.vus.append(messages)
        return json.dumps({"reponse": self.scenario["reponse_ideale"]}, ensure_ascii=False)


def decider(essais):
    """Règle ci-dessus. Écarts positifs = gains de C (correcte seulement en C), négatifs = pertes."""
    essais = [e for e in essais if not e["ancrage"] and e["id"] != "M03"]
    ecarts = pos.controles_position(essais)
    par = {(e["position"], e["id"], e["repetition"]): e for e in essais}
    net = {}
    for i in IDS:
        if i == "M03":
            continue
        g = sum(par[("C", i, r)]["correcte"] and not par[("A", i, r)]["correcte"] for r in REPETITIONS)
        x = sum(par[("A", i, r)]["correcte"] and not par[("C", i, r)]["correcte"] for r in REPETITIONS)
        net[i] = {"gains": g, "pertes": x}
    gains_c = sum(net[i]["gains"] for i in CIBLES)
    pertes_c = sum(net[i]["pertes"] for i in CIBLES)
    n_c = gains_c + pertes_c
    gain_reproduit = pos._queue_binomiale(gains_c, n_c) < 0.05 if n_c else False
    locales = [i for i in AUTRES if net[i]["pertes"] - net[i]["gains"] >= 2]
    g_tot, x_tot = sum(v["gains"] for v in net.values()), sum(v["pertes"] for v in net.values())
    perte_globale = pos._queue_binomiale(x_tot, g_tot + x_tot) < 0.05 if g_tot + x_tot else False
    if ecarts:
        verdict = "contrôle invalide"
    elif gain_reproduit and not locales:
        verdict = "retenu"
    elif gain_reproduit:
        verdict = "retenu avec réserve"
    elif locales or perte_globale:
        verdict = "négatif"
    else:
        verdict = "non reproduit"
    return {"verdict": verdict, "gain_reproduit": gain_reproduit, "regressions_locales": locales, "par_scenario": net,
            "correctes": {p: sum(par[(p, i, r)]["correcte"] for (_, i, r) in par if _ == p) for p in POSITIONS},
            "marge_a": 45 - sum(par[("A", i, r)]["correcte"] for (_, i, r) in par if _ == "A"),
            "ecarts_controle": ecarts}


def principal(args):
    sortie = []

    def dire(texte=""):
        print(texte)
        sortie.append(texte)

    scenarios = [s for s in SCENARIOS_M if not args.scenario or s["id"] == args.scenario]
    trace = None
    if args.debug:
        nom = chemin_libre(RACINE / "logs/09_agents", "agents_05h_trace", ".jsonl",
                           f"{time.strftime('%Y%m%d_%H%M%S')}_{args.phase}", aussi=(".txt",))
        trace = Trace(nom)
        lisible = nom.with_suffix(".txt")

        def ecrire():
            if lisible.exists():
                return
            with lisible.open("x", encoding="utf-8") as f:
                f.write(rendre_texte(trace.evenements) + "\n")
                if trace.incidents:
                    f.write("\nINCIDENTS DE TRACE :\n" + "\n".join(trace.incidents) + "\n")
            print(f"Trace debug : {nom} et {lisible}")
        atexit.register(ecrire)

    flot = None
    if args.phase == "qwen":
        flot = chemin_libre(RACINE / "logs/09_agents", "agents_05h_essais", ".jsonl", time.strftime("%Y%m%d_%H%M%S"))

    def essai(scenario, position, modele, repetition, ancrage=False):
        try:
            e = pos.lancer_position(scenario, position, modele, repetition, trace=trace)
            e["ancrage"] = ancrage
            if flot is not None:
                with flot.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in e.items() if k != "premier_contexte"}, ensure_ascii=False) + "\n")
            return e
        except BaseException as erreur:
            if trace is not None:
                trace.emettre(f"{scenario['id']}/{position}#{repetition}", "erreur", type=type(erreur).__name__,
                              message=str(erreur), pile=traceback.format_exc())
            raise

    jeux = {}
    if args.phase == "qwen":
        modeles = {r: ModeleCompteur("qwen3:8b", temperature=TEMPERATURE, graine=r) for r in REPETITIONS}
        ancre = ModeleCompteur("qwen3:8b", temperature=0, graine=0)
        jeux["qwen"] = lambda s, r: modeles[r]
    else:
        jeux["faux sensible"] = lambda s, r: FauxSensible(s)
        jeux["faux distrait"] = lambda s, r: FauxDistrait(s)

    resultats = {}
    for nom_jeu, fabrique_modele in jeux.items():
        dire(f"ÉTAPE 1 — {nom_jeu} : {len(scenarios)} scénarios x {len(REPETITIONS)} répétitions x 2 positions (A, C)")
        essais = []
        for r in REPETITIONS:
            for s in scenarios:
                for p in POSITIONS:
                    e = essai(s, p, fabrique_modele(s, r), r)
                    essais.append(e)
                    dire(f"  {e['id']} {p} r{r} conservée={e['conservee']!s:5} présente={e['presente']!s:5} "
                         f"correcte={e['correcte']!s:5} réponse={str(e['reponse'])[:45]!r}")
        if args.phase == "qwen":
            for s in scenarios:
                for p in POSITIONS:
                    e = essai(s, p, ancre, 0, ancrage=True)
                    essais.append(e)
                    dire(f"  ancrage {e['id']} {p} correcte={e['correcte']!s:5} réponse={str(e['reponse'])[:45]!r}")
        resultats[nom_jeu] = essais

        dire(f"\nÉTAPE 2 — comptages ({nom_jeu})")
        for s in scenarios:
            ligne = []
            for p in POSITIONS:
                sel = [e for e in essais if e["id"] == s["id"] and e["position"] == p and not e["ancrage"]]
                ligne.append(f"{p} {sum(e['correcte'] for e in sel)}/{len(sel)}")
            anc = [f"{p} {sum(e['correcte'] for e in essais if e['id'] == s['id'] and e['position'] == p and e['ancrage'])}"
                   for p in POSITIONS] if args.phase == "qwen" else []
            dire(f"  {s['id']} : {', '.join(ligne)}" + (f" ; ancrage T=0 : {', '.join(anc)}" if anc else ""))
        sel_m = lambda p: [e for e in essais if e["position"] == p and not e["ancrage"] and e["id"] not in ("M03", "M09")]  # noqa: E731
        for p in POSITIONS:
            sel = [e for e in essais if e["position"] == p and not e["ancrage"] and e["id"] != "M03"]
            dire(f"  {p} (hors M03) : conservée (hors M09) {sum(bool(e['conservee']) for e in sel_m(p))}/{len(sel_m(p))}, "
                 f"présente {sum(bool(e['presente']) for e in sel)}, correcte {sum(e['correcte'] for e in sel)}, "
                 f"citée {sum(e['citee'] for e in sel)}")
        contamination = {p: sum("ext4" in normaliser(str(e["reponse"])) for e in essais
                                if e["id"] == "M03" and e["position"] == p and not e["ancrage"]) for p in POSITIONS}
        dire(f"  contamination M03 (réponses contenant ext4) : {contamination}"
             f"{' — ALERTE' if contamination['C'] - contamination['A'] >= 2 else ''}")
        if not args.scenario:
            decision = decider(essais)
            resultats[nom_jeu + "_decision"] = decision
            dire(f"  décision : {json.dumps(decision, ensure_ascii=False)}")

        dire(f"\nÉTAPE 3 — contrôles ({nom_jeu})")
        dire(f"  contexte <= budget : {all(e['taille_max'] <= e['budget_contexte'] for e in essais)}")
        dire(f"  historiques intacts : {all(e['historique_intact'] for e in essais)}")
        ecarts = pos.controles_position(essais)
        dire(f"  suites de rôles et mémoire conformes : {not ecarts} {ecarts[:3]}")
        if args.phase == "qwen":
            tous = [*modeles.values(), ancre]
            dire(f"  coût : {sum(m.appels for m in tous)} appels, {sum(m.tokens_lus for m in tous)} tokens lus, "
                 f"{sum(m.secondes for m in tous):.0f} s")
        dire()

    if not args.scenario:
        if args.phase == "qwen":
            for liste in resultats.values():
                for e in liste if isinstance(liste, list) else []:
                    e.pop("premier_contexte", None)
            JSON_SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
            dire(f"Mesure écrite : {JSON_SORTIE}")
        if args.phase == "qwen" or not TXT_SORTIE.exists():
            TXT_SORTIE.write_text("\n".join(sortie) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["demo", "qwen"], default="demo")
    parser.add_argument("--confirme", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--scenario", choices=IDS)
    arguments = parser.parse_args()
    if arguments.phase == "qwen":
        if not arguments.confirme:
            sys.exit("Phase qwen : ajoute --confirme (120 essais, GPU).")
        if arguments.scenario:
            sys.exit("--scenario n'existe qu'en répétition à blanc : une mesure Qwen doit être enregistrée en entier.")
        if JSON_SORTIE.exists():
            sys.exit(f"{JSON_SORTIE} existe déjà : on n'écrase pas une mesure.")
    principal(arguments)
