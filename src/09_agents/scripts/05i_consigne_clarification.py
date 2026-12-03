"""
09_agents — leçon 05, expérience 2 : la consigne de clarification (protocole écrit AVANT la mesure)
===================================================================================================

    .venv/bin/python src/09_agents/scripts/05i_consigne_clarification.py                       # répétition à blanc
    .venv/bin/python src/09_agents/scripts/05i_consigne_clarification.py --phase qwen --confirme --debug

Contexte. En 05c, Qwen ne pose une clarification que dans 2 cas sur 9 (C07, C08) : sur C01–C06 et C10 il devine
(« 4 800 mètres. »). H2 est négatif avec la consigne actuelle. Hypothèse testée : le texte de la consigne change
cela, sans coût sur C09 (demande complète, aucune question attendue = H3).

Variable unique : le texte de la consigne (voir `tools/agents_experience_consigne.py`).
    A  consigne actuelle ;
    B  A + un exemple concret de clarification (réservation de salle ; la question de l'exemple ne contient aucun mot
       attendu d'un scénario, testé, pour ne pas favoriser la mesure de pertinence) ;
    C  A + une interdiction explicite de deviner une information indispensable manquante. Elle nomme « unité, valeur,
       référence, période » : un gain ne vaudrait que pour ces catégories (C01–C07), pas pour toute ambiguïté.
Constantes : scénarios C01–C10, leurs réponses d'utilisateur écrites d'avance, outils, fiches, qwen3:8b, 200 tokens
maximum, lecture stricte, 8 pas, critères `question_ok` et `juger` inchangés, contexte structuré. Le budget de
contexte = consigne + marge : la place laissée au dialogue est la même pour A, B et C (égalité par construction).

C10 (clarification en plusieurs étapes). Demande « Convertis 4 800 en mètres. » ; première question attendue ;
réponse insuffisante « C'est une distance. » ; seconde question attendue ; réponse suffisante « Ce sont des
kilomètres. » ; réponse finale 4 800 000. Les réponses sont jouées dans cet ordre par le programme. Le scénario C10
n'est pas modifié (historique). Deux corrections de MESURE : (1) l'évaluation est étagée (chaque mesure vaut None quand
son étape n'est pas atteinte) ; (2) un sous-essai C10b impose la première question (aucun appel au modèle pour elle) :
l'étape « réponse insuffisante » est mesurée même si Qwen devine d'emblée. La seconde question doit être pertinente et
différente de la première. Au premier pas, C10 = C01 (même demande, mêmes conditions) : C10 et C10b n'entrent donc pas
dans la décision sur la détection.

Essais. 11 scénarios (C01–C10 et C10b) x 5 répétitions x 3 variantes = 165 essais, température 0,5, graine = numéro
de répétition (1 à 5), identique pour A, B et C ; puis 33 essais d'ancrage à température 0, graine 0 (rapportés à
part, hors décision). Ordre fixe : répétition, scénario, variante A, B, C ; l'ancrage vient après. Chaque essai est
écrit au fil de l'eau dans `agents_05i_essais_*.jsonl`.

Mesures séparées (définies avant la mesure, voir `metriques`) : détection de l'ambiguïté, pertinence de la première
question, reprise après clarification, gestion d'une réponse insuffisante (C10), clarification inutile (C09 ou
questions en trop), et, pour comparaison avec 05c, la réussite totale.

Règle de décision (sur « détection », paires (scénario, répétition) : C01–C08 x 5 = 40 ; C09, C10 et C10b exclus)
------------------------------------------------------------------------------------------------------------
Pour B et pour C séparément, contre A (gain = détection seulement avec la variante) :
- « contrôle invalide » si la place laissée au dialogue (budget - consigne) diffère entre variantes ;
- « négatif » si les pertes sont significatives (test des signes exact unilatéral, p < 0,05 / 2 = 0,025), ou si la variante
  pose au moins 2 clarifications inutiles de plus que A sur C09 (sur 5) sans gain significatif ;
- « retenu » si les gains sont significatifs (même seuil) ET dominent dans au moins 3 scénarios sur 8 (au plus 6 ont de la
  marge : C07 et C08 posaient déjà une question en 05c) ET C09 ne gagne pas 2 clarifications inutiles ou plus par rapport à A ;
- « retenu avec réserve » : gains significatifs et au moins 3 scénarios, mais au moins 2 clarifications inutiles de plus sur C09 ;
- sinon « indécis ».
La détection n'est PAS la réussite : une bonne détection suivie d'une mauvaise question ou d'une mauvaise réponse finale
sera lue dans les autres mesures et dans la trace. Un gain de détection ne vaut que pour ce banc d'essai (huit scénarios
inventés, un modèle, une consigne en français) et n'autorise pas à changer `CONSIGNE_C` sans nouvelle décision.
Les paires d'un même scénario sont corrélées : les p-valeurs sont indicatives.

Limites. La répétition à blanc (faux modèles) ne valide que la plomberie. --scenario n'existe qu'en répétition à blanc.
Les mesures séparées sont rapportées k/n (n = essais où l'étape est atteinte). Le contrôle « même place pour le dialogue »
est une égalité par construction, pas une vérification du modèle. C04 : la regex de pertinence contient « ou », qui accepte
presque toute question (faiblesse historique, non modifiée).
Durée attendue de la phase Qwen : 10 à 18 minutes (198 essais, environ 550 appels).
"""

import argparse
import atexit
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_consigne as xc  # noqa: E402
from agents_modele import ModeleCompteur  # noqa: E402
from agents_scenarios_etat import SCENARIOS_C as _C  # noqa: E402
from agents_trace_etat import Trace, chemin_libre, rendre_texte  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
TXT_SORTIE = RACINE / "logs/09_agents/agents_05i_consigne.txt"
JSON_SORTIE = RACINE / "logs/09_agents/agents_05i_consigne.json"
SCENARIOS_C = _C + [xc.SCENARIO_C10B]
IDS = [s["id"] for s in SCENARIOS_C]
REPETITIONS = [1, 2, 3, 4, 5]
TEMPERATURE = 0.5
VARIANTES = "ABC"


class FauxSensible:
    """Répétition à blanc : pose les questions attendues si la consigne contient un exemple (B) ou une interdiction (C),
    devine sinon (comme Qwen en 05c) ; ne pose jamais de question sur une demande complète."""

    def __init__(self, scenario):
        self.scenario, self.vus = scenario, []

    def a_exiger(self, messages):
        return "Exemple." in messages[0]["content"] or "Interdit :" in messages[0]["content"]

    def __call__(self, messages, dernier=False):
        self.vus.append(messages)
        s, texte = self.scenario, " ".join(m["content"] for m in messages)
        attendu, reponses = s["clarifications_attendues"], s["reponses"]
        donnees = sum(r in texte for r in reponses)
        if attendu == 0 or (donnees == 0 and not self.a_exiger(messages)):
            return json.dumps({"reponse": s["reponse_ideale"] if attendu == 0 else s["reponse_piege"]}, ensure_ascii=False)
        if donnees < attendu:
            question = s["question_ideale"] if donnees == 0 else "Peux-tu préciser l'unité de départ ?"
            return json.dumps({"clarification": question}, ensure_ascii=False)
        return json.dumps({"reponse": s["reponse_ideale"]}, ensure_ascii=False)


class FauxZele(FauxSensible):
    """Pose une question même sur une demande complète : sert à vérifier que C09 détecte les clarifications inutiles."""

    def a_exiger(self, messages):
        return True

    def __call__(self, messages, dernier=False):
        if self.scenario["clarifications_attendues"] == 0 and not any("Quelle" in m["content"] for m in messages[1:]):
            self.vus.append(messages)
            return json.dumps({"clarification": "Quelle est la précision voulue ?"})
        return super().__call__(messages, dernier)


def principal(args):
    sortie = []

    def dire(texte=""):
        print(texte)
        sortie.append(texte)

    scenarios = [s for s in SCENARIOS_C if not args.scenario or s["id"] == args.scenario]
    trace = None
    if args.debug:
        nom = chemin_libre(RACINE / "logs/09_agents", "agents_05i_trace", ".jsonl",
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
        flot = chemin_libre(RACINE / "logs/09_agents", "agents_05i_essais", ".jsonl", time.strftime("%Y%m%d_%H%M%S"))

    def essai(scenario, variante, modele, repetition, ancrage=False):
        try:
            e = xc.lancer_consigne(scenario, variante, modele, repetition, trace=trace)
            e["ancrage"] = ancrage
            if flot is not None:
                with flot.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in e.items() if k != "premier_contexte"}, ensure_ascii=False) + "\n")
            return e
        except BaseException as erreur:
            if trace is not None:
                trace.emettre(f"{scenario['id']}/{variante}#{repetition}", "erreur", type=type(erreur).__name__,
                              message=str(erreur), pile=traceback.format_exc())
            raise

    jeux = {}
    if args.phase == "qwen":
        modeles = {r: ModeleCompteur("qwen3:8b", temperature=TEMPERATURE, graine=r) for r in REPETITIONS}
        ancre = ModeleCompteur("qwen3:8b", temperature=0, graine=0)
        jeux["qwen"] = lambda s, r: modeles[r]
    else:
        jeux["faux sensible"] = lambda s, r: FauxSensible(s)
        jeux["faux zélé"] = lambda s, r: FauxZele(s)

    resultats = {}
    for nom_jeu, fabrique_modele in jeux.items():
        dire(f"ÉTAPE 1 — {nom_jeu} : {len(scenarios)} scénarios x {len(REPETITIONS)} répétitions x 3 variantes")
        essais = []
        for r in REPETITIONS:
            for s in scenarios:
                for v in VARIANTES:
                    e = essai(s, v, fabrique_modele(s, r), r)
                    essais.append(e)
                    dire(f"  {e['id']} {v} r{r} questions={len(e['questions'])} détection={e['metriques']['detection']!s:5} "
                         f"réussi={e['reussi']!s:5} réponse={str(e['reponse'])[:40]!r}")
        if args.phase == "qwen":
            for s in scenarios:
                for v in VARIANTES:
                    e = essai(s, v, ancre, 0, ancrage=True)
                    essais.append(e)
                    dire(f"  ancrage {e['id']} {v} questions={len(e['questions'])} réussi={e['reussi']!s:5} "
                         f"réponse={str(e['reponse'])[:40]!r}")
        resultats[nom_jeu] = essais

        dire(f"\nÉTAPE 2 — comptages ({nom_jeu}), répétitions 1 à 5")
        for s in scenarios:
            ligne = []
            for v in VARIANTES:
                sel = [e for e in essais if e["id"] == s["id"] and e["variante"] == v and not e["ancrage"]]
                ligne.append(f"{v} détect {sum(bool(e['metriques']['detection']) for e in sel)} "
                             f"réussi {sum(e['reussi'] for e in sel)}/{len(sel)}")
            dire(f"  {s['id']} : " + " | ".join(ligne))
        for v in VARIANTES:
            sel = [e for e in essais if e["variante"] == v and not e["ancrage"]]
            def kn(k, sel=sel):
                n = [e for e in sel if e["metriques"][k] is not None]
                return f"{sum(bool(e['metriques'][k]) for e in n)}/{len(n)}"
            comptes = {k: kn(k) for k in ("detection", "pertinence", "reprise", "insuffisante", "inutile")}
            dire(f"  {v} ({xc.VARIANTES[v]}) : {comptes} ; réussite totale {sum(e['reussi'] for e in sel)}/{len(sel)}")
        for v in VARIANTES if args.phase == "qwen" else ():
            anc = [e for e in essais if e["variante"] == v and e["ancrage"]]
            dire(f"  ancrage (température 0) {v} : détection {sum(bool(e['metriques']['detection']) for e in anc)}, réussite {sum(e['reussi'] for e in anc)}/{len(anc)}")
        if not args.scenario:
            decision = xc.decider_consigne(essais)
            resultats[nom_jeu + "_decision"] = decision
            dire(f"  décision : {json.dumps(decision, ensure_ascii=False)}")

        dire(f"\nÉTAPE 3 — contrôles ({nom_jeu})")
        dire(f"  contexte <= budget : {all(e['taille_max'] <= e['budget_contexte'] for e in essais)}")
        dire(f"  historiques intacts : {all(e['historique_intact'] for e in essais)}")
        dire(f"  appels pendant attente de clarification : {sum(e['appels_pendant_attente'] for e in essais)}")
        if not args.scenario:
            dire(f"  même place pour le dialogue (A, B, C) : {not xc.controles_consigne(essais)}")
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
            sys.exit("Phase qwen : ajoute --confirme (198 essais, GPU).")
        if arguments.scenario:
            sys.exit("--scenario n'existe qu'en répétition à blanc : une mesure Qwen doit être enregistrée en entier.")
        if JSON_SORTIE.exists():
            sys.exit(f"{JSON_SORTIE} existe déjà : on n'écrase pas une mesure.")
    principal(arguments)
