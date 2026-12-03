"""
09_agents — leçon 05 : la mémoire structurée et la clarification aident-elles Qwen ? (protocole écrit AVANT la mesure)
=====================================================================================================================

    .venv/bin/python src/09_agents/scripts/05c_mesure_etat_qwen.py                           # démonstration, faux modèle
    .venv/bin/python src/09_agents/scripts/05c_mesure_etat_qwen.py --phase qwen --confirme  # mesure avec Qwen

Dossiers synthétiques : la vérité terrain est connue du script, Qwen ne peut pas réussir en devinant
(scénarios dans `tools/agents_scenarios_etat.py`).

Hypothèses
----------
H1. Conservation (M01 à M10). À budget de contexte identique, `contexte_structure` garde la preuve
    ancienne que `contexte_recent` a déjà perdue, et cela change la réussite de Qwen.
H2. Clarification (C01 à C08, C10). Qwen pose la bonne question AVANT de répondre, puis répond juste
    avec la réponse de l'utilisateur ; sur C10 il refuse la réponse insuffisante « C'est une distance. »
    et redemande (2 questions).
H3. Qwen ne demande PAS de clarification quand la demande est suffisante (C09).

Variables : pour H1, la fabrique de contexte, et elle seule. Constantes : qwen3:8b, température 0,
graine 0, 200 tokens maximum par sortie, lecture stricte, 8 pas (C) ou 4 pas (M).
Pour M, le PROGRAMME rejoue les épisodes (observations avec provenance, bruit hors sujet injecté,
faits, arbitrages, hypothèse du modèle) : le bruit est un banc d'essai, pas un comportement de Qwen.
Budget de contexte identique pour les deux fabriques : consigne + demande + 1200 caractères.

Essais (30, un tirage chacun) : 10 C avec la mémoire structurée ; 10 M avec chaque fabrique (20).

Règle de décision pour H1 (fixée avant la mesure)
-------------------------------------------------
- « non discriminant » si le contexte récent garde la preuve dans plus de 2 essais (M03 exclu :
  tâche indépendante, sans preuve à retrouver) ;
- « retenu » si gains >= 3 et régressions <= 1 (gain = réussi seulement en structuré) ;
- « négatif » si régressions > gains ; sinon « indécis ».
H2 et H3 : pas de verdict, comptages seulement. Dix scénarios et un tirage : aucun taux généralisable.

Contrôles déterministes, sur tous les essais : contexte <= budget, historique intact, aucun appel au
modèle pendant l'attente d'une clarification, aucun contexte initial ne contient la demande d'un autre scénario.
Durée attendue de la phase Qwen : 8 à 12 minutes.

Options d'observation (ne changent ni prompts, ni budgets, ni paramètres, ni ordre, ni critères)
------------------------------------------------------------------------------------------------
--debug         chronologie détaillée de chaque essai (contexte exact, mémoire, décision, évaluation) :
                `logs/09_agents/agents_05_trace_<date>_<phase>.jsonl` + `.txt` lisible (comparaison A/B
                pour M). Fichiers créés en mode exclusif : jamais d'écrasement.
--scenario ID   rejoue un seul scénario (ex. M05) avec les mêmes données et paramètres (graine 0, température 0).
                La mesure partielle n'est ni écrite dans le JSON ni dans le résumé standard.
"""

import argparse
import atexit
import json
import traceback
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_etat as exp  # noqa: E402
from agents_etat import contexte_recent, contexte_structure  # noqa: E402
from agents_modele import ModeleCompteur, ModeleScripte  # noqa: E402
from agents_scenarios_etat import SCENARIOS_C, SCENARIOS_M  # noqa: E402
from agents_trace_etat import Trace, chemin_libre, comparer_ab, rendre_texte  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
TXT_SORTIE = RACINE / "logs/09_agents/agents_05_mesure_qwen.txt"
JSON_SORTIE = RACINE / "logs/09_agents/agents_05_mesure_qwen.json"

parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=["demo", "qwen"], default="demo")
parser.add_argument("--confirme", action="store_true", help="obligatoire pour la phase qwen (GPU)")
parser.add_argument("--debug", action="store_true", help="trace détaillée dans logs/09_agents/")
parser.add_argument("--scenario", help="rejoue un seul scénario (ex. C10, M05)")
args = parser.parse_args()
IDENTIFIANTS = [s["id"] for s in SCENARIOS_C + SCENARIOS_M]
if args.scenario and args.scenario not in IDENTIFIANTS:
    sys.exit(f"scénario inconnu : {args.scenario} (choix : {', '.join(IDENTIFIANTS)})")
partiel = bool(args.scenario)
sortie = []


def dire(texte=""):
    print(texte)
    sortie.append(texte)


def fabrique_modele(scenario, ideal):
    """Démo : faux modèle parfait (ou piégé) ; qwen : modèle réel partagé."""
    if args.phase == "qwen":
        return qwen
    cle = "reponse_ideale" if ideal else "reponse_piege"
    if scenario["type"] == "C" and ideal:
        sc = [json.dumps({"clarification": scenario["question_ideale"]}, ensure_ascii=False)] * scenario["clarifications_attendues"]
        return ModeleScripte(sc + [json.dumps({"reponse": scenario[cle]}, ensure_ascii=False)])
    return ModeleScripte([json.dumps({"reponse": scenario[cle]}, ensure_ascii=False)])


if args.phase == "qwen":
    if not args.confirme:
        sys.exit("Phase qwen : ajoute --confirme (30 essais, 8 à 12 minutes de GPU).")
    if JSON_SORTIE.exists() and not partiel:
        sys.exit(f"{JSON_SORTIE} existe déjà : on n'écrase pas une mesure (renomme-le d'abord).")
    qwen = ModeleCompteur("qwen3:8b")

trace = None
if args.debug:
    horodatage = time.strftime("%Y%m%d_%H%M%S")
    FICHIER_TRACE = chemin_libre(RACINE / "logs/09_agents", "agents_05_trace", ".jsonl", f"{horodatage}_{args.phase}",
                                 aussi=(".txt",))
    trace = Trace(FICHIER_TRACE)
    FICHIER_LISIBLE = FICHIER_TRACE.with_suffix(".txt")


    def ecrire_lisible():
        """Restitution lisible : écrite même si la mesure s'interrompt (atexit), une seule fois."""
        if FICHIER_LISIBLE.exists():
            return
        with FICHIER_LISIBLE.open("x", encoding="utf-8") as f:
            f.write(rendre_texte(trace.evenements) + "\n\n")
            for identifiant in sorted({e["scenario"] for e in trace.evenements if e["config"] == "A"}):
                f.write(comparer_ab(trace.evenements, identifiant) + "\n\n")
            if trace.incidents:
                f.write("INCIDENTS DE TRACE (sans effet sur la mesure) :\n" + "\n".join(trace.incidents) + "\n")
        print(f"Trace debug : {FICHIER_TRACE} et {FICHIER_LISIBLE}")
    atexit.register(ecrire_lisible)


def suivre(lanceur, scenario, *arguments):
    """Lance un essai ; en debug, toute exception est tracée (avec sa pile) puis relancée telle quelle."""
    try:
        return lanceur(scenario, *arguments, trace=trace)
    except BaseException as erreur:
        if trace is not None:
            trace.emettre(f"{scenario['id']}/?", "erreur", type=type(erreur).__name__, message=str(erreur),
                          pile=traceback.format_exc())
        raise
choisis = lambda liste: [s for s in liste if not args.scenario or s["id"] == args.scenario]  # noqa: E731

for s in SCENARIOS_C + SCENARIOS_M:
    s.setdefault("type", "C" if s["id"].startswith("C") else "M")

dire(f"ÉTAPE 1 — phase {args.phase} : 10 clarifications (structuré) puis 10 conservations (récent, structuré)")
essais_c = []
for s in choisis(SCENARIOS_C):
    e = suivre(exp.lancer_clarification, s, fabrique_modele(s, True))
    essais_c.append(e)
    dire(f"  {e['id']} réussi={e['reussi']!s:5} question_ok={e['bonne_question']!s:5} juste={e['reponse_juste']!s:5} "
         f"clarifs={e['clarifications']} arrêt={e['arret']} réponse={str(e['reponse'])[:50]!r}")
recents, structures = [], []
for s in choisis(SCENARIOS_M):
    for fabrique, liste in ((contexte_recent, recents), (contexte_structure, structures)):
        e = suivre(exp.lancer_conservation, s, fabrique, fabrique_modele(s, True))
        liste.append(e)
        dire(f"  {e['id']} {e['fabrique']:17} réussi={e['reussi']!s:5} preuve_visible={e['preuve_visible']!s:5} "
             f"arrêt={e['arret']} réponse={str(e['reponse'])[:50]!r}")

if not partiel:
    dire("\nÉTAPE 2 — comptages")
    c_necessaires = [e for e in essais_c if e["id"] != "C09"]
    dire(f"  H2 : {sum(e['reussi'] for e in c_necessaires)}/{len(c_necessaires)} clarifications réussies (C09 exclu)")
    c09 = next(e for e in essais_c if e["id"] == "C09")
    dire(f"  H3 : C09 sans clarification inutile : {c09['reussi']} (clarifications posées : {c09['clarifications']})")
    m_testes = lambda l: [e for e in l if e["id"] != "M03"]  # noqa: E731
    decision = exp.decider(m_testes(recents), m_testes(structures))
    dire(f"  H1 : récent {sum(e['reussi'] for e in recents)}/10, structuré {sum(e['reussi'] for e in structures)}/10 ; {decision}")
    dire(f"  M03 (tâche indépendante, ext4 interdit) : récent={next(e for e in recents if e['id']=='M03')['reussi']}, "
         f"structuré={next(e for e in structures if e['id']=='M03')['reussi']}")

else:
    decision = None
    dire(f"\nÉTAPE 2 — rejeu isolé de {args.scenario} : pas de comptage H1/H2/H3")

dire("\nÉTAPE 3 — contrôles déterministes")
tous = essais_c + recents + structures
dire(f"  contexte <= budget : {all(e['taille_max'] <= e['budget_contexte'] for e in tous)}")
dire(f"  historiques intacts : {all(e['historique_intact'] for e in tous)}")
dire(f"  appels pendant attente de clarification : {sum(e['appels_pendant_attente'] for e in essais_c)}")
dire(f"  contaminations : {exp.contaminations(tous) or 'aucune'}")
if args.phase == "qwen":
    dire(f"  coût : {qwen.appels} appels, {qwen.tokens} tokens, {qwen.secondes:.0f} s")
    qwen([{"role": "user", "content": "ok"}], dernier=True, longueur=1)   # décharge le modèle
    if not partiel:
        for e in tous:
            e.pop("premier_contexte", None)
        JSON_SORTIE.write_text(json.dumps({"decision_H1": decision, "essais": tous}, ensure_ascii=False, indent=1), encoding="utf-8")
        dire(f"Mesure écrite : {JSON_SORTIE}")
if not partiel:
    TXT_SORTIE.parent.mkdir(parents=True, exist_ok=True)
    if args.phase == "qwen" or not TXT_SORTIE.exists():
        TXT_SORTIE.write_text("\n".join(sortie) + "\n", encoding="utf-8")
if trace is not None:
    ecrire_lisible()
