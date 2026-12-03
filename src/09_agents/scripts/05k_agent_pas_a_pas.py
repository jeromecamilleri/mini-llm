"""
09_agents — leçon 05 : lancer UN agent à la fois (sans parallélisme) et regarder chaque étape
=============================================================================================

    .venv/bin/python src/09_agents/scripts/05k_agent_pas_a_pas.py                              # C10, faux modèle
    .venv/bin/python src/09_agents/scripts/05k_agent_pas_a_pas.py --scenario M05               # une conservation
    .venv/bin/python src/09_agents/scripts/05k_agent_pas_a_pas.py --scenario C10 --phase qwen --confirme   # Qwen (GPU)

Ce que fait l'agent (boucle écrite à la main, `tools/agents_boucle_etat.py`) :
1. il reçoit une demande et une consigne ; à chaque pas il écrit UNE ligne JSON : un outil (`fiche`, `calculer`),
   une question à l'utilisateur (`clarification`) ou une réponse ;
2. chaque observation est rangée dans l'état avec sa PROVENANCE ; l'historique est chaîné, donc immuable ;
3. à chaque appel, une fabrique construit le contexte sous un budget en caractères (mémoire structurée par défaut) ;
4. une clarification SUSPEND la boucle : aucun appel au modèle pendant l'attente ; la réponse de l'utilisateur
   REPREND la boucle au même endroit ;
5. la réponse finale est jugée par le script, qui connaît la vérité terrain.

Exemples d'usage : C07 (« Augmente-le de 20 % » : à quoi « le » renvoie-t-il ?), C09 (demande complète : aucune question),
C10 (réponse insuffisante puis suffisante : deux questions), M05 (VM passée de 8 à 16 Go : garder la valeur récente),
M06 (preuve écartée : ne pas réutiliser l'observation rejetée), M09 (une déduction n'est pas un fait confirmé).

Le débogage est TOUJOURS actif ici (c'est le but du script) et ne change rien : mêmes prompts, mêmes budgets, mêmes
paramètres (température 0, graine 0), mêmes critères que `05c`. Les événements s'affichent au fur et à mesure et sont
écrits dans `logs/09_agents/agents_05k_trace_<date>_<scénario>_<phase>.{jsonl,txt}` (jamais écrasés).
Un seul essai à la fois : pas de parallélisme (pense à `OLLAMA_NUM_PARALLEL` si tu lances plusieurs scripts à la main).
Phase qwen : environ 5 à 30 secondes de GPU.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_etat as exp  # noqa: E402
from agents_etat import contexte_recent, contexte_structure  # noqa: E402
from agents_modele import ModeleCompteur, ModeleScripte  # noqa: E402
from agents_scenarios_etat import SCENARIOS_C, SCENARIOS_M  # noqa: E402
from agents_trace_etat import Trace, chemin_libre, rendre_texte  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
TOUS = {s["id"]: s for s in SCENARIOS_C + SCENARIOS_M}


class TraceAffichee(Trace):
    """Même trace, plus l'affichage immédiat de chaque événement (observation seule)."""

    def emettre(self, essai, etape, _calcul=None, **donnees):
        ligne = super().emettre(essai, etape, _calcul, **donnees)
        if ligne is not None:
            print(rendre_texte([ligne]) + "\n", flush=True)
        return ligne


def principal(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--scenario", default="C10", choices=sorted(TOUS))
    parser.add_argument("--phase", choices=["demo", "qwen"], default="demo")
    parser.add_argument("--confirme", action="store_true", help="obligatoire pour la phase qwen (GPU)")
    parser.add_argument("--fabrique", choices=["structure", "recent"], default="structure", help="contexte pour un scénario M")
    parser.add_argument("--dossier", default=str(RACINE / "logs/09_agents"), help="dossier des traces")
    args = parser.parse_args(argv)
    scenario = TOUS[args.scenario]
    scenario.setdefault("type", "C" if scenario["id"].startswith("C") else "M")
    if args.phase == "qwen":
        if not args.confirme:
            sys.exit("Phase qwen : ajoute --confirme (un seul essai, quelques secondes de GPU).")
        modele = ModeleCompteur("qwen3:8b")
    else:
        sorties = [json.dumps({"clarification": scenario["question_ideale"]}, ensure_ascii=False)] * scenario.get(
            "clarifications_attendues", 0) if scenario["type"] == "C" else []
        modele = ModeleScripte(sorties + [json.dumps({"reponse": scenario["reponse_ideale"]}, ensure_ascii=False)])

    horodatage = time.strftime("%Y%m%d_%H%M%S")
    fichier = chemin_libre(args.dossier, "agents_05k_trace", ".jsonl", f"{horodatage}_{scenario['id']}_{args.phase}", aussi=(".txt",))
    trace = TraceAffichee(fichier)
    print(f"AGENT — scénario {scenario['id']} ({scenario.get('situation', '')}), phase {args.phase}\n"
          f"Demande : {scenario['demande']}\n" + "=" * 70 + "\n", flush=True)
    try:
        if scenario["type"] == "C":
            e = exp.lancer_clarification(scenario, modele, trace=trace)
        else:
            fabrique = contexte_structure if args.fabrique == "structure" else contexte_recent
            e = exp.lancer_conservation(scenario, fabrique, modele, trace=trace)
    except BaseException as erreur:
        trace.emettre(f"{scenario['id']}/?", "erreur", type=type(erreur).__name__, message=str(erreur), pile=traceback.format_exc())
        raise
    finally:
        with fichier.with_suffix(".txt").open("x", encoding="utf-8") as f:
            f.write(rendre_texte(trace.evenements) + "\n")
    print("=" * 70 + "\nRÉSULTAT")
    print(f"  réponse finale : {e['reponse']!r}")
    print(f"  attendu        : {scenario['attendus']} (interdit : {scenario['interdits']})")
    print(f"  réussi={e['reussi']} arrêt={e['arret']} appels modèle={e['appels_modele']} "
          f"contexte max={e['taille_max']}/{e['budget_contexte']} car. historique intact={e['historique_intact']}")
    if scenario["type"] == "C":
        print(f"  questions posées : {e['questions']} ; appels pendant l'attente : {e['appels_pendant_attente']}")
    if args.phase == "qwen":
        print(f"  coût : {modele.appels} appels, {modele.tokens} tokens, {modele.secondes:.1f} s")
        modele([{"role": "user", "content": "ok"}], dernier=True, longueur=1)
    print(f"Trace : {fichier} et {fichier.with_suffix('.txt')}")
    return e


if __name__ == "__main__":
    principal()
