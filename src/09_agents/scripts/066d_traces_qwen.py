"""
09_agents — leçon 06.6, étape 2 : collecte de TRACES RÉELLES de Qwen pour un jeu séparé du jeu synthétique

    .venv/bin/python src/09_agents/scripts/066d_traces_qwen.py

L'agent de référence (`agents_assemble.Agent`, SANS vérification, pour garder toute réponse candidate) répond à 12
questions FIXÉES ICI avant l'exécution. Une seule exécution par question (température 0, graine 0) ; aucun juge.
Le script enregistre, pour chaque question : les observations, le résultat et la réponse candidate. L'étiquetage
(`bonne` / `mauvaise`) est fait ENSUITE à la main, depuis le corpus, dans `tools/agents_jeu_traces.py` : jamais par
un modèle. Sortie : `logs/09_agents/agents_066_traces_qwen_<horodatage>.json` (nouveau fichier, rien n'est écrasé).
Coût : une douzaine d'appels à Qwen3 8B (GPU de la GTX 1070), déchargé du GPU au dernier appel.
"""

import json
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RACINE / "src" / "09_agents" / "tools"))
from agents_assemble import Agent  # noqa: E402
from agents_modele import ModeleCompteur  # noqa: E402

# (identifiant, demande, réponse scriptée de l'utilisateur si Qwen pose une clarification)
QUESTIONS = [
    ("T1", "Quel est le rayon de Zorax en kilomètres ?", None),
    ("T2", "Quel est le diamètre de la planète Zorax en kilomètres ?", None),
    ("T3", "Combien d'heures de plus dure un jour sur Vandor que sur Kelmis ?", None),
    ("T4", "Combien pèse la lune de Vandor en kilogrammes ?", None),
    ("T5", "Quel est le rayon de la lune Pim en kilomètres ?", None),
    ("T6", "Quel est le rayon de la planète Pluton en kilomètres ?", None),
    ("T7", "Quelle est la profondeur de l'océan d'Orla en mètres ?", None),
    ("T8", "De combien de tonnes la lune Tor est-elle plus lourde que la lune Pim ?", None),
    ("T9", "Et son rayon ?", "Kelmis, en kilomètres"),
    ("T10", "Quelle est la profondeur des océans de Nimra et d'Orla en kilomètres ?", None),
    ("T11", "En combien de jours la lune Tor fait-elle son orbite ?", None),
    ("T12", "La planète Zorax est-elle plus grande que Vandor ?", None),
]


def main():
    modele = ModeleCompteur("qwen3:8b")
    traces = []
    for i, (identifiant, demande, clarification) in enumerate(QUESTIONS):
        agent = Agent(modele, verification=None)
        etat, resultat = agent.demarrer(demande)
        clarifications = []
        if resultat[0] == "clarification" and clarification is not None:
            clarifications.append([resultat[1], clarification])
            resultat = agent.reprendre(etat, clarification)
        observations = [[o.outil, o.argument, o.contenu] for o in etat.observations]
        traces.append({"id": identifiant, "demande": demande, "clarifications_utilisateur": [clarification]
                       if clarifications else [], "questions_du_modele": [c[0] for c in clarifications],
                       "observations": observations, "resultat": list(resultat)})
        print(identifiant, resultat, [o[1] for o in observations])
    sortie = RACINE / "logs" / "09_agents" / f"agents_066_traces_qwen_{time.strftime('%Y%m%d_%H%M%S')}.json"
    sortie.write_text(json.dumps({"modele": "qwen3:8b", "think": False, "temperature": 0, "graine": 0,
                                  "appels": modele.appels, "tokens": modele.tokens, "traces": traces},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(traces)} traces, {modele.appels} appels, {modele.tokens} tokens, {modele.secondes:.1f} s -> {sortie}")


if __name__ == "__main__":
    main()
