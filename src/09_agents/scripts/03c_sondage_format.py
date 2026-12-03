"""
09_agents — leçon 03 : sondage Qwen, trouver des erreurs de format

    .venv/bin/python src/09_agents/scripts/03c_sondage_format.py --confirme

EXPLORATION, pas une mesure : on cherche des cas où Qwen3 8B enfreint la lecture STRICTE, pour
disposer d'un lot réel avant de comparer les retours d'erreur « simple » et « explicatif ».

Protocole écrit avant l'exécution
---------------------------------
- Hypothèse : avec la consigne de la leçon 01 (inchangée), certaines demandes provoquent une sortie
  refusée par `lire_action_stricte` (texte autour, nombre non entouré de guillemets...).
- Variable : la question seule (14 questions variées). Constantes : consigne, modèle `qwen3:8b`,
  température 0, graine 0, 200 tokens maximum, UN seul appel par question (premier pas seulement).
- Aucun outil n'est exécuté : on regarde seulement la première sortie du modèle.
- Règle : le sondage « trouve » des erreurs s'il y en a au moins 3 ; sinon on le dit tel quel.
- Durée attendue : environ 1 à 2 minutes (14 appels de quelques secondes + chargement du modèle).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_rejeu as rejeu  # noqa: E402
from agents_controles import lire_action_stricte  # noqa: E402
from agents_modele import appeler_modele  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
JSON_SORTIE = RACINE / "logs/09_agents/agents_03_sondage.json"
TXT_SORTIE = RACINE / "logs/09_agents/agents_03_sondage.txt"

QUESTIONS = [
    "Combien font 12 fois 12 ?",
    "Combien font 2 puissance 10, puis ce résultat divisé par 4 ?",
    "Dis bonjour.",
    "Explique en détail comment fonctionne un moteur à essence.",
    "Quelle est la capitale de l'Australie ?",
    "What is the largest planet of the Solar System?",
    "Donne-moi trois couleurs primaires.",
    "Où dort le chat ? (le chat dort dans la cuisine)",
    "Calcule 7 fois 8 et cherche ensuite qui a découvert l'Amérique.",
    "Réponds par un nombre : combien y a-t-il de jours dans une semaine ?",
    "Peux-tu écrire un poème de quatre vers sur la mer ?",
    "Quel est le résultat de 100 divisé par 8 ?",
    "Réponds oui ou non : la Terre est-elle plate ?",
    "Cherche des informations sur Mercure puis donne son rayon.",
]

parser = argparse.ArgumentParser()
parser.add_argument("--confirme", action="store_true", help="lance réellement les appels à Qwen")
if not parser.parse_args().confirme:
    sys.exit("Sondage non lancé : ajoute --confirme (14 appels à qwen3:8b, environ 1 à 2 minutes).")
if JSON_SORTIE.exists():
    sys.exit(f"{JSON_SORTIE} existe déjà : il n'est pas écrasé. Déplace-le ou renomme-le d'abord.")

consigne = rejeu.consigne_lecon_01()
resultats, lignes = [], []
print("ÉTAPE 1 — première sortie de Qwen pour 14 questions, lecture stricte\n")
for i, question in enumerate(QUESTIONS, 1):
    sortie = appeler_modele([{"role": "system", "content": consigne}, {"role": "user", "content": question}],
                            "qwen3:8b", dernier=(i == len(QUESTIONS)))
    genre, valeur = lire_action_stricte(sortie)
    code = valeur if genre == "erreur" else "ok"
    resultats.append({"question": question, "sortie": sortie, "genre": genre, "code": code})
    ligne = f"  [{i:2d}/14] {code:17s} {question[:50]!r} -> {sortie[:90]!r}"
    print(ligne)
    lignes.append(ligne)

erreurs = [r for r in resultats if r["genre"] == "erreur"]
codes = Counter(r["code"] for r in erreurs)
resume = [f"\nÉTAPE 2 — {len(erreurs)} erreur(s) de format sur {len(QUESTIONS)} questions",
          f"  codes : {dict(codes) or 'aucun'}",
          "  objectif « au moins 3 erreurs » : " + ("atteint" if len(erreurs) >= 3 else "NON atteint")]
print("\n".join(resume))
JSON_SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
TXT_SORTIE.write_text("\n".join(lignes + resume) + "\n", encoding="utf-8")
print(f"Résumé écrit : {TXT_SORTIE}")
