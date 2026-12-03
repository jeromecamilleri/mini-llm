"""
09_agents — Leçon 01 : la boucle minimale d'un agent
====================================================

    .venv/bin/python src/09_agents/scripts/01_boucle_minimale.py

L'ESSENTIEL EN 30 SECONDES
Dans le chapitre 08, la chaîne était fixe : chercher, puis lire, puis répondre. Ici le MODÈLE
décide : il peut chercher (avec les mots de son choix), recalculer, chercher encore ou répondre.
Le programme qui l'entoure s'appelle le HARNAIS (`tools/harnais.py`, une cinquantaine de lignes).

Deux outils :
- `chercher(requête)` : les 3 passages les plus proches parmi les 28 377 de Wikipédia, par bge-m3
  (vecteurs déjà calculés à la leçon 11 : `embeddings_bge_m3.npy`) ;
- `calculer(expression)` : arithmétique évaluée sans exécuter de code.

Le modèle est `qwen3:8b` (Ollama, réflexion désactivée, température 0, 200 tokens par pas) : hors
fait-main, comme aux leçons 10 et 11. Ton mini-GPT de 17,8 M de paramètres est trop petit pour
écrire du JSON fiable : le harnais, lui, est entièrement fait à la main.

QUATRE QUESTIONS, CHOISIES AVANT LE LANCEMENT (démonstration, pas mesure)
1. « Quelle est la planète la plus proche du Soleil ? »   -> une recherche suffit.
2. « Combien font 17 fois 23 ? »                          -> aucun besoin de Wikipédia.
3. « Quel est le diamètre de Mercure en mètres ? »        -> recherche puis calcul (4 878 km).
4. « Qui a inventé le téléphone ? »                       -> article absent de l'export (leçon 09b) :
   le bon comportement est de le dire, pas d'inventer.

CE QU'ON OBSERVE (fixé avant)
- Pour chaque question : nombre de pas, outils appelés dans l'ordre, sorties au mauvais format,
  raison d'arrêt, réponse finale.
- Contrôles : la boucle se termine avant 6 pas ; la réponse 1 contient « Mercure » ; la réponse 2
  contient « 391 ». Pas de test statistique : 4 questions ne démontrent rien, elles montrent un
  mécanisme. Le plan 02–08 prévoit une évaluation spécifique aux agents, après validation.

LIMITES
- Un seul modèle, un seul tirage, quatre questions. La réponse 4 se juge à la main.
- Le modèle a probablement vu Wikipédia à l'entraînement (leçon 10) : une bonne réponse sans outil
  ne prouve pas qu'il lit.

POURQUOI PAS DE CALCULATEUR POUR MERCURE ?
Le calculateur est proposé, pas imposé : le modèle choisit l'outil ou une réponse finale.
Dans la trace, après deux recherches, il répond en km sans demander de calcul. Le harnais accepte
la réponse sans vérifier l'unité demandée. On observe donc un échec, pas sa cause interne.
Le modèle pourrait aussi convertir sans outil : l'absence d'appel seule ne prouve pas une erreur,
mais la réponse en km ne satisfait pas la demande en mètres. Vérifier l'unité et faire corriger
seront des mécanismes distincts, proposés dans le plan, pas encore implémentés.
"""

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
RACINE = SRC.parent
sys.path.insert(0, str(SRC / "09_agents" / "tools"))
sys.path.insert(0, str(SRC / "08_rag_wikipedia" / "tools"))
from bm25 import lire_passages  # noqa: E402
from harnais import boucle, calculer  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
CACHE = RACINE / "datasets/wikipedia_fr/pilote_200_v1/embeddings_bge_m3.npy"
OLLAMA_EMBED = "http://localhost:11434/api/embed"
MODELE = "qwen3:8b"
MAX_PAS = 6
QUESTIONS = ["Quelle est la planète la plus proche du Soleil ?",
             "Combien font 17 fois 23 ?",
             "Quel est le diamètre de Mercure en mètres ?",
             "Qui a inventé le téléphone ?"]

CONSIGNE = """Tu réponds à une question en plusieurs pas. À chaque pas, tu écris UNE SEULE ligne JSON, rien d'autre.
Pour utiliser un outil : {"outil": "chercher", "argument": "mots de la recherche"}
                     ou {"outil": "calculer", "argument": "17*23"}
Pour répondre : {"reponse": "ta réponse courte"}
Outils :
- chercher : renvoie 3 extraits de Wikipédia en français.
- calculer : renvoie le résultat d'une opération (+ - * / **).
Si les extraits ne contiennent pas la réponse, cherche avec d'autres mots, puis réponds {"reponse": "Je ne sais pas."} si besoin."""

print("ÉTAPE 1 — outils : passages et vecteurs bge-m3")
for chemin in (PASSAGES, CACHE):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
passages = lire_passages(PASSAGES)
vecteurs = np.load(CACHE)
vecteurs = vecteurs / np.maximum(np.linalg.norm(vecteurs, axis=1, keepdims=True), 1e-9)
print(f"  {len(passages)} passages, vecteurs {vecteurs.shape}.")


def chercher(requete):
    corps = {"model": "bge-m3", "input": [requete], "keep_alive": "2m"}
    envoi = urllib.request.Request(OLLAMA_EMBED, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(envoi, timeout=120) as reponse:
        v = np.array(json.load(reponse)["embeddings"][0], dtype=np.float32)
    meilleurs = np.argsort(-(vecteurs @ (v / np.linalg.norm(v))))[:3]
    return "\n".join(f"[{i}] {passages[n]['titre']} : {passages[n]['texte'][:400]}"
                     for i, n in enumerate(meilleurs, 1))


OUTILS = {"chercher": chercher, "calculer": calculer}

print("\nÉTAPE 2 — l'agent répond, pas à pas")
resultats = []
for numero, question in enumerate(QUESTIONS):
    print(f"\n=== Question {numero + 1} : {question}")
    reponse, trace, arret = boucle(question, CONSIGNE, OUTILS, MODELE, MAX_PAS,
                                   dernier=numero == len(QUESTIONS) - 1)
    for etape in trace:
        print(f"  pas {etape['pas']} — sortie du modèle : {etape['sortie'].strip()!r}")
        if "observation" in etape:
            print(f"        observation : {etape['observation'][:260].replace(chr(10), ' | ')}")
    print(f"  -> arrêt : {arret} ; réponse : {reponse!r}")
    resultats.append({"question": question, "reponse": reponse, "arret": arret, "trace": trace})

print("\nÉTAPE 3 — résumé")
print(f"  {'question':>3} {'pas':>4} {'outils (dans l ordre)':<34} {'format invalide':>16}  arrêt")
for n, r in enumerate(resultats, 1):
    outils = [e["outil"] for e in r["trace"] if "outil" in e]
    invalides = sum(e["genre"] == "erreur" for e in r["trace"])
    print(f"  {n:>8} {len(r['trace']):>4} {', '.join(outils) or '(aucun)':<34} {invalides:>16}  {r['arret']}")
termine = all(r["arret"] == "réponse" for r in resultats)
print(f"\n  Contrôles : toutes les boucles se terminent par une réponse : {termine}")
print(f"              réponse 1 contient « Mercure » : {'mercure' in (resultats[0]['reponse'] or '').casefold()}")
print(f"              réponse 2 contient « 391 »     : {'391' in (resultats[1]['reponse'] or '')}")

chemin = RACINE / "logs/09_agents"
chemin.mkdir(parents=True, exist_ok=True)
(chemin / "agents_01_trace.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n  Trace complète : logs/09_agents/agents_01_trace.json")
