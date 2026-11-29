"""
08_rag_wikipedia — Leçon 7f : cumuler les deux jeux d'exemples ?
================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07f_comparer_cumul.py

L'ESSENTIEL EN 30 SECONDES
Question : si on fine-tune avec 2 500 exemples à trous ET 2 500 exemples PIAF mélangés
(5 000 au total), obtient-on presque la somme des deux gains, sans trop d'oubli ?
Le script lit les réussites par question de la leçon 06 pour trois checkpoints et les compare.

PRÉALABLE
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 5000 mixte
    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py models/checkpoints/lecture_mixte_n5000.pt

ATTENTION : le cumul change DEUX choses à la fois par rapport aux essais à 2 500 :
la nature des exemples (mélange) et le nombre de pas d'entraînement (2 fois plus).
Si le résultat est ambigu, un contrôle à pas égal sera nécessaire.

RÈGLES DE DÉCISION
Priorité du projet : savoir répondre (le goulot du RAG). L'oubli des livres est mesuré mais toléré.

Règle initiale (écrite avant la mesure) : « utile » si >= 14/88, p < 0,05 contre CHACUN des
deux jeux seuls, et oubli < +0,35. Résultat : 16/88, p = 0,022 contre à trous mais
p = 0,109 contre PIAF (8 gagnées, 2 perdues), oubli +0,460 : « non démontré ».

Règle RÉVISÉE (28 novembre, APRÈS la mesure, à la demande de l'utilisateur, qui jugeait la
règle initiale trop sévère : l'exigence de p < 0,05 contre chaque jeu était excessive avec
88 questions, et l'oubli n'est pas la priorité). Elle est donc rétrospective : elle ne
compte pas comme une prédiction confirmée.
- « Le cumul est utile » si >= 14/88, au moins 5 réussites de plus que le meilleur jeu seul,
  p < 0,05 contre le jeu le plus faible, et davantage de gagnées que de perdues contre l'autre.
- L'oubli est affiché à titre d'information, sans seuil de décision.
- Reste non résolu : le cumul double aussi les pas d'entraînement (voir 07g).
- « Presque additionner » = réussites du cumul proches de 7 + 10 = 17 (indicatif).
"""

import json
import sys
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from evaluation import test_des_signes  # noqa: E402

LOGS = RACINE / "logs/08_rag_wikipedia"
CHECKPOINTS = {"à trous": "lecture_n2500", "PIAF": "lecture_piaf_n2500", "cumul": "lecture_mixte_n5000"}
CONDITIONS = ("sans document", "phrase de preuve", "RAG")
TOTAL = 88

print("ÉTAPE 1 — lecture des réussites par question")
d = {}
for nom, stem in CHECKPOINTS.items():
    chemin = LOGS / f"rag_06_reussites_{stem}.json"
    if not chemin.is_file():
        sys.exit(f"Fichier absent : {chemin.relative_to(RACINE)} (lancer la leçon 06 avec ce checkpoint)")
    d[nom] = json.loads(chemin.read_text(encoding="utf-8"))

print("\nÉTAPE 2 — réussites sur 88 questions")
for nom in d:
    print(f"  {nom:>8} : " + " ; ".join(f"{c} {len(d[nom][c])}/{TOTAL}" for c in CONDITIONS))

print("\nÉTAPE 3 — test des signes : cumul contre chaque jeu seul (phrase de preuve, puis RAG)")
p_preuve = {}
for condition in CONDITIONS[1:]:
    for autre in ("à trous", "PIAF"):
        a, b = set(d[autre][condition]), set(d["cumul"][condition])
        p = test_des_signes(len(b - a), len(a - b))
        if condition == "phrase de preuve":
            p_preuve[autre] = p
        print(f"  {condition:>17}, cumul contre {autre:>8} : {len(b - a)} gagnées, {len(a - b)} perdues, p = {p:.3f}")

print("\nÉTAPE 4 — recouvrement des réussites (phrase de preuve)")
a, b, c = (set(d[n]["phrase de preuve"]) for n in ("à trous", "PIAF", "cumul"))
print(f"  à trous ∩ PIAF : {len(a & b)} ; à trous ∪ PIAF : {len(a | b)} ; cumul : {len(c)} dont {len(c - (a | b))} nouvelles")

print("\nÉTAPE 5 — décision (l'oubli se lit dans rag_07b_fine_tuning_mixte_n5000.txt)")
utile = (len(c) >= 14 and len(c) >= max(len(a), len(b)) + 5
         and p_preuve["à trous"] < 0.05 and len(c - b) > len(b - c))
print(f"  Réussites du cumul : {len(c)}/{TOTAL} (somme indicative 17)")
print(f"  « Le cumul est utile » (règle révisée, rétrospective) : {'OUI' if utile else 'NON, non démontré'}")
