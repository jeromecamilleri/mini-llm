"""Leçon 04, essai 2 — réordonner les 10 premiers passages par meilleure phrase.

Hypothèse : la bonne preuve est dans les 10 premiers dans 81 % des cas, mais pas
en tête. Regarder la meilleure phrase de chaque passage (au lieu du passage entier)
devrait la faire monter.

LANCER (aucun réseau, aucun modèle, aucun entraînement) :
    .venv/bin/python src/08_rag_wikipedia/scripts/04d_essai_reordonner.py

PROTOCOLE (fixé avant la mesure)
- Une seule modification : BM25 donne ses 10 premiers, on les reclasse (tools/reordonner.py).
  Les 10 mêmes passages restent : le rang 10 ne peut donc pas changer.
- Mesure sur les 73 questions répondables de développement. Le test reste fermé.
- Décision par le test des signes : seuils 6 gagnées pour 0 perdue, 8 pour 1,
  10 pour 2, 12 pour 3, au rang 1.
"""

import sys
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from evaluation import (  # noqa: E402
    charger_questions, intervalle_wilson, normaliser_preuve, passages_justificatifs, rang_premier, test_des_signes,
)
from reordonner import reordonner  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
KS = (1, 3, 10)

print("ÉTAPE 1 — charger les passages et les questions de développement")
if not PASSAGES.exists():
    sys.exit(f"Passages absents : lancer d'abord la leçon 02 ({PASSAGES.relative_to(RACINE)}).")
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
titres = [p["titre"] for p in passages]
repondables = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
               if q["groupe"] == "developpement" and q["repondable"]]
cibles = {q["id"]: passages_justificatifs(q, normalises, titres) for q in repondables}
index = IndexBM25(textes)
print(f"  {len(repondables)} questions répondables de développement.")

print("\nÉTAPE 2 — BM25 seul, puis BM25 + réordonnancement des 10 premiers")
rangs = {"avant": {}, "après": {}}
for q in repondables:
    dix = index.chercher(q["question"], k=max(KS))
    rangs["avant"][q["id"]] = rang_premier(dix, cibles[q["id"]])
    rangs["après"][q["id"]] = rang_premier(reordonner(q["question"], dix, textes), cibles[q["id"]])
total = len(repondables)
print(f"  {'':>6} " + " ".join(f"{'rang ' + str(k):>26}" for k in KS))
for nom in ("avant", "après"):
    cases = []
    for k in KS:
        n = sum(r is not None and r <= k for r in rangs[nom].values())
        bas, haut = intervalle_wilson(n, total)
        cases.append(f"{n:>3}/{total} = {n / total:>4.0%} ({bas:.0%}-{haut:.0%})")
    print(f"  {nom:>6} " + " ".join(f"{c:>26}" for c in cases))

print("\nÉTAPE 3 — test des signes, question par question")
decisions = {}
for k in KS:
    gagnees = [q["id"] for q in repondables
               if not (rangs["avant"][q["id"]] or 99) <= k and (rangs["après"][q["id"]] or 99) <= k]
    perdues = [q["id"] for q in repondables
               if (rangs["avant"][q["id"]] or 99) <= k and not (rangs["après"][q["id"]] or 99) <= k]
    p = test_des_signes(len(gagnees), len(perdues))
    decisions[k] = p
    print(f"  rang {k:<2} : {len(gagnees)} gagnées, {len(perdues)} perdues, p = {p:.3f}")
    if k == 1:
        print(f"    gagnées au rang 1 : {', '.join(gagnees) or 'aucune'}")
        print(f"    perdues au rang 1 : {', '.join(perdues) or 'aucune'}")

print("\nÉTAPE 4 — ce qu'on en déduit")
if decisions[1] < 0.05:
    print("  Rang 1 : l'écart passe le seuil, le réordonnancement est retenu pour la suite.")
else:
    print("  Rang 1 : l'écart ne passe pas le seuil de 0,05 ; le réordonnancement n'est PAS démontré.")
print("  Le test fermé n'a pas été ouvert.")
