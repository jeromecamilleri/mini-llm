"""Leçon 04, essai 3 — écrire le titre de l'article devant chaque passage.

Hypothèse : un passage dit souvent « Il mesure 3 m » sans répéter le sujet, alors que la
question le nomme (« Quelle est la taille de la girafe ? »). Si l'index lit « Girafe. Il
mesure 3 m », le mot « girafe » devient un indice de plus. C'est la même idée que le
« contextual retrieval » décrit par Anthropic, réduite à sa forme la plus simple.

LANCER (aucun réseau, aucun modèle, aucun entraînement) :
    .venv/bin/python src/08_rag_wikipedia/scripts/04e_essai_titre.py

PROTOCOLE (fixé avant la mesure)
- Une seule modification : le texte INDEXÉ devient « titre + passage ». Les passages
  eux-mêmes, les réglages BM25 (k1 = 1,5 ; b = 0,75) et les questions ne changent pas.
- Les passages justificatifs sont cherchés dans le texte d'origine, sans le titre :
  l'évaluation reste identique pour « avant » et « après ».
- Seul le titre est ajouté, pas la section (une variable à la fois).
- Première mesure sur les 73 questions de développement : au rang 1, 7 gagnées pour
  1 perdue (p = 0,070), seuil manqué de justesse. On ne change pas la règle après coup.
- Confirmation : 20 questions NOUVELLES (C01–C20), sur 20 articles jamais utilisés,
  écrites à partir d'un tirage au hasard (graine 2026) puis prises dans l'ordre du tirage,
  sans regarder si le titre aide. Décision unique, fixée ici : test des signes au rang 1
  sur ces 20 questions, seuil p < 0,05 (6 gagnées pour 0 perdue, 8 pour 1, 10 pour 2).
  Le test fermé reste fermé.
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

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
KS = (1, 3, 10)

print("ÉTAPE 1 — charger les passages et les questions de développement")
if not PASSAGES.exists():
    sys.exit(f"Passages absents : lancer d'abord la leçon 02 ({PASSAGES.relative_to(RACINE)}).")
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
titres = [p["titre"] for p in passages]
toutes = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json") if q["repondable"]]
lots = {
    "développement": [q for q in toutes if q["groupe"] == "developpement"],
    "confirmation": [q for q in toutes if q["groupe"] == "confirmation"],
}
cibles = {q["id"]: passages_justificatifs(q, normalises, titres) for lot in lots.values() for q in lot}
print("  " + ", ".join(f"{len(lot)} questions de {nom}" for nom, lot in lots.items()) + ".")

print("\nÉTAPE 2 — deux index : passage seul, puis « titre. passage »")
index_avant = IndexBM25(textes)
index_apres = IndexBM25([f"{t}. {x}" for t, x in zip(titres, textes)])
decision = None
for nom_lot, repondables in lots.items():
    print(f"\nÉTAPE 3 — lot « {nom_lot} » : classement puis test des signes")
    rangs = {"avant": {}, "après": {}}
    for q in repondables:
        rangs["avant"][q["id"]] = rang_premier(index_avant.chercher(q["question"], k=max(KS)), cibles[q["id"]])
        rangs["après"][q["id"]] = rang_premier(index_apres.chercher(q["question"], k=max(KS)), cibles[q["id"]])
    total = len(repondables)
    print(f"  {'':>6} " + " ".join(f"{'rang ' + str(k):>26}" for k in KS))
    for nom in ("avant", "après"):
        cases = []
        for k in KS:
            n = sum(r is not None and r <= k for r in rangs[nom].values())
            bas, haut = intervalle_wilson(n, total)
            cases.append(f"{n:>3}/{total} = {n / total:>4.0%} ({bas:.0%}-{haut:.0%})")
        print(f"  {nom:>6} " + " ".join(f"{c:>26}" for c in cases))
    for k in KS:
        gagnees = [q["id"] for q in repondables
                   if not (rangs["avant"][q["id"]] or 99) <= k and (rangs["après"][q["id"]] or 99) <= k]
        perdues = [q["id"] for q in repondables
                   if (rangs["avant"][q["id"]] or 99) <= k and not (rangs["après"][q["id"]] or 99) <= k]
        p = test_des_signes(len(gagnees), len(perdues))
        print(f"  rang {k:<2} : {len(gagnees)} gagnées, {len(perdues)} perdues, p = {p:.3f}")
        if k == 1:
            print(f"    gagnées au rang 1 : {', '.join(gagnees) or 'aucune'}")
            print(f"    perdues au rang 1 : {', '.join(perdues) or 'aucune'}")
            if nom_lot == "confirmation":
                decision = p

print("\nÉTAPE 4 — ce qu'on en déduit (décision sur le lot de confirmation, rang 1)")
if decision < 0.05:
    print("  L'écart passe le seuil de 0,05 sur des questions neuves : le titre est retenu pour la suite.")
else:
    print("  L'écart ne passe pas le seuil de 0,05 sur des questions neuves : le titre n'est PAS démontré.")
print("  Le test fermé n'a pas été ouvert.")
