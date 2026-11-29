"""Leçon 04, essai 4 — ajouter le nom de la section après le titre.

Hypothèse : la section précise le sujet du passage (« Description / Corps / Biométrie »).
Un passage qui dit « Les femelles sont plus petites » gagne les mots « corps » et
« biométrie ». Le titre et la section sont des métadonnées de la page Wikipédia : elles
existent avant toute question et ne contiennent aucune réponse.

LANCER (aucun réseau, aucun modèle, aucun entraînement) :
    .venv/bin/python src/08_rag_wikipedia/scripts/04f_essai_section.py

PROTOCOLE (fixé avant la mesure)
- Référence « avant » : texte indexé = « titre. passage » (essai 3, adopté à titre provisoire).
- Modification « après » : « titre. section. passage ». Rien d'autre ne change
  (mêmes réglages BM25, mêmes questions, même évaluation sur le texte d'origine).
- Décision unique : test des signes au rang 1 sur les 93 questions répondables
  (73 de développement + 20 de confirmation), seuil p < 0,05. Les lots sont aussi
  affichés séparément à titre d'information. Le test fermé reste fermé.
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

print("ÉTAPE 1 — charger les passages et les questions")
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
lots["ensemble"] = lots["développement"] + lots["confirmation"]
cibles = {q["id"]: passages_justificatifs(q, normalises, titres) for q in lots["ensemble"]}
print("  " + ", ".join(f"{len(lot)} questions ({nom})" for nom, lot in lots.items()) + ".")

print("\nÉTAPE 2 — deux index : « titre. passage », puis « titre. section. passage »")
index_avant = IndexBM25([f"{t}. {x}" for t, x in zip(titres, textes)])
index_apres = IndexBM25([f"{t}. {p['section']}. {x}" for t, p, x in zip(titres, passages, textes)])
rangs = {"avant": {}, "après": {}}
for q in lots["ensemble"]:
    rangs["avant"][q["id"]] = rang_premier(index_avant.chercher(q["question"], k=max(KS)), cibles[q["id"]])
    rangs["après"][q["id"]] = rang_premier(index_apres.chercher(q["question"], k=max(KS)), cibles[q["id"]])

decision = None
for nom_lot, questions in lots.items():
    print(f"\nÉTAPE 3 — lot « {nom_lot} »")
    total = len(questions)
    print(f"  {'':>6} " + " ".join(f"{'rang ' + str(k):>26}" for k in KS))
    for nom in ("avant", "après"):
        cases = []
        for k in KS:
            n = sum((rangs[nom][q["id"]] or 99) <= k for q in questions)
            bas, haut = intervalle_wilson(n, total)
            cases.append(f"{n:>3}/{total} = {n / total:>4.0%} ({bas:.0%}-{haut:.0%})")
        print(f"  {nom:>6} " + " ".join(f"{c:>26}" for c in cases))
    for k in KS:
        gagnees = [q["id"] for q in questions
                   if not (rangs["avant"][q["id"]] or 99) <= k and (rangs["après"][q["id"]] or 99) <= k]
        perdues = [q["id"] for q in questions
                   if (rangs["avant"][q["id"]] or 99) <= k and not (rangs["après"][q["id"]] or 99) <= k]
        p = test_des_signes(len(gagnees), len(perdues))
        print(f"  rang {k:<2} : {len(gagnees)} gagnées, {len(perdues)} perdues, p = {p:.3f}")
        if k == 1:
            print(f"    gagnées au rang 1 : {', '.join(gagnees) or 'aucune'}")
            print(f"    perdues au rang 1 : {', '.join(perdues) or 'aucune'}")
            if nom_lot == "ensemble":
                decision = p

print("\nÉTAPE 4 — ce qu'on en déduit (décision sur l'ensemble, rang 1)")
if decision < 0.05:
    print("  L'écart passe le seuil de 0,05 : la section est retenue en plus du titre.")
else:
    print("  L'écart ne passe pas le seuil de 0,05 : la section n'est PAS démontrée.")
print("  Le test fermé n'a pas été ouvert.")
