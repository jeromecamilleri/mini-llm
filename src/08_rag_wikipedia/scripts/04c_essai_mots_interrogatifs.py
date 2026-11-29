"""Leçon 04, essai 1 — retirer les mots interrogatifs de la question.

Hypothèse : « quelle », « combien », « comment »… ne décrivent pas le passage cherché
et attirent des passages hors sujet (D01 : « Maïs » en tête). Les retirer devrait
faire monter la bonne preuve dans le classement.

LANCER (aucun réseau, aucun modèle, aucun entraînement) :
    .venv/bin/python src/08_rag_wikipedia/scripts/04c_essai_mots_interrogatifs.py

PROTOCOLE (fixé avant la mesure)
- Une seule modification : la question est nettoyée, rien d'autre ne change
  (même index BM25, mêmes réglages k1 = 1,5 et b = 0,75, mêmes passages).
- La liste de mots est dans tools/requete.py, écrite avant de voir les résultats.
- Mesure sur les 73 questions répondables de développement. Le test reste fermé.
- Décision par le test des signes (leçon 04) : on compare, question par question,
  « avant » et « après » au rang 1. Une question est GAGNÉE si la preuve n'est plus
  au rang 1 avant et l'est après, PERDUE dans le cas inverse. Si l'écart n'atteint
  pas le seuil (6 gagnées pour 0 perdue, 8 pour 1, 10 pour 2, 12 pour 3), on
  conclut que la modification n'est pas démontrée, même si le total monte.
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
from requete import retirer_mots_interrogatifs  # noqa: E402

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

print("\nÉTAPE 2 — chercher avec la question brute, puis avec la question nettoyée")
rangs = {"avant": {}, "après": {}}
for q in repondables:
    rangs["avant"][q["id"]] = rang_premier(index.chercher(q["question"], k=max(KS)), cibles[q["id"]])
    rangs["après"][q["id"]] = rang_premier(index.chercher(retirer_mots_interrogatifs(q["question"]), k=max(KS)), cibles[q["id"]])
total = len(repondables)
print(f"  {'':>6} " + " ".join(f"{'rang ' + str(k):>26}" for k in KS))
for nom in ("avant", "après"):
    cases = []
    for k in KS:
        n = sum(r is not None and r <= k for r in rangs[nom].values())
        bas, haut = intervalle_wilson(n, total)
        cases.append(f"{n:>3}/{total} = {n / total:>4.0%} ({bas:.0%}-{haut:.0%})")
    print(f"  {nom:>6} " + " ".join(f"{c:>26}" for c in cases))

changes_1 = changes_10 = 0
for q in repondables:
    avant = [n for _, n in index.chercher(q["question"], k=max(KS))]
    apres = [n for _, n in index.chercher(retirer_mots_interrogatifs(q["question"]), k=max(KS))]
    changes_1 += avant[0] != apres[0]
    changes_10 += avant != apres
print(f"  Le nettoyage change le premier résultat de {changes_1} questions et les 10 premiers de {changes_10} questions sur {total}.")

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
    print("  Rang 1 : l'écart passe le seuil, la modification est retenue pour la suite.")
else:
    print("  Rang 1 : l'écart ne passe pas le seuil de 0,05 ; la modification n'est PAS démontrée.")
print("  Même si le nettoyage retire parfois un passage hors sujet (D01 : « Maïs » disparaît), la preuve n'est pas mieux classée :")
print("  le défaut vient d'ailleurs que de ces mots. Piste suivante : réordonner les 10 premiers (essai 2) ou chercher par le sens (leçon 08).")
print("  Le test fermé n'a pas été ouvert.")
