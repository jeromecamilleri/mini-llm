"""
08_rag_wikipedia — Leçon 7e : exemples à trous ou vraies questions (PIAF) ?
==========================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07e_comparer_jeux.py

L'ESSENTIEL EN 30 SECONDES
Deux GPT partent du même point (P4 + théâtre) et reçoivent le même fine-tuning (mêmes
réglages, 2 500 exemples) ; seule la nature des exemples change :
- « à trous » : phrases dont un groupe est masqué (leçon 07a) ;
- « PIAF » : de vraies questions écrites par des volontaires (leçon 07d).
On les compare, question par question, sur les 88 questions de la leçon 06.
Le script ne génère rien : il lit les fichiers logs/08_rag_wikipedia/rag_06_reussites_*.json
écrits par la leçon 06 avec chaque checkpoint.

PRÉALABLE (déjà exécuté avant cette comparaison)
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 2500
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 2500 piaf
    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py models/checkpoints/lecture_n2500.pt
    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py models/checkpoints/lecture_piaf_n2500.pt

POURQUOI 2 500 ET PAS 3 000 ?
Après filtrage, PIAF ne fournit que 2 565 exemples d'apprentissage. Pour qu'une seule
variable change, les deux jeux ont le même volume.

RÈGLES DE DÉCISION (fixées avant la mesure)
Critère principal : réussites avec la phrase de preuve (88 questions), test des signes
bilatéral entre les deux checkpoints (seuil p < 0,05).
- « PIAF est meilleur » si PIAF gagne des questions que l'autre ne gagne pas, avec
  p < 0,05 ET au moins 12 réussites sur 88 (le double des 6-7 de la leçon 07).
- « La nature des exemples ne se voit pas » si l'écart n'est pas démontré : cela ne
  prouve pas l'égalité, 88 questions ne détectent qu'un écart important.
- Le RAG (contexte de la leçon 05) est examiné pour information, avec le même test.
- L'oubli des livres est mesuré à part par la leçon 07b (seuil +0,15).
"""

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
sys.path.insert(0, str(CHAPITRE / "tools"))
from evaluation import intervalle_wilson, test_des_signes  # noqa: E402

LOGS = RACINE / "logs/08_rag_wikipedia"
JEUX = {"à trous": "lecture_n2500", "PIAF": "lecture_piaf_n2500"}
TOTAL = 88

print("ÉTAPE 1 — lecture des réussites par question")
donnees = {}
for nom, stem in JEUX.items():
    chemin = LOGS / f"rag_06_reussites_{stem}.json"
    if not chemin.is_file():
        sys.exit(f"Fichier absent : {chemin.relative_to(RACINE)} (lancer la leçon 06 avec ce checkpoint)")
    donnees[nom] = json.loads(chemin.read_text(encoding="utf-8"))
    print(f"  {nom:>8} : {chemin.relative_to(RACINE)}")

print("\nÉTAPE 2 — réussites sur 88 questions")
print(f"  {'':>10} {'sans document':>16} {'phrase de preuve':>20} {'RAG':>16}")
for nom, d in donnees.items():
    cases = []
    for c in ("sans document", "phrase de preuve", "RAG"):
        n = len(d[c])
        bas, haut = intervalle_wilson(n, TOTAL)
        cases.append(f"{n:>3}/{TOTAL} ({bas:.0%}-{haut:.0%})")
    print(f"  {nom:>10} " + " ".join(f"{c:>18}" for c in cases))

print("\nÉTAPE 3 — test des signes : à trous -> PIAF")
for condition in ("phrase de preuve", "RAG"):
    a, b = set(donnees["à trous"][condition]), set(donnees["PIAF"][condition])
    gagnees, perdues = sorted(b - a), sorted(a - b)
    print(f"  {condition:>17} : {len(gagnees)} gagnées, {len(perdues)} perdues, p = {test_des_signes(len(gagnees), len(perdues)):.3f}")
    print(f"      gagnées : {', '.join(gagnees) or '—'} ; perdues : {', '.join(perdues) or '—'}")

print("\nÉTAPE 4 — décision")
a, b = set(donnees["à trous"]["phrase de preuve"]), set(donnees["PIAF"]["phrase de preuve"])
p = test_des_signes(len(b - a), len(a - b))
meilleur = len(b) > len(a) and p < 0.05 and len(b) >= 12
print(f"  PIAF : {len(b)}/{TOTAL} ; à trous : {len(a)}/{TOTAL} ; p = {p:.3f}")
print(f"  « PIAF est meilleur » : {'OUI' if meilleur else 'NON, non démontré'}")
