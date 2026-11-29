"""
08_rag_wikipedia — Leçon 7g : deux contrôles sur le cumul (pas égaux, oubli)
===========================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07g_controles_cumul.py

L'ESSENTIEL EN 30 SECONDES
Le cumul (2 500 à trous + 2 500 PIAF, 3 époques = 939 pas) a donné 16/88 avec la phrase
de preuve, contre 7 et 10 pour les jeux seuls (environ 470 pas chacun). Deux questions :
A. Le gain vient-il du mélange, ou seulement de deux fois plus de pas d'entraînement ?
   Contrôle : même mélange, 1,5 époque = 469 pas (autant que chaque jeu seul).
B. Peut-on garder ce gain en oubliant moins ? Essai : même cumul, 3 époques,
   mais LR maximal 3e-5 au lieu de 1e-4. Une seule variable change.
Chaque essai est indépendant : un seul paramètre diffère du cumul de référence.

PRÉALABLE
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 5000 mixte 1.5
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 5000 mixte 3 3e-5
    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py models/checkpoints/lecture_mixte_n5000_e1.5.pt
    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py models/checkpoints/lecture_mixte_n5000_e3_lr3e-5.pt

RÈGLES DE DÉCISION (fixées avant la mesure ; priorité : savoir répondre ; l'oubli est toléré)
Référence : cumul 16/88 (phrase de preuve), oubli +0,460 ; jeux seuls : 7/88 et 10/88.
A. Contrôle à pas égaux (réussites avec la phrase de preuve) :
   - >= 13/88 : le mélange compte (plus que le meilleur jeu seul, 10, d'au moins 3) ;
   - <= 11/88 : l'essentiel venait du nombre de pas ;
   - 12/88 : ambigu.
B. LR plus petit :
   - « on garde le gain » si >= 14/88 (il reste net) ; l'oubli est alors comparé à +0,460 ;
   - « le gain disparaît » si <= 11/88 : on accepte l'oubli, la capacité prime ;
   - 12-13/88 : ambigu.
Test des signes (cumul de référence contre chaque essai) donné pour information.
"""

import json
import sys
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from evaluation import test_des_signes  # noqa: E402

LOGS = RACINE / "logs/08_rag_wikipedia"
ESSAIS = {"référence (3 ép., LR 1e-4)": "lecture_mixte_n5000",
          "A pas égaux (1,5 ép.)": "lecture_mixte_n5000_e1.5",
          "B LR 3e-5 (3 ép.)": "lecture_mixte_n5000_e3_lr3e-5"}
TOTAL = 88

d = {}
for nom, stem in ESSAIS.items():
    chemin = LOGS / f"rag_06_reussites_{stem}.json"
    if not chemin.is_file():
        sys.exit(f"Fichier absent : {chemin.relative_to(RACINE)}")
    d[nom] = json.loads(chemin.read_text(encoding="utf-8"))

print("ÉTAPE 1 — réussites sur 88 questions")
for nom in d:
    print(f"  {nom:>28} : preuve {len(d[nom]['phrase de preuve'])}/{TOTAL} ; RAG {len(d[nom]['RAG'])}/{TOTAL}")

print("\nÉTAPE 2 — test des signes contre la référence (phrase de preuve)")
ref = set(d["référence (3 ép., LR 1e-4)"]["phrase de preuve"])
for nom in list(d)[1:]:
    e = set(d[nom]["phrase de preuve"])
    print(f"  {nom:>28} : {len(e - ref)} gagnées, {len(ref - e)} perdues, p = {test_des_signes(len(e - ref), len(ref - e)):.3f}")

print("\nÉTAPE 3 — décision")
na = len(d["A pas égaux (1,5 ép.)"]["phrase de preuve"])
nb = len(d["B LR 3e-5 (3 ép.)"]["phrase de preuve"])
print("  A :", "le mélange compte" if na >= 13 else "surtout le nombre de pas" if na <= 11 else "ambigu", f"({na}/88)")
print("  B :", "on garde le gain" if nb >= 14 else "le gain disparaît" if nb <= 11 else "ambigu", f"({nb}/88)")
print("  (oubli : lire rag_07b_fine_tuning_mixte_n5000_e*.txt)")
