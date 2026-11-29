"""
08_rag_wikipedia — Leçon 7i : plus de pas, ou plus d'exemples ?
==============================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07i_plus_de_pas_plus_d_exemples.py

L'ESSENTIEL EN 30 SECONDES
Le contrôle 07g a montré que le gain du cumul vient surtout du NOMBRE DE PAS d'entraînement
(16/88 à 939 pas, 10/88 à 470 pas avec les mêmes 5 000 exemples). On teste deux leviers,
chacun avec UNE seule variable qui change :

C. PLUS DE PAS : le cumul (5 000 exemples, LR 1e-4) à 6 époques = 1 878 pas, contre
   16/88 à 3 époques (939 pas).
D. PLUS D'EXEMPLES, PAS CONSTANTS : exemples à trous v2 (7 999 exemples distincts,
   1,128 époque = 564 pas) contre le jeu à trous v1 (3 000 exemples, 3 époques = 564 pas ;
   6/88). Même nombre de pas, mais des exemples jamais répétés.

PRÉALABLE
    .venv/bin/python src/08_rag_wikipedia/scripts/07h_fabriquer_plus_exemples.py
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 5000 mixte 6
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 7999 a_trous_v2 1.128
    puis la leçon 06 sur chaque checkpoint.

RÈGLES DE DÉCISION (fixées avant la mesure ; priorité : savoir répondre ; l'oubli est toléré
mais affiché). Critère : réussites avec la phrase de preuve sur 88 questions ; le test des
signes est donné pour information.
C. contre 16/88 :
   - >= 20/88 : plus de pas aide encore ;
   - <= 14/88 : plateau ou dégradation (le gain s'arrête vers 939 pas) ;
   - 15-19 : ambigu (écart dans le bruit).
D. contre 6/88 (v1 seul, 564 pas) :
   - >= 10/88 : plus d'exemples distincts aident à pas constants ;
   - <= 7/88 : plus d'exemples n'aident pas à ce niveau de pas ;
   - 8-9 : ambigu.
Les comparaisons D utilisent le même nombre de pas ET le même LR que le v1 ; l'écart de
composition (plus d'exemples distincts) est donc l'unique variable.
"""

import json
import sys
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from evaluation import test_des_signes  # noqa: E402

LOGS = RACINE / "logs/08_rag_wikipedia"
REF_C, REF_D = "lecture_mixte_n5000", "lecture_n3000"
C, D = "lecture_mixte_n5000_e6", "lecture_v2_n7999_e1.128"
TOTAL = 88


def charger(stem):
    chemin = LOGS / f"rag_06_reussites_{stem}.json"
    if not chemin.is_file():
        sys.exit(f"Fichier absent : {chemin.relative_to(RACINE)}")
    return json.loads(chemin.read_text(encoding="utf-8"))


print("ÉTAPE 1 — réussites sur 88 questions")
for nom, (ref, essai) in {"C plus de pas": (REF_C, C), "D plus d'exemples": (REF_D, D)}.items():
    r, e = charger(ref), charger(essai)
    for cond in ("phrase de preuve", "RAG"):
        a, b = set(r[cond]), set(e[cond])
        print(f"  {nom:>18}, {cond:>16} : référence {len(a)}/{TOTAL} -> essai {len(b)}/{TOTAL}"
              f" ({len(b - a)} gagnées, {len(a - b)} perdues, p = {test_des_signes(len(b - a), len(a - b)):.3f})")

print("\nÉTAPE 2 — décision")
nc, nd = len(charger(C)["phrase de preuve"]), len(charger(D)["phrase de preuve"])
print("  C :", "plus de pas aide encore" if nc >= 20 else "plateau ou dégradation" if nc <= 14 else "ambigu", f"({nc}/88 contre 16)")
print("  D :", "plus d'exemples aident" if nd >= 10 else "plus d'exemples n'aident pas" if nd <= 7 else "ambigu", f"({nd}/88 contre 6)")
print("  (oubli : lire rag_07b_fine_tuning_mixte_n5000_e6.txt et rag_07b_fine_tuning_v2_n7999_e1.128.txt)")
