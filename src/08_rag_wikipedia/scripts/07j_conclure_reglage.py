"""
08_rag_wikipedia — Leçon 7j : le meilleur réglage de fine-tuning (conclusion)
============================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07j_conclure_reglage.py

L'ESSENTIEL EN 30 SECONDES
Dernier essai : cumuler les EXEMPLES DISTINCTS les plus nombreux (7 999 à trous v2 + 2 565
PIAF = 10 564) avec le même nombre de pas que le cumul de référence (940 pas contre 939).
Seule la variable « nombre d'exemples distincts » change par rapport au cumul 5 000.
Le script lit les réussites de la leçon 06 pour tous les checkpoints et désigne le réglage à
GARDER, selon une règle fixée avant la mesure.

PRÉALABLE
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 10564 mixte_v2 1.424
    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py models/checkpoints/lecture_mixte_v2_n10564_e1.424.pt

RÈGLES DE DÉCISION (fixées avant la mesure ; priorité : savoir répondre ; l'oubli est toléré)
Critère : réussites avec la phrase de preuve sur 88 questions (la mesure surestime d'environ
un quart, voir la relecture dans le suivi ; elle sert à comparer, pas à annoncer un niveau).
Pour l'essai (référence : cumul 5 000, 939 pas, 16/88) :
- >= 20/88 : plus d'exemples distincts améliorent le cumul ;
- <= 14/88 : pas d'amélioration ;
- 15-19 : ambigu.
RÉGLAGE À GARDER :
- le checkpoint ayant le plus de réussites ; en cas d'égalité (écart <= 2), celui qui oublie
  le moins ; l'oubli ne décide qu'à égalité de capacité.
Le RAG et le test fermé ne servent PAS à choisir : le test fermé reste fermé jusqu'à la
leçon 09.
"""

import json
import sys
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from evaluation import test_des_signes  # noqa: E402

LOGS = RACINE / "logs/08_rag_wikipedia"
CANDIDATS = {  # nom : (stem, pas, oubli lu dans les journaux 07b)
    "à trous v1, 3 000, 3 ép.": ("lecture_n3000", 564, 0.206),
    "à trous v2, 7 999, 1,128 ép.": ("lecture_v2_n7999_e1.128", 564, 0.238),
    "PIAF 2 500, 3 ép.": ("lecture_piaf_n2500", 471, 0.350),
    "cumul 5 000, 3 ép.": ("lecture_mixte_n5000", 939, 0.460),
    "cumul 5 000, 6 ép.": ("lecture_mixte_n5000_e6", 1878, 0.762),
    "cumul v2 10 564, 1,424 ép.": ("lecture_mixte_v2_n10564_e1.424", 940, None),
}
TOTAL = 88

print("ÉTAPE 1 — réussites sur 88 questions (phrase de preuve)")
resultats = {}
for nom, (stem, pas, oubli) in CANDIDATS.items():
    chemin = LOGS / f"rag_06_reussites_{stem}.json"
    if not chemin.is_file():
        sys.exit(f"Fichier absent : {chemin.relative_to(RACINE)}")
    resultats[nom] = set(json.loads(chemin.read_text(encoding="utf-8"))["phrase de preuve"])
    oubli_txt = f"{oubli:+.3f}" if oubli is not None else "voir journal 07b"
    print(f"  {nom:>30} : {len(resultats[nom]):>2}/{TOTAL} ; {pas:>4} pas ; oubli {oubli_txt}")

print("\nÉTAPE 2 — essai contre le cumul 5 000 (3 ép.)")
ref, essai = resultats["cumul 5 000, 3 ép."], resultats["cumul v2 10 564, 1,424 ép."]
print(f"  {len(essai - ref)} gagnées, {len(ref - essai)} perdues, p = {test_des_signes(len(essai - ref), len(ref - essai)):.3f}")
n = len(essai)
print("  Décision :", "plus d'exemples distincts améliorent" if n >= 20 else "pas d'amélioration" if n <= 14 else "ambigu", f"({n}/88 contre 16)")

print("\nÉTAPE 3 — réglage à garder")
meilleur = max(len(v) for v in resultats.values())
finalistes = [nom for nom, v in resultats.items() if len(v) >= meilleur - 2]
print(f"  Finalistes (<= 2 réussites du meilleur, {meilleur}/88) : {', '.join(finalistes)}")
print("  À égalité de capacité, on garde celui qui oublie le moins (voir étape 1 et le journal du cumul v2).")
