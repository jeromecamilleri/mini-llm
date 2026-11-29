"""
08_rag_wikipedia — Leçon 7h : fabriquer PLUS d'exemples à trous (jeu v2)
=======================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07h_fabriquer_plus_exemples.py [N]

L'ESSENTIEL EN 30 SECONDES
Le jeu v1 ne compte que 3 000 exemples pour plus de 10 000 passages libres. Pour savoir si
« plus d'exemples » aide (à nombre de pas d'entraînement constant), on en fabrique plus
(8 000 par défaut), avec la même fonction que 07a.

Garanties :
- dossier séparé `lecture_v2` : le jeu v1 n'est pas modifié ;
- la VALIDATION de v1 est recopiée telle quelle : les mesures restent comparables ;
- les articles de validation et les 123 articles de questions restent exclus de
  l'apprentissage (mêmes règles que 07a) ; le script vérifie 0 fuite.
Rien n'est entraîné ici. Dossier ignoré par Git (datasets/wikipedia_fr/).
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
sys.path.insert(0, str(SRC / "06_corpus" / "tools"))
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from evaluation import charger_questions, normaliser_preuve  # noqa: E402
from exemples_lecture import fabriquer  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
V1 = RACINE / "datasets/wikipedia_fr/pilote_200_v1/lecture_v1"
V2 = RACINE / "datasets/wikipedia_fr/pilote_200_v1/lecture_v2"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8000

print("ÉTAPE 1 — fabriquer", N, "exemples (même fonction et même graine que 07a)")
bpe = BPE.charger(TOKENIZER)
questions = charger_questions(CHAPITRE / "questions_wikipedia.json")
exclus = {q["article"] for q in questions if "article" in q}
preuves = {normaliser_preuve(p) for q in questions for p in q.get("preuves", [])}
appr, _, stats = fabriquer(lire_passages(PASSAGES), exclus, preuves, bpe, 256, N, 300)
validation = [json.loads(l) for l in (V1 / "validation.jsonl").open(encoding="utf-8")]
print(f"  Apprentissage : {len(appr)} exemples ; rejets {stats['rejets']}")
print(f"  {dict(Counter(e['type'] for e in appr))} ; {len({e['article'] for e in appr})} articles")

print("\nÉTAPE 2 — vérifications")
fuite_articles = {e["article"] for e in appr} & {e["article"] for e in validation}
fuite_preuves = sum(any(p in normaliser_preuve(e["prompt"]) for p in preuves) for e in appr)
prompts_val = {e["prompt"] for e in validation}
print(f"  Articles communs apprentissage/validation : {len(fuite_articles)} (doit être 0)")
print(f"  Exemples contenant une phrase de preuve : {fuite_preuves} (doit être 0)")
print(f"  Prompts identiques à la validation : {sum(e['prompt'] in prompts_val for e in appr)} (doit être 0)")
if fuite_articles:
    sys.exit("Fuite détectée : rien n'est écrit.")
if fuite_preuves:
    appr = [e for e in appr if not any(p in normaliser_preuve(e["prompt"]) for p in preuves)]
    print(f"  {fuite_preuves} exemple(s) écarté(s) : il contenait une phrase de preuve ; reste {len(appr)} exemples.")
if len(appr) < N:
    print(f"  ATTENTION : seulement {len(appr)} exemples possibles sur {N} demandés.")

print("\nÉTAPE 3 — écriture (ignorée par Git)")
V2.mkdir(parents=True, exist_ok=True)
with (V2 / "apprentissage.jsonl").open("w", encoding="utf-8") as f:
    for i, e in enumerate(appr):
        f.write(json.dumps({"id": f"{i:05d}", **{k: v for k, v in e.items() if k != "id"}}, ensure_ascii=False) + "\n")
shutil.copy(V1 / "validation.jsonl", V2 / "validation.jsonl")
print(f"  {V2.relative_to(RACINE)} : {len(appr)} exemples d'apprentissage + validation v1 recopiée")
