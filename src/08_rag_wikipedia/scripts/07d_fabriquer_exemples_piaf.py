"""
08_rag_wikipedia — Leçon 7d : exemples PIAF (vraies questions), sans entraîner
==============================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07d_fabriquer_exemples_piaf.py

L'ESSENTIEL EN 30 SECONDES
La leçon 07 a montré que des exemples « à trou » apprennent la tâche à trou (39 %) mais
transfèrent peu aux questions naturelles (6-7 réponses sur 88). Hypothèse : c'est la
NATURE des exemples qui limite, pas leur nombre. On la teste avec PIAF, un jeu de
3 835 vraies questions sur Wikipédia français (licence MIT d'après la fiche
Hugging Face ; le texte vient de Wikipédia). Même format, même volume que 7a : une
seule variable change.

COMMENT ?
Chaque ligne PIAF a un contexte Wikipédia, une question rédigée par un volontaire et la
réponse copiée du contexte. On garde la phrase qui contient la réponse avec ses voisines
(le contexte entier dépasse le budget du GPT) ; 20 % d'exemples « sans réponse »
(source d'un autre article).

GARDE-FOUS
Articles cités par nos 138 questions exclus ; aucune phrase de preuve annotée ;
questions de moins de 4 mots écartées (« Combien d'employeurs » ne se comprend pas
sans son contexte) ; validation sur d'autres articles que l'apprentissage ; pas de
caractère inconnu du BPE.

TÉLÉCHARGEMENT (déjà fait, hors Git)
datasets/wikipedia_fr/piaf/train.jsonl : 3 835 lignes, récupérées via l'API de lecture
de Hugging Face (le format parquet demande pyarrow, absent du projet).
"""

import json
import sys
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
sys.path.insert(0, str(SRC / "06_corpus" / "tools"))
sys.path.insert(0, str(CHAPITRE / "tools"))
from bpe_rapide import BPE  # noqa: E402
from evaluation import charger_questions, normaliser_preuve  # noqa: E402
from exemples_piaf import fabriquer_piaf  # noqa: E402

PIAF = RACINE / "datasets/wikipedia_fr/piaf/train.jsonl"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
SORTIE = RACINE / "datasets/wikipedia_fr/piaf/lecture_piaf_v1"
T_MAX = 256
N_APPR, N_VAL = 3000, 300

print("ÉTAPE 1 — PIAF, questions annotées, tokenizer")
for chemin in (PIAF, TOKENIZER):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
bpe = BPE.charger(TOKENIZER)
lignes = [json.loads(l) for l in PIAF.open(encoding="utf-8")]
questions = charger_questions(CHAPITRE / "questions_wikipedia.json")
exclus = {q["article"] for q in questions if "article" in q}
preuves = {normaliser_preuve(p) for q in questions for p in q.get("preuves", [])}
print(f"  {len(lignes)} lignes PIAF ; {len({l['title'] for l in lignes})} articles ; {len(exclus)} articles exclus de notre côté.")

print("\nÉTAPE 2 — convertir (déterministe, graine 0)")
appr, val, stats = fabriquer_piaf(lignes, exclus, preuves, bpe, T_MAX, N_APPR, N_VAL)
print(f"  Lignes retenues avant tirage : {stats['candidats']} dans {stats['articles']} articles ({stats['articles_validation']} pour la validation)")
print(f"  Rejets : {stats['rejets']}")
print(f"  Apprentissage : {len(appr)} exemples ; validation : {len(val)} exemples.")

print("\nÉTAPE 3 — composition")
for nom, jeu in (("apprentissage", appr), ("validation", val)):
    print(f"  {nom} : {dict(Counter(e['type'] for e in jeu))} ; {len({e['article'] for e in jeu})} articles")
print(f"  Articles communs apprentissage/validation : {len({e['article'] for e in appr} & {e['article'] for e in val})} (doit être 0)")
tailles = [len(bpe.encoder(e["prompt"] + " " + e["reponse"] + "\n")) for e in appr]
millions = f"{sum(tailles) / 1e6:.2f}".replace(".", ",")
print(f"  Longueur prompt + réponse : min {min(tailles)}, moyenne {sum(tailles) / len(tailles):.0f}, max {max(tailles)} tokens ; total ≈ {millions} million")
fuites = sum(any(p in normaliser_preuve(e["prompt"]) for p in preuves) for e in appr + val)
print(f"  Exemples contenant une phrase de preuve annotée : {fuites} (doit être 0)")

print("\nÉTAPE 4 — douze exemples à lire (dix réguliers et deux « sans réponse »)")
pas = max(1, len(appr) // 10)
sans = [e for e in appr if e["type"] == "sans_reponse"][:2]
for e in appr[::pas][:10] + sans:
    print(f"\n  [{e['id']}] type={e['type']} article={e['article']}")
    print("  " + e["prompt"].replace("\n", "\n  "))
    print(f"   -> {e['reponse']!r}")

print("\nÉTAPE 5 — écriture des fichiers (ignorés par Git)")
SORTIE.mkdir(parents=True, exist_ok=True)
for nom, jeu in (("apprentissage", appr), ("validation", val)):
    with (SORTIE / f"{nom}.jsonl").open("w", encoding="utf-8") as f:
        for e in jeu:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"  {(SORTIE / f'{nom}.jsonl').relative_to(RACINE)} : {len(jeu)} lignes")
print("  Aucun entraînement lancé.")
