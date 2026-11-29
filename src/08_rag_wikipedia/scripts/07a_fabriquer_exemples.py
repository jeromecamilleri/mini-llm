"""
08_rag_wikipedia — Leçon 7a : fabriquer les exemples d'apprentissage (sans entraîner)
=====================================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07a_fabriquer_exemples.py

L'ESSENTIEL EN 30 SECONDES
La leçon 06 a montré que le GPT ne répond pas, même avec la phrase de preuve sous les
yeux. On va donc lui APPRENDRE le format « source -> question -> réponse ». Cette
étape ne fait que fabriquer et inspecter les exemples : aucun poids n'est modifié.

QU'EST-CE QUE LE FINE-TUNING (« ajustement fin ») ?
Le GPT P4 + théâtre a déjà été entraîné à prédire le prochain token sur des livres
(le « préentraînement », 20 000 pas, des millions de tokens). Un fine-tuning reprend
ses poids tels quels et poursuit l'entraînement sur un petit jeu d'exemples d'une
tâche précise, avec un petit pas d'apprentissage pour ne pas effacer ce qu'il sait.
Mécanisme identique à la leçon 04 : même perte, même rétropropagation ; seuls
changent les données, le point de départ (poids existants et non aléatoires) et le
pas. Une analogie : un lecteur qui a lu beaucoup de romans (préentraînement) à qui
on apprend en une après-midi à remplir un formulaire (fine-tuning).

COMMENT FABRIQUE-T-ON UN EXEMPLE ?
Fil rouge : « le chat dort dans la cuisine. ». On masque un groupe de mots (un nombre
ou un nom propre) : « Complète la phrase : « le chat dort dans ___ » ». La source
contient la phrase entière et une ou deux phrases voisines ; la réponse est le
groupe masqué. Pour 20 % des exemples la source vient d'un autre article et la
réponse est « Je ne sais pas. » : sinon le GPT apprendrait à toujours inventer.

GARDE-FOUS CONTRE LA FUITE
- les 123 articles cités par une question annotée (test fermé compris) sont exclus ;
- aucune phrase de preuve n'est utilisée ;
- l'apprentissage et la validation viennent d'articles différents ;
- seul un prompt sans caractère inconnu du BPE et qui tient dans T_max est gardé.

LIMITE ASSUMÉE
Ces questions « à trou » sont artificielles ; les questions de la leçon 06 sont
naturelles (« Quelle sorte d'étoile est notre Soleil ? »). Si le résultat reste nul,
on essaiera des vraies questions (PIAF) : une seule variable à la fois.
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
from bm25 import lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from evaluation import charger_questions, normaliser_preuve  # noqa: E402
from exemples_lecture import N_REPONSE, fabriquer  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
SORTIE = RACINE / "datasets/wikipedia_fr/pilote_200_v1/lecture_v1"
T_MAX = 256
N_APPR, N_VAL = 3000, 300

print("ÉTAPE 1 — passages, questions annotées, tokenizer")
for chemin in (PASSAGES, TOKENIZER):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
bpe = BPE.charger(TOKENIZER)
passages = lire_passages(PASSAGES)
questions = charger_questions(CHAPITRE / "questions_wikipedia.json")
exclus = {q["article"] for q in questions if "article" in q}
preuves = {normaliser_preuve(p) for q in questions for p in q.get("preuves", [])}
print(f"  {len(passages)} passages ; {len(exclus)} articles exclus ; {len(preuves)} phrases de preuve exclues.")

print("\nÉTAPE 2 — fabriquer (déterministe, graine 0)")
appr, val, stats = fabriquer(passages, exclus, preuves, bpe, T_MAX, N_APPR, N_VAL)
print(f"  Articles libres : {stats['articles_libres']} (dont {stats['articles_validation']} réservés à la validation)")
print(f"  Passages libres : {stats['passages_libres']}")
print(f"  Rejets : {stats['rejets']}")
print(f"  Apprentissage : {len(appr)} exemples ; validation : {len(val)} exemples.")

print("\nÉTAPE 3 — composition")
for nom, jeu in (("apprentissage", appr), ("validation", val)):
    print(f"  {nom} : {dict(Counter(e['type'] for e in jeu))} ; {len({e['article'] for e in jeu})} articles")
chevauchement = {e["article"] for e in appr} & {e["article"] for e in val}
print(f"  Articles communs apprentissage/validation : {len(chevauchement)} (doit être 0)")
tailles = [len(bpe.encoder(e["prompt"] + " " + e["reponse"] + "\n")) for e in appr]
print(f"  Longueur prompt + réponse : min {min(tailles)}, moyenne {sum(tailles) / len(tailles):.0f}, max {max(tailles)} tokens")
millions = f"{sum(tailles) / 1e6:.2f}".replace(".", ",")
print(f"  Total de tokens d'apprentissage ≈ {millions} million (le théâtre en comptait 4,7 millions).")
fuites = sum(any(p in normaliser_preuve(e["prompt"]) for p in preuves) for e in appr + val)
print(f"  Exemples contenant une phrase de preuve annotée : {fuites} (doit être 0)")

print("\nÉTAPE 4 — douze exemples à lire (dix réguliers et deux « sans réponse »)")
pas = len(appr) // 10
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
print("  Aucun entraînement lancé. Les 500, 1 500 et 3 000 premiers exemples formeront les trois tailles.")
