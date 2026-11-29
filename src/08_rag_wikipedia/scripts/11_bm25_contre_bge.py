"""
08_rag_wikipedia — Leçon 11 : BM25 contre bge-m3 (vrais embeddings) et recherche hybride
=======================================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/11_bm25_contre_bge.py

L'ESSENTIEL EN 30 SECONDES
La leçon 10 a montré que, avec un modèle assez grand, le maillon faible du RAG devient la RECHERCHE :
la bonne phrase n'est dans le contexte que pour 75 questions sur 88. La leçon 08 avait montré que les
vecteurs de NOTRE mini-GPT ne savent pas chercher. Ici on essaie de vrais vecteurs : `bge-m3`, un
modèle d'embeddings multilingue (1 024 dimensions) servi par Ollama. Seul le calcul des vecteurs est
délégué ; le cosinus, le classement et la fusion sont faits ici, à la main (NumPy).
Question : bge-m3 trouve-t-il la phrase de preuve plus souvent que BM25, seul ou combiné ?

LES TROIS MÉTHODES COMPARÉES
- BM25 : celle des leçons 04 et 08 (index sur le texte du passage).
- bge : cosinus entre le vecteur de la question et celui de chaque passage. Le passage est encodé
  avec « titre. section. texte » (même texte que l'index BM25 du RAG) ; la question telle quelle.
- Hybride : fusion de rangs (« reciprocal rank fusion ») : score = 1/(60 + rang BM25) + 1/(60 + rang bge)
  sur les 100 premiers de chaque liste. Le 60 est la valeur usuelle de la littérature, pas réglée ici.
Seule variable : la méthode de recherche. Mêmes questions, même mesure que la leçon 08
(la preuve annotée apparaît aux rangs 1, 3 et 10).

DONNÉES
- Décision : 73 questions répondables du DÉVELOPPEMENT. Contrôle (non décisif) : 20 de confirmation.
  Le test fermé est déjà ouvert (leçon 09) et n'est pas utilisé.
- Les 28 377 vecteurs de passages sont calculés une fois puis gardés dans
  datasets/wikipedia_fr/pilote_200_v1/embeddings_bge_m3.npy (dossier ignoré par Git).

RÈGLES DE DÉCISION (fixées avant la mesure ; rang 3 = taille du contexte du RAG ; test des signes
bilatéral contre BM25, seuil p < 0,05)
- « bge REMPLACE BM25 » : bge@3 ≥ BM25@3 + 5 et p < 0,05.
- « HYBRIDE utile » : hybride@3 ≥ BM25@3 + 5 et p < 0,05 (sinon pas retenu). Si bge seul remplace déjà
  BM25, on retient le meilleur des deux (bge ou hybride) ; en cas d'égalité, le plus simple : bge.
- « Complémentaires » (information, pas décision) : union bge ∪ BM25 au rang 3 ≥ BM25@3 + 5.
- Sinon : BM25 gardé, le gain n'est pas démontré.
- Une seule question change de 1,4 point sur 73 : un écart de moins de 5 questions n'est pas retenu.
- On regarde aussi, sans décision, l'union au rang 10 et les questions que personne ne trouve.

LIMITES
- 73 questions ; aucune relecture de la qualité des preuves annotées (une phrase équivalente non annotée
  compte pour un échec). bge-m3 a pu voir Wikipédia à l'entraînement : avantage possible, non mesuré.
- Le mesure s'arrête à la recherche : l'effet sur la réponse finale du modèle n'est pas mesuré ici.
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from evaluation import (charger_questions, intervalle_wilson, normaliser_preuve,  # noqa: E402
                        passages_justificatifs, rang_premier, test_des_signes)

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
CACHE = RACINE / "datasets/wikipedia_fr/pilote_200_v1/embeddings_bge_m3.npy"
OLLAMA = "http://localhost:11434/api/embed"
MODELE = "bge-m3"
KS = (1, 3, 10)
LOT = 32
K_RRF, PROFONDEUR = 60, 100


def embeddings(textes):
    corps = {"model": MODELE, "input": textes, "keep_alive": "2m"}
    requete = urllib.request.Request(OLLAMA, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(requete, timeout=600) as r:
        return np.array(json.load(r)["embeddings"], dtype=np.float32)


def normaliser(m):
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


print("ÉTAPE 1 — passages et questions")
if not PASSAGES.is_file():
    sys.exit(f"Fichier local requis absent : {PASSAGES.relative_to(RACINE)}")
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
titres = [p["titre"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
toutes = charger_questions(CHAPITRE / "questions_wikipedia.json")
groupes = {"développement (décision)": [q for q in toutes if q["groupe"] == "developpement" and q["repondable"]],
           "confirmation (contrôle)": [q for q in toutes if q["groupe"] == "confirmation" and q["repondable"]]}
cibles = {q["id"]: passages_justificatifs(q, normalises, titres) for g in groupes.values() for q in g}
print(f"  {len(passages)} passages ; " + " ; ".join(f"{len(g)} questions {n}" for n, g in groupes.items()))

print("\nÉTAPE 2 — vecteurs bge-m3 des passages (calculés une fois)")
if CACHE.is_file():
    vecteurs_p = np.load(CACHE)
    print(f"  Lus depuis {CACHE.relative_to(RACINE)}.")
else:
    entrees = [f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages]
    morceaux, debut = [], time.time()
    for i in range(0, len(entrees), LOT):
        morceaux.append(embeddings(entrees[i:i + LOT]))
        if (i // LOT) % 100 == 0:
            print(f"  {i}/{len(entrees)} ({time.time() - debut:.0f} s)")
    vecteurs_p = np.vstack(morceaux)
    np.save(CACHE, vecteurs_p)
    print(f"  Écrits dans {CACHE.relative_to(RACINE)} ({time.time() - debut:.0f} s).")
if vecteurs_p.shape != (len(passages), 1024):
    sys.exit(f"Forme inattendue : {vecteurs_p.shape}")
vecteurs_p = normaliser(vecteurs_p)

print("\nÉTAPE 3 — contrôle : un passage se retrouve-t-il lui-même ?")
tirage = np.random.default_rng(1).choice(len(passages), 200, replace=False)
haut = sum(int(np.argmax(vecteurs_p @ vecteurs_p[i])) == i for i in tirage)
print(f"  {haut}/200 au rang 1 ; cosinus moyen passage/passage : {float((vecteurs_p[tirage] @ vecteurs_p[tirage].T).mean()):.3f}")

index = IndexBM25(textes)


def rrf(liste_a, liste_b):
    score = {}
    for liste in (liste_a, liste_b):
        for rang, n in enumerate(liste[:PROFONDEUR], 1):
            score[n] = score.get(n, 0.0) + 1.0 / (K_RRF + rang)
    return sorted(score, key=lambda n: -score[n])


def classer(questions):
    vq = normaliser(embeddings([q["question"] for q in questions]))
    scores = vq @ vecteurs_p.T
    res = {"BM25": {}, "bge": {}, "hybride": {}}
    for r, q in enumerate(questions):
        bm = [n for _, n in index.chercher(q["question"], k=PROFONDEUR)]
        bg = [int(n) for n in np.argsort(-scores[r])[:PROFONDEUR]]
        res["BM25"][q["id"]], res["bge"][q["id"]], res["hybride"][q["id"]] = bm, bg, rrf(bm, bg)
    return res


def trouve(res, nom, q, k):
    return rang_premier([(0, n) for n in res[nom][q["id"]][:k]], cibles[q["id"]]) is not None


resultats = {}
for numero, (nom_groupe, questions) in enumerate(groupes.items(), 4):
    print(f"\nÉTAPE {numero} — {nom_groupe} : la preuve annotée est-elle aux rangs 1, 3, 10 ?")
    res = classer(questions)
    resultats[nom_groupe] = (questions, res)
    total = len(questions)
    print(f"  {'':>10} " + " ".join(f"{'@' + str(k):>18}" for k in KS))
    for nom in res:
        cases = []
        for k in KS:
            n = sum(trouve(res, nom, q, k) for q in questions)
            bas, h = intervalle_wilson(n, total)
            cases.append(f"{n:>2}/{total} ({bas:.0%}-{h:.0%})")
        print(f"  {nom:>10} " + " ".join(f"{c:>18}" for c in cases))
    for k in (3, 10):
        bm = {q["id"] for q in questions if trouve(res, "BM25", q, k)}
        bg = {q["id"] for q in questions if trouve(res, "bge", q, k)}
        print(f"  rang {k} : union BM25 ∪ bge = {len(bm | bg)}/{total} ; trouvées seulement par bge : {len(bg - bm)} ; seulement par BM25 : {len(bm - bg)} ; par aucune : {total - len(bm | bg)}")

print("\nÉTAPE 6 — tests des signes contre BM25 au rang 3 (développement)")
questions, res = resultats["développement (décision)"]
bm = {q["id"] for q in questions if trouve(res, "BM25", q, 3)}
verdict = {}
for nom in ("bge", "hybride"):
    v = {q["id"] for q in questions if trouve(res, nom, q, 3)}
    g, p_ = len(v - bm), len(bm - v)
    p = test_des_signes(g, p_)
    verdict[nom] = (len(v) - len(bm) >= 5 and p < 0.05, len(v), p)
    print(f"  {nom:>8} : {len(v)}/{len(questions)} contre BM25 {len(bm)}/{len(questions)} ; {g} gagnées, {p_} perdues, p = {p:.3f}")
    print(f"    gagnées : {', '.join(sorted(v - bm)) or '—'} ; perdues : {', '.join(sorted(bm - v)) or '—'}")
union3 = len(bm | {q["id"] for q in questions if trouve(res, "bge", q, 3)})

print("\nÉTAPE 7 — décision (règles du docstring)")
retenus = [nom for nom, (ok, _, _) in verdict.items() if ok]
if retenus:
    choix = max(retenus, key=lambda n: (verdict[n][1], n == "bge"))
    print(f"  Méthode retenue : {choix} ({verdict[choix][1]}/{len(questions)} au rang 3 contre {len(bm)} pour BM25).")
    if "bge" in retenus and "hybride" in retenus and verdict["bge"][1] == verdict["hybride"][1]:
        print("  Égalité bge / hybride : bge, plus simple.")
elif union3 >= len(bm) + 5:
    print(f"  Complémentaires sans gain démontré (union {union3} contre {len(bm)}) : BM25 gardé.")
else:
    print("  BM25 gardé : le gain de bge-m3 n'est pas démontré.")

print("\n  Questions que ni BM25 ni bge ne trouvent au rang 10 (développement) :")
for q in questions:
    if not trouve(res, "BM25", q, 10) and not trouve(res, "bge", q, 10):
        print(f"    {q['id']} — {q['question']}")
print("  Le test fermé n'a pas été utilisé.")
