"""
08_rag_wikipedia — Leçon 10b : les modèles ouverts lisent-ils mieux avec les passages choisis par bge ?
=====================================================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/10b_rag_avec_bge.py
    .venv/bin/python src/08_rag_wikipedia/scripts/10b_rag_avec_bge.py qwen3:8b

L'ESSENTIEL EN 30 SECONDES
La leçon 10 a lu les 3 meilleurs passages de BM25. La leçon 11 a montré que bge-m3 trouve la
preuve plus souvent (60 contre 47 questions au rang 3). Ici on remplace UNIQUEMENT la recherche :
mêmes 88 questions, même construction du contexte (« phrases_3 », budget de 256 tokens), même
prompt, mêmes modèles, température 0, 48 tokens, `think: false`. Question : la réponse finale
s'améliore-t-elle ?

COMPARAISON
- Côté BM25 : on relit les sorties déjà écrites par la leçon 10 (`rag_10_sorties_<modèle>.json`,
  température 0, donc reproductibles) ; rien n'est regénéré.
- Côté bge : vecteurs des passages lus dans le cache de la leçon 11 ; seule la question est encodée.
- Mesure : un mot entier de `reponses_acceptees` dans la première ligne (principale) ou dans toute
  la réponse. Test des signes bilatéral, seuil p < 0,05.

RÈGLES D'INTERPRÉTATION (fixées avant la mesure)
- « bge améliore la réponse » : RAG(bge) > RAG(BM25), p < 0,05 ; sinon NON DÉMONTRÉ.
- On compte aussi « réponse dans la source » : si elle monte mais pas la réussite, la lecture
  limite ; si elle ne monte pas, la troncature à 256 tokens ou la recherche limite encore.
- Le test fermé n'est pas utilisé. Aucun réglage décidé ici.

LIMITES
- 88 questions, un tirage. bge-m3 a peut-être vu Wikipédia. Les passages bge peuvent être
  plus longs/autres que ceux de BM25 : la troncature peut les couper différemment.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
for dossier in (SRC / "04_training" / "tools", SRC / "06_corpus" / "tools", CHAPITRE / "tools"):
    sys.path.insert(0, str(dossier))
from bm25 import lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from contexte import (assembler_prompt, budget_source, construire_source,  # noqa: E402
                      decouper_phrases, encoder_sans_inconnu)
from evaluation import (charger_questions, intervalle_wilson, normaliser_preuve,  # noqa: E402
                        passages_justificatifs, test_des_signes)

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
CACHE = RACINE / "datasets/wikipedia_fr/pilote_200_v1/embeddings_bge_m3.npy"
LOGS = RACINE / "logs/08_rag_wikipedia"
CHAT = "http://localhost:11434/api/chat"
EMBED = "http://localhost:11434/api/embed"
MODELES = sys.argv[1:] or ["llama3.2:3b", "qwen3:8b"]
T_MAX, N_REPONSE_GPT, N_REPONSE = 256, 24, 48


def post(url, corps):
    requete = urllib.request.Request(url, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(requete, timeout=300) as r:
        return json.load(r)


def contient_reponse(texte, reponses):
    t = normaliser_preuve(texte)
    return any(re.search(rf"(?<!\w){re.escape(normaliser_preuve(r))}(?!\w)", t) for r in reponses)


def premiere_ligne(sortie):
    return next((x for x in sortie.strip().split("\n") if x.strip()), "")


print("ÉTAPE 1 — questions, recherche bge et contextes")
for chemin in (PASSAGES, TOKENIZER, CACHE):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
bpe = BPE.charger(TOKENIZER)
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
vecteurs = np.load(CACHE)
vecteurs = vecteurs / np.maximum(np.linalg.norm(vecteurs, axis=1, keepdims=True), 1e-9)
questions = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
             if q["repondable"] and q["groupe"] in ("developpement", "confirmation")]
refs = {}
for modele in MODELES:
    chemin = LOGS / f"rag_10_sorties_{modele.replace(':', '_').replace('/', '_')}.json"
    if not chemin.is_file():
        sys.exit(f"Sorties de la leçon 10 absentes : {chemin.relative_to(RACINE)}")
    refs[modele] = json.loads(chemin.read_text(encoding="utf-8"))
comparables = [q for q in questions if q["id"] in refs[MODELES[0]]]
total = len(comparables)
vq = np.array(post(EMBED, {"model": "bge-m3", "input": [q["question"] for q in comparables]})["embeddings"],
              dtype=np.float32)
vq = vq / np.maximum(np.linalg.norm(vq, axis=1, keepdims=True), 1e-9)
classement = np.argsort(-(vq @ vecteurs.T), axis=1)[:, :3]
sources = {}
for r, q in enumerate(comparables):
    budget = budget_source(bpe, q["question"], T_MAX, N_REPONSE_GPT)
    classes = [textes[int(n)] for n in classement[r]]
    sources[q["id"]] = construire_source("phrases_3", q["question"], classes, budget, bpe, apostrophes_simples=True)
print(f"  Questions comparables : {total} (attendu : 88).")

resume = {}
for numero, modele in enumerate(MODELES):
    print(f"\nÉTAPE 2 — {modele} : générer avec le contexte bge")
    sorties, premiere, toute = {}, {}, {}
    for i, q in enumerate(comparables):
        corps = {"model": modele, "stream": False, "think": False,
                 "messages": [{"role": "user", "content": assembler_prompt(q["question"], sources[q["id"]])}],
                 "options": {"temperature": 0, "seed": 0, "num_predict": N_REPONSE}}
        if numero == len(MODELES) - 1 and i == total - 1:
            corps["keep_alive"] = 0
        sortie = post(CHAT, corps)["message"]["content"]
        sorties[q["id"]] = sortie
        premiere[q["id"]] = contient_reponse(premiere_ligne(sortie), q["reponses_acceptees"])
        toute[q["id"]] = contient_reponse(sortie, q["reponses_acceptees"])
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{total}")
    ancien_p = {q["id"]: contient_reponse(premiere_ligne(refs[modele][q["id"]]["RAG"]), q["reponses_acceptees"])
                for q in comparables}
    ancien_t = {q["id"]: contient_reponse(refs[modele][q["id"]]["RAG"], q["reponses_acceptees"])
                for q in comparables}
    nom = modele.replace(":", "_").replace("/", "_")
    chemin = LOGS / f"rag_10b_sorties_{nom}.json"
    chemin.write_text(json.dumps(
        {q["id"]: {"question": q["question"], "acceptees": q["reponses_acceptees"],
                   "source_bge": sources[q["id"]], "RAG_bge": sorties[q["id"]],
                   "RAG_bm25": refs[modele][q["id"]]["RAG"]} for q in comparables},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  Sorties : {chemin.relative_to(RACINE)}")
    resume[modele] = (ancien_p, premiere, ancien_t, toute)

dans_bge = sum(contient_reponse(sources[q["id"]], q["reponses_acceptees"]) for q in comparables)
print("\nÉTAPE 3 — résultats (mesure principale : première ligne)")
print(f"  Réponse présente dans la source bge : {dans_bge}/{total} (BM25 : voir leçon 10, 75/88)")
for modele, (ap, nv, at, nt) in resume.items():
    print(f"\n  {modele}")
    for nom, a, b in (("1re ligne", ap, nv), ("toute la réponse", at, nt)):
        na, nb = sum(a.values()), sum(b.values())
        bas, haut = intervalle_wilson(nb, total)
        g = sum(1 for q in comparables if not a[q["id"]] and b[q["id"]])
        p_ = sum(1 for q in comparables if a[q["id"]] and not b[q["id"]])
        print(f"  {nom:>17} : BM25 {na}/{total} -> bge {nb}/{total} ({bas:.0%}-{haut:.0%}) ;"
              f" {g} gagnées, {p_} perdues, p = {test_des_signes(g, p_):.3f}")

print("\nÉTAPE 4 — voir les règles d'interprétation du docstring ; relire les sorties à la main.")
print("  Le test fermé n'a pas été utilisé.")
