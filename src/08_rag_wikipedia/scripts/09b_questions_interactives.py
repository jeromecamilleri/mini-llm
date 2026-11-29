"""
08_rag_wikipedia — Leçon 9b : poser ses propres questions au mini-GPT augmenté par Wikipédia
==========================================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/09b_questions_interactives.py
    .venv/bin/python src/08_rag_wikipedia/scripts/09b_questions_interactives.py "Dans quelle mer la Seine se jette-t-elle ?"

L'ESSENTIEL EN 30 SECONDES
Pour chaque question tapée : BM25 cherche les 3 meilleurs passages parmi les 196 articles ; le
contexte de la leçon 05 est construit ; le mini-GPT ajusté (leçon 07, cumul 5 000) génère 24 tokens.
Le script affiche les passages trouvés, le contexte donné au modèle, puis sa réponse, avec et sans
document pour que tu voies ce que Wikipédia apporte.

COMMANDES PENDANT LA SESSION (on combine une RECHERCHE et un LECTEUR)
  Recherche des 3 passages :
    :bm25      mots en commun (par défaut)
    :bge       vecteurs bge-m3 (Ollama ; demande datasets/wikipedia_fr/pilote_200_v1/embeddings_bge_m3.npy,
               écrit par la leçon 11)
    :hybride   fusion des rangs BM25 et bge
  Lecteur qui répond :
    :ajuste    mini-GPT ajusté (leçon 07, cumul 5 000) (par défaut)
    :base      mini-GPT de départ (P4 + théâtre, sans fine-tuning)
    :llama     llama3.2:3b via Ollama (même contexte que le mini-GPT, leçon 10)
    :qwen      qwen3:8b via Ollama, réflexion désactivée (idem)
  :aide        rappeler les commandes
  :q           quitter (ou Ctrl-D)

À SAVOIR (résultats de la leçon 09)
- Le modèle ne connaît que les 196 articles de l'export ; hors de ces sujets, BM25 rend des passages
  sans rapport et le modèle invente. Les noms d'articles sont dans
  datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl.
- Il recopie souvent la bonne valeur de la phrase puis déraille : seule la PREMIÈRE LIGNE compte.
- Il ne réussit qu'une petite part des questions (voir le bilan) ; ce n'est pas un assistant.
- Questions qui marchent le mieux : un nombre ou un nom propre explicitement écrit dans un passage
  (« En quelle année Paul Verlaine s'est-il installé à Londres ? »).
"""

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
for dossier in (SRC / "04_training" / "tools", SRC / "05_inference" / "tools",
                SRC / "06_corpus" / "tools", CHAPITRE / "tools"):
    sys.path.insert(0, str(dossier))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from contexte import assembler_prompt, budget_source, construire_source  # noqa: E402
from generation import generer  # noqa: E402
from gpt_torch import GPT  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
MODELES = {"mini-GPT de base": RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt",
           "mini-GPT ajusté": RACINE / "models/checkpoints/lecture_mixte_n5000.pt"}
CACHE_BGE = RACINE / "datasets/wikipedia_fr/pilote_200_v1/embeddings_bge_m3.npy"
OLLAMA = "http://localhost:11434/api"
OUVERTS = {"llama": "llama3.2:3b", "qwen": "qwen3:8b"}
T_MAX, N_REPONSE = 256, 24
AIDE = ("Recherche : :bm25 | :bge | :hybride   Lecteur : :ajuste | :base | :llama | :qwen   "
        ":aide | :q   (une question = une ligne)")

for chemin in (PASSAGES, TOKENIZER, *MODELES.values()):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")

torch.set_num_threads(2)
bpe = BPE.charger(TOKENIZER)
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
index = IndexBM25([f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages])
modeles = {}


def charger(nom):
    if nom not in modeles:
        contenu = torch.load(MODELES[nom], map_location="cpu", weights_only=True)
        m = GPT(**contenu["config"])
        m.load_state_dict(contenu["poids"])
        m.eval()
        m.requires_grad_(False)
        modeles[nom] = m
    return modeles[nom]


vecteurs_bge = []


def appel_ollama(route, corps):
    requete = urllib.request.Request(f"{OLLAMA}/{route}", json.dumps(corps).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(requete, timeout=300) as r:
            return json.load(r)
    except OSError as erreur:
        raise RuntimeError(f"Ollama ne répond pas ({erreur}). Est-il lancé ?") from erreur


def chercher(question, methode):
    """Trois passages [(score, numéro)] ; score BM25, cosinus bge ou score de fusion."""
    bm25 = index.chercher(question, k=100)
    if methode == "bm25":
        return bm25[:3]
    if not vecteurs_bge:
        if not CACHE_BGE.is_file():
            raise RuntimeError("Vecteurs bge absents : lance d'abord la leçon 11 (11_bm25_contre_bge.py).")
        v = np.load(CACHE_BGE)
        vecteurs_bge.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
    q = np.array(appel_ollama("embed", {"model": "bge-m3", "input": [question]})["embeddings"][0], dtype=np.float32)
    cos = vecteurs_bge[0] @ (q / np.linalg.norm(q))
    bge = [(float(cos[n]), int(n)) for n in np.argsort(-cos)[:100]]
    if methode == "bge":
        return bge[:3]
    fusion = {}
    for liste in (bm25, bge):
        for rang, (_, n) in enumerate(liste, 1):
            fusion[n] = fusion.get(n, 0.0) + 1.0 / (60 + rang)
    return [(fusion[n], n) for n in sorted(fusion, key=lambda n: -fusion[n])[:3]]


def lire_ouvert(modele, prompt):
    corps = {"model": modele, "stream": False, "think": False, "messages": [{"role": "user", "content": prompt}],
             "options": {"temperature": 0, "seed": 0, "num_predict": 48}}
    return appel_ollama("chat", corps)["message"]["content"]


def repondre(question, lecteur, methode):
    classes = chercher(question, methode)
    budget = budget_source(bpe, question, T_MAX, N_REPONSE)
    source = construire_source("phrases_3", question, [textes[n] for _, n in classes], budget, bpe, apostrophes_simples=True)
    print(f"\n  Passages trouvés ({methode}) :")
    for rang, (score, n) in enumerate(classes, 1):
        p = passages[n]
        print(f"    {rang}. [{score:.3f}] {p['titre']} — {p['section']} : {textes[n][:110].replace(chr(10), ' ')}…")
    print(f"\n  Contexte donné au modèle ({len(bpe.encoder(source))} tokens) :\n    {source!r}")
    resultats = {}
    for situation, src in (("avec Wikipédia", source), ("sans document", "")):
        prompt = assembler_prompt(question, src)
        if lecteur in OUVERTS.values():
            resultats[situation] = lire_ouvert(lecteur, prompt)
            continue
        modele = charger(lecteur)
        ids = bpe.encoder(prompt)
        if 0 in ids:
            print(f"    ({situation} : caractère inconnu du tokenizer ; la question est ignorée)")
            continue
        if len(ids) + N_REPONSE > modele.T_max:
            print(f"    ({situation} : question trop longue)")
            continue
        with torch.inference_mode():
            resultats[situation] = bpe.decoder(generer(modele, ids, N_REPONSE, generateur=None)[len(ids):])
    for situation, sortie in resultats.items():
        premiere = next((x for x in sortie.strip().split("\n") if x.strip()), "")
        print(f"\n  [{lecteur}] {situation} : {premiere!r}")
        print(f"      (sortie brute : {sortie!r})")


lecteur, methode = "mini-GPT ajusté", "bm25"
if len(sys.argv) > 1:
    repondre(" ".join(sys.argv[1:]), lecteur, methode)
    sys.exit(0)

print(f"Lecteur : {lecteur} ; recherche : {methode}. {AIDE}")
while True:
    try:
        ligne = input("\nQuestion > ").strip()
    except EOFError:
        break
    if not ligne:
        continue
    if ligne in (":q", ":quit"):
        break
    if ligne == ":aide":
        print(AIDE)
    elif ligne in (":base", ":ajuste"):
        lecteur = "mini-GPT de base" if ligne == ":base" else "mini-GPT ajusté"
        print(f"Lecteur : {lecteur}.")
    elif ligne in (":llama", ":qwen"):
        lecteur = OUVERTS[ligne[1:]]
        print(f"Lecteur : {lecteur} (Ollama).")
    elif ligne in (":bm25", ":bge", ":hybride"):
        methode = ligne[1:]
        print(f"Recherche : {methode}.")
    else:
        try:
            repondre(ligne, lecteur, methode)
        except RuntimeError as erreur:
            print(f"  {erreur}")
