"""08_rag_wikipedia — Leçon 8 : la recherche vectorielle avec les embeddings du GPT
================================================================================

L'ESSENTIEL EN 30 SECONDES
BM25 (leçons 03-04) compare des MOTS. Une recherche vectorielle compare des VECTEURS : on
transforme chaque passage et chaque question en un vecteur de nombres, puis on cherche les
passages dont le vecteur « pointe dans la même direction » que celui de la question.
Question de la leçon : les vecteurs que notre GPT a appris en prédisant des tokens
conviennent-ils pour CHERCHER ? On le mesure sur les mêmes 73 questions de développement
que la leçon 04, où BM25 donne 34/73 au rang 1, 47/73 au rang 3 et 59/73 au rang 10.

LANCER (GPU recommandé, ~1 minute ; aucun entraînement)
    .venv/bin/python src/08_rag_wikipedia/scripts/08_recherche_vectorielle.py

DÉFINITIONS
- Embedding (« plongement ») : vecteur de d nombres associé à un token. Notre GPT en apprend un
  par token (table emb_mots) pour prédire le suivant.
- Vecteur d'un texte : la MOYENNE des vecteurs de ses tokens (« mean pooling »). Deux variantes :
  1. STATIQUE : moyenne des embeddings d'entrée (emb_mots). Sac de mots appris : l'ordre et le
     contexte ne comptent pas.
  2. CONTEXTUELLE : moyenne des états de sortie du GPT (après ln_final), qui tiennent compte des
     mots voisins. Ces états servent à prédire le token SUIVANT, pas à résumer le texte.
- Similarité cosinus : produit scalaire de deux vecteurs normalisés à la longueur 1, entre -1 et 1.
  Deux textes de sens proche ont un cosinus proche de 1. Chercher = trier les passages par cosinus.
- Centrage : soustraire le vecteur moyen de TOUS les passages avant de normaliser. Sans cela, les
  vecteurs d'un GPT pointent presque tous dans la même direction (« anisotropie »), donc tous
  les cosinus sont proches de 1 et le tri est peu discriminant.

QUATRE VARIANTES MESURÉES (une variable chacune par rapport à la précédente)
  statique ; statique centrée ; contextuelle ; contextuelle centrée.
Modèle : P4 + théâtre (le checkpoint de départ, non fine-tuné), passages tronqués à T_max = 256 tokens.

PROTOCOLE ET LIMITES
- Mêmes passages, mêmes 73 questions, mêmes cibles que la leçon 04 ; le test fermé reste fermé.
- Contrôle de l'implémentation : un passage doit se retrouver lui-même au rang 1 (200 passages tirés).
- 73 questions : un gain de 1 à 3 questions ne se distingue pas du hasard (test des signes).
- Les passages longs sont tronqués : la fin d'un passage de plus de 256 tokens n'est pas vue.
- Pas de pondération des mots (type IDF) : les mots fréquents (« de », « la ») pèsent dans la moyenne.

RÈGLES DE DÉCISION (fixées avant la mesure)
Critère : preuve annotée au rang 3 (le contexte de la leçon 05 utilise 3 passages), contre BM25 = 47/73.
- « Les vecteurs remplacent BM25 » : une variante gagne >= 5 questions de plus que BM25 avec p < 0,05.
- « Les vecteurs sont complémentaires » : aucune variante ne bat BM25, mais l'union (BM25 OU vecteurs,
  au rang 3) dépasse BM25 d'au moins 5 questions : une recherche hybride vaut une leçon.
- « Les vecteurs du GPT ne servent pas à chercher » : sinon.
Un mauvais résultat est un résultat : il sera documenté tel quel.
"""

import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
for dossier in (SRC / "04_training" / "tools", SRC / "06_corpus" / "tools", CHAPITRE / "tools"):
    sys.path.insert(0, str(dossier))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from evaluation import (charger_questions, intervalle_wilson, normaliser_preuve,  # noqa: E402
                        passages_justificatifs, rang_premier, test_des_signes)
from gpt_torch import GPT  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
CHECKPOINT = RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
KS = (1, 3, 10)
TAILLE_LOT = 128
appareil = "cuda" if torch.cuda.is_available() else "cpu"

print("ÉTAPE 1 — passages, questions de développement, modèle")
for chemin in (PASSAGES, CHECKPOINT, TOKENIZER):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
titres = [p["titre"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
questions = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
             if q["groupe"] == "developpement" and q["repondable"]]
cibles = {q["id"]: passages_justificatifs(q, normalises, titres) for q in questions}
bpe = BPE.charger(TOKENIZER)
contenu = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
modele = GPT(**contenu["config"]).to(appareil)
modele.load_state_dict(contenu["poids"])
modele.eval()
t_max = modele.T_max
print(f"  {len(passages)} passages ; {len(questions)} questions ; d = {contenu['config']['d']} ; T_max = {t_max} ; appareil {appareil}")
del contenu


def vecteurs(liste_textes):
    """Renvoie (statique, contextuelle) : moyennes sur les tokens, une ligne par texte."""
    ids = [bpe.encoder(t)[:t_max] or [0] for t in liste_textes]
    ordre = np.argsort([len(i) for i in ids])
    d = modele.emb_mots.embedding_dim
    stat, ctx = np.zeros((len(ids), d), np.float32), np.zeros((len(ids), d), np.float32)
    with torch.inference_mode():
        for debut in range(0, len(ordre), TAILLE_LOT):
            lot = ordre[debut:debut + TAILLE_LOT]
            L = max(len(ids[i]) for i in lot)
            x = torch.zeros(len(lot), L, dtype=torch.long)
            masque = torch.zeros(len(lot), L)
            for r, i in enumerate(lot):
                x[r, :len(ids[i])] = torch.tensor(ids[i])
                masque[r, :len(ids[i])] = 1
            x, masque = x.to(appareil), masque.to(appareil)[:, :, None]
            entree = modele.emb_mots(x)
            h = entree + modele.emb_pos(torch.arange(L, device=appareil))
            for bloc in modele.blocs:
                h = bloc(h)  # attention causale : le remplissage à droite n'influence pas les positions valides
            h = modele.ln_final(h)
            n = masque.sum(1)
            stat[lot] = ((entree * masque).sum(1) / n).cpu().numpy()
            ctx[lot] = ((h * masque).sum(1) / n).cpu().numpy()
    return stat, ctx


def normaliser(m):
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


print("\nÉTAPE 2 — vecteurs des passages et des questions")
p_stat, p_ctx = vecteurs(textes)
q_stat, q_ctx = vecteurs([q["question"] for q in questions])
variantes = {
    "statique": (normaliser(p_stat), normaliser(q_stat)),
    "statique centrée": (normaliser(p_stat - p_stat.mean(0)), normaliser(q_stat - p_stat.mean(0))),
    "contextuelle": (normaliser(p_ctx), normaliser(q_ctx)),
    "contextuelle centrée": (normaliser(p_ctx - p_ctx.mean(0)), normaliser(q_ctx - p_ctx.mean(0))),
}
cos_moyen = {nom: float((p @ p[np.random.default_rng(0).choice(len(p), 200, replace=False)].T).mean())
             for nom, (p, _) in variantes.items()}
print("  Cosinus moyen entre un passage et 200 autres (proche de 1 = vecteurs presque alignés, peu discriminants) :")
for nom, c in cos_moyen.items():
    print(f"    {nom:>22} : {c:.3f}")

print("\nÉTAPE 3 — contrôle : un passage se retrouve-t-il lui-même ?")
tirage = np.random.default_rng(1).choice(len(passages), 200, replace=False)
for nom, (p, _) in variantes.items():
    haut = sum(int(np.argmax(p @ p[i])) == i for i in tirage)
    print(f"  {nom:>22} : {haut}/200 au rang 1")

print("\nÉTAPE 4 — chercher : BM25 et les quatre variantes (73 questions)")
index = IndexBM25(textes)
classements = {"BM25": {q["id"]: [n for _, n in index.chercher(q["question"], k=max(KS))] for q in questions}}
for nom, (p, qv) in variantes.items():
    scores = qv @ p.T
    classements[nom] = {q["id"]: list(np.argsort(-scores[r])[:max(KS)]) for r, q in enumerate(questions)}


def reussit(nom, q, k):
    return rang_premier([(0, n) for n in classements[nom][q["id"]][:k]], cibles[q["id"]]) is not None


total = len(questions)
print(f"  {'':>22} " + " ".join(f"{'@' + str(k):>16}" for k in KS))
for nom in classements:
    cases = []
    for k in KS:
        n = sum(reussit(nom, q, k) for q in questions)
        bas, haut = intervalle_wilson(n, total)
        cases.append(f"{n:>2}/{total} ({bas:.0%}-{haut:.0%})")
    print(f"  {nom:>22} " + " ".join(f"{c:>16}" for c in cases))

print("\nÉTAPE 5 — contre BM25 au rang 3 : test des signes et union")
bm = {q["id"] for q in questions if reussit("BM25", q, 3)}
meilleur = None
for nom in variantes:
    v = {q["id"] for q in questions if reussit(nom, q, 3)}
    g, p_ = len(v - bm), len(bm - v)
    print(f"  {nom:>22} : {len(v)}/{total} ; {g} gagnées, {p_} perdues, p = {test_des_signes(g, p_):.3f} ; union avec BM25 : {len(v | bm)}/{total}")
    if meilleur is None or len(v | bm) > meilleur[1]:
        meilleur = (nom, len(v | bm))

print("\nÉTAPE 6 — décision (règles du docstring)")
remplace = []
for nom in variantes:
    v = {q["id"] for q in questions if reussit(nom, q, 3)}
    if len(v) - len(bm) >= 5 and test_des_signes(len(v - bm), len(bm - v)) < 0.05:
        remplace.append(nom)
if remplace:
    print(f"  Les vecteurs remplacent BM25 : {', '.join(remplace)}.")
elif meilleur[1] >= len(bm) + 5:
    print(f"  Les vecteurs sont COMPLÉMENTAIRES (union {meilleur[1]}/{total} contre {len(bm)} pour BM25, variante {meilleur[0]}) : recherche hybride à étudier.")
else:
    print("  Les vecteurs du GPT ne servent pas à chercher (ni seuls, ni en complément).")
print("  Le test fermé n'a pas été ouvert.")
