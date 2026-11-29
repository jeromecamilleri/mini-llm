"""
08_rag_wikipedia — Leçon 7b : fine-tuning « source -> question -> réponse »
==========================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 500
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 1500
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 3000
    .venv/bin/python src/08_rag_wikipedia/scripts/07b_fine_tuning.py 2500 piaf   # leçon 07e : vraies questions

L'ESSENTIEL EN 30 SECONDES
On reprend le GPT P4 + théâtre (jamais modifié) et on poursuit son entraînement sur
les exemples de la leçon 07a, avec un petit pas d'apprentissage. Le résultat est
sauvé sous un NOUVEAU nom : models/checkpoints/lecture_n<N>.pt. Une seule variable
change d'une exécution à l'autre : le nombre d'exemples (500, 1 500, 3 000).

CE QUI CHANGE PAR RAPPORT AU PRÉENTRAÎNEMENT (voir la fiche 07)
- départ : les poids de P4 + théâtre, pas des poids au hasard ;
- données : N exemples « prompt + réponse », parcourus 3 fois (3 « époques ») ;
- perte : calculée UNIQUEMENT sur les tokens de la réponse. Le prompt est donné, il
  n'y a rien à apprendre à le prédire. Les positions du prompt reçoivent l'étiquette
  -100, que cross_entropy ignore ;
- pas d'apprentissage : 1e-4 au plus (6e-4 au préentraînement), cosinus vers 1e-5.
- Les séquences ont des longueurs différentes : on complète à droite avec des jetons
  neutres. Comme l'attention est causale, ce remplissage ne change pas les positions
  qui le précèdent.

RÉGLAGES FIXÉS AVANT LA MESURE
batch 16, 3 époques, LR 1e-4 -> 1e-5 (cosinus, 10 pas d'échauffement), AdamW avec
weight_decay 0,01, écrêtage du gradient à 1, graine 0.

CE QU'ON MESURE ICI (avant la leçon 06)
1. perte sur la réponse, validation (articles jamais vus) ;
2. « réponse exacte » : la suite générée (glouton) jusqu'au premier saut de ligne
   égale la réponse attendue. Mesure la tâche d'entraînement, pas encore la leçon 06 ;
3. perte sur les livres avant/après : détecte l'OUBLI. Hausse > 0,15 = oubli notable
   (le bruit habituel est d'environ 0,03).
Le test de transfert (les 88 questions naturelles, phrase de preuve) est la leçon 07c.

RÈGLES DE DÉCISION (fixées avant la mesure)
- Le fine-tuning a « appris la tâche » si la réponse exacte en validation dépasse 50 %.
- Pas d'oubli notable si la perte sur les livres monte de moins de 0,15.
- Le transfert (07c) est évalué séparément : on ne le déduit pas d'ici.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
for dossier in (SRC / "04_training" / "tools", SRC / "06_corpus" / "tools", CHAPITRE / "tools"):
    sys.path.insert(0, str(dossier))
import json  # noqa: E402

from bpe_rapide import BPE  # noqa: E402
from donnees_corpus import charger_bin  # noqa: E402
from gpt_torch import GPT  # noqa: E402

CHECKPOINT_DEPART = RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
JEUX = {"a_trous": ("datasets/wikipedia_fr/pilote_200_v1/lecture_v1", "lecture_n{N}"),
        "piaf": ("datasets/wikipedia_fr/piaf/lecture_piaf_v1", "lecture_piaf_n{N}"),
        "a_trous_v2": ("datasets/wikipedia_fr/pilote_200_v1/lecture_v2", "lecture_v2_n{N}"),
        # mixte : N/2 exemples de chaque jeu (mélangés), validation = les deux validations
        "mixte": (None, "lecture_mixte_n{N}"),
        # mixte_v2 : tous les exemples PIAF (<= 2 565) + le reste en à trous v2 ; N = total
        "mixte_v2": (None, "lecture_mixte_v2_n{N}")}
BATCH, EPOQUES, LR_MAX, LR_MIN, ECHAUFFEMENT, GRAINE = 16, 3, 1e-4, 1e-5, 10, 0
N_REPONSE = 24

if not 2 <= len(sys.argv) <= 5 or not sys.argv[1].isdigit() or (len(sys.argv) >= 3 and sys.argv[2] not in JEUX):
    sys.exit("Usage : 07b_fine_tuning.py <nombre d'exemples> [a_trous|piaf|mixte] [époques] [LR max]")
N = int(sys.argv[1])
JEU = sys.argv[2] if len(sys.argv) >= 3 else "a_trous"
SUFFIXE = ""
if len(sys.argv) >= 4:
    EPOQUES = float(sys.argv[3])
    SUFFIXE += f"_e{sys.argv[3]}"
if len(sys.argv) == 5:
    LR_MAX = float(sys.argv[4])
    LR_MIN = LR_MAX / 10
    SUFFIXE += f"_lr{sys.argv[4]}"
DONNEES = RACINE / JEUX[JEU][0] if JEUX[JEU][0] else None
SORTIE = RACINE / f"models/checkpoints/{JEUX[JEU][1].format(N=N)}{SUFFIXE}.pt"
appareil = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(GRAINE)
rng = np.random.default_rng(GRAINE)


def lire_dossier(dossier, nom):
    with (RACINE / dossier / f"{nom}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f]


def lire(nom):
    if JEU not in ("mixte", "mixte_v2"):
        return lire_dossier(JEUX[JEU][0], nom)
    if JEU == "mixte":
        n_trous = n_piaf = N // 2 if nom == "apprentissage" else None
        trous = JEUX["a_trous"][0]
    else:
        piaf_total = len(lire_dossier(JEUX["piaf"][0], "apprentissage"))
        n_piaf = min(piaf_total, N) if nom == "apprentissage" else None
        n_trous = N - n_piaf if nom == "apprentissage" else None
        trous = JEUX["a_trous_v2"][0]
    liste = lire_dossier(trous, nom)[:n_trous] + lire_dossier(JEUX["piaf"][0], nom)[:n_piaf]
    if nom == "apprentissage":
        liste = [liste[i] for i in np.random.default_rng(GRAINE).permutation(len(liste))]
    return liste


bpe = BPE.charger(TOKENIZER)


def encoder(exemple):
    prompt = bpe.encoder(exemple["prompt"])
    reponse = bpe.encoder(" " + exemple["reponse"] + "\n")
    return prompt, reponse


def batch(exemples):
    """x, y complétés à droite ; y = -100 partout sauf sur les tokens de la réponse."""
    paires = [encoder(e) for e in exemples]
    L = max(len(p) + len(r) for p, r in paires)
    x = torch.zeros(len(paires), L, dtype=torch.long)
    y = torch.full((len(paires), L), -100, dtype=torch.long)
    for i, (p, r) in enumerate(paires):
        ids = p + r
        x[i, :len(ids)] = torch.tensor(ids)
        y[i, len(p) - 1:len(ids) - 1] = torch.tensor(r)  # la position t prédit le token t+1
    return x.to(appareil), y.to(appareil)


def perte_reponse(modele, exemples):
    """Perte moyenne par token de réponse, sur tout le jeu (par paquets)."""
    total, compte = 0.0, 0
    modele.eval()
    with torch.no_grad():
        for d in range(0, len(exemples), 25):
            x, y = batch(exemples[d:d + 25])
            scores = modele(x)
            l = torch.nn.functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), y.reshape(-1),
                                                  ignore_index=-100, reduction="sum")
            total += l.item()
            compte += (y != -100).sum().item()
    modele.train()
    return total / compte


def reponse_exacte(modele, exemples):
    """Part des exemples où la suite gloutonne, jusqu'au premier saut de ligne, est la réponse."""
    bons, par_type = 0, {}
    modele.eval()
    with torch.no_grad():
        for e in exemples:
            ids = bpe.encoder(e["prompt"])
            sortie = modele.generer(torch.tensor([ids], device=appareil), N_REPONSE, temperature=0)[0, len(ids):]
            texte = bpe.decoder(sortie.tolist()).split("\n")[0].strip()
            ok = texte.casefold() == e["reponse"].casefold()
            bons += ok
            a, b = par_type.get(e["type"], (0, 0))
            par_type[e["type"]] = (a + ok, b + 1)
    modele.train()
    return bons / len(exemples), par_type


def perte_livres(modele):
    """Perte sur 50 fenêtres fixes de validation.bin : détecte l'oubli."""
    donnees = charger_bin("validation")
    gen = np.random.default_rng(123)
    debuts = gen.integers(0, len(donnees) - modele.T_max - 1, size=50)
    total = 0.0
    modele.eval()
    with torch.no_grad():
        for d in range(0, 50, 10):
            x = torch.tensor(np.stack([donnees[s:s + modele.T_max] for s in debuts[d:d + 10]]).astype(np.int64), device=appareil)
            y = torch.tensor(np.stack([donnees[s + 1:s + modele.T_max + 1] for s in debuts[d:d + 10]]).astype(np.int64), device=appareil)
            scores = modele(x)
            total += torch.nn.functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), y.reshape(-1)).item()
    modele.train()
    return total / 5


print("ÉTAPE 1 — modèle de départ et exemples")
sources = [DONNEES] if DONNEES else [RACINE / JEUX[j][0] for j in ("a_trous_v2" if JEU == "mixte_v2" else "a_trous", "piaf")]
for chemin in (CHECKPOINT_DEPART, TOKENIZER, *[s / "apprentissage.jsonl" for s in sources]):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)} (lancer 07a si besoin)")
contenu = torch.load(CHECKPOINT_DEPART, map_location="cpu", weights_only=True)
config = contenu["config"]
modele = GPT(**config).to(appareil)
modele.load_state_dict(contenu["poids"])
modele.train()
apprentissage, validation = lire("apprentissage")[:N], lire("validation")
print(f"  appareil : {appareil} ; {modele.nb_parametres():,} paramètres ; {len(apprentissage)} exemples d'apprentissage, {len(validation)} de validation")
n_pas = round(EPOQUES * math.ceil(len(apprentissage) / BATCH))
print(f"  {EPOQUES:g} époques de {math.ceil(len(apprentissage) / BATCH)} pas = {n_pas} pas ; batch {BATCH} ; LR {LR_MAX} -> {LR_MIN}")

print("\nÉTAPE 2 — mesures AVANT le fine-tuning (le modèle de départ)")
avant = dict(perte_val=perte_reponse(modele, validation), livres=perte_livres(modele))
exact0, types0 = reponse_exacte(modele, validation)
print(f"  perte sur la réponse (validation) : {avant['perte_val']:.3f} ; réponse exacte : {exact0:.1%} ; perte livres : {avant['livres']:.3f}")

optimiseur = torch.optim.AdamW(modele.parameters(), lr=LR_MAX, weight_decay=0.01)


def taux(pas):
    if pas <= ECHAUFFEMENT:
        return LR_MAX * pas / ECHAUFFEMENT
    progres = (pas - ECHAUFFEMENT) / max(1, n_pas - ECHAUFFEMENT)
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * progres))


print("\nÉTAPE 3 — fine-tuning")
debut, pas = time.time(), 0
for epoque in range(1, math.ceil(EPOQUES) + 1):
    ordre = rng.permutation(len(apprentissage))
    somme, compte = 0.0, 0
    for d in range(0, len(ordre), BATCH):
        if pas >= n_pas:
            break
        pas += 1
        for groupe in optimiseur.param_groups:
            groupe["lr"] = taux(pas)
        x, y = batch([apprentissage[i] for i in ordre[d:d + BATCH]])
        scores = modele(x)
        l = torch.nn.functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), y.reshape(-1), ignore_index=-100)
        optimiseur.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        optimiseur.step()
        somme, compte = somme + l.item(), compte + 1
    print(f"  époque {epoque} : perte d'apprentissage {somme / compte:.3f} ; perte de validation {perte_reponse(modele, validation):.3f}"
          f" ; {(time.time() - debut) / 60:.1f} min")

print("\nÉTAPE 4 — mesures APRÈS le fine-tuning")
perte_val, livres = perte_reponse(modele, validation), perte_livres(modele)
exact, types = reponse_exacte(modele, validation)
print(f"  perte sur la réponse (validation) : {avant['perte_val']:.3f} -> {perte_val:.3f}")
print(f"  réponse exacte (validation)       : {exact0:.1%} -> {exact:.1%}")
for t, (a, b) in sorted(types.items()):
    print(f"      {t:>12} : {a}/{b}")
print(f"  perte sur les livres              : {avant['livres']:.3f} -> {livres:.3f} (variation {livres - avant['livres']:+.3f} ; seuil d'oubli +0,150)")
print(f"  Tâche apprise (> 50 %) : {'oui' if exact > 0.5 else 'non'} ; oubli notable : {'oui' if livres - avant['livres'] > 0.15 else 'non'}")

SORTIE.parent.mkdir(parents=True, exist_ok=True)
torch.save({"poids": modele.state_dict(), "config": config, "etape": pas, "perte_val": perte_val,
            "depart": CHECKPOINT_DEPART.name, "n_exemples": N}, SORTIE)
print(f"\n  Checkpoint écrit : {SORTIE.relative_to(RACINE)} (P4 + théâtre n'est pas modifié).")
