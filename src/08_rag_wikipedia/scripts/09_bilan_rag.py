"""
08_rag_wikipedia — Leçon 9 : le bilan, et l'UNIQUE ouverture du test fermé
=========================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/09_bilan_rag.py

L'ESSENTIEL EN 30 SECONDES
Question du chapitre : Wikipédia peut-elle rendre notre mini-GPT (17,8 M de paramètres,
T_max = 256, jamais agrandi) plus utile pour répondre à des questions ?
Toutes les décisions ont été prises sur le DÉVELOPPEMENT (73 + 20 questions). Ici on ouvre
une seule fois le TEST (40 questions : 30 répondables, 10 sans réponse), qu'aucune leçon n'a lu,
pour vérifier que les résultats tiennent sur des questions jamais vues. On ne règle plus rien
après : le script refuse de tourner une seconde fois (fichier-témoin).

CE QUI EST MESURÉ (réglages FIGÉS avant l'ouverture)
- Recherche : BM25 de la leçon 04 (preuve annotée aux rangs 1, 3 et 10).
- Contexte : « phrases_3 » avec apostrophes simples (leçon 05, réglage A).
- Deux modèles : BASE = P4 + théâtre ; AJUSTÉ = cumul 5 000 de la leçon 07 (2 500 à trous +
  2 500 PIAF, 3 époques, LR 1e-4).
- Quatre situations : base sans document ; base + RAG ; ajusté sans document ; ajusté + RAG ;
  plus, pour information, ajusté + phrase de preuve (oracle).
- Génération gloutonne de 24 tokens (comme la leçon 06).
- Mesure PRINCIPALE : la réponse acceptée est un mot entier de la PREMIÈRE LIGNE générée
  (la relecture de la leçon 07 a montré que la mesure sur 24 tokens surestime d'environ un quart).
  Mesure secondaire, comparable au développement : mot entier dans les 24 tokens.
- Questions sans réponse : on compte le « Je ne sais pas » en première ligne (bonne abstention),
  et sur les répondables le refus à tort.

RÈGLES DE DÉCISION (fixées avant l'ouverture)
Réponse à la question du chapitre, sur les 30 questions répondables (mesure principale) :
- « Wikipédia aide (utile) » si ajusté + RAG réussit au moins 5/30 ET gagne sur ajusté sans
  document avec p < 0,05 au test des signes.
- « Wikipédia aide un peu, non démontré » si ajusté + RAG bat ajusté sans document mais p >= 0,05.
- « Wikipédia n'aide pas à ce stade » sinon.
Sur le développement, ajusté + RAG réussissait 6/88 (24 tokens) : un test à moins de la moitié
de ce taux signalerait que le développement était déjà trop optimiste.
Les seuils sont volontairement modestes : 30 questions ne détectent qu'un gros effet.
Aucune décision de réglage n'est prise à partir de ce test.

LIMITES
- 30 questions répondables : un intervalle de Wilson large ; une question change de 3 points.
- Une seule graine d'entraînement, génération gloutonne.
- Les 10 questions sans réponse mesurent l'abstention, pas la connaissance.
"""

import json
import re
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
for dossier in (SRC / "04_training" / "tools", SRC / "05_inference" / "tools",
                SRC / "06_corpus" / "tools", CHAPITRE / "tools"):
    sys.path.insert(0, str(dossier))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from contexte import (assembler_prompt, budget_source, construire_source,  # noqa: E402
                      decouper_phrases, encoder_sans_inconnu)
from evaluation import (charger_questions, intervalle_wilson, normaliser_preuve,  # noqa: E402
                        passages_justificatifs, rang_premier, test_des_signes)
from generation import generer  # noqa: E402
from gpt_torch import GPT  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
MODELES = {"base": RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt",
           "ajusté": RACINE / "models/checkpoints/lecture_mixte_n5000.pt"}
LOGS = RACINE / "logs/08_rag_wikipedia"
TEMOIN = LOGS / "rag_09_ouverture_test.json"
N_REPONSE = 24
KS = (1, 3, 10)

if TEMOIN.exists():
    sys.exit(f"Le test a déjà été ouvert ({TEMOIN.relative_to(RACINE)}). Il ne se rouvre pas.")
for chemin in (PASSAGES, TOKENIZER, *MODELES.values()):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")


def contient(texte, reponses):
    t = normaliser_preuve(texte)
    return any(re.search(rf"(?<!\w){re.escape(normaliser_preuve(r))}(?!\w)", t) for r in reponses)


def refus(texte):
    return "ne sais pas" in texte.casefold()


print("ÉTAPE 1 — OUVERTURE UNIQUE du test fermé")
toutes = charger_questions(CHAPITRE / "questions_wikipedia.json")
test = [q for q in toutes if q["groupe"] == "test"]
repondables = [q for q in test if q["repondable"]]
sans_reponse = [q for q in test if not q["repondable"]]
print(f"  {len(test)} questions de test : {len(repondables)} répondables, {len(sans_reponse)} sans réponse.")

print("\nÉTAPE 2 — recherche BM25 sur le test (preuve annotée)")
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
titres = [p["titre"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
index = IndexBM25(textes)
cibles = {q["id"]: passages_justificatifs(q, normalises, titres) for q in repondables}
resultats = {q["id"]: index.chercher(q["question"], k=max(KS)) for q in repondables}
for k in KS:
    n = sum(rang_premier(resultats[q["id"]][:k], cibles[q["id"]]) is not None for q in repondables)
    bas, haut = intervalle_wilson(n, len(repondables))
    print(f"  preuve annotée @{k:<2} : {n}/{len(repondables)} ({bas:.0%}-{haut:.0%})")
print("  Référence développement : 34/73, 47/73, 59/73 aux rangs 1, 3, 10.")

print("\nÉTAPE 3 — construire les contextes")
bpe = BPE.charger(TOKENIZER)
T_MAX = 256
index_rag = IndexBM25([f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages])
sources = {}
for q in test:
    budget = budget_source(bpe, q["question"], T_MAX, N_REPONSE)
    classes = [textes[n] for _, n in index_rag.chercher(q["question"], k=3)]
    rag = construire_source("phrases_3", q["question"], classes, budget, bpe, apostrophes_simples=True)
    preuve = None
    if q["repondable"]:
        for n in sorted(passages_justificatifs(q, normalises, titres)):
            for phrase in decouper_phrases(textes[n]):
                if any(normaliser_preuve(p) in normaliser_preuve(phrase) for p in q["preuves"]):
                    candidate = phrase.replace("’", "'")
                    ids = encoder_sans_inconnu(bpe, candidate)
                    if ids is not None and len(ids) + 1 <= budget:
                        preuve = candidate
                    break
            if preuve:
                break
    sources[q["id"]] = {"sans document": "", "RAG": rag, "phrase de preuve": preuve}
sans_preuve = [q["id"] for q in repondables if sources[q["id"]]["phrase de preuve"] is None]
print(f"  Phrase de preuve introuvable ou trop longue (exclues de l'oracle) : {', '.join(sans_preuve) or 'aucune'}.")

print("\nÉTAPE 4 — générer (glouton, 24 tokens)")
sorties = {}  # (modele, situation) -> {id: texte}
situations = [("base", "sans document"), ("base", "RAG"), ("ajusté", "sans document"),
              ("ajusté", "RAG"), ("ajusté", "phrase de preuve")]
torch.set_num_threads(2)
for nom_modele, chemin in MODELES.items():
    contenu = torch.load(chemin, map_location="cpu", weights_only=True)
    modele = GPT(**contenu["config"])
    modele.load_state_dict(contenu["poids"])
    modele.eval()
    modele.requires_grad_(False)
    del contenu
    with torch.inference_mode():
        for m, situation in situations:
            if m != nom_modele:
                continue
            sorties[(m, situation)] = {}
            for q in test:
                source = sources[q["id"]][situation]
                if source is None:
                    continue
                ids = bpe.encoder(assembler_prompt(q["question"], source))
                if 0 in ids or len(ids) + N_REPONSE > T_MAX:
                    raise ValueError(f"Contexte invalide pour {q['id']} ({situation}) : {len(ids)} tokens.")
                sorties[(m, situation)][q["id"]] = bpe.decoder(generer(modele, ids, N_REPONSE, generateur=None)[len(ids):])
            print(f"  {m} / {situation} : fait")

print("\nÉTAPE 5 — résultats sur les 30 questions répondables")
principal, secondaire = {}, {}
print(f"  {'situation':>28} {'1re ligne (principale)':>26} {'24 tokens':>16} {'« ne sais pas » à tort':>24}")
for cle, s in sorties.items():
    ids = [q["id"] for q in repondables if q["id"] in s]
    ok1 = {q["id"] for q in repondables if q["id"] in s and contient(s[q["id"]].split("\n")[0], q["reponses_acceptees"])}
    ok24 = {q["id"] for q in repondables if q["id"] in s and contient(s[q["id"]], q["reponses_acceptees"])}
    principal[cle], secondaire[cle] = ok1, ok24
    bas, haut = intervalle_wilson(len(ok1), len(ids))
    faux_refus = sum(refus(s[i].split("\n")[0]) for i in ids)
    print(f"  {cle[0] + ' / ' + cle[1]:>28} {len(ok1):>6}/{len(ids)} ({bas:.0%}-{haut:.0%}) {len(ok24):>8}/{len(ids)} {faux_refus:>14}")

print("\nÉTAPE 6 — questions sans réponse : le modèle s'abstient-il ? (« Je ne sais pas » en première ligne)")
for cle, s in sorties.items():
    if cle[1] == "phrase de preuve":
        continue
    n = sum(refus(s[q["id"]].split("\n")[0]) for q in sans_reponse)
    print(f"  {cle[0] + ' / ' + cle[1]:>28} : {n}/{len(sans_reponse)}")

print("\nÉTAPE 7 — tests des signes (mesure principale)")
for avant, apres in ((("base", "sans document"), ("base", "RAG")),
                     (("ajusté", "sans document"), ("ajusté", "RAG")),
                     (("base", "RAG"), ("ajusté", "RAG"))):
    g, p = principal[apres] - principal[avant], principal[avant] - principal[apres]
    print(f"  {avant[0]} / {avant[1]} -> {apres[0]} / {apres[1]} : {len(g)} gagnées, {len(p)} perdues, p = {test_des_signes(len(g), len(p)):.3f}")

print("\nÉTAPE 8 — décision (règles du docstring)")
rag, sans = principal[("ajusté", "RAG")], principal[("ajusté", "sans document")]
p = test_des_signes(len(rag - sans), len(sans - rag))
if len(rag) >= 5 and len(rag - sans) > len(sans - rag) and p < 0.05:
    verdict = "Wikipédia AIDE (utile)"
elif len(rag - sans) > len(sans - rag):
    verdict = "Wikipédia aide un peu, NON DÉMONTRÉ"
else:
    verdict = "Wikipédia n'aide PAS à ce stade"
print(f"  ajusté + RAG : {len(rag)}/30 ; ajusté sans document : {len(sans)}/30 ; p = {p:.3f}")
print(f"  Verdict : {verdict}.")
print(f"  Développement : ajusté + RAG 6/88 (24 tokens) ; test (24 tokens) : {len(secondaire[('ajusté', 'RAG')])}/30.")

sortie = LOGS / "rag_09_sorties_test.json"
sortie.write_text(json.dumps(
    {q["id"]: {"question": q["question"], "repondable": q["repondable"], "acceptees": q.get("reponses_acceptees"),
               **{f"{m} / {s}": sorties[(m, s)].get(q["id"]) for m, s in sorties}} for q in test},
    ensure_ascii=False, indent=1), encoding="utf-8")
TEMOIN.write_text(json.dumps({"ouvert": True, "questions": len(test)}), encoding="utf-8")
print(f"\n  Sorties complètes : {sortie.relative_to(RACINE)}")
print("  Le test est maintenant ouvert : aucun réglage ne doit plus être fait à partir de lui.")
