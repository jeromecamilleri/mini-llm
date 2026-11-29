"""
08_rag_wikipedia — Leçon 6 : comparer les réponses du GPT
=========================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py
    .venv/bin/python src/08_rag_wikipedia/scripts/06_comparer_reponses.py models/checkpoints/lecture_n3000.pt   # leçon 07c

L'ESSENTIEL EN 30 SECONDES
Les leçons 04 et 05 ont mesuré la recherche et le contexte, sans jamais faire
parler le GPT. Ici on le fait répondre aux 93 questions répondables, dans trois
situations, avec le même checkpoint, sans aucun entraînement :
- « sans document » : la question seule ;
- « phrase de preuve » : le contexte contient la phrase utile, choisie grâce à
  l'annotation (le meilleur contexte possible : un « oracle ») ;
- « RAG » : le contexte construit à la leçon 05 (BM25 sur titre + section, trois
  passages, apostrophe corrigée), sans lire l'annotation.
Question de la leçon : le GPT sait-il LIRE la phrase quand elle est là ?

POURQUOI TROIS SITUATIONS ?
Fil rouge : « Où dort le chat ? » avec la source « le chat dort dans la cuisine. ».
- Si le GPT échoue avec la phrase de preuve, le problème est le GPT (il ne sait
  pas lire une source), pas la recherche : améliorer BM25 ne servirait à rien.
- S'il réussit avec la phrase de preuve mais pas avec le RAG, le problème est la
  recherche ou le contexte.
- « Sans document » donne le plancher : ce que le GPT sait déjà ou devine.

MESURE (fixée avant de lancer le script)
- Génération gloutonne (le token le plus probable à chaque pas), 24 tokens, comme
  à la leçon 01. Aucune génération aléatoire : le résultat est reproductible.
- Réussite : une des `reponses_acceptees` apparaît, comme mot entier (casse,
  apostrophes et espaces insécables normalisés), dans les 24 tokens produits.
  C'est une mesure indulgente : elle ne juge pas la grammaire ni le reste du texte.
- Questions : les 93 répondables du développement et de la confirmation. Le test
  fermé reste fermé, comme les 5 questions sans réponse du développement (leçon 09).
- Phrase de preuve : la phrase du premier passage justificatif qui contient une
  preuve, avec le même budget et la même correction d'apostrophe que le RAG.
  Si elle ne tient pas (budget, caractère inconnu), la question n'est PAS
  comparable : elle est exclue de toutes les comparaisons et comptée à part.
- Comparaisons par le test des signes (seuil p < 0,05), comme aux leçons 04 et 05 :
  sans document -> phrase de preuve ; sans document -> RAG ; RAG -> phrase de preuve.

RÈGLES D'INTERPRÉTATION (fixées avant la mesure)
- « Le GPT sait lire » : phrase de preuve > sans document, p < 0,05.
- « Le RAG aide » : RAG > sans document, p < 0,05.
- Sinon : pas démontré, ce qui n'est PAS « démontré qu'il n'aide pas » : avec peu
  de questions, un écart modeste reste invisible.
- On regarde aussi, sans la compter comme réussite, la part de réponses qui
  contiennent « ne sais pas » : c'est le refus appris par la consigne.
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
                        passages_justificatifs, test_des_signes)
from generation import generer  # noqa: E402
from gpt_torch import GPT  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
CHECKPOINT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
N_REPONSE = 24
CONDITIONS = ("sans document", "phrase de preuve", "RAG")


def contient_reponse(texte, reponses):
    """Une réponse acceptée apparaît-elle comme mot entier ?"""
    t = normaliser_preuve(texte)
    return any(re.search(rf"(?<!\w){re.escape(normaliser_preuve(r))}(?!\w)", t) for r in reponses)


print("ÉTAPE 1 — modèle, tokenizer, passages, questions")
for chemin in (PASSAGES, CHECKPOINT, TOKENIZER):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
torch.set_num_threads(2)
bpe = BPE.charger(TOKENIZER)
contenu = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
modele = GPT(**contenu["config"])
modele.load_state_dict(contenu["poids"])
modele.eval()
modele.requires_grad_(False)
t_max = modele.T_max
del contenu
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
titres = [p["titre"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
index = IndexBM25([f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages])
questions = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
             if q["repondable"] and q["groupe"] in ("developpement", "confirmation")]
print(f"  T_max = {t_max} ; réponse = {N_REPONSE} tokens ; {len(questions)} questions répondables.")

print("\nÉTAPE 2 — construire les trois contextes (sans rien générer)")
sources, non_comparables = {}, []
for q in questions:
    budget = budget_source(bpe, q["question"], t_max, N_REPONSE)
    classes = [textes[n] for _, n in index.chercher(q["question"], k=3)]
    rag = construire_source("phrases_3", q["question"], classes, budget, bpe, apostrophes_simples=True)
    preuve = None
    cibles = sorted(passages_justificatifs(q, normalises, titres))
    if cibles:
        for phrase in decouper_phrases(textes[cibles[0]]):
            if any(normaliser_preuve(p) in normaliser_preuve(phrase) for p in q["preuves"]):
                candidate = phrase.replace("’", "'")
                ids = encoder_sans_inconnu(bpe, candidate)
                if ids is not None and len(ids) + 1 <= budget:
                    preuve = candidate
                break
    if preuve is None:
        non_comparables.append(q["id"])
    sources[q["id"]] = {"sans document": "", "phrase de preuve": preuve, "RAG": rag}
comparables = [q for q in questions if q["id"] not in non_comparables]
print(f"  Questions comparables : {len(comparables)}/{len(questions)}.")
print(f"  Exclues (phrase de preuve introuvable ou trop longue) : {', '.join(non_comparables) or 'aucune'}.")

print("\nÉTAPE 3 — générer (glouton, 24 tokens) ; peut prendre quelques minutes sur CPU")
reussites = {c: {} for c in CONDITIONS}
refus = {c: 0 for c in CONDITIONS}
sorties = {c: {} for c in CONDITIONS}
with torch.inference_mode():
    for q in comparables:
        for c in CONDITIONS:
            prompt = assembler_prompt(q["question"], sources[q["id"]][c])
            ids = bpe.encoder(prompt)
            if 0 in ids or len(ids) + N_REPONSE > t_max:
                raise ValueError(f"Contexte invalide pour {q['id']} ({c}) : {len(ids)} tokens.")
            sortie = bpe.decoder(generer(modele, ids, N_REPONSE, generateur=None)[len(ids):])
            sorties[c][q["id"]] = sortie
            reussites[c][q["id"]] = contient_reponse(sortie, q["reponses_acceptees"])
            refus[c] += "ne sais pas" in sortie.casefold()
total = len(comparables)
print(f"  {'':>18} {'réponse acceptée':>20} {'« ne sais pas »':>16} {'réponse dans la source':>24}")
for c in CONDITIONS:
    n = sum(reussites[c].values())
    bas, haut = intervalle_wilson(n, total)
    dans = sum(contient_reponse(sources[q["id"]][c], q["reponses_acceptees"]) for q in comparables)
    print(f"  {c:>18} {n:>3}/{total} = {n / total:>4.0%} ({bas:.0%}-{haut:.0%}) {refus[c]:>10} {dans:>20}")

print("\nÉTAPE 4 — test des signes entre situations")
for avant, apres in (("sans document", "phrase de preuve"), ("sans document", "RAG"), ("RAG", "phrase de preuve")):
    g = [q["id"] for q in comparables if not reussites[avant][q["id"]] and reussites[apres][q["id"]]]
    p_ = [q["id"] for q in comparables if reussites[avant][q["id"]] and not reussites[apres][q["id"]]]
    print(f"  {avant} -> {apres} : {len(g)} gagnées, {len(p_)} perdues, p = {test_des_signes(len(g), len(p_)):.3f}")
    print(f"    gagnées : {', '.join(g) or '—'} ; perdues : {', '.join(p_) or '—'}")

# Une ligne par question : permet de comparer deux checkpoints question par question (leçon 07e).
reussites_json = RACINE / "logs/08_rag_wikipedia" / f"rag_06_reussites_{CHECKPOINT.stem}.json"
reussites_json.write_text(json.dumps({c: sorted(i for i, v in reussites[c].items() if v) for c in CONDITIONS},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
print(f"  Réussites par question : {reussites_json.relative_to(RACINE)}")

# Sorties complètes, pour relire à la main les réussites (leçon 07h).
sorties_json = reussites_json.with_name(reussites_json.name.replace("reussites", "sorties"))
sorties_json.write_text(json.dumps(
    {q["id"]: {"question": q["question"], "acceptees": q["reponses_acceptees"],
               "preuve": sources[q["id"]]["phrase de preuve"],
               **{c: sorties[c][q["id"]] for c in CONDITIONS}} for q in comparables},
    ensure_ascii=False, indent=1), encoding="utf-8")

print("\nÉTAPE 5 — trois exemples complets (les trois premières questions comparables)")
for q in comparables[:3]:
    print(f"\n  {q['id']} — {q['question']}  (acceptées : {q['reponses_acceptees']})")
    for c in CONDITIONS:
        print(f"    {c:>18} : {sorties[c][q['id']]!r}")
    print(f"    phrase de preuve donnée : {sources[q['id']]['phrase de preuve']!r}")

print("\nÉTAPE 6 — ce qu'on en déduit")
print("  Voir les règles d'interprétation du docstring. Les chiffres sont à lire avec leur intervalle.")
print("  Le test fermé n'a pas été ouvert.")
