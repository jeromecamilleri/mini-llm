"""
08_rag_wikipedia — Leçon 05, essais A et B : récupérer des preuves perdues dans le contexte
===========================================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/05c_essais_contexte.py

L'ESSENTIEL EN 30 SECONDES
Le diagnostic 05b a expliqué 13 pertes (preuve trouvée par la recherche, absente du
contexte). Deux essais indépendants, chacun comparé à la référence « phrases_3 »
(56 questions sur 93), avec UNE seule variable :

- Essai A : remplacer l'apostrophe typographique ’ par l'apostrophe simple ' dans le
  texte donné au GPT. Le BPE ne connaît que la seconde : une phrase avec ’ est rejetée
  en entier. Cible : 7 questions.
- Essai B : à score égal (mots de la question présents), préférer la phrase la plus
  courte en tokens. Aujourd'hui l'ordre de lecture départage ; une phrase longue peut
  donc consommer la place d'une phrase courte utile. Cible : 4 questions.

Recherche, consigne, budget (T_max = 256, 24 tokens de réponse) et tokenizer ne changent
pas. Aucune génération, aucun entraînement. Le test fermé n'est PAS ouvert.

RÈGLES DE DÉCISION (fixées avant la mesure, comme à la leçon 04)
Comparaison avec la référence au test des signes (seules comptent les questions qui
changent d'état), sur les 93 questions de développement et de confirmation :
1. p < 0,05 et plus de gagnées que de perdues : RETENU (démontré) ;
2. sinon, 0 perdue et au moins 1 gagnée : RETENU PAR CHOIX (gratuit, non démontré),
   à confirmer sur le test fermé ;
3. sinon : ÉCARTÉ (au moins une perdue sans preuve que le gain l'emporte).
Synthèse : si A et B sont tous deux retenus, la combinaison A + B est mesurée ; on la
garde seulement si elle ne contient pas moins de preuves que le meilleur des deux seuls.
La combinaison n'est jamais mesurée avant d'avoir jugé A et B séparément.

LIMITE À GARDER EN TÊTE
Ces deux pistes viennent du diagnostic des 13 pertes, lui-même fait sur ces 93 questions :
un gain ici est « sur les données qui ont inspiré l'essai ». Seul le test fermé, ouvert une
fois à la comparaison finale, pourra le confirmer.
"""

import sys
from pathlib import Path

import torch

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(RACINE / "src/06_corpus/tools"))
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from contexte import assembler_prompt, budget_source, construire_source  # noqa: E402
from evaluation import charger_questions, intervalle_wilson, normaliser_preuve, test_des_signes  # noqa: E402

N_REPONSE = 24
STRATEGIE = "phrases_3"

print("ÉTAPE 1 — recherche et référence (phrases_3)")
passages = lire_passages(RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl")
bpe = BPE.charger(RACINE / "datasets/tokenized/bpe_4000.json")
t_max = torch.load(RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt", map_location="cpu", weights_only=True)["config"]["T_max"]
index = IndexBM25([f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages])
questions = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
             if q["repondable"] and q["groupe"] in ("developpement", "confirmation")]
premiers = {q["id"]: [passages[n]["texte"] for _, n in index.chercher(q["question"], k=3)] for q in questions}
budgets = {q["id"]: budget_source(bpe, q["question"], t_max, N_REPONSE) for q in questions}
total = len(questions)
print(f"  {total} questions (test fermé non évalué) ; T_max = {t_max}.")


def mesurer(**options):
    """{id: preuve présente dans le contexte ?}, avec contrôle strict du budget et des inconnus."""
    resultat = {}
    for q in questions:
        source = construire_source(STRATEGIE, q["question"], premiers[q["id"]], budgets[q["id"]], bpe, **options)
        ids = bpe.encoder(assembler_prompt(q["question"], source))
        if 0 in ids or len(ids) + N_REPONSE > t_max:
            raise ValueError(f"Contexte invalide pour {q['id']} : {len(ids)} tokens.")
        texte = normaliser_preuve(source)
        resultat[q["id"]] = any(normaliser_preuve(p) in texte for p in q["preuves"])
    return resultat


def comparer(nom, avant, apres):
    gagnees = [i for i in avant if not avant[i] and apres[i]]
    perdues = [i for i in avant if avant[i] and not apres[i]]
    n = sum(apres.values())
    bas, haut = intervalle_wilson(n, total)
    p = test_des_signes(len(gagnees), len(perdues))
    print(f"  {nom}: {n}/{total} = {n / total:.0%} ({bas:.0%}-{haut:.0%}) ; {len(gagnees)} gagnées, "
          f"{len(perdues)} perdues, p = {p:.3f}")
    print(f"    gagnées : {gagnees or 'aucune'}")
    print(f"    perdues : {perdues or 'aucune'}")
    if p < 0.05 and len(gagnees) > len(perdues):
        decision = "RETENU (démontré)"
    elif not perdues and gagnees:
        decision = "RETENU PAR CHOIX (gratuit, non démontré ; à confirmer sur le test fermé)"
    else:
        decision = "ÉCARTÉ"
    print(f"    décision selon les règles : {decision}")
    return decision.startswith("RETENU"), gagnees, perdues


reference = mesurer()
print(f"  Référence : {sum(reference.values())}/{total} (attendu : 56).")
if sum(reference.values()) != 56:
    raise ValueError("La référence ne reproduit pas les 56/93 de la leçon 05.")

print("\nÉTAPE 2 — essai A : apostrophe simple (cible : D12, D21, D22, D25, D69, D77, C19)")
essai_a = mesurer(apostrophes_simples=True)
retenu_a, gagnees_a, perdues_a = comparer("A", reference, essai_a)
cible_a = ["D12", "D21", "D22", "D25", "D69", "D77", "C19"]
print(f"    cibles récupérées : {[i for i in cible_a if i in gagnees_a]} ; non récupérées : {[i for i in cible_a if i not in gagnees_a]}")

print("\nÉTAPE 3 — essai B : à score égal, la phrase la plus courte d'abord (cible : D13, D41, D47, C04)")
essai_b = mesurer(egalite_courte=True)
retenu_b, gagnees_b, perdues_b = comparer("B", reference, essai_b)
cible_b = ["D13", "D41", "D47", "C04"]
print(f"    cibles récupérées : {[i for i in cible_b if i in gagnees_b]} ; non récupérées : {[i for i in cible_b if i not in gagnees_b]}")

print("\nÉTAPE 4 — synthèse")
print(f"  {'':>12} {'preuves':>8} {'gagnées':>8} {'perdues':>8}")
print(f"  {'référence':>12} {sum(reference.values()):>5}/{total} {'':>8} {'':>8}")
print(f"  {'A':>12} {sum(essai_a.values()):>5}/{total} {len(gagnees_a):>8} {len(perdues_a):>8}  {'retenu' if retenu_a else 'écarté'}")
print(f"  {'B':>12} {sum(essai_b.values()):>5}/{total} {len(gagnees_b):>8} {len(perdues_b):>8}  {'retenu' if retenu_b else 'écarté'}")
if retenu_a and retenu_b:
    combine = mesurer(apostrophes_simples=True, egalite_courte=True)
    n_c = sum(combine.values())
    meilleur = max(sum(essai_a.values()), sum(essai_b.values()))
    g = [i for i in reference if not reference[i] and combine[i]]
    pe = [i for i in reference if reference[i] and not combine[i]]
    print(f"  {'A + B':>12} {n_c:>5}/{total} {len(g):>8} {len(pe):>8}  mesurée seulement parce que A et B sont retenus")
    print(f"    gagnées : {g or 'aucune'}")
    print(f"    perdues : {pe or 'aucune'}")
    print(f"  Combinaison {'gardée' if n_c >= meilleur else 'écartée'} (règle : au moins {meilleur}/{total}).")
elif retenu_a or retenu_b:
    print("  Un seul essai retenu : pas de combinaison à mesurer.")
else:
    print("  Aucun essai retenu : la référence phrases_3 est inchangée.")
print("  Rappel : essais conçus d'après les 13 pertes de ces 93 questions ; le test fermé n'a pas été ouvert.")
