"""08_rag_wikipedia — Leçon 05 : comprendre les preuves perdues dans le contexte.

L'ESSENTIEL EN 30 SECONDES
La recherche trouve la preuve pour 69 questions sur 93, mais « phrases_3 » ne
la conserve que pour 56. Ce diagnostic explique les 13 pertes sans changer
la recherche, la consigne, le tokenizer ou la sélection des phrases.

    .venv/bin/python src/08_rag_wikipedia/scripts/05b_diagnostic_pertes.py

Une trace rejoue la sélection et doit reproduire exactement le contexte officiel
pour chaque question. Les preuves annotées servent ensuite à localiser les rejets,
jamais à choisir le texte. Seuls développement et confirmation sont évalués.
Aucun entraînement ni génération. Le journal ne recopie pas les passages sources.

Observation du 28 novembre 2026 : 9 rejets pour caractères inconnus (7 apostrophes
typographiques, 1 tiret cadratin, 1 transcription phonétique), 4 pour place déjà
occupée. D12 cumule un caractère inconnu et un manque de place au moment du rejet.
Les 13 phrases utiles tiennent seules dans le comptage actuel ; aucun doublon
textuel normalisé parmi les phrases retenues de ces 13 contextes.
"""

import sys
from collections import Counter
from pathlib import Path

import torch

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(RACINE / "src/06_corpus/tools"))
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from contexte import assembler_prompt, budget_source, construire_source, decouper_phrases  # noqa: E402
from evaluation import charger_questions, normaliser_preuve  # noqa: E402
from reordonner import mots_utiles  # noqa: E402


def contient_preuve(texte, question):
    texte = normaliser_preuve(texte)
    return any(normaliser_preuve(p) in texte for p in question["preuves"])


def tracer_selection(question, textes, budget, bpe):
    """Rejoue « phrases_3 » sans consulter les annotations de preuve."""
    mots = mots_utiles(question)
    candidates = []
    for rang, texte in enumerate(textes, 1):
        for numero, phrase in enumerate(decouper_phrases(texte), 1):
            ids = bpe.encoder(phrase)
            candidates.append({
                "texte": phrase, "passage": rang, "phrase": numero,
                "score": len(mots & mots_utiles(phrase)),
                "cout": len(ids) + 1, "inconnu": 0 in ids,
            })
    ordre = sorted(range(len(candidates)), key=lambda i: (-candidates[i]["score"], i))
    utilise, gardees = 0, []
    for position, i in enumerate(ordre, 1):
        c = candidates[i]
        c["priorite"] = position
        c["reste"] = budget - utilise
        if c["inconnu"]:
            c["raison"] = "caractère inconnu"
        elif c["cout"] > budget:
            c["raison"] = "phrase trop longue seule"
        elif c["cout"] > c["reste"]:
            c["raison"] = "place déjà occupée"
        else:
            c["raison"] = "retenue"
            gardees.append(i)
            utilise += c["cout"]
    source = " ".join(candidates[i]["texte"] for i in sorted(gardees))
    return source, candidates


def main():
    passages = lire_passages(RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl")
    bpe = BPE.charger(RACINE / "datasets/tokenized/bpe_4000.json")
    checkpoint = RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt"
    t_max = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]["T_max"]
    questions = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
                 if q["repondable"] and q["groupe"] in ("developpement", "confirmation")]
    index = IndexBM25([f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages])
    trouvees, conservees, pertes = 0, 0, []

    print("ÉTAPE 1 — reproduire la référence, sans modification")
    print(f"  {len(questions)} questions de développement et confirmation ; test fermé non évalué.")
    print(f"  BM25 : titre + section + passage ; stratégie phrases_3 ; T_max={t_max}, réponse=24.")
    for q in questions:
        resultats = index.chercher(q["question"], k=3)
        textes = [passages[i]["texte"] for _, i in resultats]
        budget = budget_source(bpe, q["question"], t_max, 24)
        source = construire_source("phrases_3", q["question"], textes, budget, bpe)
        trace, candidates = tracer_selection(q["question"], textes, budget, bpe)
        if trace != source:
            raise ValueError(f"Trace différente du sélecteur officiel pour {q['id']}.")
        ids = bpe.encoder(assembler_prompt(q["question"], source))
        if 0 in ids or len(ids) + 24 > t_max:
            raise ValueError(f"Contexte officiel invalide pour {q['id']}.")
        trouve = any(contient_preuve(t, q) for t in textes)
        conserve = contient_preuve(source, q)
        if conserve and not trouve:
            raise ValueError(f"Preuve apparue seulement après assemblage pour {q['id']}.")
        trouvees += trouve
        conservees += conserve
        if trouve and not conserve:
            pertes.append((q, budget, candidates))
    print(f"  Traces identiques aux {len(questions)} contextes officiels, budgets respectés, aucun <inc>.")
    print(f"  Preuve retrouvée : {trouvees}/{len(questions)} ; conservée : {conservees}/{len(questions)}.")
    print(f"  Pertes à expliquer : {len(pertes)}.")

    print("\nÉTAPE 2 — localiser les preuves après la sélection")
    print("  Coût = tokens de la phrase + 1 (réserve de séparation du sélecteur).")
    print("  Priorité = ordre d'examen ; une égalité de score garde l'ordre des passages et phrases.")
    causes, caracteres = Counter(), Counter()
    trop_longues, doublons, doubles_obstacles = [], [], []
    for q, budget, candidates in pertes:
        utiles = [c for c in candidates if contient_preuve(c["texte"], q)]
        retenues = [c for c in candidates if c["raison"] == "retenue"]
        raisons = sorted({c["raison"] for c in utiles})
        causes[" + ".join(raisons) if raisons else "fractionnement ou transformation à examiner"] += 1
        repetes = len(retenues) - len({normaliser_preuve(c["texte"]) for c in retenues})
        if repetes:
            doublons.append(q["id"])
        print(f"\n  {q['id']} — {q['question']} (budget source : {budget})")
        if not utiles:
            print("    Preuve dans le passage, mais pas dans une phrase entière : examiner le découpage.")
        inconnus_question = set()
        for c in utiles:
            inconnus = sorted({car for car in c["texte"] if 0 in bpe.encoder(car)})
            inconnus_question.update(inconnus)
            print(f"    Preuve : passage {c['passage']}, phrase {c['phrase']}, "
                  f"score {c['score']}, priorité {c['priorite']}, coût {c['cout']}, reste {c['reste']}.")
            print(f"    Rejet : {c['raison']}. Inconnus : "
                  + (", ".join(f"{car!r} U+{ord(car):04X}" for car in inconnus) or "aucun") + ".")
            if c["cout"] > budget:
                trop_longues.append(q["id"])
            if c["inconnu"] and c["cout"] > c["reste"]:
                doubles_obstacles.append(q["id"])
                print("    Autre obstacle : même au coût actuel, la place restante est insuffisante.")
        caracteres.update(inconnus_question)
        print(f"    Doublons textuels normalisés retenus : {repetes}.")
        for c in sorted(retenues, key=lambda c: c["priorite"]):
            print(f"    Retenue : passage {c['passage']}, phrase {c['phrase']}, "
                  f"score {c['score']}, priorité {c['priorite']}, coût {c['cout']}.")

    print("\nÉTAPE 3 — bilan descriptif, pas un essai d'amélioration")
    for cause, nombre in sorted(causes.items()):
        print(f"  {cause} : {nombre} questions.")
    for car, nombre in sorted(caracteres.items()):
        print(f"  {car!r} U+{ord(car):04X} dans les phrases utiles de {nombre} questions.")
    print(f"  Phrases utiles trop longues seules (comptage actuel) : {sorted(set(trop_longues))}.")
    print(f"  Contextes perdants avec doublons textuels normalisés retenus : {doublons}.")
    print(f"  Caractère inconnu ET place restante insuffisante : {sorted(set(doubles_obstacles))}.")
    print(f"  Apostrophe simple connue du BPE : {0 not in bpe.encoder(chr(39))}.")
    print("  Les caractères phonétiques ne sont pas une simple variante typographique.")
    print("  Aucun remplacement appliqué : normaliser peut changer plusieurs phrases concurrentes.")
    print("  Le nombre de rejets ne prédit donc pas le nombre de questions gagnées après correction.")


if __name__ == "__main__":
    main()
