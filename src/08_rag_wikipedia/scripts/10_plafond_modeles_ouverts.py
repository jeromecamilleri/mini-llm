"""
08_rag_wikipedia — Leçon 10 : le plafond avec des modèles ouverts (Ollama)
=========================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/10_plafond_modeles_ouverts.py
    .venv/bin/python src/08_rag_wikipedia/scripts/10_plafond_modeles_ouverts.py llama3.2:3b

L'ESSENTIEL EN 30 SECONDES
Les leçons 06 à 09 ont montré que le goulot du RAG est la LECTURE par notre mini-GPT
(17,8 M de paramètres). Ici on pose les mêmes questions, avec EXACTEMENT les mêmes contextes
(mêmes trois situations que la leçon 06), à deux modèles ouverts déjà installés dans Ollama :
`llama3.2:3b` (3 milliards de paramètres) et `qwen3:8b` (8 milliards, quantifié en 4 bits).
Ce n'est pas du « fait main » : ce sont des instruments de mesure, pas des briques du parcours.
Ils ne sont ni entraînés ni ajustés ici ; Ollama tourne en local (localhost:11434), sans
dépendance Python nouvelle (urllib).

Question de la leçon : avec la même recherche BM25 et les mêmes passages, un modèle bien plus
grand lit-il mieux ? Si oui, le maillon faible du chapitre était bien la taille du modèle.

CE QUI EST IDENTIQUE À LA LEÇON 06 (comparaison honnête)
- Mêmes 88 questions comparables (développement + confirmation), même construction des contextes
  (phrase de preuve, RAG « phrases_3 » avec apostrophes simples, budget de 256 tokens du GPT).
  Le contexte est donc court et tronqué comme pour le GPT : les modèles ouverts pourraient en
  lire davantage ; ce choix mesure « même entrée », pas « meilleure entrée possible ».
- Même texte de consigne, même format « Source : … Question : … Réponse : ».
- Les 40 questions de test ne sont pas utilisées (le test est ouvert depuis la leçon 09).

CE QUI DIFFÈRE
- Génération : température 0, graine 0, 48 tokens au plus. Un modèle conversationnel écrit
  souvent une phrase entière ; la mesure principale reste la PREMIÈRE LIGNE de la réponse.
- Qwen3 est un modèle « à réflexion » (il écrit un raisonnement avant de répondre) : la réflexion
  est désactivée (`think: false`) pour obtenir une réponse courte, comparable.
- Le prompt est envoyé comme message d'un utilisateur (format conversation de l'interface /api/chat).
- Quantification 4 bits pour les deux modèles : léger biais possible par rapport au modèle d'origine.

MESURE (fixée avant de lancer le script)
- Réussite : une des `reponses_acceptees` est un mot entier de la première ligne (normalisation
  de la leçon 06). Mesure secondaire : mot entier dans toute la réponse (48 tokens).
- On compte aussi « ne sais pas » (refus à tort, puisque ces questions sont répondables) et
  « réponse dans la source » (plafond de ce que la source permet).
- Référence : mini-GPT ajusté (cumul 5 000) de la leçon 07, relu dans
  `logs/08_rag_wikipedia/rag_06_reussites_lecture_mixte_n5000.json` (mesure sur 24 tokens, donc
  plus indulgente ; on compare aussi avec la mesure indulgente de chaque modèle ouvert).

RÈGLES D'INTERPRÉTATION (fixées avant la mesure ; test des signes bilatéral, seuil p < 0,05)
- « Le modèle ouvert lit mieux que le GPT » : RAG(modèle ouvert) > RAG(GPT ajusté), p < 0,05.
- « Le RAG aide ce modèle » : RAG > sans document, p < 0,05.
- « La recherche/le contexte limite encore ce modèle » : phrase de preuve > RAG, p < 0,05.
- Sinon : non démontré (pas « démontré non »).
- Aucune décision de réglage n'est prise ici ; une seule variable change : le modèle.

LIMITES
- 88 questions ; un seul prompt ; un seul tirage (température 0). Les modèles ouverts ont peut-être
  déjà vu Wikipédia à l'entraînement : « sans document » mesure aussi de la mémoire, pas de la lecture.
- Plus un modèle est grand, plus « sans document » devient élevé : le gain du RAG se lit par la
  différence RAG − sans document, pas par le RAG seul.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
for dossier in (SRC / "04_training" / "tools", SRC / "06_corpus" / "tools", CHAPITRE / "tools"):
    sys.path.insert(0, str(dossier))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from contexte import (assembler_prompt, budget_source, construire_source,  # noqa: E402
                      decouper_phrases, encoder_sans_inconnu)
from evaluation import (charger_questions, intervalle_wilson, normaliser_preuve,  # noqa: E402
                        passages_justificatifs, test_des_signes)

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
REFERENCE_GPT = RACINE / "logs/08_rag_wikipedia/rag_06_reussites_lecture_mixte_n5000.json"
OLLAMA = "http://localhost:11434/api/chat"
MODELES = sys.argv[1:] or ["llama3.2:3b", "qwen3:8b"]
T_MAX, N_REPONSE_GPT, N_REPONSE = 256, 24, 48
CONDITIONS = ("sans document", "phrase de preuve", "RAG")


def contient_reponse(texte, reponses):
    t = normaliser_preuve(texte)
    return any(re.search(rf"(?<!\w){re.escape(normaliser_preuve(r))}(?!\w)", t) for r in reponses)


def demander(modele, prompt, dernier):
    corps = {"model": modele, "stream": False, "think": False,
             "messages": [{"role": "user", "content": prompt}],
             "options": {"temperature": 0, "seed": 0, "num_predict": N_REPONSE}}
    if dernier:
        corps["keep_alive"] = 0  # décharge le modèle de la carte à la fin
    requete = urllib.request.Request(OLLAMA, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(requete, timeout=300) as reponse:
        return json.load(reponse)["message"]["content"]


print("ÉTAPE 1 — questions et contextes (identiques à la leçon 06)")
for chemin in (PASSAGES, TOKENIZER, REFERENCE_GPT):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
bpe = BPE.charger(TOKENIZER)
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
titres = [p["titre"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
index = IndexBM25([f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages])
questions = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
             if q["repondable"] and q["groupe"] in ("developpement", "confirmation")]
sources, non_comparables = {}, []
for q in questions:
    budget = budget_source(bpe, q["question"], T_MAX, N_REPONSE_GPT)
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
total = len(comparables)
print(f"  Questions comparables : {total}/{len(questions)} (attendu : 88).")
gpt = json.loads(REFERENCE_GPT.read_text(encoding="utf-8"))
gpt_rag = {q["id"]: q["id"] in gpt["RAG"] for q in comparables}
print(f"  Référence GPT ajusté (RAG, 24 tokens) : {sum(gpt_rag.values())}/{total}.")

resume = {}
for numero, modele in enumerate(MODELES):
    print(f"\nÉTAPE 2 — {modele} : générer ({total} questions × 3 situations)")
    sorties = {c: {} for c in CONDITIONS}
    premiere = {c: {} for c in CONDITIONS}
    toute = {c: {} for c in CONDITIONS}
    refus = {c: 0 for c in CONDITIONS}
    for i, q in enumerate(comparables):
        for c in CONDITIONS:
            dernier = numero == len(MODELES) - 1 and i == total - 1 and c == CONDITIONS[-1]
            sortie = demander(modele, assembler_prompt(q["question"], sources[q["id"]][c]), dernier)
            sorties[c][q["id"]] = sortie
            ligne = next((x for x in sortie.strip().split("\n") if x.strip()), "")
            premiere[c][q["id"]] = contient_reponse(ligne, q["reponses_acceptees"])
            toute[c][q["id"]] = contient_reponse(sortie, q["reponses_acceptees"])
            refus[c] += "ne sais pas" in sortie.casefold()
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{total}")
    nom = modele.replace(":", "_").replace("/", "_")
    chemin = RACINE / "logs/08_rag_wikipedia" / f"rag_10_sorties_{nom}.json"
    chemin.write_text(json.dumps(
        {q["id"]: {"question": q["question"], "acceptees": q["reponses_acceptees"],
                   "preuve": sources[q["id"]]["phrase de preuve"],
                   **{c: sorties[c][q["id"]] for c in CONDITIONS}} for q in comparables},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  Sorties complètes : {chemin.relative_to(RACINE)}")
    print(f"\n  {modele} — {'':>10} {'1re ligne (principale)':>26} {'toute la réponse':>18} {'« ne sais pas »':>16} {'réponse dans la source':>24}")
    for c in CONDITIONS:
        n = sum(premiere[c].values())
        bas, haut = intervalle_wilson(n, total)
        dans = sum(contient_reponse(sources[q["id"]][c], q["reponses_acceptees"]) for q in comparables)
        print(f"  {c:>28} {n:>3}/{total} ({bas:.0%}-{haut:.0%}) {sum(toute[c].values()):>12}/{total} {refus[c]:>12} {dans:>20}")
    resume[modele] = {"premiere": premiere, "toute": toute}

print("\nÉTAPE 3 — tests des signes (mesure principale : première ligne)")


def signes(titre, avant, apres):
    g = sum(1 for q in comparables if not avant[q["id"]] and apres[q["id"]])
    p_ = sum(1 for q in comparables if avant[q["id"]] and not apres[q["id"]])
    print(f"  {titre} : {g} gagnées, {p_} perdues, p = {test_des_signes(g, p_):.3f}")


for modele, r in resume.items():
    print(f"\n  {modele}")
    signes("RAG vs GPT ajusté + RAG (réf. 24 tokens, indulgente)", gpt_rag, r["premiere"]["RAG"])
    signes("RAG (toute la réponse) vs GPT ajusté + RAG", gpt_rag, r["toute"]["RAG"])
    signes("sans document -> RAG", r["premiere"]["sans document"], r["premiere"]["RAG"])
    signes("RAG -> phrase de preuve", r["premiere"]["RAG"], r["premiere"]["phrase de preuve"])

print("\nÉTAPE 4 — ce qu'on en déduit")
print("  Voir les règles d'interprétation du docstring ; lire aussi les sorties complètes (relecture à la main).")
print("  Le test fermé n'a pas été utilisé.")
