"""
08_rag_wikipedia — Leçon 5 : construire le contexte
===================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/05_construire_contexte.py

L'ESSENTIEL EN 30 SECONDES
Le GPT ne lit que T_max = 256 tokens à la fois. Dans ce budget il faut loger la
consigne, la source, la question ET la place de la réponse. Une recherche qui trouve
la bonne preuve ne sert à rien si la phrase utile est coupée avant d'arriver au GPT.
Cette leçon mesure UNE chose : la phrase de preuve est-elle encore dans le contexte ?
Elle ne lance aucune génération et n'entraîne rien.

POURQUOI UNE LEÇON ENTRE LA RECHERCHE ET LA RÉPONSE ?
Le contexte est le texte fourni au GPT : la consigne, la source et la question.
La leçon 04 vérifie qu'on trouve le passage utile ; la leçon 05 qu'on conserve
la phrase utile dans ce texte ; la leçon 06 que le GPT sait en tirer une réponse.
Imaginons « Que fait le chat ? » et un long passage qui finit par « le chat dort . » :
la recherche trouve le bon passage, mais n'en garder que le début peut supprimer
la réponse. On veut repérer cette perte avant de juger le GPT.
62/93 signifie donc 62 textes préparés contenant la preuve, PAS 62 bonnes réponses
du modèle. Séparer les étapes permet de localiser l'erreur.

EXEMPLE FIL ROUGE
« le chat dort . » est court : il tient partout. Un passage Wikipédia fait en moyenne
116 tokens et la place libre pour la source n'est que de 160 environ : un seul passage
tient souvent, trois passages jamais en entier.

CALCUL DU BUDGET
    place pour la source = T_max - tokens réservés à la réponse - tokens de la consigne
                           et de la question
On réserve 24 tokens de réponse, comme à la leçon 01. On refuse tout dépassement et tout
caractère inconnu du BPE (<inc>) au lieu de les masquer.

TROIS STRATÉGIES (fixées avant la mesure, voir tools/contexte.py)
- debut      : premières phrases du premier passage, dans l'ordre du texte ;
- phrases_1  : phrases du premier passage les plus proches de la question ;
- phrases_3  : idem, parmi les 3 premiers passages.
Le choix ne lit jamais la preuve annotée : seulement la question et le texte.

MESURE
Sur les 93 questions répondables (développement + confirmation ; le test reste fermé),
avec la recherche de la leçon 04 (BM25 sur « titre. section. passage »), on compte les
questions dont le contexte contient une phrase de preuve entière. On compare les
stratégies au test des signes, comme à la leçon 04 (seuil p < 0,05).
Aucune génération : le GPT lui-même est mesuré à la leçon 06.

DIAGNOSTIC DES 13 PERTES (scripts/05b_diagnostic_pertes.py, 28 novembre 2026)
Parmi les 69 preuves retrouvées, 56 sont conservées. Les 13 pertes viennent de
9 rejets pour caractères inconnus (dont 7 apostrophes typographiques) et de
4 rejets pour place déjà occupée par d'autres phrases. Les phrases utiles
tiennent seules dans le comptage actuel. D12 cumule apostrophe inconnue et manque
de place au moment du rejet : corriger un caractère ne garantit pas un gain.
Le diagnostic lui-même ne modifie ni recherche ni contexte.

CORRECTION RETENUE : L'APOSTROPHE (essai A, scripts/05c_essais_contexte.py)
Le BPE ne connaît que l'apostrophe simple '. Le contexte remplace donc ’ par '
(apostrophes_simples=True ci-dessous). Sur phrases_3 : 56/93 -> 62/93, 6 gagnées,
0 perdue, p = 0,031. L'essai B (phrase la plus courte à score égal) est écarté :
il gagne 1 question et, combiné à A, en perd une. Les chiffres 49/51/56 cités plus
haut sont ceux d'AVANT la correction ; le journal de la leçon donne les nouveaux.
"""

import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = SRC.parent
sys.path.insert(0, str(SRC / "06_corpus" / "tools"))
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from bpe_rapide import BPE  # noqa: E402
from contexte import assembler_prompt, budget_source, construire_source, decouper_phrases  # noqa: E402
from evaluation import charger_questions, intervalle_wilson, normaliser_preuve, test_des_signes  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
CHECKPOINT = RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
N_REPONSE = 24
STRATEGIES = ("debut", "phrases_1", "phrases_3")

print("ÉTAPE 1 — modèle (configuration seulement), tokenizer, passages, questions")
for chemin in (PASSAGES, CHECKPOINT, TOKENIZER):
    if not chemin.is_file():
        sys.exit(f"Fichier local requis absent : {chemin.relative_to(RACINE)}")
t_max = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["config"]["T_max"]
bpe = BPE.charger(TOKENIZER)
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
index = IndexBM25([f"{p['titre']}. {p['section']}. {p['texte']}" for p in passages])
questions = [q for q in charger_questions(CHAPITRE / "questions_wikipedia.json")
             if q["repondable"] and q["groupe"] in ("developpement", "confirmation")]
print(f"  T_max = {t_max} ; réponse réservée = {N_REPONSE} ; {len(questions)} questions répondables.")

print("\nÉTAPE 2 — le budget et la taille des passages, en tokens")
budgets = [budget_source(bpe, q["question"], t_max, N_REPONSE) for q in questions]
print(f"  Place pour la source : de {min(budgets)} à {max(budgets)} tokens (selon la longueur de la question).")
premiers = {q["id"]: [textes[n] for _, n in index.chercher(q["question"], k=3)] for q in questions}
longueurs = [len(bpe.encoder(premiers[q["id"]][0])) for q in questions]
entiers = sum(l <= b for l, b in zip(longueurs, budgets))
inconnus = sum(0 in bpe.encoder(premiers[q["id"]][0]) for q in questions)
print(f"  Premier passage : {min(longueurs)} à {max(longueurs)} tokens ; tient en entier pour {entiers}/{len(questions)}.")
print(f"  Premier passage contenant un caractère inconnu du BPE (<inc>) : {inconnus}/{len(questions)}.")
print("  Le BPE vient des livres : il ne connaît pas tous les caractères de Wikipédia.")

print("\nÉTAPE 3 — la phrase de preuve est-elle dans le contexte ?")
contextes = {s: {} for s in STRATEGIES}
for q, budget in zip(questions, budgets):
    for s in STRATEGIES:
        source = construire_source(s, q["question"], premiers[q["id"]], budget, bpe,
                                   apostrophes_simples=True)
        prompt = assembler_prompt(q["question"], source)
        ids = bpe.encoder(prompt)
        if 0 in ids or len(ids) + N_REPONSE > t_max:
            raise ValueError(f"Contexte invalide pour {q['id']} ({s}) : {len(ids)} tokens.")
        contextes[s][q["id"]] = (source, len(ids))


def preuve_dans(source, q):
    texte = normaliser_preuve(source)
    return any(normaliser_preuve(p) in texte for p in q["preuves"])


presents = {s: {q["id"]: preuve_dans(contextes[s][q["id"]][0], q) for q in questions} for s in STRATEGIES}
# Plafond : la preuve est-elle dans l'un des 3 premiers passages (avant tout découpage) ?
plafond = {q["id"]: any(preuve_dans(t, q) for t in premiers[q["id"]]) for q in questions}
plafond_1 = {q["id"]: preuve_dans(premiers[q["id"]][0], q) for q in questions}
total = len(questions)
print(f"  {'':>26} {'preuve dans le contexte':>30} {'tokens du prompt (max)':>24}")
for libelle, resultats in (("plafond : premier passage", plafond_1), ("plafond : 3 premiers", plafond)):
    n = sum(resultats.values())
    print(f"  {libelle:>26} {n:>3}/{total} = {n / total:>4.0%}")
for s in STRATEGIES:
    n = sum(presents[s].values())
    bas, haut = intervalle_wilson(n, total)
    maxi = max(l for _, l in contextes[s].values())
    print(f"  {s:>26} {n:>3}/{total} = {n / total:>4.0%} ({bas:.0%}-{haut:.0%}) {maxi:>10}/{t_max - N_REPONSE}")

print("\nÉTAPE 4 — test des signes entre stratégies")
for avant, apres in (("debut", "phrases_1"), ("phrases_1", "phrases_3")):
    g = [q["id"] for q in questions if not presents[avant][q["id"]] and presents[apres][q["id"]]]
    p_ = [q["id"] for q in questions if presents[avant][q["id"]] and not presents[apres][q["id"]]]
    print(f"  {avant} -> {apres} : {len(g)} gagnées, {len(p_)} perdues, p = {test_des_signes(len(g), len(p_)):.3f}")

print("\nÉTAPE 5 — un contexte complet (C06, stratégie phrases_3)")
exemple = next(q for q in questions if q["id"] == "C06")
source, longueur = contextes["phrases_3"][exemple["id"]]
print("--- début du prompt ---")
print(assembler_prompt(exemple["question"], source))
print("--- fin du prompt ---")
print(f"  {longueur} tokens + {N_REPONSE} de réponse = {longueur + N_REPONSE} / {t_max} ; aucun <inc>, aucune coupure silencieuse.")
print(f"  Preuve annotée : {exemple['preuves'][0]!r} -> présente : {presents['phrases_3'][exemple['id']]}")

print("\nÉTAPE 6 — ce qu'on en déduit")
n1, n3 = sum(presents["phrases_1"].values()), sum(presents["phrases_3"].values())
print(f"  Le contexte ne peut pas contenir plus de preuves que la recherche n'en trouve : plafond {sum(plafond_1.values())}/{total} (rang 1), {sum(plafond.values())}/{total} (rang 3).")
print(f"  Avec phrases_1, {n1}/{total} contextes contiennent la preuve ; avec phrases_3, {n3}/{total}.")
print("  Reste à voir à la leçon 06 si le GPT sait la lire. Le test fermé n'a pas été ouvert.")
