"""Leçon 05 — construire le contexte : consigne + source + question dans un budget de tokens.

Le GPT ne voit que T_max tokens. Le contexte (prompt) doit donc tenir dans
    tokens du prompt + tokens réservés à la réponse <= T_max.
On ne coupe jamais en silence : si rien ne convient, on refuse.

Trois façons de remplir la place réservée à la source, sans jamais lire la réponse :
- « debut »     : les premières phrases du premier passage, dans l'ordre du texte ;
- « phrases_1 » : les phrases du premier passage qui partagent le plus de mots avec la question ;
- « phrases_3 » : idem, mais choisies parmi les 3 premiers passages.
Le choix des phrases ne regarde que la question et le texte : jamais la preuve annotée.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reordonner import mots_utiles  # noqa: E402

CONSIGNE = (
    "Réponds brièvement à la question. Utilise la source si elle est fournie.\n"
    "Si tu ne sais pas, indique-le.\n"
)
COUPE_PHRASES = re.compile(r"(?<=[.!?])\s+|\n+")


def decouper_phrases(texte):
    return [p.strip() for p in COUPE_PHRASES.split(texte) if p.strip()]


def assembler_prompt(question, source):
    texte_source = f"Source : {source}\n" if source else ""
    return f"{CONSIGNE}{texte_source}Question : {question}\nRéponse :"


def encoder_sans_inconnu(bpe, texte):
    """Identifiants BPE, ou None si un caractère inconnu (<inc>, identifiant 0) apparaît."""
    ids = bpe.encoder(texte)
    return None if 0 in ids else ids


def budget_source(bpe, question, t_max, n_reponse):
    """Tokens libres pour la source : T_max - réponse - consigne et question (« Source : » compris)."""
    vide = len(bpe.encoder(assembler_prompt(question, "x"))) - len(bpe.encoder("x"))
    return t_max - n_reponse - vide


def choisir_phrases(question, candidates, budget, bpe, par_proximite, egalite_courte=False):
    """candidates : liste de phrases dans l'ordre de lecture voulu.

    Sans proximité : on prend dans l'ordre tant que ça tient. Avec proximité : on classe
    d'abord par nombre de mots de la question présents (égalité : ordre de lecture), on
    prend tant que ça tient, puis on rétablit l'ordre de lecture. Une phrase seule trop
    longue ou avec un caractère inconnu est sautée.

    egalite_courte (essai B de la leçon 05) : à score égal, la phrase la plus courte en
    tokens passe d'abord ; l'ordre de lecture ne départage plus que les phrases de même longueur.
    """
    mots = mots_utiles(question)
    ordre = list(range(len(candidates)))
    if par_proximite and egalite_courte:
        longueurs = [len(bpe.encoder(c)) for c in candidates]
        ordre.sort(key=lambda i: (-len(mots & mots_utiles(candidates[i])), longueurs[i], i))
    elif par_proximite:
        ordre.sort(key=lambda i: (-len(mots & mots_utiles(candidates[i])), i))
    gardees, utilise = [], 0
    for i in ordre:
        ids = encoder_sans_inconnu(bpe, candidates[i])
        if ids is None or utilise + len(ids) + 1 > budget:
            if not par_proximite:
                break
            continue
        gardees.append(i)
        utilise += len(ids) + 1
    return " ".join(candidates[i] for i in sorted(gardees))


def construire_source(strategie, question, textes_classes, budget, bpe,
                      apostrophes_simples=False, egalite_courte=False):
    """textes_classes : textes des passages, meilleur d'abord.

    apostrophes_simples (essai A de la leçon 05) : remplace l'apostrophe typographique ’
    par l'apostrophe simple ' dans les textes du contexte, car le BPE ne connaît que la seconde.
    Seul le texte donné au GPT change : la recherche et les sources stockées restent intactes.
    """
    if apostrophes_simples:
        textes_classes = [t.replace("’", "'") for t in textes_classes]
    if strategie == "debut":
        return choisir_phrases(question, decouper_phrases(textes_classes[0]), budget, bpe, False)
    if strategie == "phrases_1":
        return choisir_phrases(question, decouper_phrases(textes_classes[0]), budget, bpe, True, egalite_courte)
    if strategie == "phrases_3":
        phrases = [ph for t in textes_classes[:3] for ph in decouper_phrases(t)]
        return choisir_phrases(question, phrases, budget, bpe, True, egalite_courte)
    raise ValueError(strategie)
