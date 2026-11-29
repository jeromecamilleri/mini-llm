"""Leçon 07d — convertir PIAF (vraies questions sur Wikipédia français) en exemples « source -> question -> réponse ».

PIAF (Keraron et al., LREC 2020) : 3 835 questions rédigées par des volontaires, avec un
contexte Wikipédia et la réponse copiée dans ce contexte. Fiche Hugging Face : licence MIT.

Même format que les exemples à trous de la leçon 07a, pour qu'UNE SEULE variable change :
la nature des questions (naturelles au lieu de phrases à trou).
- source : la phrase qui contient la réponse + ses voisines (3, sinon 2, sinon 1) ;
- 20 % d'exemples « sans réponse » : même question, source d'un AUTRE article ;
- exclus : les articles cités par nos 138 questions, toute phrase de preuve annotée,
  les questions trop courtes pour être comprises seules (moins de 4 mots).
"""

import hashlib
import random

from contexte import assembler_prompt, decouper_phrases, encoder_sans_inconnu
from exemples_lecture import N_REPONSE, REFUS, normaliser


def titre_normalise(titre):
    return normaliser(titre).casefold().strip()


def empreinte(titre):
    return int(hashlib.sha256(titre.encode()).hexdigest(), 16)


def phrases_avec_position(contexte):
    """(phrase, position dans le contexte) pour chaque phrase, dans l'ordre."""
    resultat, curseur = [], 0
    for phrase in decouper_phrases(contexte):
        debut = contexte.find(phrase, curseur)
        if debut < 0:
            continue
        resultat.append((phrase, debut))
        curseur = debut + len(phrase)
    return resultat


def fabriquer_piaf(lignes, titres_exclus, preuves_normalisees, bpe, t_max, n_appr, n_val, part_sans_reponse=0.2, graine=0):
    hasard = random.Random(graine)
    exclus = {titre_normalise(t) for t in titres_exclus}
    rejets = {"article_exclu": 0, "preuve": 0, "question_courte": 0, "reponse_hors_contexte": 0,
              "inconnu": 0, "budget": 0}
    candidats = []
    for ligne in lignes:
        if titre_normalise(ligne["title"]) in exclus:
            rejets["article_exclu"] += 1
            continue
        question = normaliser(ligne["question"]).strip()
        if len(question.split()) < 4:
            rejets["question_courte"] += 1
            continue
        reponse = normaliser(ligne["answers"]["text"][0]).strip()
        debut_rep = ligne["answers"]["answer_start"][0]
        contexte = ligne["context"]
        if contexte[debut_rep:debut_rep + len(ligne["answers"]["text"][0])] != ligne["answers"]["text"][0]:
            rejets["reponse_hors_contexte"] += 1
            continue
        phrases = phrases_avec_position(contexte)
        indice = next((i for i, (p, d) in enumerate(phrases) if d <= debut_rep < d + len(p)), None)
        if indice is None or reponse not in normaliser(phrases[indice][0]):
            rejets["reponse_hors_contexte"] += 1
            continue
        if any(pr in normaliser(contexte).casefold() for pr in preuves_normalisees):
            rejets["preuve"] += 1
            continue
        candidats.append({"article": ligne["title"], "question": question, "reponse": reponse,
                          "phrases": [normaliser(p) for p, _ in phrases], "indice": indice})

    par_article = {}
    for c in candidats:
        par_article.setdefault(c["article"], []).append(c)
    val_titres = {t for t in par_article if empreinte(t) % 10 == 0}

    def construire(c, source, reponse):
        prompt = assembler_prompt(c["question"], source)
        ids = encoder_sans_inconnu(bpe, prompt)
        ids_rep = encoder_sans_inconnu(bpe, " " + reponse + "\n")
        if ids is None or ids_rep is None:
            rejets["inconnu"] += 1
            return None
        if len(ids) + len(ids_rep) > t_max or len(ids_rep) > N_REPONSE:
            rejets["budget"] += 1
            return None
        return {"article": c["article"], "type": "piaf" if reponse != REFUS else "sans_reponse",
                "prompt": prompt, "reponse": reponse}

    def echantillon(titres_cibles, n):
        cands = [c for t in sorted(titres_cibles) for c in par_article[t]]
        hasard.shuffle(cands)
        exemples = []
        n_sans = round(n * part_sans_reponse)
        for c in cands:
            if len(exemples) >= n:
                break
            sans = len(exemples) % 5 == 4 and sum(e["type"] == "sans_reponse" for e in exemples) < n_sans
            if sans:
                autre = hasard.choice([a for a in titres_cibles if a != c["article"]])
                source_phr = hasard.choice(par_article[autre])["phrases"]
                source = " ".join(source_phr[:3])
                if c["reponse"].casefold() in source.casefold():
                    continue
                ex = construire(c, source, REFUS)
            else:
                ex = None
                i = c["indice"]
                for debut, fin in ((max(0, i - 1), i + 2), (i, i + 2), (i, i + 1)):  # 3 phrases, 2, puis 1
                    ex = construire(c, " ".join(c["phrases"][debut:fin]), c["reponse"])
                    if ex is not None:
                        break
            if ex is not None:
                ex["id"] = f"{len(exemples):05d}"
                exemples.append(ex)
        return exemples

    appr = echantillon([t for t in par_article if t not in val_titres], n_appr)
    val = echantillon(val_titres, n_val)
    stats = {"lignes": len(lignes), "candidats": len(candidats), "articles": len(par_article),
             "articles_validation": len(val_titres), "rejets": rejets}
    return appr, val, stats
