"""Leçon 07 — fabriquer des exemples « source -> question -> réponse », sans rien annoter à la main.

Fil rouge : de la phrase « le chat dort dans la cuisine. » on masque un groupe de mots :
    Question : Complète la phrase : « le chat dort dans ___ . »     Réponse : la cuisine
La source contient la phrase entière (plus une ou deux phrases voisines qui servent de
distracteurs) : pour répondre, le GPT doit chercher dans la source, pas dans sa mémoire.

Exemples « sans réponse » : la source vient d'un AUTRE article ; la réponse est « Je ne sais pas. ».

Garde-fous (mesurés et affichés par scripts/07a_fabriquer_exemples.py) :
- les articles cités par une question annotée (138 questions, test fermé compris) sont exclus ;
- aucune phrase de preuve n'est réutilisée ;
- apprentissage et validation viennent d'articles différents ;
- aucun prompt ou réponse avec un caractère inconnu du BPE ; prompt + 24 tokens <= T_max.
"""

import hashlib
import random
import re

from contexte import assembler_prompt, decouper_phrases, encoder_sans_inconnu

NOMBRE = re.compile(r"\d[\d\u00a0\u202f ]*\d|\d")
MOT_PROPRE = re.compile(r"[A-ZÉÈÀÂÊÎÔÛÇ][\w'-]+(?:\s[A-ZÉÈÀÂÊÎÔÛÇ][\w'-]+)*")
REFUS = "Je ne sais pas."
N_REPONSE = 24
TYPES_PHRASE = ("nombre", "nom_propre")


def normaliser(texte):
    return texte.replace("’", "'").replace("\u00a0", " ").replace("\u202f", " ")


def groupes_masquables(phrase):
    """(type, groupe) possibles : nombres et noms propres hors début de phrase."""
    trouves = [("nombre", m.group().strip()) for m in NOMBRE.finditer(phrase)]
    for m in MOT_PROPRE.finditer(phrase):
        if m.start() > 0 and len(m.group()) >= 3:
            trouves.append(("nom_propre", m.group()))
    return [(t, g) for t, g in trouves if phrase.count(g) == 1 and len(g.split()) <= 4]


def question_a_trou(phrase, groupe):
    return f"Complète la phrase : « {phrase.replace(groupe, '___')} »"


def empreinte_article(titre):
    return int(hashlib.sha256(titre.encode()).hexdigest(), 16)


def fabriquer(passages, titres_exclus, preuves_normalisees, bpe, t_max, n_appr, n_val, part_sans_reponse=0.2, graine=0):
    """Renvoie (apprentissage, validation, statistiques). Déterministe pour une graine donnée."""
    hasard = random.Random(graine)
    libres = [p for p in passages if p["titre"] not in titres_exclus]
    par_article = {}
    for p in libres:
        par_article.setdefault(p["titre"], []).append(p)
    titres = sorted(par_article)
    val_titres = {t for t in titres if empreinte_article(t) % 10 == 0}
    refus_stats = {"preuve": 0, "inconnu": 0, "budget": 0, "autre": 0}

    def candidats(titres_cibles):
        sortie = []
        for t in titres_cibles:
            for p in par_article[t]:
                phrases = [normaliser(s) for s in decouper_phrases(p["texte"])]
                for i, phrase in enumerate(phrases):
                    if not 5 <= len(phrase.split()) <= 40:
                        continue
                    if any(pr in phrase.casefold() or phrase.casefold() in pr for pr in preuves_normalisees):
                        refus_stats["preuve"] += 1
                        continue
                    for type_, groupe in groupes_masquables(phrase):
                        sortie.append((t, phrases, i, type_, groupe))
        return sortie

    def construire(t, phrases, i, type_, groupe, source):
        question = question_a_trou(phrases[i], groupe)
        prompt = assembler_prompt(question, source)
        ids = encoder_sans_inconnu(bpe, prompt)
        reponse = groupe if source and groupe in source else REFUS
        ids_rep = encoder_sans_inconnu(bpe, " " + reponse + "\n")
        if ids is None or ids_rep is None:
            refus_stats["inconnu"] += 1
            return None
        if len(ids) + len(ids_rep) > t_max or len(ids_rep) > N_REPONSE:
            refus_stats["budget"] += 1
            return None
        return {"article": t, "type": type_ if reponse != REFUS else "sans_reponse",
                "prompt": prompt, "reponse": reponse}

    def echantillon(titres_cibles, n):
        cands = candidats(titres_cibles)
        hasard.shuffle(cands)
        autres = [t for t in titres_cibles]
        n_sans = round(n * part_sans_reponse)
        exemples, vus = [], set()
        for t, phrases, i, type_, groupe in cands:
            if len(exemples) >= n:
                break
            if (t, phrases[i]) in vus:
                continue
            vus.add((t, phrases[i]))
            sans_reponse = (len(exemples) % 5) == 4 and sum(e["type"] == "sans_reponse" for e in exemples) < n_sans
            if sans_reponse:
                t2 = hasard.choice([a for a in autres if a != t])
                p2 = hasard.choice(par_article[t2])
                voisines = [normaliser(s) for s in decouper_phrases(p2["texte"])][:3]
                source = " ".join(voisines)
                if groupe in source:
                    continue
            else:
                debut = max(0, i - 1)
                source = " ".join(phrases[debut:i + 2])
            ex = construire(t, phrases, i, type_, groupe, source)
            if ex is not None:
                ex["id"] = f"{len(exemples):05d}"
                exemples.append(ex)
        return exemples

    appr = echantillon([t for t in titres if t not in val_titres], n_appr)
    val = echantillon(sorted(val_titres), n_val)
    stats = {"articles_libres": len(titres), "articles_validation": len(val_titres),
             "passages_libres": len(libres), "rejets": refus_stats}
    return appr, val, stats
