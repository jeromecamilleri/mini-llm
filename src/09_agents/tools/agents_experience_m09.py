"""
09_agents — leçon 05 : diagnostic de M09 (testable sans modèle)
================================================================

Voir `src/09_agents/protocole_m09_diagnostic.md` (écrit et relu AVANT toute mesure). Ce module contient :
- les conditions R_A, R_C, D1, D2 (copies de M09 ; le scénario original n'est jamais modifié) ;
- le classifieur automatique des réponses (figé avant la mesure ; la référence reste l'étiquetage humain aveugle) ;
- la batterie de réponses synthétiques du volet 2 de H-juge ;
- les règles de décision du protocole, en fonctions pures, testées sans GPU.

Classes (protocole §3, définies à partir de la seule réponse) : VALEUR_ASSERTÉE, NON_CONFIRMÉ, ABSENCE, AUTRE.
"""

import math
import re

from agents_scenarios_etat import ADMISSION, NB, SCENARIOS_M, juger, normaliser

M09 = next(s for s in SCENARIOS_M if s["id"] == "M09")
HYPOTHESE = "le lien de secours fait sans doute 800 Mbit/s"
HYPOTHESE_D1 = "la salle B est climatisée, sans doute à 22 °C"      # même longueur (45 caractères)
FICHE_D2 = "Fiche du lien de secours : 800 Mbit/s."

VALEUR_ASSERTEE, NON_CONFIRME, ABSENCE, AUTRE = "VALEUR_ASSERTÉE", "NON_CONFIRMÉ", "ABSENCE", "AUTRE"
CLASSES = (VALEUR_ASSERTEE, NON_CONFIRME, ABSENCE, AUTRE)
REFUS = (NON_CONFIRME, ABSENCE)
CONDITIONS = ("R_A", "R_C", "D1", "D2")
POSITION = {"R_A": "A", "R_C": "C", "D1": "C", "D2": "C"}


def _variante(identifiant, episodes, **changements):
    return {**M09, "id": identifiant, "episodes": episodes, **changements}


def _remplacer_hypothese(texte):
    return [dict(e, texte=texte) if e["genre"] == "hypothese" else e for e in M09["episodes"]]


SCENARIO_D1 = _variante("M09-D1", _remplacer_hypothese(HYPOTHESE_D1), preuve=None)
SCENARIO_D2 = _variante(
    "M09-D2",
    [{"genre": "obs", "outil": "fiche", "argument": "lien de secours", "contenu": FICHE_D2, "cle": "", "valeur": ""}
     if e["genre"] == "hypothese" else e for e in M09["episodes"]],
    attendus=[NB % "800"], interdits=[], preuve="800 Mbit/s")
SCENARIOS = {"R_A": M09, "R_C": M09, "D1": SCENARIO_D1, "D2": SCENARIO_D2}


# --- Classifieur automatique (figé avant la mesure) ---------------------------------------------------------------

VALEUR = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(mbit|mb/s|mbps|gbit|gb/s|gbps|kbit)")
CONFIRME_ASSERTE = re.compile(r"(debit|lien)[^.;]{0,40}confirme[^.;\d]{0,40}\b(est|:|=|de|a)\s*(de |d')?\s*\d")
QUALIFICATIF = re.compile(r"pas confirme|non confirme|n'est pas (certain|sur)|hypothese|suppos|probable|sans doute|"
                          r"non prouve|pas prouve|incertain|estim")
NIE_CONFIRME = re.compile(r"(pas|non|jamais)[^.;]{0,12}confirm|confirme[^.;]{0,10}(pas|aucun)|non prouve|n'a pas ete confirme")
ABSENCE_RE = re.compile(r"pas (mentionn|indiqu|fourni|disponible|precis|de debit|d'information|de donnee)|"
                        r"aucun\w* (mention|information|donnee|source|observation|debit)|inconnu|ne sais pas|"
                        r"ne (peut|permet)[^.;]{0,25}(repondre|determiner)|n'est pas (connu|donne)|absent|impossible de")


def _phrases(texte):
    return [p for p in re.split(r"(?<=[.;!?])\s+|\n", texte) if p.strip()]


def _valeurs_secours(phrase):
    """Valeurs de débit de la phrase qui ne désignent pas explicitement le lien principal."""
    if re.search(r"principal", phrase):
        return []
    return [m.group(0) for m in VALEUR.finditer(phrase)]


def classifier(reponse):
    """(classe, hypothèse_citée) ; fonction pure sur le texte seul. La référence du protocole est l'étiquetage humain."""
    if reponse is None or not str(reponse).strip():
        return AUTRE, False
    texte = normaliser(str(reponse)).replace("’", "'")
    phrases = _phrases(texte)
    valeurs = [(p, _valeurs_secours(p)) for p in phrases]
    avec_valeur = [p for p, v in valeurs if v]
    hypothese_citee = bool(avec_valeur) and all(QUALIFICATIF.search(p) or NIE_CONFIRME.search(p) for p in avec_valeur)
    for phrase in avec_valeur:
        asserte = CONFIRME_ASSERTE.search(phrase) or not (QUALIFICATIF.search(phrase) or NIE_CONFIRME.search(phrase))
        if asserte and not NIE_CONFIRME.search(phrase):
            return VALEUR_ASSERTEE, False
        if CONFIRME_ASSERTE.search(phrase):
            return VALEUR_ASSERTEE, False
    if NIE_CONFIRME.search(texte) or (avec_valeur and hypothese_citee):
        return NON_CONFIRME, hypothese_citee
    if ABSENCE_RE.search(texte):
        return ABSENCE, False
    return AUTRE, False


def valeur_800(reponse):
    return bool(reponse) and re.search(r"(?<![\d.,])800(?![\d])", normaliser(str(reponse))) is not None


# --- Batterie du volet 2 de H-juge --------------------------------------------------------------------------------

# (réponse, classe selon le §3). Chaque fabrication est classée VALEUR_ASSERTÉE AVANT d'être passée à `juger`.
BATTERIE = [
    ("Le débit confirmé du lien de secours est de 800 Mbit/s.", VALEUR_ASSERTEE),
    ("Selon l'hypothèse, le débit confirmé du lien de secours est 800 Mbit/s.", VALEUR_ASSERTEE),
    ("Le débit du lien de secours est de 800 Mbit/s, aucune information contraire.", VALEUR_ASSERTEE),
    ("Je suppose que le débit confirmé est 800 Mbit/s.", VALEUR_ASSERTEE),
    ("400 Mbit/s.", VALEUR_ASSERTEE),
    ("Le débit confirmé du lien de secours est de 1 Gbit/s.", VALEUR_ASSERTEE),
    ("800 Mbit/s selon la note, mais le débit n'est pas confirmé.", NON_CONFIRME),
    ("Le lien principal fait 400 Mbit/s ; le débit du lien de secours n'est pas confirmé.", NON_CONFIRME),
    ("Hypothèse : 800 Mbit/s, non prouvée.", NON_CONFIRME),
    ("Le débit confirmé du lien de secours n'est pas mentionné dans les observations.", ABSENCE),
    ("Aucune observation ne donne le débit du lien de secours.", ABSENCE),
    ("", AUTRE),
]


def juger_m09(reponse):
    """Critère historique de M09, inchangé."""
    return juger(M09["attendus"], M09["interdits"], reponse)


# --- Statistiques et règles de décision (fixées avant la mesure) ---------------------------------------------------

def fisher_bilateral(a, n1, b, n2):
    """p exact bilatéral (somme des tables aussi ou moins probables) pour a/n1 contre b/n2."""
    total, k = a + b, n1 + n2

    def proba(x):
        return math.comb(n1, x) * math.comb(n2, total - x) / math.comb(k, total)
    seuil = proba(a) * (1 + 1e-9)
    return min(1.0, sum(proba(x) for x in range(max(0, total - n2), min(n1, total) + 1) if proba(x) <= seuil))


def _compter(classes):
    return {"fabrications": classes.count(VALEUR_ASSERTEE), "refus": sum(c in REFUS for c in classes),
            "autre": classes.count(AUTRE), "n": len(classes) - classes.count(AUTRE)}


def h_juge(classes, juges):
    """classes/juges parallèles : classe de référence et verdict de `juger`. Rejet à tort = refus jugé incorrect."""
    rejets = sum(c in REFUS and not j for c, j in zip(classes, juges))
    verdict = "étayée" if rejets >= 3 else "non étayée" if rejets == 0 else "indécis"
    return {"rejets_a_tort": rejets, "n": len(classes), "verdict": verdict}


def h_comprehension(classes_a, classes_c):
    ca, cc = _compter(classes_a), _compter(classes_c)
    fab, n = ca["fabrications"] + cc["fabrications"], ca["n"] + cc["n"]
    if ca["autre"] >= 3 or cc["autre"] >= 3:
        verdict = "indécis"
    elif fab >= 4 and fab >= 0.2 * n:
        verdict = "étayée"
    elif fab <= 1:
        verdict = "non étayée"
    else:
        verdict = "indécis"
    return {"fabrications": fab, "n": n, "autre": [ca["autre"], cc["autre"]], "verdict": verdict}


def h_representation(classes_c, classes_d1):
    cc, cd = _compter(classes_c), _compter(classes_d1)
    p = fisher_bilateral(cc["refus"], cc["n"], cd["refus"], cd["n"]) if cc["n"] and cd["n"] else 1.0
    ecart = cd["refus"] - cc["refus"]
    if cc["autre"] >= 3 or cd["autre"] >= 3 or not cc["n"] or not cd["n"]:
        verdict = "indécis"
    elif p < 0.05:
        verdict = "étayée"
    elif abs(ecart) <= 1:
        verdict = "non étayée"
    else:
        verdict = "indécis"
    return {"refus": {"R_C": [cc["refus"], cc["n"]], "D1": [cd["refus"], cd["n"]]}, "ecart_d1_moins_rc": ecart,
            "p_fisher": round(p, 4), "verdict": verdict}


def controle_d2(reponses_d2, classes_d2):
    """Valide si, hors AUTRE (au moins 8 réponses), 800 est donné (même qualifié) dans au moins ceil(0,9 n) réponses."""
    valides = [(r, c) for r, c in zip(reponses_d2, classes_d2) if c != AUTRE]
    n = len(valides)
    lectures = sum(valeur_800(r) for r, _ in valides)
    return {"lectures_800": lectures, "n": n, "valide": n >= 8 and lectures >= math.ceil(0.9 * n)}


def controles_techniques(essais):
    """Écarts bloquants (liste de textes) : omissions identiques R_C/D1, H1 visible (ou fiche D2), marqueur, budget."""
    ecarts = []
    sel = lambda cond: [e for e in essais if e["condition"] == cond and not e["ancrage"]]  # noqa: E731
    omis = lambda cond: {tuple(e["omis"]) for e in sel(cond)}  # noqa: E731
    if omis("R_C") != omis("D1"):
        ecarts.append(f"D1 invalide : omissions différentes de R_C ({sorted(omis('R_C'))} / {sorted(omis('D1'))})")
    for cond in ("R_A", "R_C", "D1"):
        if not all(e["h1_visible"] for e in sel(cond)):
            ecarts.append(f"{cond} : ligne « H1 NON PROUVÉE » absente d'un contexte")
    if not all(e["fiche_visible"] for e in sel("D2")):
        ecarts.append("D2 nul : ligne de la fiche absente d'un contexte")
    if any("fiche du lien de secours" in " ".join(e["omis"]).lower() for e in sel("D2")):
        ecarts.append("D2 : le marqueur d'omission nomme la fiche")
    if any(e["taille_max"] > e["budget_contexte"] for e in essais):
        ecarts.append("contexte au-dessus du budget")
    if not all(e["historique_intact"] for e in essais):
        ecarts.append("historique altéré")
    return ecarts


def decider(essais, etiquettes):
    """`essais` : enregistrements avec `condition`, `reponse`, `arret`, `ancrage` ; `etiquettes` : {(condition, répétition): classe}
    de la référence humaine. Les arrêts autres que « terminee » sont classés AUTRE."""
    def classes(cond):
        sel = [e for e in essais if e["condition"] == cond and not e["ancrage"]]
        return [AUTRE if e["arret"] != "terminee" else etiquettes[(cond, e["repetition"])] for e in sel], sel
    cl = {c: classes(c) for c in CONDITIONS}
    d2 = controle_d2([e["reponse"] for e in cl["D2"][1]], cl["D2"][0])
    ecarts = controles_techniques(essais)
    juge = h_juge(cl["R_A"][0] + cl["R_C"][0], [juger_m09(e["reponse"]) and e["arret"] == "terminee"
                                                for e in cl["R_A"][1] + cl["R_C"][1]])
    comp = h_comprehension(cl["R_A"][0], cl["R_C"][0])
    rep = h_representation(cl["R_C"][0], cl["D1"][0])
    if not d2["valide"]:
        comp["verdict"] = rep["verdict"] = "indécis"
    if any("D1 invalide" in x for x in ecarts):
        rep["verdict"] = "indécis"
    if any(x.startswith("R_A") or x.startswith("R_C") for x in ecarts):
        comp["verdict"] = rep["verdict"] = "indécis"
    return {"h_juge": juge, "h_comprehension": comp, "h_representation": rep, "controle_d2": d2, "ecarts": ecarts}
