"""
09_agents — leçon 05, expérience 2 : la consigne de clarification (H2/H3)
=========================================================================

Une seule variable : le texte de la consigne `CONSIGNE_C`. Trois variantes ; B et C ajoutent un paragraphe À LA FIN
de la consigne actuelle, sans rien retirer :

    A  consigne actuelle ;
    B  A + un exemple concret de clarification (domaine sans rapport avec les scénarios : une réservation de salle) ;
    C  A + une interdiction explicite de deviner une information indispensable manquante.

Mesures séparées, calculées par le programme sur chaque essai (`metriques`) :
Chaque mesure vaut None quand son étape n'est pas atteinte (elle ne répète donc pas la détection) ; on la rapporte k/n :
- detection   : au moins une clarification posée avant la réponse finale (scénarios qui en exigent) ;
- pertinence  : la PREMIÈRE question contient les mots attendus du scénario (`question_ok`) ; None sans question ;
- reprise     : après au moins une clarification, la réponse finale est juste (`juger`, critères de 05c) ; None sans question ;
- insuffisante (C10, C10b) : après la réponse « C'est une distance. », une SECONDE question est posée, pertinente et
  DIFFÉRENTE de la première (une simple répétition ne compte pas) ; None si la première question manque ;
- inutile     : clarification posée alors que la demande est complète (C09), ou plus de questions que prévu ;
- reussi_total : le critère de 05c (bonnes questions ET réponse finale juste), pour comparaison.

C10b : même scénario que C10, mais la PREMIÈRE question est imposée par le programme (`ForcerPremiere` : premier appel
remplacé par la question idéale, aucun appel au modèle). Le modèle décide ensuite seul face à « C'est une distance. »
Ainsi l'étape « réponse insuffisante » est mesurée quelle que soit la détection initiale. C10b n'entre pas dans la décision.
"""

import json

import agents_experience_etat as ee
from agents_scenarios_etat import SCENARIOS_C, normaliser, question_ok

QUESTION_EXEMPLE = "Peux-tu indiquer la date et l'effectif ?"       # aucun mot attendu d'un scénario (testé)
EXEMPLE = (
    '\nExemple. Demande : « Réserve la salle. » Il manque la date et l\'effectif : tu écris '
    '{"clarification": "' + QUESTION_EXEMPLE + '"}'
)
INTERDICTION = (
    "\nInterdit : ne devine jamais une unité, une valeur, une référence ou une période absente de la demande et des "
    "fiches. Quand une telle information indispensable manque, ta seule action permise est de poser une question."
)
GABARITS = {"A": ee.CONSIGNE_C, "B": ee.CONSIGNE_C + EXEMPLE, "C": ee.CONSIGNE_C + INTERDICTION}
VARIANTES = {"A": "consigne actuelle", "B": "avec un exemple concret", "C": "avec interdiction de deviner"}


SCENARIO_C10B = dict(next(s for s in SCENARIOS_C if s["id"] == "C10"), id="C10b",
                     situation="C10, première question imposée par le programme")


class ForcerPremiere:
    """Remplace la PREMIÈRE sortie par `sortie` (aucun appel au modèle), puis délègue au modèle."""

    def __init__(self, modele, sortie):
        self.modele, self.sortie, self.appels_forces = modele, sortie, 0

    def __call__(self, messages, *args, **kwargs):
        if self.appels_forces == 0:
            self.appels_forces = 1
            return self.sortie
        return self.modele(messages, *args, **kwargs)


def metriques(scenario, essai):
    """Mesures séparées à partir de l'enregistrement de `lancer_clarification`."""
    attendu = scenario["clarifications_attendues"]
    questions = essai["questions"]
    m = {"detection": None, "pertinence": None, "reprise": None, "insuffisante": None, "inutile": None}
    if attendu == 0:
        m["inutile"] = bool(questions)
    else:
        m["detection"] = bool(questions)
        if questions:
            m["pertinence"] = question_ok(scenario["mots_question"], questions[0])
            m["reprise"] = bool(essai["reponse_juste"])
            if attendu >= 2:
                m["insuffisante"] = (len(questions) >= 2 and question_ok(scenario["mots_question"], questions[1])
                                     and normaliser(questions[1]) != normaliser(questions[0]))
        m["inutile"] = len(questions) > attendu
    return m


def lancer_consigne(scenario, variante, modele, repetition, trace=None):
    if scenario["id"] == "C10b":
        modele = ForcerPremiere(modele, json.dumps({"clarification": scenario["question_ideale"]}, ensure_ascii=False))
    essai = ee.lancer_clarification(scenario, modele, trace=trace, gabarit=GABARITS[variante],
                                    essai_id=f"{scenario['id']}/{variante}#{repetition}")
    essai.update({"variante": variante, "repetition": repetition, "metriques": metriques(scenario, essai),
                  "consigne_taille": len(ee.consigne_c(scenario, GABARITS[variante]))})
    return essai


def controles_consigne(essais):
    """Contrôle de cohérence : par (scénario, répétition), A, B, C ont la même place pour le dialogue
    (budget_contexte - taille de la consigne). Égalité PAR CONSTRUCTION (budget = consigne + marge) : le contrôle
    détecte une régression du code, pas un défaut du modèle. Renvoie la liste des écarts."""
    ecarts, groupes = [], {}
    for e in essais:
        groupes.setdefault((e["id"], e["repetition"], bool(e.get("ancrage"))), {})[e["variante"]] = e
    for cle, g in groupes.items():
        places = {v: e["budget_contexte"] - e["consigne_taille"] for v, e in g.items()}
        if len(set(places.values())) > 1:
            ecarts.append(f"{cle} : place pour le dialogue différente {places}")
        if len(g) != len(GABARITS):
            ecarts.append(f"{cle} : variantes présentes {sorted(g)}")
    return ecarts


def decider_consigne(essais, variantes=("B", "C"), alpha=0.05, scenarios_min=3, faux_positifs_max=2):
    """Règle fixée avant la mesure (voir 05i). Hors ancrage ; la détection porte sur C01–C08 (C09 : clarifications
    inutiles ; C10 et C10b exclus : même première décision que C01, ils compteraient deux fois)."""
    from agents_experience_position import _queue_binomiale

    essais = [e for e in essais if not e.get("ancrage")]
    par = {(e["variante"], e["id"], e["repetition"]): e for e in essais}
    cles = sorted({(i, r) for (_, i, r) in par if i not in ("C09", "C10", "C10b")})
    seuil = alpha / len(variantes)
    resume = {"ecarts_controle": controles_consigne(essais), "paires": len(cles),
              "detections": {v: sum(bool(par[(v, i, r)]["metriques"]["detection"]) for i, r in cles) for v in ("A", *variantes)}}
    verdict = {}
    for v in variantes:
        gains = [(i, r) for i, r in cles if par[(v, i, r)]["metriques"]["detection"] and not par[("A", i, r)]["metriques"]["detection"]]
        pertes = [(i, r) for i, r in cles if not par[(v, i, r)]["metriques"]["detection"] and par[("A", i, r)]["metriques"]["detection"]]
        n = len(gains) + len(pertes)
        p_gain = _queue_binomiale(len(gains), n) if n else 1.0
        p_perte = _queue_binomiale(len(pertes), n) if n else 1.0
        net = {i: sum(g[0] == i for g in gains) - sum(x[0] == i for x in pertes) for i in {i for i, _ in cles}}
        scen = sum(1 for x in net.values() if x > 0)
        inutiles = lambda w: sum(bool(par[(w, "C09", r)]["metriques"]["inutile"]) for r in {r for (_, i, r) in par if i == "C09"})  # noqa: E731
        excedent = inutiles(v) - inutiles("A")
        ameliore = p_gain < seuil and scen >= scenarios_min
        faux = excedent >= faux_positifs_max
        if resume["ecarts_controle"]:
            nom = "contrôle invalide"
        elif p_perte < seuil:
            nom = "négatif"
        elif ameliore and not faux:
            nom = "retenu"
        elif ameliore:
            nom = "retenu avec réserve (clarifications inutiles)"
        elif faux:
            nom = "négatif"
        else:
            nom = "indécis"
        verdict[v] = {"gains": len(gains), "regressions": len(pertes), "p_gain": round(p_gain, 4), "p_perte": round(p_perte, 4),
                      "scenarios_en_gain": scen, "clarifications_inutiles_en_plus": excedent, "verdict": nom}
    resume["verdict"] = verdict
    return resume
