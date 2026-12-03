"""
09_agents — leçon 04 : le plan court, son suivi et la règle de décision
=========================================================================

Un PLAN est une liste de 2 à 4 étapes que le modèle écrit AVANT d'agir. Ce n'est ni une preuve ni une
exécution : le plan est inséré dans la question, la boucle reste la même (même budget, mêmes outils).
Le programme ne croit pas le modèle sur parole : la réussite, les dépendances et les appels inutiles
sont recalculés depuis la trace.

Coût : l'appel qui écrit le plan consomme le budget total (tokens et secondes) de la configuration
« avec plan ».
"""

import json
import statistics

from agents_boucle_controlee import boucle_controlee
from agents_controles import Budget, calculer_borne
from agents_taches import nombres, recherche_simulee, reponse_correcte

CONSIGNE_PLAN = (
    "Tu prépares un plan avant de répondre. Écris UNE SEULE ligne JSON, rien d'autre :\n"
    '{"plan": ["étape 1", "étape 2"]}\n'
    "Le plan a de 2 à 4 étapes courtes. Outils disponibles : chercher (renvoie 3 extraits) et "
    "calculer (renvoie le résultat d'une opération). N'exécute rien et ne réponds pas à la question.")

OUTILS = {"chercher": recherche_simulee, "calculer": calculer_borne}


def lire_plan(texte, max_etapes=4, max_car=150):
    """Renvoie ('plan', [étapes]) ou ('erreur', code). Format strict : {"plan": [str, ...]}."""
    brut = texte.strip()
    try:
        objet = json.loads(brut)
    except json.JSONDecodeError:
        return "erreur", "json_invalide"
    if not isinstance(objet, dict) or set(objet) != {"plan"}:
        return "erreur", "cles_inattendues"
    etapes = objet["plan"]
    if not isinstance(etapes, list) or not all(isinstance(e, str) and e.strip() for e in etapes):
        return "erreur", "etapes_invalides"
    if not 2 <= len(etapes) <= max_etapes:
        return "erreur", "nombre_d_etapes"
    if any(len(e) > max_car for e in etapes):
        return "erreur", "etape_trop_longue"
    return "plan", [e.strip() for e in etapes]


def question_avec_plan(question, etapes):
    liste = "\n".join(f"{i}. {e}" for i, e in enumerate(etapes, 1))
    return f"{question}\n\nPlan prévu (un guide, pas une obligation) :\n{liste}"


def mesurer(tache, reponse, trace, arret):
    """Indicateurs d'un essai, recalculés depuis la trace (jamais déclarés par le modèle)."""
    appels = [e for e in trace if e.get("statut") in ("ok", "vide", "panne")]
    recherches = [e for e in appels if e["outil"] == "chercher"]
    calculs = [e for e in appels if e["outil"] == "calculer"]
    vus, dependance = set(), False
    for e in trace:
        if e.get("outil") == "calculer" and set(nombres(e["argument"])) & vus:
            dependance = True
        if e.get("statut") == "ok" and e.get("outil") == "chercher":
            vus |= set(nombres(e["observation"]))
    necessaires = tache["recherches_min"] + (1 if tache["calcul_necessaire"] else 0)
    return {"reussi": reponse_correcte(tache, reponse), "arret": arret, "pas": len(trace),
            "appels_outils": len(appels), "recherches": len(recherches), "calculs": len(calculs),
            "calcul_depend_des_observations": dependance, "appels_inutiles": max(0, len(appels) - necessaires)}


def executer_tache(tache, avec_plan, modele, consigne, budget=Budget(max_pas=8), journal=None):
    """Un essai complet. `modele` : callable (messages, dernier=False) avec compteurs `tokens`,
    `secondes` et `appels` (ModeleCompteur ou équivalent). Renvoie un enregistrement."""
    tokens0, secondes0, appels0 = modele.tokens, modele.secondes, modele.appels
    question, plan, etat_plan = tache["question"], None, "sans plan"
    if avec_plan:
        sortie = modele([{"role": "system", "content": CONSIGNE_PLAN}, {"role": "user", "content": question}])
        genre, valeur = lire_plan(sortie)
        if genre == "plan":
            plan, etat_plan = valeur, "plan valide"
            question = question_avec_plan(question, plan)
        else:
            etat_plan = f"plan refusé ({valeur})"
    reponse, trace, arret = boucle_controlee(question, consigne, OUTILS, modele, budget=budget, journal=journal)
    enregistrement = mesurer(tache, reponse, trace, arret)
    enregistrement.update({"id": tache["id"], "avec_plan": avec_plan, "etat_plan": etat_plan, "plan": plan,
                           "reponse": reponse, "tokens": modele.tokens - tokens0,
                           "secondes": round(modele.secondes - secondes0, 2), "appels_modele": modele.appels - appels0})
    return enregistrement


def decider(sans, avec, gain_min=2, regressions_max=1, surcout_max=0.5):
    """Règle fixée avant la mesure. `sans` et `avec` : enregistrements des MÊMES tâches.
    Retenu si gains >= gain_min, régressions <= regressions_max et surcoût médian en tokens < surcout_max.
    Sinon : « négatif » si régressions > gains, « indécis » sinon."""
    par_id = {e["id"]: e for e in sans}
    gains = sum(1 for a in avec if a["reussi"] and not par_id[a["id"]]["reussi"])
    regressions = sum(1 for a in avec if not a["reussi"] and par_id[a["id"]]["reussi"])
    surcouts = [a["tokens"] / par_id[a["id"]]["tokens"] - 1 for a in avec if par_id[a["id"]]["tokens"]]
    surcout = statistics.median(surcouts) if surcouts else float("nan")
    if gains >= gain_min and regressions <= regressions_max and surcout < surcout_max:
        verdict = "retenu"
    else:
        verdict = "négatif" if regressions > gains else "indécis"
    return {"gains": gains, "regressions": regressions, "surcout_median": surcout, "verdict": verdict}
