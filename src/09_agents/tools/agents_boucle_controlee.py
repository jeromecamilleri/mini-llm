"""
09_agents — leçon 03 : la boucle contrôlée
===========================================

Même squelette que `agents_boucle.boucle`, avec les contrôles de `agents_controles`. Nouveautés :

- lecture stricte de l'action, erreurs comptées par CODE ;
- argument vérifié (non vide, taille bornée) AVANT d'appeler l'outil ;
- panne transitoire : reprise limitée ; autre panne : observation d'erreur, la boucle continue ;
- appel identique déjà fait : NON réexécuté (le modèle reçoit un rappel) ; au-delà de
  `max_refus_repetition` refus, arrêt `répétition` (couvre aussi l'alternance A, B, A, B) ;
- observation vide signalée comme telle ; observation volumineuse tronquée, avec marque ;
- échéance et nombre de pas vérifiés avant CHAQUE appel du modèle ;
- panne du modèle : arrêt `panne du modèle`, jamais une réponse inventée ;
- trace écrite au fil des étapes grâce à `journal(etape)` (si fourni) ;
- leçon 06 : `verificateur(reponse, trace)` (renvoie un objet avec `ok`, `codes`, `retour`) contrôle
  la réponse candidate AVANT de la rendre. Refus : si `max_corrections` n'est pas épuisé, le modèle
  reçoit la raison et peut corriger (au pas suivant, dans le même budget) ; sinon arrêt `rejet` et
  aucune réponse n'est présentée. Sans vérificateur, comportement inchangé.

Raisons d'arrêt stables : `réponse`, `limite de pas`, `échéance`, `panne du modèle`, `répétition`,
`erreurs de format`, `rejet`.

`retour="simple"` ou `"explicatif"` : seule différence = la phrase renvoyée au modèle après une
erreur (toutes les autres règles sont identiques).
"""

import time

from agents_controles import (EXPLICATIONS, Budget, PanneTransitoire, borner_observation,
                              lire_action_stricte)


def _retour_erreur(code, retour):
    return "Erreur de format." if retour == "simple" else EXPLICATIONS[code]


def boucle_controlee(question, consigne, outils, appeler, budget=Budget(), retour="explicatif",
                     horloge=time.monotonic, journal=None, dernier=False, verificateur=None, max_corrections=0):
    """Renvoie (réponse ou None, trace, raison d'arrêt). `outils` : nom -> fonction(str) -> str."""
    debut = horloge()
    messages = [{"role": "system", "content": consigne}, {"role": "user", "content": question}]
    trace, deja_faits, refus, erreurs_consecutives, corrections = [], {}, 0, 0, 0

    def noter(etape):
        trace.append(etape)
        if journal:
            journal(etape)

    for pas in range(1, budget.max_pas + 1):
        if horloge() - debut > budget.max_secondes:
            noter({"pas": pas, "arret": "échéance"})
            return None, trace, "échéance"
        try:
            sortie = appeler(messages, dernier=dernier and pas == budget.max_pas)
        except Exception as erreur:
            noter({"pas": pas, "arret": "panne du modèle", "erreur": str(erreur)})
            return None, trace, "panne du modèle"
        genre, valeur = lire_action_stricte(sortie)
        etape = {"pas": pas, "sortie": sortie, "genre": genre}
        messages.append({"role": "assistant", "content": sortie})
        if genre == "reponse":
            if verificateur is not None:
                verdict = verificateur(valeur, trace)
                etape["verdict"] = list(verdict.codes)
                if not verdict.ok:
                    etape["statut"], etape["observation"] = "refusée", verdict.retour
                    noter(etape)
                    if corrections >= max_corrections:
                        return None, trace, "rejet"
                    corrections += 1
                    messages.append({"role": "user", "content": (
                        f"Réponse refusée par le contrôle : {verdict.retour} Corrige-la, en utilisant "
                        "les outils si nécessaire, puis réponds par une seule ligne JSON.")})
                    continue
            noter(etape)
            return valeur, trace, "réponse"
        if genre == "erreur":
            erreurs_consecutives += 1
            etape["code"] = valeur
            observation = _retour_erreur(valeur, retour)
            if erreurs_consecutives >= budget.max_erreurs_format:
                etape["observation"] = observation
                noter(etape)
                return None, trace, "erreurs de format"
        else:
            erreurs_consecutives = 0
            nom, argument = valeur
            etape["outil"], etape["argument"] = nom, argument
            observation = _executer(nom, argument, outils, budget, deja_faits, etape)
            if etape.get("statut") == "répété":
                refus += 1
                if refus >= budget.max_refus_repetition:
                    etape["observation"] = observation
                    noter(etape)
                    return None, trace, "répétition"
        etape["observation"] = observation
        noter(etape)
        messages.append({"role": "user", "content": f"Observation : {observation}"})
    return None, trace, "limite de pas"


def _executer(nom, argument, outils, budget, deja_faits, etape):
    """Exécute un appel d'outil et renvoie l'observation ; remplit `statut` (et `reprises`,
    `tronquee`) dans l'étape. Statuts : ok, vide, inconnu, argument_invalide, répété, panne."""
    if nom not in outils:
        etape["statut"] = "inconnu"
        return f"Outil inconnu : {nom}. Outils permis : {', '.join(outils)}."
    if not argument.strip() or len(argument) > budget.max_argument:
        etape["statut"] = "argument_invalide"
        return f"Argument refusé : de 1 à {budget.max_argument} caractères attendus."
    cle = (nom, argument.strip())
    if cle in deja_faits:
        etape["statut"] = "répété"
        return "Appel identique déjà effectué ; utilise son résultat ou change d'argument."
    deja_faits[cle] = True
    reprises = 0
    while True:
        try:
            brut = outils[nom](argument)
            break
        except PanneTransitoire as erreur:
            if reprises >= budget.max_reprises:
                etape["statut"], etape["reprises"] = "panne", reprises
                return f"L'outil a échoué : {erreur}"
            reprises += 1
        except Exception as erreur:
            etape["statut"], etape["reprises"] = "panne", reprises
            return f"L'outil a échoué : {erreur}"
    etape["reprises"] = reprises
    if not str(brut).strip():
        etape["statut"] = "vide"
        return "L'outil n'a rien renvoyé."
    observation, tronquee = borner_observation(brut, budget)
    etape["statut"], etape["tronquee"] = "ok", tronquee
    return observation
