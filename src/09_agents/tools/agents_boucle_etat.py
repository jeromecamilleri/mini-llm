"""
09_agents — leçon 05 : la boucle à état, avec clarification (suspension et reprise)
====================================================================================

Même discipline que `agents_boucle_controlee` (lecture stricte, budgets, motifs d'arrêt stables), mais
la conversation n'est plus une liste qui grossit : à chaque pas, le contexte est FABRIQUÉ depuis
l'état (`contexte_structure` ou `contexte_recent`) avec un budget en caractères.

Nouvelle action : {"clarification": "question posée à l'utilisateur"}. La boucle SUSPEND alors la
tâche : statut `en_attente_clarification`, retour immédiat, et plus aucun appel au modèle tant que
l'utilisateur n'a pas répondu. `reprendre` enregistre la vraie réponse dans l'historique puis repart
du MÊME état (même historique, mêmes observations, même budget de pas).

Résultats de `executer` et `reprendre` : ("reponse", texte), ("clarification", question) ou
("arret", raison). Une seule clarification par tâche par défaut : la suivante est refusée avec un
message au modèle, pour qu'il ne puisse pas poser des questions indéfiniment.
"""

import json
import time

from agents_boucle_controlee import _executer
from agents_controles import EXPLICATIONS, Budget, lire_action_stricte
from agents_etat import BudgetInsuffisant, contexte_structure


def lire_action_etat(texte):
    """Lecture stricte, plus l'action {"clarification": "..."}. Renvoie (genre, valeur)."""
    try:
        objet = json.loads(texte.strip())
    except json.JSONDecodeError:
        return lire_action_stricte(texte)
    if isinstance(objet, dict) and set(objet) == {"clarification"}:
        question = objet["clarification"]
        if isinstance(question, str) and question.strip():
            return "clarification", question.strip()
        return "erreur", "mauvais_type"
    return lire_action_stricte(texte)


def _arreter(etat, raison):
    etat.raison_arret = raison
    etat.historique.ajouter("arret", raison, "programme", etat.pas)
    etat.changer_statut("arretee", etat.pas)
    return "arret", raison


def _configurer(etat, budget, budget_contexte, fabrique, extracteur, utile, max_clarifications, horloge):
    """Les réglages sont fixés au premier appel et attachés à l'état : la reprise ne peut pas les changer."""
    voulu = {"budget": budget, "budget_contexte": budget_contexte, "fabrique": fabrique, "extracteur": extracteur,
             "utile": utile, "max_clarifications": max_clarifications, "horloge": horloge}
    if etat.config is None:
        defauts = {"budget": Budget(), "budget_contexte": 6000, "fabrique": contexte_structure,
                   "max_clarifications": 1, "horloge": time.monotonic}
        etat.config = {nom: (defauts.get(nom) if valeur is None else valeur) for nom, valeur in voulu.items()}
    else:
        for nom, valeur in voulu.items():
            if valeur is not None and valeur != etat.config[nom]:
                raise ValueError(f"réglage « {nom} » déjà fixé pour cette tâche : il ne change pas à la reprise")
    return etat.config


def executer(etat, consigne, outils, appeler, budget=None, budget_contexte=None, fabrique=None,
             extracteur=None, utile=None, max_clarifications=None, horloge=None):
    """Fait avancer la tâche jusqu'à une réponse, une clarification ou un arrêt.
    `extracteur(nom, argument, observation) -> (cle, valeur)` sert à détecter les contradictions ;
    `utile(nom, argument, observation) -> bool` marque une observation à garder en priorité.
    Défauts : Budget(), 6000 caractères, `contexte_structure`, 1 clarification, `time.monotonic`.
    Le temps d'attente d'une clarification n'est pas compté dans `max_secondes`."""
    c = _configurer(etat, budget, budget_contexte, fabrique, extracteur, utile, max_clarifications, horloge)
    if etat.statut == "en_attente_clarification":
        return "clarification", etat.question_en_attente          # attente : AUCUN appel au modèle
    if etat.statut == "terminee":
        return "reponse", etat.reponse
    if etat.statut == "arretee":
        return "arret", etat.raison_arret
    debut = c["horloge"]()
    try:
        return _boucle(etat, consigne, outils, appeler, c, debut)
    finally:
        etat.secondes += c["horloge"]() - debut


def _boucle(etat, consigne, outils, appeler, c, debut):
    budget = c["budget"]
    while etat.pas < budget.max_pas:
        if etat.secondes + (c["horloge"]() - debut) > budget.max_secondes:
            return _arreter(etat, "échéance")
        etat.pas += 1
        pas = etat.pas
        try:
            messages = c["fabrique"](etat, consigne, c["budget_contexte"])
        except BudgetInsuffisant as erreur:
            etat.historique.ajouter("retour_outil", f"budget de contexte : {erreur}", "programme", pas)
            return _arreter(etat, "budget de contexte")
        try:
            sortie = appeler(messages)
        except Exception as erreur:
            etat.historique.ajouter("retour_outil", f"panne du modèle : {erreur}", "programme", pas)
            return _arreter(etat, "panne du modèle")
        genre, valeur = lire_action_etat(sortie)
        if genre == "reponse":
            etat.historique.ajouter("sortie_modele", sortie, "modèle", pas)
            etat.terminer(valeur, pas)
            return "reponse", valeur
        if genre == "clarification":
            if etat.clarifications >= c["max_clarifications"] or pas >= budget.max_pas:
                etat.historique.ajouter("sortie_modele", sortie, "modèle", pas)
                etat.historique.ajouter("retour_outil", "Une clarification a déjà été demandée ou n'est plus possible : "
                                        "réponds ou utilise un outil.", "programme", pas)
                etat.refus_repetition += 1
                if etat.refus_repetition >= budget.max_refus_repetition:
                    return _arreter(etat, "répétition")
                continue
            etat.clarifications += 1
            etat.question_en_attente = valeur
            etat.historique.ajouter("clarification_demandee", sortie, "modèle", pas)
            etat.changer_statut("en_attente_clarification", pas)
            return "clarification", valeur
        etat.historique.ajouter("sortie_modele", sortie, "modèle", pas)
        if genre == "erreur":
            etat.erreurs_format += 1
            etat.historique.ajouter("retour_outil", EXPLICATIONS[valeur], "programme", pas)
            if etat.erreurs_format >= budget.max_erreurs_format:
                return _arreter(etat, "erreurs de format")
            continue
        etat.erreurs_format = 0
        nom, argument = valeur
        etape = {}
        observation = _executer(nom, argument, outils, budget, etat.deja_faits, etape)
        if etape.get("statut") == "ok":
            cle, valeur_lue = "", ""
            if c["extracteur"]:
                try:
                    cle, valeur_lue = c["extracteur"](nom, argument, observation)
                except Exception as erreur:
                    etat.historique.ajouter("retour_outil", f"extracteur en échec : {erreur}", "programme", pas)
            obs = etat.ajouter_observation(observation, nom, argument, pas, cle, valeur_lue)
            if c["utile"] and c["utile"](nom, argument, observation):
                etat.marquer_utile(obs.identifiant)
        else:
            etat.historique.ajouter("retour_outil", observation, f"outil:{nom}", pas)
        if etape.get("statut") == "répété":
            etat.refus_repetition += 1
            if etat.refus_repetition >= budget.max_refus_repetition:
                return _arreter(etat, "répétition")
    return _arreter(etat, "limite de pas")


def reprendre(etat, reponse_utilisateur, consigne, outils, appeler, **options):
    """Reprise RÉELLE : enregistre la réponse de l'utilisateur puis relance la boucle sur le même état,
    avec les réglages fixés au premier appel (changer un réglage est refusé)."""
    if etat.statut != "en_attente_clarification":
        raise ValueError(f"rien à reprendre : statut {etat.statut}")
    if not reponse_utilisateur.strip():
        raise ValueError("réponse de clarification vide")
    etat.noter_clarification(etat.question_en_attente, reponse_utilisateur.strip(), etat.pas)
    etat.question_en_attente = None
    etat.changer_statut("en_cours", etat.pas)
    return executer(etat, consigne, outils, appeler, **options)
