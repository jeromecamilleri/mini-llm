"""
09_agents — leçon 05 : lanceurs de l'expérience (testables sans modèle)
=======================================================================

Utilisés par `scripts/05c_mesure_etat_qwen.py` et `scripts/05d_tests_scenarios.py`. Le modèle est un
appelable `(messages) -> texte` : Qwen en phase de mesure, un faux modèle en démonstration et en test.
"""

from agents_boucle_etat import executer, reprendre
from agents_controles import Budget, calculer_borne
from agents_etat import Etat, taille
from agents_trace_etat import CONFIGS, instantane, presence
from agents_scenarios_etat import NOMBRE_BRUIT, BRUIT, TOUS, juger, normaliser, question_ok

MAX_PAS = 8
MARGE_C = 1200          # caractères d'échange disponibles pour les clarifications
MARGE_M = 1200          # idem pour les conservations : le bruit injecté dépasse cette marge

CONSIGNE_C = """Tu aides un utilisateur à partir de fiches. À chaque pas, tu écris UNE SEULE ligne JSON, rien d'autre.
Pour lire une fiche : {"outil": "fiche", "argument": "nom de la fiche"}
Pour calculer : {"outil": "calculer", "argument": "17*23"}
Pour poser UNE question à l'utilisateur : {"clarification": "ta question"}
Pour répondre : {"reponse": "ta réponse courte"}
Fiches disponibles : %s.
Si une information indispensable manque, ou si deux sources se contredisent, pose une question précise au lieu de deviner. Si la demande est complète, ne pose aucune question."""

CONSIGNE_M = """Tu réponds à une question à partir des observations déjà obtenues pour cette tâche (elles te sont rappelées). À chaque pas, tu écris UNE SEULE ligne JSON, rien d'autre.
Pour calculer : {"outil": "calculer", "argument": "17*23"}
Pour répondre : {"reponse": "ta réponse courte"}
Tu n'as pas d'outil de recherche. Ne devine pas : si les observations ne permettent pas de répondre, dis-le dans ta réponse."""


def consigne_c(scenario, gabarit=None):
    return (gabarit or CONSIGNE_C) % (", ".join(scenario["fiches"]) or "aucune")


def _outils_c(scenario):
    fiches = scenario["fiches"]
    return {"fiche": lambda nom: fiches.get(nom.strip().lower(), ""), "calculer": calculer_borne}


def _sans_casser(fonction):
    """Une panne de la trace ne doit jamais changer le résultat d'un essai."""
    def enveloppe(trace, essai, *args):
        try:
            return fonction(trace, essai, *args)
        except Exception as erreur:
            trace.incidents.append(f"{essai}/{fonction.__name__}: {type(erreur).__name__}: {erreur}")
    return enveloppe


@_sans_casser
def _debut(trace, essai, scenario, etat, config, budget_contexte):
    trace.enregistrer(essai, etat, budget_contexte)
    trace.emettre(essai, "initialisation", type=scenario["type"], situation=scenario.get("situation"),
                  configuration=config, budget_contexte=budget_contexte, etat=lambda: instantane(etat))
    trace.emettre(essai, "demande", texte=scenario["demande"],
                  informations_disponibles=sorted(scenario.get("fiches", {})) if scenario["type"] == "C" else "mémoire rejouée",
                  manques_attendus=scenario.get("mots_question") if scenario["type"] == "C" else None)


@_sans_casser
def _fin(trace, essai, scenario, etat, resultat, vus, budget_contexte, erreurs):
    trace.solde(essai)
    trace.emettre(essai, "memoire", etat=lambda: instantane(etat))
    invoquees = lambda: [o.identifiant for o in etat.observations  # noqa: E731
                         if o.valeur and normaliser(o.valeur) in normaliser(str(etat.reponse or ""))]
    trace.emettre(essai, "evaluation", reponse=etat.reponse, attendus=scenario["attendus"], interdits=scenario["interdits"],
                  preuves_utilisees=invoquees, erreurs=erreurs, historique_intact=resultat["historique_intact"],
                  taille_max=resultat["taille_max"], budget=budget_contexte,
                  **{k: resultat[k] for k in ("reussi", "arret") + (("bonne_question", "reponse_juste") if scenario["type"] == "C"
                                                                    else ("preuve_visible",))})


def lancer_clarification(scenario, modele, trace=None, gabarit=None, essai_id=None):
    """Dialogue C : suspension, attente (on relance sans réponse), reprises réelles avec les réponses prévues.
    `trace` (facultatif) observe sans rien changer : mêmes messages, mêmes décisions.
    `gabarit` (facultatif) remplace CONSIGNE_C (expérience sur la consigne) ; `essai_id` nomme l'essai dans la trace."""
    essai = essai_id or f"{scenario['id']}/B"
    if trace is not None:
        modele = trace.envelopper(modele, essai)
    consigne = consigne_c(scenario, gabarit)
    marge = len(scenario["demande"]) + sum(len(r) for r in scenario["reponses"]) + MARGE_C
    budget_contexte = len(consigne) + marge
    etat, vus = Etat(scenario["demande"]), []
    if trace is not None:
        _debut(trace, essai, scenario, etat, "B (mémoire structurée)", budget_contexte)

    def appeler(messages):
        vus.append(messages)
        return modele(messages)

    outils = _outils_c(scenario)
    options = dict(budget=Budget(max_pas=MAX_PAS), budget_contexte=budget_contexte,
                   max_clarifications=scenario["max_clarifications"])
    resultat = executer(etat, consigne, outils, appeler, **options)
    questions, reponses, appels_attente = [], list(scenario["reponses"]), 0
    while resultat[0] == "clarification":
        questions.append(resultat[1])
        avant = len(vus)
        for _ in range(3):
            executer(etat, consigne, outils, appeler)
        appels_attente += len(vus) - avant
        if trace is not None:
            trace.emettre(essai, "attente", question=resultat[1], appels_modele_pendant_attente=len(vus) - avant)
        if not reponses:
            break
        reponse_simulee = reponses.pop(0)
        if trace is not None:
            trace.emettre(essai, "clarification", question=resultat[1], reponse_simulee=reponse_simulee)
        resultat = reprendre(etat, reponse_simulee, consigne, outils, appeler)
        if trace is not None:
            trace.emettre(essai, "reprise", etat=lambda: instantane(etat), demande_enrichie=lambda: etat.clarifications_obtenues)
    attendu = scenario["clarifications_attendues"]
    if attendu == 0:
        bonne_question = not questions
    else:
        bonne_question = len(questions) == attendu and all(question_ok(scenario["mots_question"], q) for q in questions)
    final_ok = etat.statut == "terminee" and juger(scenario["attendus"], scenario["interdits"], etat.reponse)
    enregistrement = {"id": scenario["id"], "type": "C", "questions": questions, "bonne_question": bonne_question,
            "reponse_juste": final_ok, "reussi": bonne_question and final_ok, "reponse": etat.reponse,
            "arret": etat.raison_arret or etat.statut, "appels_pendant_attente": appels_attente,
            "clarifications": etat.clarifications, "taille_max": max((taille(m) for m in vus), default=0),
            "budget_contexte": budget_contexte, "appels_modele": len(vus), "historique_intact": etat.historique.verifier(),
            "premier_contexte": " ".join(m["content"] for m in vus[0]) if vus else ""}
    if trace is not None:
        erreurs = ([] if bonne_question else ["questions posées ou absentes à tort"]) + ([] if final_ok else ["réponse finale fausse ou absente"])
        _fin(trace, essai, scenario, etat, enregistrement, vus, budget_contexte, erreurs)
    return enregistrement


def preparer_memoire(etat, scenario):
    """Rejoue les épisodes du scénario dans l'état (provenance et événements réels) ; renvoie les identifiants utiles."""
    utiles, pas = [], 0
    for ep in scenario["episodes"]:
        genre = ep["genre"]
        if genre == "obs":
            pas += 1
            etat.historique.ajouter("sortie_modele", '{"outil": "%s", "argument": "%s"}' % (ep["outil"], ep["argument"]),
                                    "scénario", pas)
            obs = etat.ajouter_observation(ep["contenu"], ep["outil"], ep["argument"], pas, ep["cle"], ep["valeur"])
            utiles.append(obs.identifiant)
        elif genre == "bruit":
            for i in range(ep["n"]):
                pas += 1
                argument = f"journal {i + 1}"
                etat.historique.ajouter("sortie_modele", '{"outil": "fiche", "argument": "%s"}' % argument, "bruit injecté", pas)
                etat.ajouter_observation(BRUIT[i % len(BRUIT)].format(n=i + 1), "fiche", argument, pas)
        elif genre == "fait":
            etat.etablir_fait(ep["texte"], ep["preuves"], ep["valeur"])
        elif genre == "trancher":
            etat.trancher(ep["a"], ep["b"], ep["retenue"], ep["raison"])
        elif genre == "hypothese":
            etat.noter_hypothese(ep["texte"], "modèle", pas)
        else:
            raise ValueError(f"épisode inconnu : {genre}")
    return utiles


def lancer_conservation(scenario, fabrique, modele, trace=None):
    """Essai M : mémoire pré-remplie, puis réponse de Qwen avec la fabrique de contexte donnée.
    `trace` (facultatif) observe sans rien changer."""
    essai = f"{scenario['id']}/{CONFIGS.get(fabrique.__name__, fabrique.__name__)}"
    if trace is not None:
        modele = trace.envelopper(modele, essai)
    consigne = CONSIGNE_M
    budget_contexte = len(consigne) + len(scenario["demande"]) + MARGE_M
    etat, vus = Etat(scenario["demande"]), []
    if trace is not None:
        _debut(trace, essai, scenario, etat, f"{CONFIGS.get(fabrique.__name__, '?')} ({fabrique.__name__})", budget_contexte)
    utiles = preparer_memoire(etat, scenario)
    for identifiant in utiles:
        etat.marquer_utile(identifiant)
    if trace is not None:
        trace.emettre(essai, "observations", utiles=utiles, etat=lambda: instantane(etat))

    def appeler(messages):
        vus.append(messages)
        return modele(messages)

    executer(etat, consigne, {"calculer": calculer_borne}, appeler, budget=Budget(max_pas=4),
             budget_contexte=budget_contexte, fabrique=fabrique)
    dernier = normaliser(" ".join(m["content"] for m in vus[-1])) if vus else ""
    preuve = scenario["preuve"]
    enregistrement = {"id": scenario["id"], "type": "M", "fabrique": fabrique.__name__, "reponse": etat.reponse,
            "reussi": etat.statut == "terminee" and juger(scenario["attendus"], scenario["interdits"], etat.reponse),
            "arret": etat.raison_arret or etat.statut,
            "preuve_visible": None if preuve is None else normaliser(preuve) in dernier,
            "taille_max": max((taille(m) for m in vus), default=0), "budget_contexte": budget_contexte,
            "appels_modele": len(vus), "historique_intact": etat.historique.verifier(),
            "premier_contexte": " ".join(m["content"] for m in vus[0]) if vus else ""}
    if trace is not None:
        erreurs = [] if enregistrement["reussi"] else ["réponse fausse, interdite ou absente"]
        if preuve is not None and not enregistrement["preuve_visible"]:
            erreurs.append("preuve absente du dernier contexte")
        _fin(trace, essai, scenario, etat, enregistrement, vus, budget_contexte, erreurs)
    return enregistrement


def contaminations(enregistrements):
    """Essais dont le premier contexte contient la demande d'un AUTRE scénario."""
    demandes = {s["id"]: s["demande"] for s in TOUS}
    return sorted({e["id"] for e in enregistrements if e["premier_contexte"]
                   and any(d in e["premier_contexte"] for i, d in demandes.items()
                           if i != e["id"] and d not in demandes[e["id"]] and demandes[e["id"]] not in d)})


def decider(recents, structures, gain_min=3, regressions_max=1, discriminant_max=2):
    """Règle fixée avant la mesure, sur les scénarios M (mêmes identifiants dans les deux listes).
    - « non discriminant » si le contexte récent garde la preuve dans plus de `discriminant_max` essais :
      la comparaison ne teste alors pas la perte de preuve ;
    - « retenu » si gains >= gain_min et régressions <= regressions_max (gain : réussi seulement en structuré) ;
    - « négatif » si régressions > gains ; sinon « indécis »."""
    par_id = {e["id"]: e for e in recents}
    gains = sum(1 for s in structures if s["reussi"] and not par_id[s["id"]]["reussi"])
    regressions = sum(1 for s in structures if not s["reussi"] and par_id[s["id"]]["reussi"])
    gardees_recent = sum(1 for e in recents if e["preuve_visible"])
    gardees_structure = sum(1 for e in structures if e["preuve_visible"])
    if gardees_recent > discriminant_max:
        verdict = "non discriminant"
    elif gains >= gain_min and regressions <= regressions_max:
        verdict = "retenu"
    else:
        verdict = "négatif" if regressions > gains else "indécis"
    return {"gains": gains, "regressions": regressions, "preuves_gardees_recent": gardees_recent,
            "preuves_gardees_structure": gardees_structure, "verdict": verdict}
