"""
09_agents — leçon 05, expérience 1 : où placer la mémoire structurée ? (testable sans modèle)
=============================================================================================

Une seule variable : la POSITION du bloc « Mémoire de la tâche » dans les messages. Le texte de la
mémoire est produit par `contexte_structure` (donc mêmes observations retenues, mêmes omissions,
même budget) ; on ne fait que le déplacer.

    A  position actuelle : dans le message utilisateur, après la demande ;
    B  message système dédié, juste après la consigne ;
    C  à la fin du dernier message utilisateur, donc après les observations (la question reste en tête) ;
    D  comme C, plus un rappel « Question : … » à la toute fin (isole l'effet de la question de celui de la mémoire).

La suite des rôles de A est conservée en C et D. B ajoute un message système. Attention : le gabarit Ollama de
qwen3:8b n'affiche pas les messages « system » dans la conversation, il les réunit dans le bloc système initial
(`ollama show qwen3:8b --template`, vérifié le 29 novembre 2026) : en B, la mémoire arrive donc dans le bloc
système, juste après la consigne. Le gabarit réunit aussi deux messages utilisateur consécutifs.
Budget : B retire 2 caractères (séparateur) ; C n'en change aucun ; D garde exactement la mémoire de A (réserver
la place du rappel faisait omettre une observation de plus en M06) et dépasse donc le budget de
len(RAPPEL) + len(demande) caractères : écart connu, rapporté, jamais caché.
"""

import math

import re

from agents_boucle_etat import executer
from agents_controles import Budget, calculer_borne
from agents_etat import Etat, contexte_structure, taille
from agents_experience_etat import CONSIGNE_M, MARGE_M, _debut, _fin, preparer_memoire
from agents_scenarios_etat import juger, normaliser

COUPURE = "\n\nMémoire de la tâche"
POSITIONS = {"A": "position actuelle", "B": "message système dédié", "C": "fin du dernier message utilisateur",
             "D": "comme C + question rappelée"}
RAPPEL = "\n\nQuestion : "
MAX_PAS_POSITION = 4


def _couper(messages):
    """(avant, memoire) du message utilisateur d'index 1 ; None si la mémoire est absente."""
    contenu = messages[1]["content"]
    i = contenu.find(COUPURE)
    return None if i < 0 else (contenu[:i], contenu[i + 2:])


def contexte_position_a(etat, consigne, budget):
    return contexte_structure(etat, consigne, budget)


def contexte_position_b(etat, consigne, budget):
    messages = contexte_structure(etat, consigne, budget)
    coupe = _couper(messages)
    if coupe is None:
        return messages
    demande, memoire = coupe
    return [messages[0], {"role": "system", "content": memoire}, {"role": "user", "content": demande}] + messages[2:]


def _fin_de_conversation(messages, ajout):
    """Ajoute `ajout` au dernier message utilisateur (même suite de rôles que A) ; sinon dans un nouveau message."""
    if messages[-1]["role"] == "user" and len(messages) > 2:
        return messages[:-1] + [{"role": "user", "content": messages[-1]["content"] + ajout}]
    return messages + [{"role": "user", "content": ajout.lstrip("\n")}]


def contexte_position_c(etat, consigne, budget):
    messages = contexte_structure(etat, consigne, budget)
    coupe = _couper(messages)
    if coupe is None:
        return messages
    demande, memoire = coupe
    return _fin_de_conversation([messages[0], {"role": "user", "content": demande}] + messages[2:], "\n\n" + memoire)


def contexte_position_d(etat, consigne, budget):
    messages = contexte_structure(etat, consigne, budget)       # même mémoire que A : le rappel dépasse le budget
    coupe = _couper(messages)
    if coupe is None:
        return messages
    demande, memoire = coupe
    return _fin_de_conversation([messages[0], {"role": "user", "content": demande}] + messages[2:],
                                "\n\n" + memoire + RAPPEL + etat.demande)


FABRIQUES = {"A": contexte_position_a, "B": contexte_position_b, "C": contexte_position_c, "D": contexte_position_d}
TOUTES = "ABCD"


def _preuve(etat, scenario):
    if not scenario["preuve"]:
        return None
    return next((o for o in etat.observations if scenario["preuve"] in o.contenu), None)


def lancer_position(scenario, position, modele, repetition, trace=None):
    """Un essai M pour une position et une répétition. Métriques séparées (fixées avant la mesure) :
    - conservee : l'observation-preuve figure dans le bloc mémoire du contexte envoyé (non omise) ;
    - presente  : le texte de la preuve figure dans les messages réellement envoyés ;
    - correcte  : `juger` (mêmes critères que la leçon 05) ;
    - citee     : la réponse nomme l'observation-preuve (identifiant ou nom de la fiche source)."""
    essai = f"{scenario['id']}/{position}#{repetition}"
    brut = modele                                  # compteurs de tokens lus sur le vrai modèle, avec ou sans trace
    if trace is not None:
        modele = trace.envelopper(modele, essai)
    fabrique = FABRIQUES[position]
    budget_contexte = len(CONSIGNE_M) + len(scenario["demande"]) + MARGE_M
    etat, vus = Etat(scenario["demande"]), []
    if trace is not None:
        _debut(trace, essai, scenario, etat, f"{position} ({POSITIONS[position]}), répétition {repetition}", budget_contexte)
    utiles = preparer_memoire(etat, scenario)
    for identifiant in utiles:
        etat.marquer_utile(identifiant)

    def appeler(messages):
        vus.append(messages)
        return modele(messages)

    avant = getattr(brut, "tokens_lus", None)
    executer(etat, CONSIGNE_M, {"calculer": calculer_borne}, appeler, budget=Budget(max_pas=MAX_PAS_POSITION),
             budget_contexte=budget_contexte, fabrique=fabrique)
    dernier = vus[-1] if vus else []
    texte = "\n".join(m["content"] for m in dernier)
    obs = _preuve(etat, scenario)
    reponse = str(etat.reponse or "")
    conservee = None if not scenario["preuve"] else obs is not None and re.search(rf"^- {re.escape(obs.identifiant)}\b", texte, re.M) is not None
    presente = normaliser(scenario["preuve"]) in normaliser(texte) if scenario["preuve"] else None
    citee = obs is not None and (re.search(rf"\b{re.escape(obs.identifiant)}\b", reponse) is not None
                                 or normaliser(obs.argument) in normaliser(reponse))
    correcte = etat.statut == "terminee" and juger(scenario["attendus"], scenario["interdits"], etat.reponse)
    enregistrement = {
        "id": scenario["id"], "type": "M", "position": position, "repetition": repetition, "reponse": etat.reponse,
        "arret": etat.raison_arret or etat.statut, "conservee": conservee, "presente": presente, "correcte": correcte,
        "citee": citee, "reussi": correcte, "preuve_visible": presente, "taille_max": max((taille(m) for m in vus), default=0),
        "budget_contexte": budget_contexte, "appels_modele": len(vus), "historique_intact": etat.historique.verifier(),
        "tokens_lus": None if avant is None else brut.tokens_lus - avant,
        "roles": [m["role"] for m in vus[0]] if vus else [],
        "lignes_memoire": sorted(l for m in (vus[0] if vus else []) for l in m["content"].splitlines()
                                 if l.startswith("- O") or l.startswith("(omis")),
        "dernier_message_role": dernier[-1]["role"] if dernier else None,
        "premier_contexte": " ".join(m["content"] for m in vus[0]) if vus else ""}
    if trace is not None:
        erreurs = ([] if correcte else ["réponse fausse, interdite ou absente"]) + (["preuve absente"] if presente is False else [])
        _fin(trace, essai, scenario, etat, enregistrement, vus, budget_contexte, erreurs)
    return enregistrement


def controles_position(essais):
    """Contrôles de validité (ils portent sur le PREMIER contexte, déterministe) : par scénario et répétition,
    A, C et D ont la même suite de rôles, B a la même suite plus un message système en 2e place, et les quatre
    positions contiennent exactement les mêmes lignes de mémoire. Renvoie la liste des écarts."""
    groupes, ecarts = {}, []
    for e in essais:
        groupes.setdefault((e["id"], e["repetition"], bool(e.get("ancrage"))), {})[e["position"]] = e
    for cle, g in groupes.items():
        a = g.get("A")
        if a is None:
            ecarts.append(f"{cle} : essai A manquant")
            continue
        for p, e in g.items():
            attendu = a["roles"][:1] + ["system"] + a["roles"][1:] if p == "B" else a["roles"]
            if e["roles"] != attendu:
                ecarts.append(f"{cle} {p} : rôles {e['roles']} au lieu de {attendu}")
            if e["lignes_memoire"] != a["lignes_memoire"]:
                ecarts.append(f"{cle} {p} : mémoire différente de A")
    return ecarts


def _queue_binomiale(k, n):
    """P(X >= k) pour X ~ Binomiale(n, 1/2) : test des signes exact, unilatéral."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def decider_position(essais, variantes=("B", "C", "D"), alpha=0.05, plafond=12, scenarios_min=2):
    """Règle fixée avant la mesure. `essais` : enregistrements de `lancer_position` (hors ancrage).
    - « contrôle invalide » si `controles_position` signale un écart ;
    - par variante, sur les paires (scénario, répétition) : gains = correcte seulement avec la variante,
      régressions = correcte seulement en A ; test des signes exact unilatéral, seuil alpha / nombre de variantes ;
    - « négatif » si les régressions sont significatives ET dominent dans au moins `scenarios_min` scénarios ;
    - « non discriminant » si A réussit au moins `plafond` fois (rien à gagner) ;
    - « retenu » si les gains sont significatifs ET dominent dans au moins `scenarios_min` scénarios ;
    - sinon « indécis ». Les paires d'un même scénario sont corrélées : les p-valeurs sont indicatives."""
    essais = [e for e in essais if not e.get("ancrage")]
    par = {(e["position"], e["id"], e["repetition"]): e for e in essais}
    cles = sorted({(i, r) for (_, i, r) in par})
    resume = {"ecarts_controle": controles_position(essais), "paires": len(cles),
              "correctes": {p: sum(par[(p, i, r)]["correcte"] for i, r in cles) for p in ("A", *variantes)}}
    if resume["ecarts_controle"]:
        resume["verdict"] = {v: "contrôle invalide" for v in variantes}
        return resume
    seuil = alpha / len(variantes)
    verdict = {}
    for v in variantes:
        gains = [(i, r) for i, r in cles if par[(v, i, r)]["correcte"] and not par[("A", i, r)]["correcte"]]
        pertes = [(i, r) for i, r in cles if not par[(v, i, r)]["correcte"] and par[("A", i, r)]["correcte"]]
        n = len(gains) + len(pertes)
        p_gain, p_perte = _queue_binomiale(len(gains), n), _queue_binomiale(len(pertes), n)
        ids = sorted({i for i, _ in cles})
        net = {i: sum(1 for g in gains if g[0] == i) - sum(1 for x in pertes if x[0] == i) for i in ids}
        scen_gain, scen_perte = sum(1 for x in net.values() if x > 0), sum(1 for x in net.values() if x < 0)
        if p_perte < seuil and scen_perte >= scenarios_min:
            nom = "négatif"
        elif resume["correctes"]["A"] >= plafond:
            nom = "non discriminant"
        elif p_gain < seuil and scen_gain >= scenarios_min:
            nom = "retenu"
        else:
            nom = "indécis"
        verdict[v] = {"gains": len(gains), "regressions": len(pertes), "p_gain": round(p_gain, 4),
                      "p_perte": round(p_perte, 4), "scenarios_en_gain": scen_gain, "verdict": nom}
    resume["verdict"] = verdict
    return resume


def comparer_positions(evenements, scenario, repetition):
    """Côte à côte, pour un scénario et une répétition : les trois contextes envoyés au dernier appel."""
    lignes = [f"=== {scenario}, répétition {repetition} : A / B / C / D ==="]
    for p in TOUTES:
        essai = f"{scenario}/{p}#{repetition}"
        ev = {}
        for e in evenements:
            if e["essai"] == essai and e["etape"] in ("contexte", "presence", "evaluation"):
                ev[e["etape"]] = e
        if not ev:
            lignes.append(f"--- {p} : non tracé ---")
            continue
        pre, evl = ev.get("presence", {}), ev.get("evaluation", {})
        lignes += [f"--- {p} ({POSITIONS[p]}) : {ev['contexte']['taille']} caractères ---",
                   f"  présents : {pre.get('presents')} ; absents : {pre.get('absents')}",
                   f"  réponse : {evl.get('reponse')!r} -> correcte={evl.get('reussi')}"]
        for m in ev["contexte"]["messages"]:
            lignes.append(f"  <{m['role']}> " + m["content"].replace("\n", "\n      "))
    return "\n".join(lignes)
