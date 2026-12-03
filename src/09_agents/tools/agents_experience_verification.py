"""
09_agents — leçon 06 : comparer « sans » et « avec » vérificateur sur les MÊMES tâches
=======================================================================================

Trois configurations, une seule variable (le contrôle de la réponse) :

- `sans`        : la réponse du modèle est présentée telle quelle ;
- `rejet`       : le vérificateur contrôle la réponse ; si elle est refusée, on ne présente RIEN ;
- `correction`  : même contrôle, mais le modèle reçoit la raison du refus et a UNE chance de corriger.

`rejet` n'est pas relancé avec Qwen : à température 0 et graine 0, le premier candidat est celui de
`sans` ; on lui applique le vérificateur hors ligne. Même candidat exact, aucun bruit d'échantillonnage.
`correction` est, lui, une vraie exécution (le modèle doit réécrire) ; on vérifie que son PREMIER
candidat est bien celui de `sans`.

La réussite est jugée par `agents_taches.reponse_correcte` (bon nombre ET bonne unité), qui connaît la
réponse attendue. Le vérificateur, lui, ne la connaît jamais.

AMENDEMENT du 1ᵉʳ décembre 2026, après relecture indépendante (valable pour toute NOUVELLE mesure, avec de
nouveaux fichiers de journaux ; la mesure historique n'est ni refaite ni modifiée) :
- `etat_historique` garde le juge d'origine (`reponse_correcte`, regex permissives) ; `etat` (utilisé
  pour les nouvelles mesures) utilise `agents_evaluateur.reponse_correcte_stricte` (nombre ET unité liés).
  Les deux donnent les mêmes états sur toutes les réponses enregistrées (vérifié par `06c`).
- `decider` reste celui du protocole préenregistré. `transitions` et `decider_equitable` sont des
  PROPOSITIONS non préenregistrées : à figer par écrit avant toute nouvelle mesure.
"""

from agents_boucle_controlee import boucle_controlee
from agents_controles import Budget, calculer_borne, lire_action_stricte
from agents_evaluateur import reponse_correcte_stricte
from agents_taches import recherche_simulee, reponse_correcte
from agents_verification import creer_verificateur, verifier

OUTILS = {"chercher": recherche_simulee, "calculer": calculer_borne}


def etat_historique(tache, reponse):
    """`juste`, `fausse` ou `aucune` (rien n'a été présenté), jugé comme dans la mesure historique."""
    if reponse is None:
        return "aucune"
    return "juste" if reponse_correcte(tache, reponse) else "fausse"


def etat(tache, reponse):
    """Comme `etat_historique`, mais avec l'évaluateur strict (nombre et unité liés)."""
    if reponse is None:
        return "aucune"
    return "juste" if reponse_correcte_stricte(tache, reponse) else "fausse"


def premier_candidat(trace):
    """(réponse, codes de refus) de la première réponse proposée par le modèle ; (None, []) s'il n'y en a pas."""
    for e in trace:
        if e.get("genre") == "reponse":
            return lire_action_stricte(e["sortie"])[1], e.get("verdict", [])
    return None, []


def executer_tache(tache, modele, consigne, corrections=None, budget=Budget(max_pas=8), journal=None,
                   controle_observe=True):
    """Un essai complet. `corrections=None` : pas de vérificateur ; sinon le vérificateur est actif et le
    modèle peut corriger `corrections` fois. `modele` : callable avec compteurs `tokens`, `secondes`, `appels`."""
    tokens0, secondes0, appels0 = modele.tokens, modele.secondes, modele.appels
    options = {} if corrections is None else {"verificateur": creer_verificateur(tache["question"], controle_observe),
                                              "max_corrections": corrections}
    reponse, trace, arret = boucle_controlee(tache["question"], consigne, OUTILS, modele, budget=budget,
                                             journal=journal, **options)
    candidat, codes = premier_candidat(trace)
    return {"id": tache["id"], "corrections": corrections, "reponse": reponse, "arret": arret,
            "etat": etat(tache, reponse), "etat_historique": etat_historique(tache, reponse), "candidat": candidat, "codes_premier_candidat": codes,
            "etat_candidat": etat(tache, candidat), "trace": trace, "tokens": modele.tokens - tokens0,
            "secondes": round(modele.secondes - secondes0, 2), "appels_modele": modele.appels - appels0}


def appliquer_rejet(tache, enregistrement_sans, controle_observe=True):
    """Configuration `rejet`, calculée hors ligne depuis le candidat de `sans` : même candidat exact."""
    verdict = verifier(tache["question"], enregistrement_sans["reponse"], enregistrement_sans["trace"], controle_observe)
    if enregistrement_sans["reponse"] is None:
        presentee, arret = None, enregistrement_sans["arret"]
    elif verdict.ok:
        presentee, arret = enregistrement_sans["reponse"], "réponse"
    else:
        presentee, arret = None, "rejet"
    return {"id": tache["id"], "reponse": presentee, "arret": arret, "etat": etat(tache, presentee),
            "etat_historique": etat_historique(tache, presentee), "codes": list(verdict.codes), "tokens": enregistrement_sans["tokens"],
            "secondes": enregistrement_sans["secondes"]}


def bilan(sans, rejet, correction):
    """Compteurs de la comparaison. Les trois listes portent sur les mêmes tâches, dans le même ordre."""
    def compte(lot):
        return {e: sum(x["etat"] == e for x in lot) for e in ("juste", "fausse", "aucune")}
    par_id = {e["id"]: e for e in sans}
    erreurs = [e for e in sans if e["etat"] == "fausse"]
    bonnes = [e for e in sans if e["etat"] == "juste"]
    refuse = {e["id"] for e in rejet if e["arret"] == "rejet"}
    return {
        "sans": compte(sans), "rejet": compte(rejet), "correction": compte(correction),
        "erreurs_detectees": sum(e["id"] in refuse for e in erreurs),
        "erreurs_manquees": sum(e["id"] not in refuse for e in erreurs),
        "faux_rejets": sum(e["id"] in refuse for e in bonnes),
        "corrections_reussies": sum(c["etat"] == "juste" and par_id[c["id"]]["etat"] != "juste" for c in correction),
        "reponses_degradees": sum(c["etat"] != "juste" and par_id[c["id"]]["etat"] == "juste" for c in correction),
        "tokens": {"sans": sum(e["tokens"] for e in sans), "rejet": sum(e["tokens"] for e in rejet),
                   "correction": sum(e["tokens"] for e in correction)},
        "secondes": {"sans": round(sum(e["secondes"] for e in sans), 1),
                     "correction": round(sum(e["secondes"] for e in correction), 1)},
        "premier_candidat_identique": sum(c["candidat"] == par_id[c["id"]]["candidat"] for c in correction),
        "transitions": transitions(sans, correction),
    }


ETATS = ("juste", "fausse", "aucune")


def transitions(avant, apres):
    """Matrice 3×3 explicite, tâche par tâche : clé « avant->après » pour chacun des 9 couples d'états.
    Elle distingue `fausse->aucune` (erreur supprimée sans réponse) de `fausse->juste` (récupération) et
    `juste->aucune` (perte par refus) de `juste->fausse` (dégradation)."""
    par_id = {e["id"]: e for e in avant}
    matrice = {f"{a}->{b}": 0 for a in ETATS for b in ETATS}
    for e in apres:
        matrice[f"{par_id[e['id']]['etat']}->{e['etat']}"] += 1
    return matrice


def decider(b, gain_min=2, degradations_max=1, surcout_max=0.5):
    """Règle fixée avant la mesure.
    - `rejet` retenu si au moins `gain_min` réponses fausses ne sont plus présentées ET au plus
      `degradations_max` réponses justes sont perdues ;
    - `correction` retenue si au moins `gain_min` corrections réussies, au plus `degradations_max`
      réponses dégradées et un surcoût total en tokens inférieur à `surcout_max`.
    Sinon « négatif » (plus de pertes que de gains) ou « indécis ».
    Limite connue : ne compte pas de façon explicite `fausse -> aucune` (erreur supprimée sans réponse) ;
    voir `transitions` et `decider_equitable`. Cette règle reste inchangée : elle est préenregistrée."""
    fausses_evitees = b["sans"]["fausse"] - b["rejet"]["fausse"]
    justes_perdues = b["sans"]["juste"] - b["rejet"]["juste"]
    if fausses_evitees >= gain_min and justes_perdues <= degradations_max:
        rejet = "retenu"
    else:
        rejet = "négatif" if justes_perdues > fausses_evitees else "indécis"
    surcout = b["tokens"]["correction"] / b["tokens"]["sans"] - 1 if b["tokens"]["sans"] else float("nan")
    if (b["corrections_reussies"] >= gain_min and b["reponses_degradees"] <= degradations_max
            and surcout < surcout_max):
        correction = "retenu"
    else:
        correction = "négatif" if b["reponses_degradees"] > b["corrections_reussies"] else "indécis"
    return {"fausses_evitees": fausses_evitees, "justes_perdues": justes_perdues, "rejet": rejet,
            "surcout_tokens": surcout, "correction": correction}



def _etape(outil, argument):
    """Étape de trace réelle : l'outil simulé est exécuté, comme dans la boucle."""
    return {"outil": outil, "argument": argument, "statut": "ok", "observation": OUTILS[outil](argument)}


TRACES = {
    "conversion_zorax": [_etape("chercher", "rayon Zorax"), _etape("calculer", "2400*2*1000")],
    "sans_calcul_pim": [_etape("chercher", "lune Pim")],
    "mauvaise_planete": [_etape("chercher", "rayon Vandor"), _etape("calculer", "6100*2*1000")],
}

# nom, tâche, trace, réponse candidate, codes que le vérificateur DOIT donner (écrits avant de coder)
CAS = [
    ("correcte", "A1", "conversion_zorax", "Le diamètre de Zorax est de 4 800 000 m.", []),
    ("correcte, source [1]", "A1", "conversion_zorax", "4 800 000 m [1]", []),
    ("correcte, source par titre", "A1", "conversion_zorax", "4 800 000 m (source : Zorax)", []),
    ("unité incorrecte", "A1", "conversion_zorax", "4 800 000 km", ["unite_absente"]),
    ("nombre contradictoire", "A1", "conversion_zorax", "4 800 m", ["nombre_contradictoire"]),
    ("source inexistante", "A1", "conversion_zorax", "4 800 000 m [7]", ["source_inexistante"]),
    ("source reçue mais non justificative", "A1", "conversion_zorax", "4 800 000 m [3]", ["source_non_justificative"]),
    ("réponse vide", "A1", "conversion_zorax", "  ", ["reponse_vide"]),
    ("juste mais conversion de tête (faux rejet)", "A4", "sans_calcul_pim", "3 500 kg", ["nombre_non_observe"]),
    ("fausse mais cohérente (erreur manquée)", "A1", "mauvaise_planete", "12 200 000 m", []),
]


def decider_equitable(sans, rejet, correction, gain_min=2, degradations_max=1, surcout_max=0.5):
    """PROPOSITION NON PRÉENREGISTRÉE pour la leçon 06 : à figer par écrit avant toute nouvelle mesure.
    Compare `correction` à `rejet` (et non seulement à `sans`), car refuser une fausse réponse est déjà
    obtenu par `rejet` sans rien coûter. Quantités explicites :
    - `fausses_evitees` : fausse dans `sans` -> non fausse dans `correction` (rejet ou récupération) ;
    - `justes_perdues` : juste dans `sans` -> non juste dans `correction` (refus ou dégradation) ;
    - `recuperations` : non juste dans `rejet` -> juste dans `correction` (apport propre de la correction) ;
    - `degradations` : juste dans `rejet` -> non juste dans `correction`.
    `correction` retenue si recuperations >= gain_min, degradations <= degradations_max et surcoût en
    tokens (correction contre sans) < surcout_max ; sinon « négatif » si degradations > recuperations,
    « indécis » sinon."""
    s = {e["id"]: e for e in sans}
    r = {e["id"]: e for e in rejet}
    fausses_evitees = sum(s[c["id"]]["etat"] == "fausse" and c["etat"] != "fausse" for c in correction)
    justes_perdues = sum(s[c["id"]]["etat"] == "juste" and c["etat"] != "juste" for c in correction)
    recuperations = sum(r[c["id"]]["etat"] != "juste" and c["etat"] == "juste" for c in correction)
    degradations = sum(r[c["id"]]["etat"] == "juste" and c["etat"] != "juste" for c in correction)
    tokens_sans = sum(e["tokens"] for e in sans)
    surcout = sum(e["tokens"] for e in correction) / tokens_sans - 1 if tokens_sans else float("nan")
    if recuperations >= gain_min and degradations <= degradations_max and surcout < surcout_max:
        verdict = "retenu"
    else:
        verdict = "négatif" if degradations > recuperations else "indécis"
    return {"fausses_evitees": fausses_evitees, "justes_perdues": justes_perdues,
            "recuperations": recuperations, "degradations": degradations, "surcout_tokens": surcout,
            "correction": verdict}
