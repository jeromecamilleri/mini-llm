"""
valider_dossier — interface humaine minimale : présenter une fiche, décider, autoriser. EXPÉRIMENTAL
====================================================================================================

Le modèle n'appelle jamais ce module : il est utilisé par du code humain (terminal ou script). `entree` et `sortie`
sont injectables, ce qui permet de tester sans clavier ni écran.

- `presenter` affiche la fiche et des AVERTISSEMENTS : valeurs de la demande retrouvées dans la fiche et leur
  emplacement (détecteur hors ligne `detecteur_valeurs`). C'est de l'information pour l'humain, jamais un rejet ni
  une réécriture. Limites du détecteur : voir `detecteur_mesure_horsligne.md` (mots simples en minuscules non détectés).
- `revue_interactive` demande UNE décision parmi accepter, refuser, modifier, différer ; toute autre saisie est
  refusée ; la fin de la saisie (EOF) ne décide rien.
- `autoriser` exige une phrase exacte contenant le nom et l'empreinte de la fiche : on autorise CE qui a été lu.
  Accepter une fiche ne suffit jamais à rendre la capacité disponible.
- Une décision « modifier » enregistre la note ; la fiche révisée est écrite par un humain puis passée à
  `Dossier.reviser` (revalidée par Python). Ce module ne rédige pas de fiche.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capacites as C
import detecteur_valeurs as DV

DECISIONS = {"a": "accepter", "accepter": "accepter", "r": "refuser", "refuser": "refuser",
             "m": "modifier", "modifier": "modifier", "d": "differer", "differer": "differer"}
ESSAIS_MAX = 3
EMPLACEMENTS_LEGITIMES = ("justification", "risques", "tests_necessaires")


def avertissements(proposition, demande):
    """[(valeur, type, emplacements)] : valeurs de la demande retrouvées dans la fiche. Ne modifie rien."""
    fiche = json.loads(json.dumps(C._vers_dict(proposition)))
    trouves = []
    for valeur, genre in DV.valeurs_de_la_demande(demande or ""):
        lieux = DV.emplacements(fiche, valeur)
        if lieux:
            trouves.append((valeur, genre, lieux))
    return trouves


def presenter(dossier, demande=""):
    p = dossier.proposition
    def ligne(parametre):
        details = []
        if parametre.choix:
            details.append("choix " + "/".join(parametre.choix))
        if parametre.minimum is not None or parametre.maximum is not None:
            details.append(f"{parametre.minimum}..{parametre.maximum}")
        return f"{parametre.nom} ({parametre.type}{', ' + ', '.join(details) if details else ''})"
    texte = [f"── Dossier {p.identifiant} (révision {p.revision}, état : {dossier.etat}) ──",
             f"Nom           : {p.nom}", f"Description   : {p.description}", f"Justification : {p.justification}",
             f"Ressource     : {p.ressource} ; actions : {', '.join(p.actions)} ; classe : {p.classe}",
             f"Paramètres    : {'; '.join(ligne(x) for x in p.parametres) or 'aucun'}",
             f"Résultat      : {p.resultat_attendu}", f"Fournisseur   : {p.fournisseur} ; permissions : {', '.join(p.permissions)}",
             f"Risques       : {' | '.join(p.risques)}", f"Tests requis  : {' | '.join(p.tests_necessaires)}",
             f"Empreinte     : {p.empreinte()[:12]}"]
    alertes = avertissements(p, demande) if demande else []
    texte.append("AVERTISSEMENTS (information pour la décision humaine ; ce n'est PAS un rejet) :")
    if not demande:
        texte.append("  demande d'origine non fournie : aucun contrôle de valeurs.")
    elif not alertes:
        texte.append("  aucune valeur de la demande retrouvée dans la fiche (mots simples en minuscules non détectés).")
    for valeur, genre, lieux in alertes:
        fige = [x for x in lieux if x.split(".")[0] not in EMPLACEMENTS_LEGITIMES]
        texte.append(f"  « {valeur} » ({genre}) apparaît dans : {', '.join(lieux)}"
                     + ("  → peut figer la capacité sur cette demande" if fige else "  → emplacements normalement légitimes"))
    return "\n".join(texte)


def decider(dossier, decision, note=""):
    """Applique UNE décision de l'utilisateur. Toute autre valeur est refusée."""
    action = DECISIONS.get(str(decision).strip().lower())
    if action is None:
        raise ValueError(f"décision inconnue : {str(decision)[:20]!r}")
    return dossier.appliquer(action, "utilisateur", note=str(note)[:C.LONGUEUR_MAX])


def revue_interactive(dossier, demande="", entree=input, sortie=print):
    """Présente puis demande une décision. Renvoie l'état du dossier, ou None si aucune décision n'a été prise."""
    sortie(presenter(dossier, demande))
    for _ in range(ESSAIS_MAX):
        try:
            saisie = entree("Décision [a]ccepter / [r]efuser / [m]odifier / [d]ifférer : ")
        except EOFError:
            return None
        if str(saisie).strip().lower() not in DECISIONS:
            sortie("Saisie non reconnue : aucune décision prise.")
            continue
        try:
            note = entree("Note (facultatif) : ")
        except EOFError:
            note = ""
        return decider(dossier, saisie, note)
    return None


def phrase_autorisation(dossier):
    p = dossier.proposition
    return f"AUTORISER {p.nom} {p.empreinte()[:12]}"


def autoriser(dossier, saisie):
    """True si la saisie est EXACTEMENT la phrase attendue ; alors l'utilisateur autorise ce dossier."""
    if str(saisie).strip() != phrase_autorisation(dossier):
        return False
    dossier.appliquer("autoriser", "utilisateur")
    return True
