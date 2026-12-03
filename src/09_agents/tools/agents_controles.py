"""
09_agents — leçon 03 : les contrôles du harnais
================================================

Briques sans modèle, vérifiables avec de faux modèles, de fausses pannes et une fausse horloge :

- `lire_action_stricte` : UN seul objet JSON, rien autour, clés et types exacts. Chaque refus a un
  CODE stable (`aucun_json`, `json_invalide`, ...) pour pouvoir le compter.
- `calculer_borne` : `calculer` avec une longueur d'expression, un exposant et une taille de résultat
  limités. Une fonction locale bloquée ne peut pas être interrompue depuis la boucle : on borne donc
  le travail AVANT de le faire.
- `Budget` : pas, temps, taille d'observation, répétitions, erreurs de format consécutives.
- `PanneTransitoire` : seule panne qui justifie une reprise (nouvelle tentative explicite, limitée).
- `verifier_cache` : forme et cohérence du cache de vecteurs avant de lancer la recherche.

Limite assumée : l'échéance est vérifiée ENTRE les appels. Une fonction qui se bloquerait n'est pas
interrompue ; un délai dur exigerait un processus séparé, hors de ce chapitre.
"""

import ast
import json
import math
from dataclasses import dataclass

import numpy as np

from agents_calcul import OPERATIONS


class PanneTransitoire(Exception):
    """Panne passagère d'un outil : la boucle peut réessayer (au plus `Budget.max_reprises` fois)."""


@dataclass(frozen=True)
class Budget:
    max_pas: int = 6
    max_secondes: float = 120.0
    max_observation: int = 1500       # caractères conservés dans une observation
    max_argument: int = 300           # caractères permis dans un argument
    max_refus_repetition: int = 2     # appels identiques refusés avant l'arrêt
    max_erreurs_format: int = 3       # erreurs de format CONSÉCUTIVES avant l'arrêt
    max_reprises: int = 1             # nouvelles tentatives après une PanneTransitoire


# ---- lecture stricte -------------------------------------------------------------------------

def lire_action_stricte(texte):
    """Renvoie ('reponse', texte) ou ('outil', (nom, argument)) ou ('erreur', code).
    Accepté : exactement {"reponse": str} ou {"outil": str, "argument": str}, sans texte autour."""
    brut = texte.strip()
    if "{" not in brut:
        return "erreur", "aucun_json"
    try:
        objet = json.loads(brut)
    except json.JSONDecodeError:
        try:
            json.JSONDecoder().raw_decode(brut[brut.find("{"):])
        except json.JSONDecodeError:
            return "erreur", "json_invalide"
        return "erreur", "texte_autour"
    if not isinstance(objet, dict):
        return "erreur", "pas_un_objet"
    cles = set(objet)
    if cles == {"reponse"}:
        return ("reponse", objet["reponse"]) if isinstance(objet["reponse"], str) else ("erreur", "mauvais_type")
    if cles == {"outil", "argument"}:
        if isinstance(objet["outil"], str) and isinstance(objet["argument"], str):
            return "outil", (objet["outil"], objet["argument"])
        return "erreur", "mauvais_type"
    if "reponse" in cles and cles & {"outil", "argument"}:
        return "erreur", "reponse_et_outil"
    return "erreur", "cles_inattendues"


EXPLICATIONS = {
    "aucun_json": "Aucun objet JSON. Écris une seule ligne JSON.",
    "json_invalide": "JSON invalide ou tronqué. Écris un objet JSON complet sur une ligne.",
    "texte_autour": "Du texte entoure le JSON. Écris UNIQUEMENT l'objet JSON.",
    "pas_un_objet": "Le JSON doit être un objet {...}.",
    "mauvais_type": "Les valeurs doivent être des chaînes de caractères entre guillemets.",
    "reponse_et_outil": "Choisis : soit un appel d'outil, soit une réponse, pas les deux.",
    "cles_inattendues": 'Clés permises : "outil" et "argument", ou seulement "reponse".',
}


# ---- calcul borné ----------------------------------------------------------------------------

def calculer_borne(expression, max_car=60, max_noeuds=15, max_exposant=100, max_resultat=1e30):
    """Comme `calculer`, mais refuse AVANT d'évaluer une expression trop longue ou trop complexe,
    un exposant trop grand ou un résultat démesuré."""
    nettoyee = expression.replace(" ", "").replace(",", ".")
    if not nettoyee:
        raise ValueError("expression vide")
    if len(nettoyee) > max_car:
        raise ValueError(f"expression trop longue (plus de {max_car} caractères)")
    arbre = ast.parse(nettoyee, mode="eval")
    if sum(1 for _ in ast.walk(arbre)) > max_noeuds:
        raise ValueError("expression trop complexe")

    def evaluer(noeud):
        if isinstance(noeud, ast.Constant) and isinstance(noeud.value, (int, float)) and not isinstance(noeud.value, bool):
            valeur = noeud.value
        elif isinstance(noeud, ast.BinOp) and type(noeud.op) in OPERATIONS:
            gauche, droite = evaluer(noeud.left), evaluer(noeud.right)
            if isinstance(noeud.op, ast.Pow) and abs(droite) > max_exposant:
                raise ValueError(f"exposant trop grand (plus de {max_exposant})")
            valeur = OPERATIONS[type(noeud.op)](gauche, droite)
        elif isinstance(noeud, ast.UnaryOp) and type(noeud.op) in OPERATIONS:
            valeur = OPERATIONS[type(noeud.op)](evaluer(noeud.operand))
        else:
            raise ValueError("seules les opérations + - * / ** sont permises")
        if isinstance(valeur, complex) or not math.isfinite(valeur) or abs(valeur) > max_resultat:
            raise ValueError("résultat hors limites")
        return valeur
    return str(evaluer(arbre.body))


# ---- observations et cache -------------------------------------------------------------------

def borner_observation(observation, budget):
    """Renvoie (texte, tronquée). Le texte tronqué le dit explicitement au modèle."""
    texte = str(observation)
    if len(texte) <= budget.max_observation:
        return texte, False
    return texte[:budget.max_observation] + f" […tronqué : {len(texte)} caractères au total]", True


def verifier_cache(passages, vecteurs):
    """Liste des problèmes du cache de vecteurs (liste vide si cohérent) : forme, nombre, valeurs
    finies, vecteurs normés. À appeler avant de lancer une recherche."""
    problemes = []
    if getattr(vecteurs, "ndim", 0) != 2:
        return ["les vecteurs ne forment pas une matrice"]
    if len(vecteurs) != len(passages):
        problemes.append(f"{len(vecteurs)} vecteurs pour {len(passages)} passages")
    if not np.isfinite(vecteurs).all():
        problemes.append("valeurs non finies")
        return problemes
    normes = np.linalg.norm(vecteurs, axis=1)
    if len(normes) and (abs(normes - 1) > 1e-3).any():
        problemes.append("vecteurs non normés")
    return problemes
