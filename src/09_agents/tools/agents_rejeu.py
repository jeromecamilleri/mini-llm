"""
09_agents — leçon 02 : rejouer la leçon 01 sans modèle
=======================================================

Outils de vérification partagés par la leçon 02 et ses tests :
- relire la consigne et la trace de la leçon 01 SANS exécuter son script (qui appellerait Qwen) ;
- rejouer une question enregistrée avec un faux modèle et de fausses observations, d'abord par
  l'ANCIENNE boucle (`harnais.boucle`), puis par la NOUVELLE (`agents_boucle.boucle`) ;
- fabriquer le registre à deux outils de la leçon 01.

Rejouer ne prouve pas que Qwen se comporterait pareil : cela prouve que, face aux MÊMES sorties
du modèle et aux MÊMES observations, l'ancienne et la nouvelle boucle font la même chose.
"""

import ast
import json
from pathlib import Path
from unittest import mock

import agents_boucle
import harnais
from agents_calcul import calculer
from agents_modele import ModeleScripte
from agents_registre import Outil, construire_consigne, creer_registre, fonctions

RACINE = Path(__file__).resolve().parents[3]
SCRIPT_01 = RACINE / "src/09_agents/scripts/01_boucle_minimale.py"
TRACE_01 = RACINE / "logs/09_agents/agents_01_trace.json"

DEBUT_CONSIGNE = "Tu réponds à une question en plusieurs pas. À chaque pas, tu écris UNE SEULE ligne JSON, rien d'autre.\n"
FIN_CONSIGNE = ("Si les extraits ne contiennent pas la réponse, cherche avec d'autres mots, puis réponds "
                '{"reponse": "Je ne sais pas."} si besoin.')


def consigne_lecon_01():
    """Valeur de la constante CONSIGNE du script 01, lue dans son code source sans l'exécuter."""
    arbre = ast.parse(SCRIPT_01.read_text(encoding="utf-8"))
    for noeud in arbre.body:
        if isinstance(noeud, ast.Assign) and any(getattr(c, "id", "") == "CONSIGNE" for c in noeud.targets):
            return ast.literal_eval(noeud.value)
    raise LookupError("CONSIGNE introuvable dans le script 01")


def trace_lecon_01():
    """Les quatre questions enregistrées par la leçon 01 : liste de {question, reponse, arret, trace}."""
    return json.loads(TRACE_01.read_text(encoding="utf-8"))


def registre_lecon_01(chercher):
    """Les deux outils de la leçon 01, avec les descriptions de sa consigne."""
    return creer_registre(
        Outil("chercher", "renvoie 3 extraits de Wikipédia en français.", "mots de la recherche", chercher),
        Outil("calculer", "renvoie le résultat d'une opération (+ - * / **).", "17*23", calculer))


def consigne_du_registre(registre):
    return construire_consigne(registre, DEBUT_CONSIGNE, FIN_CONSIGNE)


def observations_enregistrees(cas):
    """Observations des appels d'outil d'un cas, rangées par outil dans l'ordre des appels."""
    par_outil = {}
    for etape in cas["trace"]:
        if "outil" in etape:
            par_outil.setdefault(etape["outil"], []).append(etape["observation"])
    return par_outil


def faux_outils(cas, noms):
    """Fonctions qui renvoient, dans l'ordre, les observations enregistrées de leur outil."""
    restantes = {nom: list(obs) for nom, obs in observations_enregistrees(cas).items()}

    def fabriquer(nom):
        def outil(_argument):
            return restantes[nom].pop(0)
        return outil
    return {nom: fabriquer(nom) for nom in noms}


def rejouer_ancienne(cas, consigne, noms_outils, max_pas=6):
    sorties = [e["sortie"] for e in cas["trace"]]
    faux = ModeleScripte(sorties)
    with mock.patch.object(harnais, "appeler_modele",
                           lambda messages, modele, dernier=False, longueur=200: faux(messages, dernier)):
        resultat = harnais.boucle(cas["question"], consigne, faux_outils(cas, noms_outils), "faux", max_pas)
    return resultat, faux


def rejouer_nouvelle(cas, consigne, noms_outils, max_pas=6):
    faux = ModeleScripte([e["sortie"] for e in cas["trace"]])
    resultat = agents_boucle.boucle(cas["question"], consigne, faux_outils(cas, noms_outils), faux, max_pas)
    return resultat, faux
