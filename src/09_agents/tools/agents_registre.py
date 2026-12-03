"""
09_agents — leçon 02 : le registre d'outils
============================================

Un REGISTRE associe, pour chaque outil, TROIS choses au même endroit :
    nom         -> ce que le modèle écrit dans {"outil": nom, ...}
    description -> ce qu'on dit au modèle dans la consigne
    fonction    -> ce que le harnais exécute

À la leçon 01, la description (dans la consigne) et le dictionnaire des fonctions étaient deux
listes séparées : on pouvait en modifier une sans l'autre. Ici une seule liste fabrique les deux.

Le CONTRAT d'un outil est volontairement minimal (celui de la leçon 01) : un seul argument texte,
une observation texte. Le contrat plus strict (types, statuts, erreurs) est l'objet de la leçon 03.
Ce n'est pas un système de plugins : on enregistre à la main, dans le code.
"""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Outil:
    nom: str
    description: str   # phrase après « nom : » dans la consigne
    exemple: str       # argument d'exemple montré au modèle
    fonction: Callable[[str], str]


def creer_registre(*outils):
    """Registre = dictionnaire nom -> Outil, dans l'ordre donné. Refuse les noms en double ou vides."""
    registre = {}
    for outil in outils:
        if not outil.nom or not outil.nom.isidentifier():
            raise ValueError(f"nom d'outil invalide : {outil.nom!r}")
        if outil.nom in registre:
            raise ValueError(f"outil enregistré deux fois : {outil.nom}")
        registre[outil.nom] = outil
    return registre


def verifier_registre(registre):
    """Liste des problèmes (liste vide si tout va bien) : description vide, exemple vide,
    fonction non appelable, clé différente du nom."""
    problemes = []
    for cle, outil in registre.items():
        if cle != outil.nom:
            problemes.append(f"{cle} : clé différente du nom {outil.nom}")
        if not outil.description.strip():
            problemes.append(f"{cle} : description vide")
        if not outil.exemple.strip():
            problemes.append(f"{cle} : exemple vide")
        if not callable(outil.fonction):
            problemes.append(f"{cle} : fonction non appelable")
    return problemes


def fonctions(registre):
    """Dictionnaire nom -> fonction, tel que l'attend la boucle."""
    return {nom: outil.fonction for nom, outil in registre.items()}


def construire_consigne(registre, debut, fin):
    """Consigne = `debut`, la présentation des outils fabriquée depuis le registre, puis `fin`.
    Avec les deux outils de la leçon 01, le résultat est identique caractère pour caractère."""
    if not registre:
        raise ValueError("registre vide")
    lignes = []
    for rang, outil in enumerate(registre.values()):
        appel = f'{{"outil": "{outil.nom}", "argument": "{outil.exemple}"}}'
        lignes.append(f"Pour utiliser un outil : {appel}" if rang == 0 else f"                     ou {appel}")
    lignes.append('Pour répondre : {"reponse": "ta réponse courte"}')
    lignes.append("Outils :")
    lignes.extend(f"- {outil.nom} : {outil.description}" for outil in registre.values())
    return debut + "\n".join(lignes) + "\n" + fin
