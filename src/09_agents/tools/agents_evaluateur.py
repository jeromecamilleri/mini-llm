"""
09_agents — leçon 06 : l'évaluateur strict (juge la justesse, connaît la réponse attendue)
============================================================================================

Le VÉRIFICATEUR (`agents_verification`) ne connaît jamais la réponse attendue ; l'ÉVALUATEUR, lui, la
connaît et juge si la réponse est juste. Ce module remplace, pour les NOUVELLES mesures de la leçon 06,
`agents_taches.reponse_correcte` (qui reste intacte : les leçons 04 et 05 en dépendent). Il ne partage
avec le vérificateur ni sa lecture des nombres, ni sa normalisation du texte, ni sa lecture de l'unité
(l'unité attendue est ANNOTÉE par tâche, pas déduite de la question).

Règle : une réponse est juste s'il existe un COUPLE (nombre, unité) où le nombre vaut l'attendu (tolérance
relative de la tâche) et où l'unité est le mot placé juste après le nombre (espaces permis) et appartient
aux alias de l'unité attendue. « 4 800 000 kilomètres » n'est pas juste pour des mètres ; « 1800 heures au
minimum » n'est pas juste pour des minutes.

Limites assumées (documentées, pas masquées) :
- plusieurs couples : la réponse est juste si le couple attendu est présent, même s'il côtoie d'autres
  valeurs (« 30 heures, soit 8 heures de plus » est juste pour B2). Une réponse qui hésite
  (« 30 heures ou 1 800 minutes ») est donc jugée juste pour A2 ; `valeurs_dans_l_unite` permet de
  compter ces cas pour audit, sans effet sur la décision ;
- « 3 150 » est lu 3150, « 1.234 » est lu 1,234, « 8 h 30 » contient le couple (8, h) ;
- les nombres écrits en lettres (« huit cents ») ne sont pas lus.
"""

import re
import unicodedata

UNITE_ATTENDUE = {"A1": "m", "A2": "min", "A3": "m", "A4": "kg", "B1": "km", "B2": "h", "B3": "km", "B4": "t"}

ALIAS = {
    "m": {"m", "metre", "metres"},
    "km": {"km", "kilometre", "kilometres"},
    "kg": {"kg", "kilogramme", "kilogrammes"},
    "t": {"t", "tonne", "tonnes"},
    "h": {"h", "heure", "heures"},
    "min": {"min", "minute", "minutes"},
}

_ACCENTS = str.maketrans("àâäéèêëîïôöùûüç", "aaaeeeeiioouuuc")
_SEPARATEURS = " \u00a0\u202f"
_NOMBRE = re.compile(r"(?:(?<!\w)[-\u2212])?\d(?:[ \u00a0\u202f]?\d)*(?:[.,]\d+)?")
_UNITE = re.compile(r"[ \u00a0\u202f]*([a-z]+)(?![a-z0-9²³/])")


def normaliser(texte):
    """Minuscules sans accents français, après recomposition NFC (un « è » décomposé devient « e »)."""
    return unicodedata.normalize("NFC", texte).casefold().translate(_ACCENTS)


def _valeurs(brut):
    """Valeurs d'un paquet de chiffres. Un groupe de 1 à 3 chiffres absorbe les groupes de 3 chiffres qui
    le suivent (milliers) ; tout autre groupe commence un nouveau nombre. La partie décimale va au dernier."""
    signe = -1.0 if brut[0] in "-\u2212" else 1.0
    entier, _, decimale = re.sub(r"(?<=\d)[.,](?=\d+$)", "|", brut.lstrip("-\u2212")).partition("|")
    paquets = []
    for groupe in re.split("[" + _SEPARATEURS + "]", entier):
        if paquets and len(groupe) == 3 and len(paquets[-1][0]) <= 3:
            paquets[-1].append(groupe)
        else:
            paquets.append([groupe])
    valeurs = []
    for i, paquet in enumerate(paquets):
        texte = "".join(paquet) + ("." + decimale if decimale and i == len(paquets) - 1 else "")
        valeurs.append(signe * float(texte))
    return valeurs


def nombres_avec_fin(texte):
    """[(valeur, position de fin dans le texte normalisé)] ; le texte normalisé est renvoyé en second."""
    texte = normaliser(texte)
    trouves = []
    for m in _NOMBRE.finditer(texte):
        valeurs = _valeurs(m.group(0))
        trouves += [(v, m.end()) for v in valeurs]
    return trouves, texte


def nombres(texte):
    return [v for v, _ in nombres_avec_fin(texte)[0]]


def couples(texte):
    """[(valeur, unité ou None)] : l'unité est le mot qui suit immédiatement le nombre (dernier nombre d'un
    paquet de chiffres seulement : les nombres précédents d'un paquet scindé n'ont pas d'unité)."""
    trouves, normal = nombres_avec_fin(texte)
    resultat = []
    for i, (valeur, fin) in enumerate(trouves):
        dernier_du_paquet = i + 1 == len(trouves) or trouves[i + 1][1] != fin
        suite = _UNITE.match(normal, fin) if dernier_du_paquet else None
        resultat.append((valeur, suite.group(1) if suite else None))
    return resultat


def valeurs_dans_l_unite(tache, reponse):
    """Valeurs de la réponse exprimées dans l'unité attendue (pour l'audit des réponses qui hésitent)."""
    alias = ALIAS[UNITE_ATTENDUE[tache["id"]]]
    return sorted({v for v, u in couples(reponse or "") if u in alias})


def reponse_correcte_stricte(tache, reponse):
    """Vrai si la réponse contient le couple (valeur attendue, unité attendue)."""
    if reponse is None:
        return False
    a, tolerance = tache["attendu"], tache["tolerance"]
    return any(abs(v - a) <= tolerance * max(1.0, abs(a)) for v in valeurs_dans_l_unite(tache, reponse))
