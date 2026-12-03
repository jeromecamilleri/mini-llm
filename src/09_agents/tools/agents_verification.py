"""
09_agents — leçon 06 : le vérificateur déterministe
====================================================

Une RÉPONSE CANDIDATE est la réponse que le modèle propose avant qu'on la présente comme finale. Le
VÉRIFICATEUR la contrôle avec des règles Python explicites : aucun appel au modèle, aucun GPU.

Exemple filé : si le modèle répond « le chat dort 3 heures » alors que la question demandait des
minutes, la règle d'unité le voit sans rien comprendre au chat.

Règles (chacune a un CODE stable, pour pouvoir les compter) :

- `reponse_vide`            : rien d'écrit.
- `unite_absente`           : la question demande une unité (« en mètres », « combien de minutes »)
                              et la réponse n'en contient pas.
- `nombre_contradictoire`   : un calcul a été exécuté, mais aucun de ses résultats n'apparaît dans la réponse.
- `nombre_non_observe`      : un nombre de la réponse ne vient ni de la question, ni d'une observation,
                              ni d'un calcul (conversion « de tête », valeur inventée).
- `source_inexistante`      : la réponse cite `[n]` ou « (source : Titre) » alors qu'aucune observation reçue
                              ne contient cette source.
- `source_non_justificative`: la source citée existe, mais aucun nombre de la réponse (ni des calculs qui y
                              mènent) n'y figure.

Trois niveaux à ne pas confondre : « source PRÉSENTE » (elle a été reçue), « valeur COHÉRENTE » (le nombre
vient des observations) et « justification FACTUELLE relue » (le passage implique vraiment la réponse).
Ce module contrôle les deux premiers ; le troisième exigerait une relecture, qui n'est pas ici : une
réponse fausse mais cohérente avec des observations hors sujet est ACCEPTÉE (limite assumée).

La réponse attendue n'est JAMAIS donnée au vérificateur : il ne connaît que la question, la réponse
candidate et les observations réellement reçues.
"""

import re
import unicodedata
from dataclasses import dataclass, field

# Ce module N'IMPORTE PAS `agents_taches` : sa lecture des nombres et sa normalisation du texte sont
# écrites ici, séparément de celles de l'évaluateur (`agents_evaluateur`), pour que le vérificateur et
# l'évaluateur ne partagent pas une même erreur de lecture. La SPÉCIFICATION des nombres reste la même
# (voir `_nombres`) : seul le code est indépendant, pas l'angle mort éventuel de la spécification.

# famille d'unité : (mots dans la question, expression de la réponse), textes sans accents.
# Dans la réponse, l'unité doit SUIVRE un chiffre (« 3 t », « 30h ») et ne pas être suivie d'un caractère
# qui en ferait autre chose (m², km/h, m3) : « pèse-t-elle » ou « m'a » ne sont donc pas des unités.
FIN_UNITE = r"(?![a-z0-9²³/])"
UNITES = {
    "mètre": (r"\bmetres?\b", r"\d\s*(?:metres?|m)" + FIN_UNITE),
    "kilomètre": (r"\bkilometres?\b", r"\d\s*(?:kilometres?|km)" + FIN_UNITE),
    "kilogramme": (r"\bkilogrammes?\b", r"\d\s*(?:kilogrammes?|kg)" + FIN_UNITE),
    "tonne": (r"\btonnes?\b", r"\d\s*(?:tonnes?|t)" + FIN_UNITE),
    "heure": (r"\bheures?\b", r"\d\s*(?:heures?|h)" + FIN_UNITE),
    "minute": (r"\bminutes?\b", r"\d\s*(?:minutes?|min)" + FIN_UNITE),
}

CITATION_INDICE = re.compile(r"\[(\d+)\]")
CITATION_TITRE = re.compile(r"\(\s*source\s*:\s*([^)]+?)\s*\)", re.IGNORECASE)
PASSAGE = re.compile(r"^\[(\d+)\]\s*([^:\n]*?)\s*:\s*(.*)$", re.MULTILINE)


@dataclass
class Verdict:
    codes: list = field(default_factory=list)
    explications: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.codes

    @property
    def retour(self):
        """Phrase renvoyée au modèle quand on lui demande de corriger."""
        return " ".join(self.explications)

    def refuser(self, code, explication):
        self.codes.append(code)
        self.explications.append(explication)


def sans_accents(texte):
    """Minuscules sans accents (décomposition NFD puis suppression des marques)."""
    return "".join(c for c in unicodedata.normalize("NFD", texte.casefold()) if unicodedata.category(c) != "Mn")


def unite_demandee(question):
    """Nom de l'unité demandée par la question, ou None si absente OU ambiguë (plusieurs unités)."""
    texte = sans_accents(question)
    trouvees = [nom for nom, (dans_question, _) in UNITES.items() if re.search(dans_question, texte)]
    return trouvees[0] if len(trouvees) == 1 else None


def _sans_citations(reponse):
    return CITATION_TITRE.sub(" ", CITATION_INDICE.sub(" ", reponse))


# Spécification des nombres : groupes de milliers = 1 à 3 chiffres puis des groupes d'EXACTEMENT 3 chiffres,
# séparés par espace, espace insécable ou fine insécable ; décimale = virgule ou point. Ambiguïtés assumées :
# « 3 150 » est lu 3150, « 1.234 » est lu 1,234. Le signe est ignoré : le vérificateur contrôle la
# cohérence des valeurs (un écart « 3 700 » après le calcul 2400-6100 reste cohérent), pas leur justesse.
NOMBRE = re.compile(r"(?<!\d)(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d])|\d+)(?:[.,]\d+)?")


def _nombres(texte):
    return {round(float(re.sub(r"[ \u00a0\u202f]", "", m).replace(",", ".")), 9) for m in NOMBRE.findall(texte)}


def _passages_recus(trace):
    """(indice, titre, texte) de chaque passage renvoyé par une recherche réussie."""
    recus = []
    for etape in trace:
        if etape.get("outil") == "chercher" and etape.get("statut") == "ok":
            recus += [(int(i), t.strip(), x) for i, t, x in PASSAGE.findall(etape["observation"])]
    return recus


def _calculs(trace):
    """(argument, résultat) de chaque calcul réussi."""
    return [(e["argument"], e["observation"]) for e in trace
            if e.get("outil") == "calculer" and e.get("statut") == "ok"]


def verifier(question, reponse, trace, controle_observe=True):
    """Contrôle la réponse candidate. `trace` : étapes de la boucle (outil, statut, observation).
    `controle_observe=False` désactive la seule règle `nombre_non_observe` (variante « souple »)."""
    verdict = Verdict()
    if reponse is None or not str(reponse).strip():
        verdict.refuser("reponse_vide", "La réponse est vide.")
        return verdict
    reponse = str(reponse)
    texte = _sans_citations(reponse)
    ses_nombres = _nombres(texte)
    calculs = _calculs(trace)
    resultats = set().union(*[_nombres(r) for _, r in calculs]) if calculs else set()

    unite = unite_demandee(question)
    if unite and not re.search(UNITES[unite][1], sans_accents(texte)):
        verdict.refuser("unite_absente", f"La question demande une réponse en {unite}s ; la tienne n'en contient pas.")

    if calculs and resultats and not (ses_nombres & resultats):
        derniers = ", ".join(r for _, r in calculs)
        verdict.refuser("nombre_contradictoire",
                        f"Ton calcul a donné {derniers} mais ta réponse n'utilise pas ce résultat.")
    elif controle_observe:
        autorises = _nombres(question) | resultats
        for etape in trace:
            if etape.get("statut") == "ok" and etape.get("outil") in ("chercher", "calculer"):
                autorises |= _nombres(etape["observation"])
        inconnus = sorted(ses_nombres - autorises)
        if inconnus:
            liste = ", ".join(f"{n:g}" for n in inconnus)
            verdict.refuser("nombre_non_observe",
                            f"Le nombre {liste} ne vient d'aucune observation ni d'aucun calcul : "
                            "utilise les outils (chercher, calculer) au lieu de deviner.")

    _verifier_sources(reponse, ses_nombres, calculs, trace, verdict)
    return verdict


def _verifier_sources(reponse, ses_nombres, calculs, trace, verdict):
    indices = {int(n) for n in CITATION_INDICE.findall(reponse)}
    titres = {t.strip().casefold() for t in CITATION_TITRE.findall(reponse)}
    if not indices and not titres:
        return
    recus = _passages_recus(trace)
    cites, inexistantes = [], []
    demandes = [(f"[{n}]", [p for p in recus if p[0] == n]) for n in sorted(indices)]
    demandes += [(f"« {t} »", [p for p in recus if p[1].casefold() == t]) for t in sorted(titres)]
    for nom, trouves in demandes:
        if trouves:
            cites += trouves
        else:
            inexistantes.append(nom)
    if inexistantes:
        verdict.refuser("source_inexistante",
                        f"Source citée absente des observations reçues : {', '.join(inexistantes)}.")
        return
    soutien = set(ses_nombres)
    for argument, _ in calculs:
        soutien |= _nombres(argument)
    if not any(soutien & _nombres(texte) for _, _, texte in cites):
        verdict.refuser("source_non_justificative",
                        "La source citée existe mais ne contient aucun des nombres de ta réponse ni de ton calcul.")


def creer_verificateur(question, controle_observe=True):
    """Fonction `verificateur(reponse, trace)` à passer à `boucle_controlee`."""
    return lambda reponse, trace: verifier(question, reponse, trace, controle_observe)
