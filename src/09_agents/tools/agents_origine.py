"""
09_agents — leçon 06.6, étape 1 : origine des nombres (règles DÉTERMINISTES)
===========================================================================

Question posée : d'où vient chaque nombre annoncé par la réponse ? À quelle observation, à quel passage,
à quelle entité, avec quelle unité ? Le module ne juge pas si la réponse est BONNE : il vérifie que chaque
valeur est RATTACHÉE à une source de la tâche, et signale ce qui ne l'est pas.

    entrée : question complète (demande + réponses de l'utilisateur), réponse, observations
             [(outil, argument, contenu), ...]  — les identifiants O1, O2... suivent l'ordre de la liste
    sortie : `Verdict` IMMUABLE (classe, anomalies, drapeaux, rattachements) que le futur juge recevra tel quel

Les observations `chercher` ont la forme `[i] Titre : texte`. Le TITRE désigne l'entité. Un fait est une
valeur suivie d'une unité dans un passage : (valeur, unité, observation, passage, titre).

Règles (codes d'anomalie) :
    reponse_vide          la réponse est vide
    unite_absente         la question demande une unité et la réponse n'en donne pas (abstention exemptée)
    nombre_non_observe    une valeur annoncée n'est ni un fait, ni un résultat de calcul, ni un nombre de la question,
                          ni une dérivation simple de faits (voir ci-dessous)
    unite_incoherente     la valeur existe dans un fait, mais avec une autre unité (« 2 400 m » pour 2 400 km)
    operande_non_source   un opérande de `calculer` n'a aucune source (hors constantes 1000, 60, 2)
    entite_non_demandee   une valeur (ou un opérande) ne vient que de passages d'entités absentes de la question
    entite_inconnue       la question nomme une entité absente des passages, et la réponse annonce un nombre

Deux assouplissements (révision de l'étape 2, décidée après le constat de 5 faux rejets sur 9 bonnes réponses de Qwen ;
conçus à partir des 5 traces concernées et de quatre cas dédiés, JAMAIS à partir des cas de test du jeu) :
    dérivation de tête   une valeur annoncée est acceptée si elle vaut ×2, ÷2, somme ou différence de faits de MÊME grandeur
                         rattachés à des entités demandées. Le verdict reste « accepte » mais porte le drapeau
                         `calcul_de_tete` (opération, opérandes, observations, passages) : l'opération n'a pas été
                         vérifiée par un outil, c'est au juge de dire si elle est PERTINENTE.
    entité par relation  « la lune de Vandor » désigne le passage « Tor est la lune de Vandor » : le titre Tor est admis
                         si la question contient « lune de Vandor » ET le passage dit « Tor est la lune de Vandor »
                         (drapeau `entite_par_relation`). Une simple mention de Vandor dans un passage ne suffit pas.

Abstention : une réponse SANS chiffre qui contient une formule d'abstention est classée « abstention » ; elle
n'est pas rejetée pour l'unité. Le drapeau `abstention_a_examiner` signale que les passages des entités
demandées sont pourtant présents : il ne bloque rien, c'est le juge qui l'examinera.

Ce que ce module NE fait PAS (limites, voir la fiche) :
- il ne dit pas si un calcul est PERTINENT pour la question : ses opérandes viennent d'une source, c'est tout ;
- il ne contrôle pas la GRANDEUR (rayon ou diamètre, durée ou profondeur) ;
- les entités sont reconnues par les titres observés et par les noms propres (mot capitalisé) : heuristique ;
- si un nombre existe dans plusieurs passages, il est rattaché à TOUS (bénéfice du doute) ;
- les nombres sans unité dans la réponse sont considérés comme accessoires ;
- la dérivation de tête est volontairement limitée (×2, ÷2, + et − de deux faits) : une coïncidence arithmétique reste
  possible, et une opération non listée (×3, ratio, moyenne) est rejetée comme `nombre_non_observe`.

Indépendance : aucun import de `agents_verification`, `agents_evaluateur` ni `agents_taches`. L'extraction des
nombres et la normalisation du texte sont ré-écrites ici, volontairement.
"""

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass

CONSTANTES = (1000.0, 60.0, 2.0)
FORMULES_ABSTENTION = ("ne trouve pas", "pas d'information", "pas d information", "aucune information",
                       "ne permet pas", "ne permettent pas", "n'est pas mentionne", "ne sont pas mentionne",
                       "impossible de", "ne dispose pas", "je ne sais pas")
MOTS_OUTILS = {"quel", "quelle", "quels", "quelles", "combien", "de", "du", "des", "et", "le", "la", "les", "un",
               "une", "sur", "pour", "dans", "en", "je", "il", "elle", "que", "qu", "comment", "pourquoi", "ou",
               "est", "a", "quand", "donne", "dis", "calcule", "cherche", "merci", "bonjour", "oui", "non", "c"}

# jeton d'unité -> (grandeur, facteur vers l'unité de base de la grandeur)
UNITES = {"m": ("longueur", 1), "metre": ("longueur", 1), "km": ("longueur", 1000), "kilometre": ("longueur", 1000),
          "kg": ("masse", 1), "kilogramme": ("masse", 1), "t": ("masse", 1000), "tonne": ("masse", 1000),
          "min": ("durée", 1), "minute": ("durée", 1), "h": ("durée", 60), "heure": ("durée", 60)}
JETON = r"kilometres?|kilogrammes?|metres?|minutes?|heures?|tonnes?|km|kg|min|m|h|t"
VALEUR_UNITE = re.compile(rf"(-?\d+(?:[.,]\d+)?)\s*({JETON})(?![\w²³/])")
PASSAGE = re.compile(r"^\[(\d+)\] (.+?) : (.*)$", re.MULTILINE)


def normaliser(texte):
    decompose = unicodedata.normalize("NFD", texte)
    return "".join(c for c in decompose if not unicodedata.combining(c)).lower()


def sans_milliers(texte):
    return re.sub(r"(?<=\d)[ \u202f\u00a0](?=\d{3}(?!\d))", "", texte)


def nombres_du_texte(texte):
    return [abs(float(n.replace(",", "."))) for n in re.findall(r"\d+(?:[.,]\d+)?", sans_milliers(texte))]


def valeurs_avec_unite(texte):
    """[(valeur absolue, unité normalisée)] : seuls les nombres directement suivis d'une unité."""
    brut = normaliser(sans_milliers(texte))
    return [(abs(float(n.replace(",", "."))), normaliser_unite(u)) for n, u in VALEUR_UNITE.findall(brut)]


def normaliser_unite(jeton):
    return jeton[:-1] if jeton.endswith("s") and jeton not in ("km", "kg") else jeton


def proche(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


# ---- structures immuables ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    """D'où vient une valeur : type = fait | calcul | question | constante."""
    type: str
    observation: str = ""      # O1, O2... (identifiant d'observation)
    passage: int = 0           # indice [i] du passage dans l'observation
    titre: str = ""            # entité du passage
    valeur: float = 0.0
    unite: str = ""
    operation: str = ""        # pour type = derive : l'opération complète, ex. « 30 h − 22 h »


@dataclass(frozen=True)
class Rattachement:
    """Traçabilité : valeur -> (observation, titre, passage) de chaque source possible."""
    role: str                  # annoncee | operande
    valeur: float
    unite: str
    sources: tuple


@dataclass(frozen=True)
class Anomalie:
    code: str
    detail: str
    valeur: float = 0.0
    sources: tuple = ()


@dataclass(frozen=True)
class Drapeau:
    code: str
    detail: str


@dataclass(frozen=True)
class Verdict:
    classe: str                # accepte | rejet | abstention
    anomalies: tuple
    drapeaux: tuple
    rattachements: tuple
    entites_question: tuple
    entites_inconnues: tuple

    @property
    def codes(self):
        return list(dict.fromkeys(a.code for a in self.anomalies))

    def en_dict(self):
        return asdict(self)

    def empreinte(self):
        """Sceau du verdict : le juge reçoit le verdict ET peut vérifier qu'il n'a pas été altéré."""
        return hashlib.sha256(json.dumps(self.en_dict(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


# ---- extraction des faits ----------------------------------------------------------------------------------

def extraire_faits(observations):
    """Faits des observations `chercher` : (Source de type fait). Les identifiants suivent l'ordre de la liste."""
    faits, titres = [], set()
    for rang, (outil, _, contenu) in enumerate(observations, 1):
        if outil != "chercher":
            continue
        for indice, titre, texte in PASSAGE.findall(contenu):
            titres.add(titre.strip())
            for valeur, unite in valeurs_avec_unite(texte):
                faits.append(Source("fait", f"O{rang}", int(indice), titre.strip(), valeur, unite))
    return faits, titres


def extraire_calculs(observations):
    """[(identifiant, argument, résultats)] des calculs réussis."""
    return [(f"O{rang}", argument, nombres_du_texte(contenu))
            for rang, (outil, argument, contenu) in enumerate(observations, 1) if outil == "calculer"]


def entites_de_la_question(question, titres_observes):
    """(entités connues = titres observés cités, entités inconnues = noms propres sans passage)."""
    q = normaliser(question)
    connues = tuple(sorted(t for t in titres_observes if re.search(rf"\b{re.escape(normaliser(t))}\b", q)))
    propres = re.findall(r"[A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ]+(?:-[A-Za-zà-ÿ]+)*", question)
    inconnues = tuple(sorted({p for p in propres if normaliser(p) not in MOTS_OUTILS
                              and normaliser(p) not in {normaliser(t) for t in titres_observes}}))
    return connues, inconnues


def entites_par_relation(question, passages, connues):
    """Titres admis par une relation explicite : question « la lune de Vandor » + passage « Tor est la lune de Vandor »."""
    q = normaliser(question)
    admis = set()
    for titre, texte in passages:
        if titre in connues:
            continue
        m = re.match(rf"{re.escape(normaliser(titre))} est (?:le |la |l')?(\w+) de (\w+)", normaliser(texte))
        if m and normaliser(m.group(2)) in {normaliser(c) for c in connues} and re.search(rf"\b{m.group(1)} de {m.group(2)}\b", q):
            admis.add(titre)
    return admis


def derivations(valeur, unite, faits):
    """Façons d'obtenir `valeur unite` par ×2, ÷2, somme ou différence de faits de même grandeur.
    Renvoie [(operation, (Source, ...))] ; chaque Source est un fait opérande."""
    grandeur, facteur = UNITES[unite]
    cible = valeur * facteur
    vus, memes = set(), []
    for f in faits:                                # un même passage lu deux fois ne forme pas deux opérandes
        cle = (f.titre, f.valeur, f.unite)
        if UNITES[f.unite][0] == grandeur and cle not in vus:
            vus.add(cle)
            memes.append(f)
    base = lambda f: f.valeur * UNITES[f.unite][1]
    texte = lambda f: f"{f.valeur:g} {f.unite}"
    trouvees = []
    for f in memes:
        for nom, resultat in (("× 2", base(f) * 2), ("÷ 2", base(f) / 2)):
            if proche(resultat, cible):
                trouvees.append((f"{texte(f)} {nom}", (f,)))
    for i, f1 in enumerate(memes):
        for f2 in memes[i + 1:]:
            if (f1.observation, f1.passage) == (f2.observation, f2.passage):
                continue
            if proche(base(f1) + base(f2), cible):
                trouvees.append((f"{texte(f1)} + {texte(f2)}", (f1, f2)))
            if proche(abs(base(f1) - base(f2)), cible):
                grand, petit = (f1, f2) if base(f1) >= base(f2) else (f2, f1)
                trouvees.append((f"{texte(grand)} − {texte(petit)}", (grand, petit)))
    return trouvees


def est_abstention(reponse):
    texte = normaliser(reponse)
    return not re.search(r"\d", texte) and any(f in texte for f in FORMULES_ABSTENTION)


# ---- le contrôle -------------------------------------------------------------------------------------------

def unite_demandee(question):
    q = normaliser(question)
    demandees = {"metres?": ("m", "metre"), "kilometres?": ("km", "kilometre"), "kilogrammes?": ("kg", "kilogramme"),
                 "tonnes?": ("t", "tonne"), "heures?": ("h", "heure"), "minutes?": ("min", "minute")}
    return [acceptees for motif, acceptees in demandees.items() if re.search(rf"\b(?:{motif})\b", q)]


def verifier_origine(question, reponse, observations):
    """Rattache chaque nombre annoncé à une source. Renvoie un `Verdict` immuable."""
    faits, titres = extraire_faits(observations)
    calculs = extraire_calculs(observations)
    connues, inconnues = entites_de_la_question(question, titres)
    passages = [(t.strip(), x) for outil, _, contenu in observations if outil == "chercher"
                for _, t, x in PASSAGE.findall(contenu)]
    liees = entites_par_relation(question, passages, connues)
    admises = set(connues) | liees
    if not reponse.strip():
        return Verdict("rejet", (Anomalie("reponse_vide", "La réponse est vide."),), (), (), connues, inconnues)

    if est_abstention(reponse):
        drapeaux = ()
        if connues and not inconnues:
            drapeaux = (Drapeau("abstention_a_examiner", "Abstention alors que les passages des entités demandées "
                                                         f"({', '.join(connues)}) sont présents."),)
        return Verdict("abstention", (), drapeaux, (), connues, inconnues)

    anomalies, rattachements = [], []
    drapeaux, liees_utilisees = [], set()
    nombres_question = nombres_du_texte(question)
    resultats = [(o, r) for o, _, rs in calculs for r in rs]

    def source_question(valeur):
        return [Source("question", valeur=n) for n in nombres_question if proche(n, valeur)]

    def signaler_entite(valeur, sources):
        titres_fait = {s.titre for s in sources if s.type == "fait"}
        if sources and all(s.type == "fait" for s in sources) and not titres_fait & admises:
            anomalies.append(Anomalie("entite_non_demandee",
                                      f"{valeur:g} vient de {', '.join(sorted(titres_fait))}, "
                                      f"absent(s) de la question ({', '.join(connues) or 'aucune entité reconnue'}).",
                                      valeur, tuple(sources)))
        elif titres_fait & liees and not titres_fait & set(connues):
            liees_utilisees.update(titres_fait & liees)

    # 1. valeurs annoncées (nombre + unité)
    annoncees = valeurs_avec_unite(reponse)
    for valeur, unite in annoncees:
        grandeur, facteur = UNITES[unite]
        memes_unites = [f for f in faits if UNITES[f.unite][0] == grandeur and proche(valeur * facteur, f.valeur * UNITES[f.unite][1])]
        par_calcul = [Source("calcul", o, valeur=r) for o, r in resultats
                      if any(proche(valeur, r * k) for k in (1, 1000, 1 / 1000, 60, 1 / 60))]
        par_question = source_question(valeur)
        sources = tuple(memes_unites + par_calcul + par_question)
        if sources:
            rattachements.append(Rattachement("annoncee", valeur, unite, sources))
            if not par_calcul and not par_question:
                signaler_entite(valeur, memes_unites)
            continue
        autre_unite = tuple(f for f in faits if proche(valeur, f.valeur))
        derivees = derivations(valeur, unite, faits)
        if derivees:
            admissibles = [d for d in derivees if all(f.titre in admises for f in d[1])]
            retenues = admissibles or derivees
            sources = tuple(Source("derive", f.observation, f.passage, f.titre, f.valeur, f.unite, operation)
                            for operation, operandes in retenues for f in operandes)
            rattachements.append(Rattachement("annoncee", valeur, unite, sources))
            if admissibles:
                detail = " ; ".join(f"{operation} [" + ", ".join(f"{f.observation} [{f.passage}] {f.titre}" for f in operandes)
                                    + "]" for operation, operandes in admissibles)
                drapeaux.append(Drapeau("calcul_de_tete", f"{valeur:g} {unite} = {detail} (opération non outillée, "
                                        "toutes les dérivations possibles listées) : la pertinence n'est pas vérifiée."))
                liees_utilisees.update({f.titre for _, ops in admissibles for f in ops} & liees - set(connues))
            else:
                titres_op = sorted({f.titre for _, ops in derivees for f in ops})
                anomalies.append(Anomalie("entite_non_demandee",
                                          f"{valeur:g} dérive de {', '.join(titres_op)}, absent(s) de la question "
                                          f"({', '.join(connues) or 'aucune entité reconnue'}).", valeur, sources))
            continue
        rattachements.append(Rattachement("annoncee", valeur, unite, ()))
        if autre_unite:
            anomalies.append(Anomalie("unite_incoherente", f"{valeur:g} {unite} : ce nombre existe avec une autre "
                                      "unité dans les passages.", valeur, autre_unite))
        else:
            anomalies.append(Anomalie("nombre_non_observe", f"{valeur:g} {unite} n'apparaît dans aucune "
                                      "observation ni dans la question.", valeur))

    # 2. opérandes des calculs
    precedents = []
    for observation, argument, rs in calculs:
        for operande in (abs(float(n)) for n in re.findall(r"\d+(?:\.\d+)?", argument)):
            sources = tuple([f for f in faits if proche(operande, f.valeur)] + source_question(operande)
                            + [Source("calcul", o, valeur=r) for o, r in precedents if proche(operande, r)])
            if not sources and any(proche(operande, c) for c in CONSTANTES):
                sources = (Source("constante", valeur=operande),)
            rattachements.append(Rattachement("operande", operande, "", sources))
            if not sources:
                anomalies.append(Anomalie("operande_non_source", f"{operande:g} dans « {argument} » ({observation}) "
                                          "n'a aucune source.", operande))
            else:
                signaler_entite(operande, [s for s in sources])
        precedents += [(observation, r) for r in rs]

    # 3. entité inconnue, unité
    if annoncees or calculs:
        for nom in inconnues:
            anomalies.append(Anomalie("entite_inconnue", f"« {nom} » est citée dans la question mais absente des "
                                      "passages, et la réponse annonce un nombre."))
    demandees = unite_demandee(question)
    if demandees and not any(normaliser_unite(u) in acceptees for acceptees in demandees for _, u in annoncees):
        anomalies.insert(0, Anomalie("unite_absente", "La question demande une unité que la réponse ne donne pas."))

    drapeaux += [Drapeau("entite_par_relation", f"« {t} » est admis comme entité demandée : la question la désigne par "
                 "une relation (« la lune de X ») que le passage confirme.") for t in sorted(liees_utilisees)]
    classe = "rejet" if anomalies else "accepte"
    return Verdict(classe, tuple(anomalies), tuple(drapeaux), tuple(rattachements), connues, inconnues)
