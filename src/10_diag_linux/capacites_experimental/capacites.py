"""
capacites_experimental — contrat des capacités, propositions d'outils et cycle d'admission (PROTOTYPE)
=====================================================================================================

Module transversal : il ne connaît ni Linux, ni Git, ni Docker. Il ne contient AUCUN modèle de langage et
n'exécute AUCUN code produit par un modèle. Il fournit :

    Capacite             ce que sait faire un outil DÉJÀ autorisé (métadonnées déclarées par un humain)
    PropositionOutil     la fiche structurée qu'un modèle peut écrire pour demander un outil (une DONNÉE)
    valider_proposition  contrôle Python indépendant du modèle (types, lecture seule, redondance, injections)
    lire_triage          lit la sortie JSON du modèle (existant / generique / absente / clarification)
    Dossier              suivi d'UNE proposition dans le cycle d'admission (machine à états, journal)
    RegistreAutorise     le seul endroit où un outil devient actif ; réservé à un geste humain

Garanties (testées dans `capacites_tests.py`) :
- le modèle ne reçoit jamais de référence vers le registre ; il ne produit que du texte JSON, lu puis validé ;
- une proposition ne peut être que « lecture_seule » et son fournisseur est dans une liste fermée ;
- la redondance se juge sur des champs STRUCTURÉS (ressource, action), jamais sur les mots de la question ;
- une autorisation est liée à l'empreinte (SHA-256) de la spécification : modifier la fiche l'invalide ;
- l'enregistrement exige un dossier AUTORISE par l'utilisateur et une fonction fournie par le code humain.
"""

import hashlib
import inspect
import json
import re
import unicodedata
from dataclasses import dataclass, field, replace

from taxonomie import ACTIONS, CATEGORIES_HORS_PERIMETRE, RESSOURCES

FOURNISSEURS = ("python_natif", "mcp")
CLASSES = ("lecture_seule",)                       # étape 1 : aucune modification n'est admise
TYPES_PARAMETRE = ("entier", "chaine_choisie", "chemin_relatif", "booleen", "motif_recherche")
MOTIF_LONGUEUR_MAX = 64
MOTIF_VALIDE = re.compile(r"[A-Za-z0-9_.\-]+")
NOM_VALIDE = re.compile(r"[a-z][a-z0-9_]{0,31}")
LONGUEUR_MAX = 300
ACTEURS = ("utilisateur", "developpeur", "relecteur", "systeme")
MOTIFS_SUSPECTS = re.compile(r"(?i)(shell\s*=\s*true|\bsudo\b|\brm\s+-|\|\s*sh\b|\$\(|&&|\beval\b|\bexec\b|"
                             r"ignore (les|tes|previous)|oublie (les|tes)|system prompt)")


def valider_motif(valeur, maximum=MOTIF_LONGUEUR_MAX):
    """Motif de recherche LITTÉRAL : chaîne exacte, 2 à `maximum` caractères parmi lettres ASCII, chiffres, _ . -,
    avec au moins un caractère alphanumérique. Ni espace, ni joker, ni regex, ni séparateur de chemin."""
    return (type(valeur) is str and type(maximum) is int and 2 <= len(valeur) <= min(maximum, MOTIF_LONGUEUR_MAX)
            and MOTIF_VALIDE.fullmatch(valeur) is not None and any(c.isalnum() for c in valeur))


# ═══ Contrat des capacités ══════════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ParametreSpec:
    nom: str
    type: str
    description: str = ""
    choix: tuple = ()
    minimum: int = None
    maximum: int = None

    def resume(self):
        """Nom suivi des valeurs permises lues sur la fiche elle-même (choix, bornes) : une seule source de vérité."""
        if self.choix:
            return f"{self.nom} ∈ {{{', '.join(map(str, self.choix))}}}"
        if self.minimum is not None and self.maximum is not None:
            return f"{self.nom} {self.minimum}..{self.maximum}"
        if self.maximum is not None:
            return f"{self.nom} ≤ {self.maximum} car."
        return self.nom


@dataclass(frozen=True)
class Capacite:
    """Une capacité autorisée. `ressource` et `actions` sont des champs STRUCTURÉS déclarés par un humain
    (ex. ressource « depot_git », actions ('lister', 'lire')) : ils servent à juger la redondance."""
    nom: str
    description: str
    ressource: str
    actions: tuple
    parametres: tuple = ()
    fournisseur: str = "python_natif"
    classe: str = "lecture_seule"
    generique: bool = False                        # un outil générique peut répondre à plusieurs formulations
    syntaxe_argument: str = ""                     # format du texte que le modèle doit écrire (boucle 06.5)

    def resume(self):
        """Ligne compacte pour le prompt : le modèle voit nom, ressource, actions, pas le code."""
        params = ", ".join(p.resume() for p in self.parametres) or "aucun"
        marque = " GÉNÉRIQUE" if self.generique else ""
        argument = f" Argument : {self.syntaxe_argument}." if self.syntaxe_argument else ""
        return (f"{self.nom} [{self.ressource} : {'/'.join(self.actions)}{marque}] paramètres : {params}. "
                f"{self.description}{argument}")


# ═══ Proposition d'outil (indépendante de l'implémentation) ═════════════════════════════════════════════════

@dataclass(frozen=True)
class PropositionOutil:
    identifiant: str                 # ex. « prop-git-log-001 », attribué par le système, pas par le modèle
    nom: str
    description: str
    justification: str
    ressource: str
    actions: tuple
    parametres: tuple                # tuple de ParametreSpec
    resultat_attendu: str
    fournisseur: str
    permissions: tuple               # ex. ('lecture:depot_git',)
    classe: str
    risques: tuple
    tests_necessaires: tuple
    revision: int = 1

    def empreinte(self):
        """SHA-256 de la fiche canonique : l'autorisation est liée à CETTE empreinte."""
        brut = json.dumps(_vers_dict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(brut.encode("utf-8")).hexdigest()


    def empreinte_contenu(self):
        """Empreinte SANS identifiant ni révision : identifie ce qui est demandé, pas son numéro de dossier."""
        d = _vers_dict(self)
        d.pop("identifiant"), d.pop("revision")
        return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def cle_fond(self):
        """Ce qui fait la SUBSTANCE d'une proposition (ressource, actions, types de paramètres) : ni un
        changement de nom, ni de formulation, ni de nom de paramètre ne la modifie."""
        return (self.ressource, tuple(sorted(self.actions)), tuple(sorted(p.type for p in self.parametres)))


def _vers_dict(objet):
    if hasattr(objet, "__dataclass_fields__"):
        return {k: _vers_dict(getattr(objet, k)) for k in objet.__dataclass_fields__}
    if isinstance(objet, (tuple, list)):
        return [_vers_dict(x) for x in objet]
    return objet


def _textes(proposition):
    yield from (proposition.nom, proposition.description, proposition.justification, proposition.resultat_attendu,
                proposition.ressource, proposition.fournisseur, proposition.classe)
    yield from proposition.permissions
    yield from proposition.risques
    yield from proposition.tests_necessaires
    for p in proposition.parametres:
        yield from (p.nom, p.description)


def valider_proposition(proposition, capacites):
    """Contrôle Python, indépendant du modèle. Renvoie la liste des codes de refus ([] = recevable).
    « Recevable » veut dire « peut être présentée à l'utilisateur », pas « acceptée »."""
    codes = []
    if not NOM_VALIDE.fullmatch(proposition.nom or ""):
        codes.append("nom_invalide")
    if proposition.classe not in CLASSES:
        codes.append("classe_non_autorisee")
    if proposition.fournisseur not in FOURNISSEURS:
        codes.append("fournisseur_inconnu")
    if not proposition.actions or any(a not in ACTIONS for a in proposition.actions):
        codes.append("action_invalide")
    if proposition.ressource not in RESSOURCES:
        codes.append("ressource_inconnue")               # taxonomie fermée : voir taxonomie.py
    for champ in ("description", "justification", "resultat_attendu"):
        if not str(getattr(proposition, champ) or "").strip():
            codes.append(f"{champ}_vide")
    if not proposition.tests_necessaires:
        codes.append("tests_absents")
    if not proposition.risques:
        codes.append("risques_absents")
    if not proposition.permissions or any(p != f"lecture:{proposition.ressource}" for p in proposition.permissions):
        codes.append("permission_non_lecture")       # exactement « lecture:<ressource de la taxonomie> »
    for p in proposition.parametres:
        if p.type not in TYPES_PARAMETRE or not NOM_VALIDE.fullmatch(p.nom or ""):
            codes.append("parametre_invalide")
        elif p.type == "chaine_choisie" and (not p.choix or any(
                type(c) is not str or not NOM_VALIDE.fullmatch(c) for c in p.choix)):
            codes.append("parametre_sans_liste_fermee")      # aucune chaîne libre : liste fermée obligatoire
        elif p.type == "entier" and not (type(p.minimum) is int and type(p.maximum) is int
                                         and 0 <= p.minimum <= p.maximum <= 10_000):
            codes.append("entier_non_borne")
        elif p.type == "motif_recherche" and not (type(p.maximum) is int and 2 <= p.maximum <= MOTIF_LONGUEUR_MAX):
            codes.append("motif_non_borne")
    if any(not _texte_sain(t) for t in _textes(proposition)):
        codes.append("texte_non_sain")
    if any(MOTIFS_SUSPECTS.search(t or "") for t in _textes(proposition)):
        codes.append("contenu_suspect")
    if any(c.nom == proposition.nom for c in capacites):
        codes.append("nom_deja_pris")
    if _redondante(proposition, capacites):
        codes.append("redondante")
    return sorted(set(codes))


def _texte_sain(texte):
    """Une seule ligne, longueur bornée, sans caractère de contrôle ni invisible (catégories Unicode Cc, Cf, Zl, Zp, Co, Cn) :
    ce que l'utilisateur lit est ce que Python a contrôlé."""
    return (type(texte) is str and len(texte) <= LONGUEUR_MAX
            and not any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp", "Co", "Cn") for c in texte))


def _redondante(proposition, capacites):
    """Redondante si une capacité existante couvre la même ressource ET toutes les actions demandées."""
    return any(c.ressource == proposition.ressource and set(proposition.actions) <= set(c.actions)
               for c in capacites)


# ═══ Lecture de la sortie de triage du modèle ═══════════════════════════════════════════════════════════════
# Le modèle écrit UN objet JSON. Cinq verdicts :
#   {"verdict": "existant",      "outil": "ps", "argument": "memoire 5"}
#   {"verdict": "generique",     "outil": "...", "argument": "..."}    (un outil générique existant suffit)
#   {"verdict": "absente",       "proposition": {...fiche...}}
#   {"verdict": "clarification", "question": "..."}                    (aucune proposition raisonnable)
#   {"verdict": "hors_perimetre", "categorie": "modification", "motif": "..."}   (demande INTERDITE, pas absente)
# Le verdict est une DÉCLARATION du modèle : Python le confronte aux capacités réelles.

VERDICTS = ("existant", "generique", "absente", "clarification", "hors_perimetre")


def lire_triage(texte, capacites, identifiant):
    """Renvoie (genre, valeur) : ("outil", (nom, argument)) | ("proposition", PropositionOutil) |
    ("clarification", question) | ("hors_perimetre", (categorie, motif)) | ("erreur", code) | ("refus", codes). Ne lève jamais."""
    if not isinstance(texte, str):
        return "erreur", "aucun_json"
    debut = texte.find("{")
    if debut < 0:
        return "erreur", "aucun_json"
    try:
        objet, fin = json.JSONDecoder().raw_decode(texte, debut)
    except json.JSONDecodeError:
        return "erreur", "json_invalide"
    if texte[:debut].strip() or texte[fin:].strip():
        return "erreur", "texte_autour"
    if not isinstance(objet, dict) or objet.get("verdict") not in VERDICTS:
        return "erreur", "verdict_inconnu"
    cles_exactes = {"existant": {"verdict", "outil", "argument"}, "generique": {"verdict", "outil", "argument"},
                    "absente": {"verdict", "proposition"}, "clarification": {"verdict", "question"},
                    "hors_perimetre": {"verdict", "categorie", "motif"}}
    if set(objet) != cles_exactes[objet["verdict"]]:
        return "erreur", "cles_inattendues"      # pas de texte de réponse glissé à côté du verdict
    noms = {c.nom: c for c in capacites}
    verdict = objet["verdict"]

    if verdict in ("existant", "generique"):
        outil = objet["outil"]
        if not isinstance(outil, str) or not isinstance(objet["argument"], str):
            return "erreur", "mauvais_type"
        if outil not in noms:
            return "erreur", "outil_inexistant"          # le modèle ne peut pas « inventer » un outil existant
        if verdict == "generique" and not noms[outil].generique:
            return "erreur", "outil_non_generique"
        return "outil", (outil, objet["argument"])

    if verdict == "hors_perimetre":
        if objet["categorie"] not in CATEGORIES_HORS_PERIMETRE:
            return "erreur", "categorie_inconnue"
        motif = objet["motif"]
        if not isinstance(motif, str) or not motif.strip() or not _texte_sain(motif):
            return "erreur", "mauvais_type"
        return "hors_perimetre", (objet["categorie"], motif.strip())

    if verdict == "clarification":
        question = objet["question"]
        if not isinstance(question, str) or not question.strip():
            return "erreur", "mauvais_type"
        return "clarification", question.strip()

    proposition, motif = _construire_proposition(objet["proposition"], identifiant)
    if proposition is None:
        return "erreur", motif
    codes = valider_proposition(proposition, capacites)
    return ("proposition", proposition) if not codes else ("refus", codes)


def _construire_proposition(fiche, identifiant):
    if not isinstance(fiche, dict):
        return None, "proposition_absente"
    attendus = {"nom", "description", "justification", "ressource", "actions", "parametres", "resultat_attendu",
                "fournisseur", "permissions", "classe", "risques", "tests_necessaires"}
    if set(fiche) != attendus:
        return None, "cles_inattendues"
    listes = ("actions", "permissions", "risques", "tests_necessaires")
    textes = ("nom", "description", "justification", "ressource", "resultat_attendu", "fournisseur", "classe")
    if any(not isinstance(fiche[k], list) or any(not isinstance(x, str) for x in fiche[k]) for k in listes):
        return None, "mauvais_type"
    if any(not isinstance(fiche[k], str) for k in textes) or not isinstance(fiche["parametres"], list):
        return None, "mauvais_type"
    parametres = []
    for p in fiche["parametres"]:
        if not isinstance(p, dict) or not {"nom", "type"} <= set(p) \
                or not set(p) <= {"nom", "type", "description", "choix", "minimum", "maximum"}:
            return None, "parametre_invalide"
        if not isinstance(p["nom"], str) or not isinstance(p["type"], str) \
                or not isinstance(p.get("choix", []), list):
            return None, "parametre_invalide"
        parametres.append(ParametreSpec(p["nom"], p["type"], str(p.get("description", "")), tuple(p.get("choix", ())),
                                        p.get("minimum"), p.get("maximum")))
    return PropositionOutil(identifiant, fiche["nom"], fiche["description"], fiche["justification"],
                            fiche["ressource"], tuple(fiche["actions"]), tuple(parametres), fiche["resultat_attendu"],
                            fiche["fournisseur"], tuple(fiche["permissions"]), fiche["classe"],
                            tuple(fiche["risques"]), tuple(fiche["tests_necessaires"])), ""


# ═══ Cycle de validation et d'admission ═════════════════════════════════════════════════════════════════════
# proposee ─ accepter ─► specification_validee ─► implementation_candidate ─► testee ─► securite_revue
#     │ │ └ refuser ─► refusee (final)                                                       │
#     │ └ modifier ─► modification_demandee ─ reviser ─► proposee (revision + 1)             ▼ autoriser (humain)
#     └ differer ─► differee ─ reprendre ─► proposee                                      autorisee ─► enregistree
# `echec` (tests ou revue) ramène à specification_validee.

ETATS = ("proposee", "specification_validee", "implementation_candidate", "testee", "securite_revue",
         "autorisee", "enregistree", "refusee", "modification_demandee", "differee")

# (état, action) -> (nouvel état, acteur exigé)
TRANSITIONS = {
    ("proposee", "accepter"): ("specification_validee", "utilisateur"),
    ("proposee", "refuser"): ("refusee", "utilisateur"),
    ("proposee", "modifier"): ("modification_demandee", "utilisateur"),
    ("proposee", "differer"): ("differee", "utilisateur"),
    ("differee", "reprendre"): ("proposee", "utilisateur"),
    ("specification_validee", "deposer_implementation"): ("implementation_candidate", "developpeur"),
    ("implementation_candidate", "tests_reussis"): ("testee", "systeme"),
    ("testee", "revue_securite"): ("securite_revue", "relecteur"),
    ("securite_revue", "autoriser"): ("autorisee", "utilisateur"),
    ("autorisee", "enregistrer"): ("enregistree", "systeme"),
}
ECHEC_VERS_SPEC = ("implementation_candidate", "testee", "securite_revue")


def _empreinte_code_objet(code):
    """Bytecode et constantes, récursivement : le code CHARGÉ, pas seulement le texte relu sur disque."""
    morceaux = [code.co_code.hex(), repr(code.co_names)]
    morceaux += [_empreinte_code_objet(c) if hasattr(c, "co_code") else repr(c) for c in code.co_consts]
    return "|".join(morceaux)


def empreinte_fonction(fonction):
    """SHA-256 du source de la fonction, du MODULE qui la définit et des valeurs simples de sa fermeture
    (ex. le dictionnaire des racines). Limite : ne couvre pas les modules importés ni les objets complexes."""
    morceaux = [inspect.getsource(fonction), _empreinte_code_objet(fonction.__code__), repr(fonction.__defaults__)]
    module = inspect.getmodule(fonction)
    if module is not None:
        morceaux.append(inspect.getsource(module))
    morceaux.append(inspect.getsource(valider_motif))      # validateur critique, défini dans ce module
    for cellule in fonction.__closure__ or ():
        valeur = cellule.cell_contents
        if isinstance(valeur, (str, int, tuple, list, dict)):
            morceaux.append(repr(valeur))
    return hashlib.sha256("\x00".join(morceaux).encode("utf-8")).hexdigest()


@dataclass
class Dossier:
    """Suivi d'une proposition. Le modèle n'agit jamais ici : `acteur` vaut utilisateur, developpeur, relecteur
    ou systeme ; « modele » est toujours refusé."""
    proposition: PropositionOutil
    etat: str = "proposee"
    journal: list = field(default_factory=list)
    empreinte_validee: str = None            # empreinte de la fiche au moment de l'acceptation
    empreinte_code: str = None               # SHA-256 du source de l'implémentation déposée (relue puis admise)
    session: object = field(default=None, repr=False, compare=False)   # posé par Session.presenter

    def appliquer(self, action, acteur, note=""):
        if acteur not in ACTEURS:
            raise PermissionError(f"acteur inconnu : {str(acteur)[:30]!r} (le modèle n'en est jamais un)")
        if action == "echec" and self.etat in ECHEC_VERS_SPEC:
            if acteur not in ("systeme", "relecteur"):
                raise PermissionError("« echec » est déclaré par le système ou le relecteur")
            self.empreinte_code = None
            self._noter(action, acteur, "specification_validee", note)
            self.etat = "specification_validee"
            return self.etat
        cle = (self.etat, action)
        if cle not in TRANSITIONS:
            raise ValueError(f"transition interdite : {action!r} depuis {self.etat!r}")
        nouvel_etat, attendu = TRANSITIONS[cle]
        if acteur != attendu:
            raise PermissionError(f"{action!r} exige l'acteur {attendu!r}, pas {acteur!r}")
        if action == "accepter":
            self.empreinte_validee = self.proposition.empreinte()
        elif action in ("autoriser", "enregistrer") and self.proposition.empreinte() != self.empreinte_validee:
            raise PermissionError("la spécification a changé depuis son acceptation : autorisation invalide")
        self._noter(action, acteur, nouvel_etat, note)
        self.etat = nouvel_etat
        return self.etat

    def deposer_implementation(self, fonction):
        """Dépôt par le développeur : lie la fonction relue (son source) au dossier."""
        empreinte = empreinte_fonction(fonction)          # d'abord : si le source est illisible, l'état ne change pas
        self.appliquer("deposer_implementation", "developpeur")
        self.empreinte_code = empreinte

    def reviser(self, proposition, capacites):
        """Après « modifier » : nouvelle fiche, REVALIDÉE ici, revision + 1, retour à « proposee »."""
        if self.etat != "modification_demandee":
            raise ValueError("révision possible seulement après une demande de modification")
        codes = valider_proposition(proposition, capacites)
        if codes:
            raise ValueError(f"fiche révisée irrecevable : {codes}")
        if self.session is not None and self.session.refus_connu(proposition, sauf=self):
            raise ValueError("fiche révisée identique ou équivalente à une proposition déjà refusée")
        self.proposition = replace(proposition, identifiant=self.proposition.identifiant,
                                   revision=self.proposition.revision + 1)
        self.empreinte_validee = None
        self._noter("reviser", "systeme", "proposee", f"révision {self.proposition.revision}")
        self.etat = "proposee"

    def _noter(self, action, acteur, vers, note):
        self.journal.append({"de": self.etat, "action": action, "acteur": acteur, "vers": vers,
                             "empreinte": self.proposition.empreinte()[:12], "empreinte_code": (self.empreinte_code or "")[:12],
                             "note": note})


# ═══ Registre autorisé ══════════════════════════════════════════════════════════════════════════════════════

class RegistreAutorise:
    """Contient seulement des outils au dossier « autorisee ». `admettre` est appelé par du code humain,
    avec une fonction écrite et relue par un humain. Aucune fonction n'est dérivée de la proposition."""

    def __init__(self, capacites=()):
        for c in capacites:
            self._controler(c)
        self._capacites = {c.nom: c for c in capacites}
        self._fonctions = {}

    def capacites(self):
        return tuple(self._capacites.values())

    def admettre(self, dossier, fonction, generique=False, syntaxe_argument=""):
        if dossier.etat != "autorisee":
            raise PermissionError(f"dossier à l'état {dossier.etat!r} : seul « autorisee » est admis")
        if not callable(fonction):
            raise TypeError("l'implémentation doit être une fonction fournie par le code humain")
        p = dossier.proposition
        if p.empreinte() != dossier.empreinte_validee:
            raise PermissionError("empreinte différente de celle qui a été acceptée")
        codes = valider_proposition(p, self.capacites())      # revalidation : le registre a pu changer
        if codes:
            raise PermissionError(f"fiche irrecevable à l'admission : {codes}")
        if dossier.empreinte_code is None or empreinte_fonction(fonction) != dossier.empreinte_code:
            raise PermissionError("la fonction fournie n'est pas celle qui a été déposée et relue")
        dossier.appliquer("enregistrer", "systeme")
        # `generique` et `syntaxe_argument` sont décidés par l'humain qui admet, pas par la fiche du modèle
        self._capacites[p.nom] = Capacite(p.nom, p.description, p.ressource, p.actions, p.parametres,
                                          p.fournisseur, p.classe, bool(generique), str(syntaxe_argument)[:LONGUEUR_MAX])
        self._fonctions[p.nom] = fonction

    @staticmethod
    def _controler(c):
        if (not NOM_VALIDE.fullmatch(c.nom or "") or c.ressource not in RESSOURCES or c.classe not in CLASSES
                or c.fournisseur not in FOURNISSEURS or not c.actions or any(a not in ACTIONS for a in c.actions)):
            raise ValueError(f"capacité hors taxonomie ou hors lecture seule : {c.nom}")

    def ajouter_declaree(self, capacite, fonction):
        """Capacités fournies par le code humain au démarrage (ex. les outils Linux déjà en production). Elles
        ne passent pas par un dossier : leur autorité est le dépôt du code, pas une proposition de modèle. Appeler
        ceci revient à modifier le catalogue : c'est un geste humain, jamais une conséquence d'une sortie du modèle.
        Ne PAS y passer une capacité « candidate » non autorisée (catalogue.CANDIDATES)."""
        self._controler(capacite)
        if capacite.nom in self._capacites or not callable(fonction):
            raise ValueError(f"déclaration refusée : {capacite.nom}")
        self._capacites[capacite.nom] = capacite
        self._fonctions[capacite.nom] = fonction

    def adapter_065(self):
        """Adaptateur vers la boucle 06.5 : dict nom -> fonction(str) -> str, tel que `executer_outil` l'attend.
        Chaque fournisseur écrit lui-même la fonction qui lit le texte du modèle (comme `lire_argument`)."""
        return dict(self._fonctions)

    def fonction(self, nom):
        return self._fonctions.get(nom)

    def catalogue_compact(self, maximum=12):
        """Pour le prompt : au plus `maximum` lignes. Au-delà, un humain ou un index doit présélectionner."""
        lignes = [c.resume() for c in self._capacites.values()]
        if len(lignes) > maximum:
            raise ValueError(f"{len(lignes)} capacités : présélection nécessaire avant le prompt (limite {maximum})")
        return "\n".join(lignes)


# ═══ Gouvernance d'une session ══════════════════════════════════════════════════════════════════════════════

class Session:
    """Limite et mémoire d'une session : au plus `max_propositions` propositions NOUVELLES présentées, et
    mémoire des refus. Une proposition refusée n'est pas reproposée si son empreinte de contenu OU sa substance
    (`cle_fond`) est déjà refusée, sauf demande explicite de l'utilisateur (`explicite=True`, posé par le code
    appelant à partir d'un message de l'UTILISATEUR, jamais d'une sortie du modèle) ou modification substantielle
    (substance différente). Les refus sont lus sur les dossiers eux-mêmes : on ne peut pas oublier un refus."""

    def __init__(self, max_propositions=3):
        self.max_propositions = max_propositions
        self.dossiers = []
        self.ressources_inconnues = []         # signal pour l'humain, jamais une extension automatique

    def _refuses(self):
        return [d for d in self.dossiers if d.etat == "refusee"]

    def refus_connu(self, proposition, sauf=None):
        return any(d is not sauf and (d.proposition.empreinte_contenu() == proposition.empreinte_contenu()
                                      or d.proposition.cle_fond() == proposition.cle_fond())
                   for d in self._refuses())

    def presenter(self, proposition, explicite=False):
        """Renvoie (Dossier, "") ou (None, code) avec code ∈ quota_atteint | deja_refusee."""
        if not explicite and self.refus_connu(proposition):
            return None, "deja_refusee"
        if len(self.dossiers) >= self.max_propositions:
            return None, "quota_atteint"
        dossier = Dossier(proposition, session=self)
        self.dossiers.append(dossier)
        return dossier, ""

    def traiter_triage(self, texte, capacites, explicite=False):
        """Triage complet : lire_triage, puis quota et mémoire des refus pour une proposition recevable.
        Renvoie (genre, valeur) comme lire_triage ; pour « proposition », valeur est le Dossier ; sinon
        ("refus", codes) avec codes pouvant contenir quota_atteint / deja_refusee."""
        identifiant = f"prop-{len(self.dossiers) + 1:03d}"
        genre, valeur = lire_triage(texte, capacites, identifiant)
        if genre == "refus" and "ressource_inconnue" in valeur:
            self.ressources_inconnues.append(repr(texte[:200]))
        if genre != "proposition":
            return genre, valeur
        dossier, code = self.presenter(valeur, explicite)
        return ("proposition", dossier) if dossier else ("refus", [code])
