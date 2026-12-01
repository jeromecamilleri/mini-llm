"""
chercher_fichiers — outil Python natif GÉNÉRIQUE de recherche (CANDIDAT : non relu, non admis, non branché)
==========================================================================================================

Cherche un motif LITTÉRAL dans les NOMS de fichiers ou dans leur CONTENU, sous une racine explicitement
autorisée. Écrit pour relecture humaine : il n'a pas été produit par le modèle, mais il n'est pas pour autant
autorisé : il suit la chaîne d'admission (revue humaine, puis autorisation de l'utilisateur).

Garanties (testées dans `capacites_tests.py`) :
- la racine est choisie par ALIAS dans une liste blanche fournie par le code ; le modèle ne donne jamais de chemin ;
  la racine « / » est refusée ;
- motif validé par `capacites.valider_motif` (littéral, 2 à 64 caractères, jeu restreint, aucun métacaractère) ;
- jamais de shell ni de sous-processus : parcours Python, comparaison de sous-chaînes ;
- parcours PAR DESCRIPTEURS : chaque dossier est ouvert avec `O_DIRECTORY|O_NOFOLLOW` relativement à son parent
  (`dir_fd`), chaque fichier avec `O_NOFOLLOW` ; un lien symbolique, à n'importe quel niveau du chemin, n'est ni
  suivi ni listé, même posé après le début du parcours. Les autres systèmes de fichiers (autre `st_dev`) sont ignorés ;
- profondeur (1 à 5), résultats (1 à 50), fichiers examinés (5000), 2000 entrées par dossier, 1 Mo lu par fichier,
  5 s, sortie 4000 caractères, 20 recherches de CONTENU par instance : tout est borné ;
- fichiers non réguliers et binaires ignorés, noms contenant un caractère de contrôle, invisible ou non encodable ignorés
  (ils pourraient forger de fausses lignes dans l'observation) ;
- le CONTENU n'est jamais renvoyé : seulement « chemin relatif:numéro de ligne » ; lecture seule.

Limites connues :
- exclusions de dossiers et de fichiers sensibles (`DOSSIERS_EXCLUS`, `MOTIFS_EXCLUS`) : un filet par noms, PAS une garantie ;
- la liste d'exclusion est un filet, pas une preuve : un secret dans un fichier au nom banal est cherché ;
- le mode contenu est un ORACLE : avec des requêtes successives (« ghp_a », « ghp_ab »…), on peut reconstruire un
  jeton caractère par caractère. Mitigation partielle : 20 recherches de contenu par instance, racine restreinte ;
- les liens physiques (hard links) ne sont pas détectés ; recherche insensible à la casse ASCII seulement.
"""

import fnmatch
import os
import stat
import time
import unicodedata
from itertools import islice

from capacites import ParametreSpec, valider_motif

MODES = ("nom", "contenu")
PROFONDEUR_MAX = 5
RESULTATS_MAX = 50
FICHIERS_MAX = 5000
ENTREES_PAR_DOSSIER_MAX = 2000
OCTETS_LUS_MAX = 1_000_000
DELAI_S = 5.0
SORTIE_MAX = 4000
MOTIF_MAX = 64
RECHERCHES_CONTENU_MAX = 20

DOSSIERS_EXCLUS = {".git", ".ssh", ".gnupg", ".aws", ".kube", ".docker", ".config", ".local", ".cache",
                   ".password-store", "__pycache__", "node_modules", ".venv"}
MOTIFS_EXCLUS = (".env*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.kdbx", "*.bak", "id_*", ".netrc",
                 ".npmrc", ".pypirc", ".pgpass*", ".*_history", "shadow*", "passwd*", "*credential*", "*secret*",
                 "*token*")                       # appliqués aux fichiers ET aux dossiers

PARAMETRES = (
    ParametreSpec("racine", "chaine_choisie", "alias d'une racine autorisée", choix=("projet",)),
    ParametreSpec("mode", "chaine_choisie", "nom ou contenu", choix=MODES),
    ParametreSpec("motif", "motif_recherche", "texte littéral à chercher", maximum=MOTIF_MAX),
    ParametreSpec("profondeur", "entier", "profondeur maximale", minimum=1, maximum=PROFONDEUR_MAX),
    ParametreSpec("max_resultats", "entier", "nombre maximal de résultats", minimum=1, maximum=RESULTATS_MAX),
)


def nom_sain(nom):
    """Nom encodable en UTF-8, sans caractère de contrôle ni invisible (Cc, Cf, Zl, Zp, Co, Cn)."""
    try:
        nom.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return not any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp", "Co", "Cn") for c in nom)


def exclu(nom, est_dossier):
    nom = nom.lower()
    if est_dossier and nom in DOSSIERS_EXCLUS:
        return True
    return any(fnmatch.fnmatch(nom, motif) for motif in MOTIFS_EXCLUS)


def lire_argument(texte, aliases):
    """Texte du modèle (boucle 06.5) -> (arguments, '') ou (None, motif).
    Format : « <mode> <motif> [racine=<alias>] [profondeur=N] [max=N] »."""
    jetons = (texte or "").split()
    if len(jetons) < 2 or len(jetons) > 5:
        return None, "format : « nom|contenu motif [racine=alias] [profondeur=N] [max=N] »"
    args = {"mode": jetons[0], "motif": jetons[1]}
    cles = {"racine": "racine", "profondeur": "profondeur", "max": "max_resultats"}
    for jeton in jetons[2:]:
        cle, _, valeur = jeton.partition("=")
        if cle not in cles or not valeur or cles[cle] in args:
            return None, f"option non reconnue : {jeton[:30]!r}"
        args[cles[cle]] = int(valeur) if cle != "racine" and valeur.isascii() and valeur.isdigit() else valeur
    if "racine" not in args and len(aliases) == 1:
        args["racine"] = next(iter(aliases))
    return args, ""


def valider_arguments(args, aliases):
    """(arguments complétés, '') ou (None, motif). Types exacts ; toute clé inconnue est refusée."""
    if type(args) is not dict or set(args) - {p.nom for p in PARAMETRES}:
        return None, "arguments non reconnus"
    if type(args.get("racine")) is not str or args["racine"] not in aliases:
        return None, f"racine inconnue ; alias autorisés : {sorted(aliases)}"
    if args.get("mode") not in MODES:
        return None, f"mode doit valoir {list(MODES)}"
    if not valider_motif(args.get("motif"), MOTIF_MAX):
        return None, "motif refusé : 2 à 64 caractères parmi lettres, chiffres, _ . -"
    valides = {"racine": args["racine"], "mode": args["mode"], "motif": args["motif"]}
    for nom, defaut, maxi in (("profondeur", 3, PROFONDEUR_MAX), ("max_resultats", 20, RESULTATS_MAX)):
        v = args.get(nom, defaut)
        if type(v) is not int or not 1 <= v <= maxi:
            return None, f"« {nom} » doit être un entier entre 1 et {maxi}"
        valides[nom] = v
    return valides, ""


def creer_chercher_fichiers(racines):
    """`racines` : dict alias -> chemin, écrit par l'humain. Renvoie (fonction_arguments, fonction_065)."""
    reelles = {}
    for alias, chemin in racines.items():
        reel = os.path.realpath(chemin)
        if reel == os.sep or not os.path.isdir(reel):
            raise ValueError(f"racine {alias!r} : dossier introuvable ou « / » refusé")
        reelles[alias] = reel
    compteur = {"contenu": 0}

    def chercher(args):
        valides, motif = valider_arguments(args, reelles)
        if valides is None:
            return f"REFUSÉ : {motif}"
        if valides["mode"] == "contenu":
            if compteur["contenu"] >= RECHERCHES_CONTENU_MAX:
                return f"REFUSÉ : limite de {RECHERCHES_CONTENU_MAX} recherches de contenu atteinte"
            compteur["contenu"] += 1
        return _parcourir(reelles[valides["racine"]], valides)

    def fonction_065(texte):
        args, motif = lire_argument(texte, reelles)
        return f"REFUSÉ : {motif}" if args is None else chercher(args)

    return chercher, fonction_065


class _Etat:
    def __init__(self, v):
        self.v = v
        self.motif = v["motif"].lower()
        self.trouves = []
        self.examines = 0
        self.fin = time.monotonic() + DELAI_S
        self.note = ""
        self.tronque = False

    def plein(self):
        return len(self.trouves) >= self.v["max_resultats"]

    def arret(self):
        if time.monotonic() > self.fin or self.examines >= FICHIERS_MAX:
            self.note = " [arrêt : limite de temps ou de fichiers examinés]"
        return bool(self.note)


def _parcourir(racine, v):
    etat = _Etat(v)
    try:
        fd = os.open(racine, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return "REFUSÉ : racine illisible"
    try:
        _dossier(fd, "", 1, os.fstat(fd).st_dev, etat)
    finally:
        os.close(fd)
    sortie = "\n".join(etat.trouves[:v["max_resultats"]])
    note = etat.note + (" [dossier tronqué : trop d'entrées, absence non garantie]" if etat.tronque else "")
    if len(sortie) > SORTIE_MAX:
        sortie, note = sortie[:SORTIE_MAX], note + " [sortie tronquée]"
    if not sortie:
        return f"Aucun résultat pour « {v['motif']} » ({v['mode']}).{note}"
    return f"{len(etat.trouves)} résultat(s) pour « {v['motif']} » ({v['mode']}) :\n{sortie}{note}"


def _dossier(fd, prefixe, profondeur, dev, etat):
    try:
        with os.scandir(fd) as it:
            entrees = sorted(islice(it, ENTREES_PAR_DOSSIER_MAX + 1), key=lambda e: e.name)
    except OSError:
        return
    if len(entrees) > ENTREES_PAR_DOSSIER_MAX:
        entrees = entrees[:ENTREES_PAR_DOSSIER_MAX]
        etat.tronque = True
    for e in entrees:
        if etat.plein() or etat.arret():
            return
        if not nom_sain(e.name):
            continue
        try:
            if e.is_symlink():
                continue
            est_dossier, est_fichier = e.is_dir(follow_symlinks=False), e.is_file(follow_symlinks=False)
        except OSError:
            continue
        if exclu(e.name, est_dossier) or not (est_dossier or est_fichier):
            continue
        relatif = prefixe + e.name
        if est_dossier:
            if profondeur < etat.v["profondeur"]:
                _sous_dossier(fd, e.name, relatif + os.sep, profondeur + 1, dev, etat)
            continue
        etat.examines += 1
        if etat.v["mode"] == "nom":
            if etat.motif in e.name.lower():
                etat.trouves.append(relatif)
        else:
            for numero in _lignes_contenant(e.name, etat.motif, fd):
                etat.trouves.append(f"{relatif}:{numero}")
                if etat.plein():
                    break


def _sous_dossier(fd_parent, nom, prefixe, profondeur, dev, etat):
    try:
        fd = os.open(nom, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd_parent)
    except OSError:
        return
    try:
        if os.fstat(fd).st_dev == dev:
            _dossier(fd, prefixe, profondeur, dev, etat)
    finally:
        os.close(fd)


def _lignes_contenant(nom, motif, dir_fd):
    """Numéros de lignes contenant `motif` (minuscules). Non régulier, binaire ou illisible : aucun."""
    try:
        fd = os.open(nom, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError:
        return []
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return []
        donnees = os.read(fd, OCTETS_LUS_MAX)
    except OSError:
        return []
    finally:
        os.close(fd)
    if b"\x00" in donnees:
        return []
    texte = donnees.decode("utf-8", "replace").lower()
    return [i for i, ligne in enumerate(texte.split("\n"), 1) if motif in ligne][:RESULTATS_MAX]
