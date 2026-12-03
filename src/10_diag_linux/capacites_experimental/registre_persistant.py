"""
registre_persistant — mémoire des capacités autorisées (métadonnées seulement) et rechargement vérifié. EXPÉRIMENTAL
====================================================================================================================

Un dossier « enregistree » est conservé dans un fichier JSON. Au redémarrage, `charger` reconstruit les capacités
dans un `RegistreAutorise` fourni par l'humain, SANS jamais exécuter ni importer quoi que ce soit venu du fichier.

    JSON (fiche, empreintes, journal)  ──►  contrôles Python  ──►  RegistreAutorise.ajouter_declaree
    table `installes` écrite par un humain : {nom: fabrique}  ──►  fonction recréée, empreinte comparée

Ce que le fichier ne contient pas : du code, un chemin d'import, un nom de module. Une capacité absente de `installes`
n'est pas chargée. Pour chaque entrée, `charger` vérifie :
- la structure exacte (aucune clé en trop ou manquante) ;
- la fiche : reconstruite par le même contrôle de types que les fiches du modèle, empreinte égale à celle qui a été
  acceptée, puis REVALIDÉE (lecture seule, taxonomie, redondance) face aux capacités déjà chargées ;
- l'empreinte du code : la fonction recréée par la fabrique humaine doit avoir l'empreinte déposée, relue et autorisée ;
- le journal : les étapes accepter, déposer, tester, revue, autoriser, enregistrer, par les acteurs prévus, dans l'ordre.
Une entrée refusée n'empêche pas les autres et n'est jamais supprimée du fichier (rien n'est perdu, rien n'est réparé).

Limites déclarées :
- le JSON est modifiable par quiconque écrit sur le disque. Un JSON forgé ne peut rien exposer d'autre que du code DÉJÀ
  installé par un humain (`installes`) et dont l'empreinte correspond, mais il peut en changer la fiche si l'empreinte
  de la fiche est recalculée. Aucune signature : hors périmètre.
- `empreinte_fonction` couvre le module, le bytecode et les valeurs simples de la fermeture (ex. la racine), pas les
  modules importés. Une racine différente au redémarrage donne une empreinte différente : la capacité n'est pas chargée.
- pas de révocation automatique : retirer une capacité est un geste humain (éditer ou supprimer le fichier).
- le journal enregistre un acteur « relecteur » ; ce module ne prouve pas qu'une relecture a réellement eu lieu.
"""

import json
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import capacites as C

VERSION_FORMAT = 1
CLES_ENTREE = {"nom", "fiche", "empreinte_fiche", "empreinte_code", "generique", "syntaxe_argument", "journal",
               "enregistre_le"}
ETAPES = (("accepter", "utilisateur"), ("deposer_implementation", "developpeur"), ("tests_reussis", "systeme"),
          ("revue_securite", "relecteur"), ("autoriser", "utilisateur"), ("enregistrer", "systeme"))
CLES_JOURNAL = {"de", "action", "acteur", "vers", "empreinte", "empreinte_code", "note"}


class ErreurPersistance(Exception):
    """Fichier illisible ou incohérent : on n'écrit rien par-dessus."""


def _lire_brut(chemin):
    chemin = Path(chemin)
    if not chemin.exists():
        return []
    try:
        objet = json.loads(chemin.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ErreurPersistance(f"fichier illisible : {type(e).__name__}") from None
    if (not isinstance(objet, dict) or set(objet) != {"version", "capacites"}
            or objet["version"] != VERSION_FORMAT or not isinstance(objet["capacites"], list)):
        raise ErreurPersistance("format inconnu (version ou clés)")
    return objet["capacites"]


def _ecrire(chemin, entrees):
    """Écriture atomique, droits 0600 : le fichier précédent reste intact tant que le nouveau n'est pas complet."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=chemin.parent, prefix=".capacites_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump({"version": VERSION_FORMAT, "capacites": entrees}, f, ensure_ascii=False, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, chemin)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class MemoireCapacites:
    """Fichier de capacités autorisées. Sans état : chaque appel relit le fichier."""

    def __init__(self, chemin):
        self.chemin = Path(chemin)

    # ── écriture ───────────────────────────────────────────────────────────────────────────────────────────
    def enregistrer(self, dossier, registre):
        """À appeler APRÈS `registre.admettre`. Refuse tout dossier qui n'est pas « enregistree » ou dont le registre
        ne contient pas exactement la capacité et la fonction admises."""
        p = dossier.proposition
        if dossier.etat != "enregistree":
            raise PermissionError(f"dossier à l'état {dossier.etat!r} : seul « enregistree » est conservé")
        capacite = next((c for c in registre.capacites() if c.nom == p.nom), None)
        fonction = registre.fonction(p.nom)
        if capacite is None or not callable(fonction):
            raise PermissionError("la capacité n'est pas dans le registre")
        if p.empreinte() != dossier.empreinte_validee or dossier.empreinte_code is None \
                or C.empreinte_fonction(fonction) != dossier.empreinte_code:
            raise PermissionError("le registre ne contient pas ce qui a été accepté et relu")
        entrees = _lire_brut(self.chemin)
        if any(isinstance(e, dict) and e.get("nom") == p.nom for e in entrees):
            raise ValueError(f"capacité déjà conservée : {p.nom}")
        entrees.append({"nom": p.nom, "fiche": C._vers_dict(p), "empreinte_fiche": p.empreinte(),
                        "empreinte_code": dossier.empreinte_code, "generique": capacite.generique,
                        "syntaxe_argument": capacite.syntaxe_argument,
                        "journal": json.loads(json.dumps(dossier.journal)),
                        "enregistre_le": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        _ecrire(self.chemin, entrees)

    # ── lecture ────────────────────────────────────────────────────────────────────────────────────────────
    def charger(self, registre, installes):
        """Ajoute au `registre` (créé par l'humain) les capacités conservées qui passent tous les contrôles.
        `installes` : {nom: fabrique() -> fonction}, écrite par un humain. Renvoie un rapport
        [{"nom", "statut": "chargee" | "refusee" | "fichier_invalide", "raison"}]. Ne lève jamais."""
        try:
            entrees = _lire_brut(self.chemin)
        except ErreurPersistance as e:
            return [{"nom": None, "statut": "fichier_invalide", "raison": str(e)}]
        rapport = []
        for entree in entrees:
            nom = entree.get("nom") if isinstance(entree, dict) else None
            raison = self._charger_une(entree, registre, installes)
            rapport.append({"nom": nom, "statut": "refusee" if raison else "chargee", "raison": raison})
        return rapport

    def _charger_une(self, entree, registre, installes):
        """'' si chargée, sinon le code du refus."""
        if not isinstance(entree, dict) or set(entree) != CLES_ENTREE:
            return "structure_invalide"
        nom, fiche = entree["nom"], entree["fiche"]
        if (not isinstance(nom, str) or not isinstance(fiche, dict) or fiche.get("nom") != nom
                or not isinstance(entree["generique"], bool) or not isinstance(entree["syntaxe_argument"], str)
                or not all(isinstance(entree[k], str) for k in ("empreinte_fiche", "empreinte_code", "enregistre_le"))):
            return "structure_invalide"
        if not self._journal_complet(entree):
            return "journal_incomplet"
        proposition = self._reconstruire(fiche)
        if proposition is None:
            return "fiche_invalide"
        if proposition.empreinte() != entree["empreinte_fiche"]:
            return "empreinte_fiche_differente"
        if C.valider_proposition(proposition, registre.capacites()):
            return "fiche_irrecevable"
        fabrique = installes.get(nom) if isinstance(installes, dict) else None
        if not callable(fabrique):
            return "fonction_inconnue"
        try:
            fonction = fabrique()
            empreinte = C.empreinte_fonction(fonction) if callable(fonction) else None
        except Exception:
            return "fabrique_en_echec"
        if empreinte is None:
            return "fonction_inconnue"
        if empreinte != entree["empreinte_code"]:
            return "empreinte_code_differente"
        p = proposition
        capacite = C.Capacite(p.nom, p.description, p.ressource, p.actions, p.parametres, p.fournisseur, p.classe,
                              entree["generique"], entree["syntaxe_argument"][:C.LONGUEUR_MAX])
        try:
            registre.ajouter_declaree(capacite, fonction)
        except ValueError:
            return "declaration_refusee"
        return ""

    @staticmethod
    def _reconstruire(fiche):
        """Fiche conservée -> PropositionOutil, par le contrôle de types des fiches du modèle ; None si invalide."""
        if not isinstance(fiche.get("identifiant"), str) or type(fiche.get("revision")) is not int:
            return None
        brut = {k: v for k, v in fiche.items() if k not in ("identifiant", "revision")}
        proposition, _ = C._construire_proposition(brut, fiche["identifiant"])
        return None if proposition is None else replace(proposition, revision=fiche["revision"])

    @staticmethod
    def _journal_complet(entree):
        journal = entree["journal"]
        if (not isinstance(journal, list) or not journal
                or any(not isinstance(j, dict) or set(j) != CLES_JOURNAL for j in journal)):
            return False
        suite = iter((j["action"], j["acteur"]) for j in journal)
        if not all(etape in suite for etape in ETAPES):          # sous-suite ordonnée
            return False
        dernier = journal[-1]
        return (dernier["vers"] == "enregistree" and dernier["empreinte"] == entree["empreinte_fiche"][:12]
                and dernier["empreinte_code"] == entree["empreinte_code"][:12])
