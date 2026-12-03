"""
10_diag_linux — socle : outils système en lecture seule, en liste fermée
=======================================================================

Ce module est le socle de l'agent de diagnostic. Il ne contient AUCUN modèle de langage. Il garantit que ce que
le modèle peut déclencher est limité à quatre commandes fixes :

| outil    | commande exécutée                                     | arguments que le modèle peut choisir     |
|----------|-------------------------------------------------------|------------------------------------------|
| uptime   | uptime                                                | aucun                                    |
| free     | free -m                                               | aucun                                    |
| df       | df -P -k                                              | aucun                                    |
| ps       | ps -eo pid,user,pcpu,pmem,rss,etime,comm --sort=-<t>  | tri ∈ {cpu, memoire} ; n entier de 1 à 20 |

Garanties (testées) :
- le modèle ne fournit jamais une commande, une option ou un chemin : seulement un nom d'outil et, pour `ps`,
  deux paramètres dont les valeurs sont validées strictement (liste fermée, ou entier borné) ;
- `subprocess.run` reçoit une LISTE d'arguments, jamais `shell=True` ; le binaire est un chemin absolu cherché
  dans /usr/bin puis /bin (le PATH de l'appelant n'est pas utilisé) ;
- environnement minimal (`LC_ALL=C`, PATH fixe), entrée standard fermée, délai maximal, sortie tronquée ;
- ni sudo, ni SSH, ni écriture : les quatre commandes ne font que lire.

Un `Resultat` conserve la sortie brute, l'erreur, le code retour, et des `donnees` structurées quand l'analyse
réussit (`None` sinon : la sortie brute reste la référence). Les sorties sont des DONNÉES non fiables
(un nom de processus peut contenir n'importe quoi) : elles ne sont jamais des consignes.
"""

import os
import subprocess
import time
from dataclasses import dataclass, field

DOSSIERS_BINAIRES = ("/usr/bin", "/bin")
ENVIRONNEMENT = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C"}
DELAI_S = 10
OCTETS_MAX = 20_000
STATUTS = ("ok", "echec", "delai", "refuse", "inconnu", "indisponible")


@dataclass(frozen=True)
class Resultat:
    outil: str
    statut: str                  # ok | echec (code ≠ 0) | delai | refuse (arguments) | inconnu | indisponible
    arguments: dict = field(default_factory=dict)
    commande: tuple = ()
    code_retour: int = None
    sortie: str = ""
    erreur: str = ""
    tronque: bool = False
    duree_s: float = 0.0
    donnees: object = None       # structure exploitable, ou None si l'analyse a échoué

    @property
    def reussi(self):
        return self.statut == "ok"


@dataclass(frozen=True)
class Parametre:
    """Un paramètre autorisé : soit une liste fermée de valeurs (`choix`), soit un entier borné."""
    nom: str
    choix: tuple = ()
    minimum: int = None
    maximum: int = None
    defaut: object = None

    def valider(self, valeur):
        """Renvoie (valeur, '') ou (None, motif). Types exacts : ni booléen, ni flottant, ni chaîne numérique."""
        if self.choix:
            if type(valeur) is not str or valeur not in self.choix:
                return None, f"« {self.nom} » doit valoir l'une des valeurs {list(self.choix)}"
            return valeur, ""
        if type(valeur) is not int or not self.minimum <= valeur <= self.maximum:
            return None, f"« {self.nom} » doit être un entier entre {self.minimum} et {self.maximum}"
        return valeur, ""


@dataclass(frozen=True)
class Outil:
    nom: str
    description: str
    binaire: str                          # nom nu, résolu dans DOSSIERS_BINAIRES
    argv_fixe: tuple                      # options fixes, écrites ici et jamais fournies par le modèle
    parametres: tuple = ()
    construire: object = None             # (arguments validés) -> options supplémentaires, calculées par nous
    analyser: object = None               # (sortie brute) -> données structurées


# ---- analyse de la sortie ------------------------------------------------------------------------------------

def analyser_uptime(sortie):
    import re
    m = re.search(r"up\s+(.+?),\s+(\d+)\s+users?,\s+load average:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)", sortie)
    if not m:
        return None
    return {"duree_fonctionnement": m.group(1).strip(), "utilisateurs": int(m.group(2)),
            "charge_1m": float(m.group(3)), "charge_5m": float(m.group(4)), "charge_15m": float(m.group(5))}


def analyser_free(sortie):
    donnees = {}
    for ligne in sortie.splitlines():
        cols = ligne.split()
        if cols and cols[0] in ("Mem:", "Swap:") and len(cols) >= 4:
            cle = "memoire" if cols[0] == "Mem:" else "swap"
            valeurs = [int(c) for c in cols[1:] if c.lstrip("-").isdigit()]
            noms = ("total_mo", "utilise_mo", "libre_mo", "partage_mo", "cache_mo", "disponible_mo")
            donnees[cle] = dict(zip(noms, valeurs))
    if "memoire" not in donnees or "total_mo" not in donnees["memoire"]:
        return None
    m = donnees["memoire"]
    if m["total_mo"]:
        m["utilise_pct"] = round(100 * (m["total_mo"] - m.get("disponible_mo", m["libre_mo"])) / m["total_mo"], 1)
    return donnees


def analyser_df(sortie):
    lignes = sortie.splitlines()[1:]
    systemes = []
    for ligne in lignes:
        cols = ligne.split(None, 5)
        if len(cols) < 6 or not cols[4].endswith("%") or not (cols[1] + cols[2] + cols[3]).isdigit():
            return None
        systemes.append({"systeme": cols[0], "taille_ko": int(cols[1]), "utilise_ko": int(cols[2]),
                         "disponible_ko": int(cols[3]), "utilise_pct": int(cols[4][:-1]), "monte_sur": cols[5]})
    return systemes or None


def analyser_ps(sortie):
    lignes = sortie.splitlines()[1:]
    processus = []
    for ligne in lignes:
        cols = ligne.split(None, 6)
        if len(cols) < 7 or not cols[0].isdigit():
            return None
        try:
            processus.append({"pid": int(cols[0]), "utilisateur": cols[1], "cpu_pct": float(cols[2]),
                              "memoire_pct": float(cols[3]), "rss_ko": int(cols[4]), "duree": cols[5],
                              "commande": cols[6]})
        except ValueError:
            return None
    return processus or None


def _options_ps(args):
    # le tri et le nombre de lignes sont calculés ici ; `n` est appliqué en Python (pas passé à ps)
    return ("--sort=-pcpu" if args["tri"] == "cpu" else "--sort=-pmem",)


REGISTRE = {o.nom: o for o in (
    Outil("uptime", "Durée de fonctionnement et charge moyenne (1, 5, 15 min).", "uptime", (),
          analyser=analyser_uptime),
    Outil("free", "Mémoire et swap, en Mo.", "free", ("-m",), analyser=analyser_free),
    Outil("df", "Occupation des systèmes de fichiers, en Ko.", "df", ("-P", "-k"), analyser=analyser_df),
    Outil("ps", "Processus les plus gourmands. tri : cpu | memoire ; n : 1 à 20.", "ps",
          ("-eo", "pid,user,pcpu,pmem,rss,etime,comm"),
          parametres=(Parametre("tri", choix=("cpu", "memoire"), defaut="cpu"),
                      Parametre("n", minimum=1, maximum=20, defaut=10)),
          construire=_options_ps, analyser=analyser_ps),
)}


def catalogue(registre=None):
    """Description des outils, pour le futur prompt du modèle (sans aucune commande)."""
    return [{"nom": o.nom, "description": o.description,
             "parametres": {p.nom: (list(p.choix) if p.choix else f"entier {p.minimum}-{p.maximum}")
                            for p in o.parametres}}
            for o in (registre or REGISTRE).values()]


# ---- validation et exécution ---------------------------------------------------------------------------------

def valider_arguments(outil, arguments):
    """Renvoie (arguments complétés par les défauts, '') ou (None, motif). Toute clé inconnue est refusée."""
    if arguments is None:
        arguments = {}
    if type(arguments) is not dict:
        return None, "les arguments doivent être un objet"
    autorises = {p.nom: p for p in outil.parametres}
    inconnus = [k for k in arguments if k not in autorises]
    if inconnus:
        return None, f"argument(s) non autorisé(s) : {[str(k)[:40] for k in inconnus]}"
    valides = {}
    for nom, p in autorises.items():
        valeur, motif = p.valider(arguments[nom]) if nom in arguments else (p.defaut, "")
        if motif:
            return None, motif
        valides[nom] = valeur
    return valides, ""


def trouver_binaire(nom):
    """Chemin absolu du binaire dans les dossiers système fixes, sinon None. `nom` vient du registre, pas du modèle."""
    if os.sep in nom:
        return None
    for dossier in DOSSIERS_BINAIRES:
        chemin = os.path.join(dossier, nom)
        if os.path.isfile(chemin) and os.access(chemin, os.X_OK):
            return chemin
    return None


def executer(nom_outil, arguments=None, registre=None, delai=DELAI_S, octets_max=OCTETS_MAX):
    """Point d'entrée unique. Ne lève jamais : tout échec est un `Resultat` avec un statut explicite."""
    registre = REGISTRE if registre is None else registre
    outil = registre.get(nom_outil) if type(nom_outil) is str else None
    if outil is None:
        return Resultat(str(nom_outil)[:40], "inconnu", erreur="outil hors de la liste autorisée")
    valides, motif = valider_arguments(outil, arguments)
    if valides is None:
        return Resultat(outil.nom, "refuse", erreur=motif)
    binaire = trouver_binaire(outil.binaire)
    if binaire is None:
        return Resultat(outil.nom, "indisponible", valides, erreur=f"binaire « {outil.binaire} » introuvable")
    argv = (binaire, *outil.argv_fixe, *(outil.construire(valides) if outil.construire else ()))
    debut = time.monotonic()
    try:
        p = subprocess.run(list(argv), capture_output=True, timeout=delai, stdin=subprocess.DEVNULL,
                           env=dict(ENVIRONNEMENT), shell=False, check=False)
    except subprocess.TimeoutExpired:
        return Resultat(outil.nom, "delai", valides, argv, erreur=f"délai de {delai} s dépassé",
                        duree_s=round(time.monotonic() - debut, 2))
    except OSError as e:
        return Resultat(outil.nom, "indisponible", valides, argv, erreur=f"{type(e).__name__}: {e}")
    brut = p.stdout.decode("utf-8", "replace")
    tronque = len(p.stdout) > octets_max
    sortie = p.stdout[:octets_max].decode("utf-8", "replace")
    statut = "ok" if p.returncode == 0 else "echec"
    donnees = None
    if statut == "ok" and outil.analyser:
        try:
            donnees = outil.analyser(brut)
        except (ValueError, KeyError, IndexError):
            donnees = None
        if donnees is not None and "n" in valides and isinstance(donnees, list):
            donnees = donnees[:valides["n"]]
    if "n" in valides:
        lignes = brut.splitlines()
        tronque = len(lignes) > valides["n"] + 1
        sortie = "\n".join(lignes[:valides["n"] + 1])
    return Resultat(outil.nom, statut, valides, argv, p.returncode, sortie,
                    p.stderr.decode("utf-8", "replace")[:2000], tronque, round(time.monotonic() - debut, 2), donnees)
