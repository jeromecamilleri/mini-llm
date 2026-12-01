"""
catalogue — SOURCE DE VÉRITÉ centrale des capacités déclarées (écrite et relue par un humain)
=============================================================================================

Ce fichier ne dépend ni de `diag_outils.Outil`, ni de la boucle 06.5. Chaque fournisseur (outils Linux, futur
Git, futur MCP) y est déclaré par une `Capacite` ; la fonction exécutable reste dans le module du fournisseur.

    fournisseur (module) ──déclare──► Capacite (ici) ──► RegistreAutorise ──adapter_065()──► dict de la boucle 06.5
                                                                    └──catalogue_compact()──► prompt de triage

Les capacités Linux ci-dessous DUPLIQUENT volontairement la description de `diag_outils.REGISTRE` : les outils
existants ne sont pas modifiés. Un test de cohérence (`capacites_tests.py`) vérifie que les noms restent
identiques ; un écart de description n'est pas détecté (limite connue, voir README §6).

`CANDIDATES` contient les outils PRÉPARÉS mais NON autorisés : ils ne figurent dans aucun registre actif tant que
l'utilisateur n'a pas relu le code et autorisé l'admission.
"""

from capacites import Capacite
import chercher_fichiers as CF

LINUX = (
    Capacite("uptime", "Durée de fonctionnement et charge moyenne (1, 5, 15 min).", "processeur", ("lire",), syntaxe_argument="tout"),
    Capacite("free", "Mémoire et swap, en Mo.", "memoire", ("lire",), syntaxe_argument="tout"),
    Capacite("df", "Occupation des systèmes de fichiers, en Ko.", "stockage", ("lire", "lister"), syntaxe_argument="tout"),
    Capacite("ps", "Processus les plus gourmands (tri cpu ou memoire, 1 à 20).", "processus", ("lire", "lister"), syntaxe_argument="cpu|memoire [n], ex. memoire 5"),
)

CHERCHER_FICHIERS = Capacite(
    "chercher_fichiers",
    "Cherche un motif littéral dans les noms ou le contenu de fichiers d'une racine autorisée ; "
    "renvoie chemin et numéro de ligne, jamais le contenu.",
    "fichiers", ("lister", "chercher"), CF.PARAMETRES, generique=True,
    syntaxe_argument="<nom|contenu> <motif littéral> [racine=alias] [profondeur=N] [max=N], ex. contenu postgresql")

CANDIDATES = (CHERCHER_FICHIERS,)


def capacites_autorisees():
    """Capacités actives : uniquement celles déclarées par l'humain et en production."""
    return LINUX
