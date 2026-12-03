"""
fabriques — la SEULE table des implémentations installables par un humain. EXPÉRIMENTAL
=======================================================================================

Le fichier de persistance ne contient jamais de code : au rechargement, `registre_persistant.charger` reconstruit les
fonctions uniquement depuis `INSTALLES`, écrite et relue par un humain. Une capacité absente d'ici n'est pas chargée.

`chercher_fichiers` n'expose ici que le mode `nom`, par un ADAPTATEUR. Ce qu'il fait et ne fait pas :
- il refuse tout argument dont le premier jeton n'est pas exactement `nom`, AVANT tout appel à l'implémentation ;
- il ne corrige RIEN dans `chercher_fichiers.py` : le mode `contenu` existe toujours dans ce code, et les corrections
  proposées (`chercher_fichiers_revue_a_appliquer.md`) ne sont pas appliquées. Seul l'adaptateur est enregistré ;
- il ne garantit pas la confidentialité : les noms de fichiers sont déjà une information, les exclusions de noms
  sensibles sont un filet, pas une garantie.

Empreinte : `empreinte_fonction` ne hache pas les fonctions de la fermeture. L'adaptateur referme donc la racine et le
SHA-256 du source de `chercher_fichiers.py` (deux chaînes) : changer l'un ou l'autre change l'empreinte, et le
rechargement est refusé.
"""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chercher_fichiers as CF

DEPOT = HERE.parents[2]
DOSSIER_MEMOIRE = DEPOT / "models" / "capacites"
CHEMIN_MEMOIRE = DOSSIER_MEMOIRE / "capacites_autorisees.json"
RACINE_PROJET = DOSSIER_MEMOIRE / "projet_demo"
SYNTAXE_NOM = ("nom <motif>, ex. nom postgresql ; options facultatives après le motif : profondeur=N (1 à 5) et max=N (1 à 50), "
                "ex. nom postgresql profondeur=3 ; racine facultative (seule valeur : projet), inutile de l'écrire")
REFUS_MODE = "REFUSÉ : seul le mode « nom » est exposé"


def creer_chercher_fichiers_nom(racine):
    """Renvoie la fonction 06.5 `texte -> str` de la capacité `chercher_fichiers`, limitée au mode `nom`."""
    racine = str(racine)
    sha_implementation = hashlib.sha256(Path(CF.__file__).read_bytes()).hexdigest()
    _, sous_jacente = CF.creer_chercher_fichiers({"projet": racine})
    liaison = (racine, sha_implementation)

    def chercher_fichiers_nom(texte):
        if not liaison or type(texte) is not str:       # `liaison` : référencée pour entrer dans l'empreinte
            return REFUS_MODE
        jetons = texte.split()
        if not jetons or jetons[0] != "nom":
            return REFUS_MODE
        return sous_jacente(texte)

    return chercher_fichiers_nom


INSTALLES = {"chercher_fichiers": lambda: creer_chercher_fichiers_nom(RACINE_PROJET)}
