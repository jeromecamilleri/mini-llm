"""
demo_acquisition --simule : cycle complet d'acquisition d'une capacité, SANS modèle de langage. EXPÉRIMENTAL
=============================================================================================================

    demande ─► triage (modèle SCRIPTÉ) ─► « absente » + fiche ─► revue humaine SIMULÉE (modifier, puis accepter)
        ─► dépôt de l'implémentation écrite par un humain ─► contrôles ─► revue de sécurité SIMULÉE ─► autorisation
        ─► admission au registre ─► conservation JSON ─► « redémarrage » (nouveau registre, rechargement vérifié)
        ─► triage : le modèle scripté voit maintenant l'outil dans le catalogue ─► reprise de la demande par l'agent 06.5

Ce que la démonstration montre : la mécanique (états, empreintes, persistance, rechargement, reprise). Ce qu'elle ne
montre PAS : qu'un modèle réel propose une bonne fiche ou choisit l'outil ; que `chercher_fichiers.py` est sûr.
- les décisions humaines et la revue de sécurité sont SCRIPTÉES : la revue réelle de `chercher_fichiers.py` reste à
  faire (corrections différées : `chercher_fichiers_revue_a_appliquer.md`) ; le fichier de persistance est temporaire ;
- le mode `contenu` n'est pas utilisé ; la fiche déclare le seul mode `nom`, mais le code accepte encore `contenu` :
  le refus par le code est une correction différée ;
- aucun appel à Qwen ni à Ollama ; 06.5 est utilisé tel quel (`Agent`, `Outil`, `creer_registre`).

    .venv/bin/python src/10_diag_linux/capacites_experimental/demo_acquisition.py --simule
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "09_agents" / "tools"))

import capacites as C
import catalogue as CAT
import chercher_fichiers as CF
import registre_persistant as RP
import triage as TR
import valider_dossier as VD
from agents_assemble import Agent
from agents_controles import Budget
from agents_registre import Outil, construire_consigne, creer_registre, fonctions

DEMANDE = "Quels fichiers de configuration de ce projet ont un nom qui mentionne PostgreSQL ?"
SYNTAXE = "nom <motif littéral> [racine=alias] [profondeur=N] [max=N], ex. nom postgresql"

FICHE_SPECIALISEE = {   # ce qu'un modèle peut proposer : valide pour Python, mais figée sur la demande
    "nom": "recherche_config_postgresql",
    "description": "Recherche les fichiers de configuration dont le nom mentionne PostgreSQL",
    "justification": "Aucun outil du catalogue ne cherche des fichiers.", "ressource": "fichiers",
    "actions": ["chercher"], "parametres": [{"nom": "motif", "type": "motif_recherche", "maximum": 64}],
    "resultat_attendu": "Liste des fichiers de configuration dont le nom mentionne PostgreSQL",
    "fournisseur": "python_natif", "permissions": ["lecture:fichiers"], "classe": "lecture_seule",
    "risques": ["Les noms de fichiers peuvent révéler des informations sensibles."],
    "tests_necessaires": ["motif invalide refusé"]}

FICHE_GENERIQUE = {     # révision écrite par l'humain : capacité réutilisable, la valeur reste dans la demande
    "nom": "chercher_fichiers",
    "description": "Cherche un motif littéral dans les noms de fichiers d'une racine autorisée ; renvoie les chemins relatifs.",
    "justification": "La demande porte sur la recherche de fichiers, absente du catalogue ; un outil à motif paramétré "
                     "couvre cette demande et d'autres.",
    "ressource": "fichiers", "actions": ["lister", "chercher"],
    "parametres": [{"nom": "racine", "type": "chaine_choisie", "choix": ["projet"]},
                   {"nom": "mode", "type": "chaine_choisie", "choix": ["nom"]},
                   {"nom": "motif", "type": "motif_recherche", "maximum": 64},
                   {"nom": "profondeur", "type": "entier", "minimum": 1, "maximum": 5},
                   {"nom": "max_resultats", "type": "entier", "minimum": 1, "maximum": 50}],
    "resultat_attendu": "Chemins relatifs des fichiers dont le nom contient le motif ; jamais le contenu.",
    "fournisseur": "python_natif", "permissions": ["lecture:fichiers"], "classe": "lecture_seule",
    "risques": ["Les noms de fichiers sont déjà une information sensible.",
                "Les exclusions par noms sont un filet, pas une garantie de confidentialité."],
    "tests_necessaires": ["motif invalide refusé", "lien symbolique non suivi", "fichiers sensibles exclus",
                          "résultats et profondeur bornés"]}


def _triage_json(verdict, **reste):
    return json.dumps({"verdict": verdict, **reste}, ensure_ascii=False)


def modele_triage_scripte(prompt):
    """Réagit au prompt : il ne propose une capacité que si le catalogue affiché ne contient pas `chercher_fichiers`."""
    if "chercher_fichiers" in prompt:
        return _triage_json("generique", outil="chercher_fichiers", argument="nom postgresql")
    return _triage_json("absente", proposition=FICHE_SPECIALISEE)


def modele_agent_scripte(messages):
    """Appelle l'outil, puis répond à partir de l'observation reçue."""
    texte = "\n".join(str(m.get("content", "")) for m in messages)
    if "résultat(s) pour" not in texte:
        return json.dumps({"outil": "chercher_fichiers", "argument": "nom postgresql"})
    corps = texte.rsplit("résultat(s) pour", 1)[1].split("\n")[1:]
    chemins = [ligne.strip() for ligne in corps if ligne.strip() and "«" not in ligne]
    return json.dumps({"reponse": "Fichiers dont le nom mentionne postgresql : " + ", ".join(chemins)}, ensure_ascii=False)


def preparer_projet(racine):
    (racine / "conf").mkdir(parents=True)
    (racine / "docs").mkdir()
    (racine / "conf" / "postgresql.conf").write_text("listen_addresses = 'localhost'\n")
    (racine / "conf" / "nginx.conf").write_text("worker_processes 2;\n")
    (racine / "conf" / ".env").write_text("POSTGRESQL_MOT_DE_PASSE=secret\n")        # exclu : nom sensible
    (racine / "docs" / "notes_postgresql.txt").write_text("notes\n")


def controles_implementation(fonction):
    """Contrôles automatiques minimaux de la démonstration (pas la batterie complète de `capacites_tests.py`)."""
    echecs = []
    if "conf/postgresql.conf" not in fonction("nom postgresql"):
        echecs.append("fichier attendu non trouvé")
    if ".env" in fonction("nom env"):
        echecs.append("fichier sensible listé")
    if not fonction("nom a;b").startswith("REFUSÉ"):
        echecs.append("motif invalide accepté")
    return echecs


def executer_simulation(sortie=print, chemin_memoire=None):
    """Déroule le cycle. Renvoie un dictionnaire de constats ; lève une exception si une étape échoue."""
    res = {}
    avec = lambda *a: sortie(" ".join(str(x) for x in a))
    avec("=== SIMULATION : modèle, décisions humaines et revue de sécurité SCRIPTÉS. Ne valide PAS chercher_fichiers.py. ===")
    with tempfile.TemporaryDirectory() as tmp:
        racine = Path(tmp) / "projet"
        preparer_projet(racine)
        memoire = RP.MemoireCapacites(chemin_memoire or Path(tmp) / "capacites_autorisees.json")
        installes = {"chercher_fichiers": lambda: CF.creer_chercher_fichiers({"projet": str(racine)})[1]}

        # 1. triage : capacité absente
        registre = C.RegistreAutorise(CAT.LINUX)
        session = C.Session()
        texte = modele_triage_scripte(TR.consigne_triage(registre.catalogue_compact()) + "\nDemande : " + DEMANDE)
        genre, dossier = session.traiter_triage(texte, registre.capacites())
        res["avant"] = genre
        avec("1. triage (catalogue R0) :", genre, "→ fiche", dossier.proposition.nom)

        # 2. revue humaine simulée : modifier (valeur figée), puis accepter
        saisies = iter(["m", "Nom et description figés sur PostgreSQL : définir une capacité générique.", "a", ""])
        entree = lambda invite: next(saisies)
        res["revue1"] = VD.revue_interactive(dossier, DEMANDE, entree, sortie)
        genre, revisee = C.lire_triage(_triage_json("absente", proposition=FICHE_GENERIQUE), registre.capacites(), "rev")
        if genre != "proposition":
            raise RuntimeError(f"fiche révisée refusée par Python : {revisee}")
        dossier.reviser(revisee, registre.capacites())
        res["revue2"] = VD.revue_interactive(dossier, DEMANDE, entree, sortie)
        avec("2. décisions :", res["revue1"], "puis", res["revue2"])

        # 3. implémentation (code humain), contrôles, revue de sécurité (SIMULÉE), autorisation
        fonction = installes["chercher_fichiers"]()
        dossier.deposer_implementation(fonction)
        echecs = controles_implementation(fonction)
        if echecs:
            dossier.appliquer("echec", "systeme", note="; ".join(echecs))
            raise RuntimeError(f"contrôles en échec : {echecs}")
        dossier.appliquer("tests_reussis", "systeme")
        dossier.appliquer("revue_securite", "relecteur", note="SIMULATION : relecture humaine NON réalisée")
        if not VD.autoriser(dossier, VD.phrase_autorisation(dossier)):
            raise RuntimeError("autorisation refusée")
        registre.admettre(dossier, fonction, generique=True, syntaxe_argument=SYNTAXE)
        memoire.enregistrer(dossier, registre)
        res["etat_final"] = dossier.etat
        avec("3. admission et conservation :", dossier.etat, "→", memoire.chemin.name)

        # 4. « redémarrage » : nouveau registre, rechargement vérifié
        registre2 = C.RegistreAutorise(CAT.LINUX)
        res["rapport"] = memoire.charger(registre2, installes)
        avec("4. rechargement :", [(r["nom"], r["statut"], r["raison"]) for r in res["rapport"]])
        altere = {"chercher_fichiers": lambda: (lambda texte: "REFUSÉ : fonction remplacée")}
        res["rapport_altere"] = memoire.charger(C.RegistreAutorise(CAT.LINUX), altere)
        res["rapport_inconnu"] = memoire.charger(C.RegistreAutorise(CAT.LINUX), {})
        avec("   contrôles négatifs :", res["rapport_altere"][0]["raison"], "/", res["rapport_inconnu"][0]["raison"])

        # 5. triage avec le nouveau catalogue
        texte = modele_triage_scripte(TR.consigne_triage(registre2.catalogue_compact()) + "\nDemande : " + DEMANDE)
        genre, valeur = C.lire_triage(texte, registre2.capacites(), "p2")
        res["apres"] = (genre, valeur)
        avec("5. triage (catalogue enrichi) :", genre, valeur)

        # 6. reprise de la demande par l'agent 06.5, avec le seul outil admis
        capacite = next(c for c in registre2.capacites() if c.nom == "chercher_fichiers")
        outils = creer_registre(Outil(capacite.nom, capacite.description, "nom postgresql", registre2.fonction(capacite.nom)))
        consigne = construire_consigne(outils, "Tu aides à explorer un projet en lecture seule.\n", "")
        agent = Agent(modele_agent_scripte, outils=fonctions(outils), consigne=consigne, verification=None,
                      budget=Budget(max_pas=4, max_observation=2500))
        etat, (issue, reponse) = agent.demarrer(DEMANDE)
        res["issue"], res["reponse"] = issue, reponse
        avec("6. reprise (06.5) :", issue, "→", reponse)
    return res


def main():
    parseur = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parseur.add_argument("--simule", action="store_true", help="modèle scripté, aucun appel à Ollama")
    parseur.add_argument("--reel", action="store_true", help="NON implémenté, non autorisé")
    args = parseur.parse_args()
    if args.reel or not args.simule:
        print("Seul --simule est disponible : aucun appel à Qwen n'est autorisé à ce stade.", file=sys.stderr)
        return 2
    executer_simulation()
    return 0


if __name__ == "__main__":
    sys.exit(main())
