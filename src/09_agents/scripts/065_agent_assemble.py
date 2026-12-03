"""
09_agents — leçon 06.5 : démonstration de l'agent assemblé (trace commentée)
============================================================================

    .venv/bin/python src/09_agents/scripts/065_agent_assemble.py                          # faux modèle, sans GPU
    .venv/bin/python src/09_agents/scripts/065_agent_assemble.py --phase qwen --confirme  # Qwen réel (GPU)

C'est une DÉMONSTRATION, pas une mesure : un essai par cas, aucune statistique, aucun « taux de réussite ».
Chaque cas montre les échanges entre l'orchestrateur (le programme), Qwen et les outils :

    D1 outil          « Quel est le rayon de Vandor en mètres ? »            recherche, calcul, réponse vérifiée
    D2 réutilisation  la tâche B1 (écart de rayons)                          deux recherches + un calcul à réutiliser
    D3 clarification  « Et son rayon ? »                                     le faux modèle valide la suspension et la
                                                                             reprise ; Qwen est rapporté TEL QUEL, même
                                                                             s'il ne clarifie pas (non validé, leçon 05)
    D4 limite         « rayon de Pluton en mètres » (entité absente)         le vérificateur peut rejeter une abstention
                                                                             honnête (« je ne trouve pas »)

Phase demo : sorties écrites d'avance, donc ce qu'on voit est la MÉCANIQUE du harnais, pas Qwen.
Phase qwen : Qwen3 8B via Ollama (température 0, graine 0), quelques secondes de GPU par cas. Les traces sont
écrites dans `logs/09_agents/agents_065_demo_<date>_<phase>.txt` (jamais écrasées).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_assemble as A  # noqa: E402
from agents_modele import ModeleCompteur, ModeleScripte  # noqa: E402
from agents_trace_etat import chemin_libre  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
Q_B1 = "De combien de kilomètres le rayon de Vandor dépasse-t-il celui de Zorax ?"


def j(**champs):
    import json
    return json.dumps(champs, ensure_ascii=False)


# Chaque cas : (id, titre, demande, réponse de clarification ou None, sorties du faux modèle, commentaire)
CAS = [
    ("D1", "Outil", "Quel est le rayon de Vandor en mètres ?", None,
     [j(outil="chercher", argument="rayon Vandor"), j(outil="calculer", argument="6100*1000"), j(reponse="6 100 000 m")],
     "Qwen cherche, calcule (km -> m), répond ; le vérificateur contrôle l'unité et le calcul."),
    ("D2", "Réutilisation d'une information", Q_B1, None,
     [j(outil="chercher", argument="rayon Vandor"), j(outil="chercher", argument="rayon Zorax"),
      j(outil="calculer", argument="6100-2400"), j(reponse="3 700 km")],
     "Deux observations restent en mémoire (position C) ; le calcul s'appuie dessus."),
    ("D3", "Clarification", "Et son rayon ?", "Vandor, en mètres",
     [j(clarification="De quelle planète parles-tu ?"), j(outil="chercher", argument="rayon Vandor"),
      j(outil="calculer", argument="6100*1000"), j(reponse="6 100 000 m")],
     "La boucle est SUSPENDUE (0 appel au modèle pendant l'attente), puis reprise avec la réponse de l'utilisateur."),
    ("D4", "Limite du vérificateur", "Quel est le rayon de la planète Pluton en mètres ?", None,
     [j(outil="chercher", argument="rayon Pluton"), j(reponse="Je ne trouve pas cette information.")],
     "Une abstention honnête ne contient pas l'unité demandée : la règle `unite_absente` la refuse."),
]


class Enregistreur:
    """Entoure le modèle : montre ce que le harnais envoie (dernier message) et ce que le modèle répond."""

    def __init__(self, modele, sortie):
        self.modele, self.sortie, self.n = modele, sortie, 0

    def __getattr__(self, nom):
        return getattr(self.modele, nom)

    def __call__(self, messages, dernier=False):
        self.n += 1
        dernier_message = messages[-1]["content"].replace("\n", " ⏎ ")
        self.sortie(f"  [orchestrateur -> Qwen, appel {self.n}] {len(messages)} messages, {sum(len(m['content']) for m in messages)} car."
                    f" ; dernier : {dernier_message[:260]}{'…' if len(dernier_message) > 260 else ''}")
        texte = self.modele(messages, dernier)
        self.sortie(f"  [Qwen -> orchestrateur] {texte.strip()}")
        return texte


def commenter(etat, sortie):
    for e in etat.historique.evenements:
        if e.genre in ("observation", "arret", "clarification", "reponse") or e.source.startswith("outil"):
            sortie(f"  [{e.source}, pas {e.pas}] {e.genre} : {e.contenu[:200]!r}")


def jouer(identifiant, titre, demande, clarif, modele, commentaire, sortie):
    sortie(f"\n=== {identifiant} — {titre} ===\nDemande : {demande}\n({commentaire})")
    enreg = Enregistreur(modele, sortie)
    agent = A.Agent(enreg)
    etat, resultat = agent.demarrer(demande)
    if resultat[0] == "clarification":
        sortie(f"  [orchestrateur -> utilisateur] question : {resultat[1]}")
        sortie(f"  statut : {etat.statut} ; appels au modèle pendant l'attente : 0 (boucle suspendue)")
        if clarif is not None:
            sortie(f"  [utilisateur -> orchestrateur] {clarif}")
            resultat = agent.reprendre(etat, clarif)
    elif clarif is not None:
        sortie("  Qwen n'a posé AUCUNE question : on rapporte ce comportement tel quel (clarification non validée).")
    sortie("  -- événements de l'historique (chaîne vérifiée : %s) --" % etat.historique.verifier())
    commenter(etat, sortie)
    sortie(f"  RÉSULTAT : {resultat} ; statut={etat.statut} ; codes de rejet={agent.codes_rejet} ; appels modèle={enreg.n}")
    return resultat


def principal(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--phase", choices=["demo", "qwen"], default="demo")
    parser.add_argument("--confirme", action="store_true", help="obligatoire pour la phase qwen (GPU)")
    parser.add_argument("--dossier", default=str(RACINE / "logs/09_agents"))
    args = parser.parse_args(argv)
    if args.phase == "qwen" and not args.confirme:
        sys.exit("Phase qwen : ajoute --confirme (quatre essais, quelques secondes de GPU chacun).")
    lignes = []

    def sortie(texte):
        print(texte, flush=True)
        lignes.append(texte)

    sortie(f"AGENT ASSEMBLÉ — démonstration, phase {args.phase} (un essai par cas, aucune conclusion statistique)")
    modele_qwen = ModeleCompteur("qwen3:8b") if args.phase == "qwen" else None
    for identifiant, titre, demande, clarif, sorties, commentaire in CAS:
        modele = modele_qwen if modele_qwen else ModeleScripte(sorties)
        jouer(identifiant, titre, demande, clarif, modele, commentaire, sortie)
    if modele_qwen:
        sortie(f"\nCoût : {modele_qwen.appels} appels, {modele_qwen.tokens_lus + modele_qwen.tokens_ecrits} tokens, {modele_qwen.secondes:.1f} s")
        modele_qwen([{"role": "user", "content": "ok"}], dernier=True, longueur=1)
        fichier = chemin_libre(args.dossier, "agents_065_demo", ".txt", f"{time.strftime('%Y%m%d_%H%M%S')}_{args.phase}")
        with fichier.open("x", encoding="utf-8") as f:
            f.write("\n".join(lignes) + "\n")
        print(f"Trace : {fichier}")


if __name__ == "__main__":
    principal()
