"""
essai_T2a — essai fonctionnel réduit : consigne T2a-v1 sur 10 formulations du jeu de DÉVELOPPEMENT, 3 graines (30 appels).
============================================================================================================================

Ni statistique ni validation : il vérifie que T2a produit le comportement recherché (verdicts corrects, fiche pertinente).
Sortie dans un fichier DISTINCT de T1 et de V1 ; jamais mélangée à leurs résultats. Sans option, rien n'est appelé.

    .venv/bin/python essai_T2a.py --statique    contrôles sans modèle
    .venv/bin/python essai_T2a.py --reel        30 appels réels à Qwen3:8b via Ollama (autorisation explicite requise)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import manifeste_T2a as MF
import triage_mesure as M
import triage_t2a as T2

SORTIE = M.RACINE / "logs" / "10_diag_linux" / "capacites_triage_T2a_essai.jsonl"


def formulations():
    dev = {f[0]: f for f in M.FORMULATIONS_R0}
    return [dev[fid] for fid, _ in MF.ESSAI_FONCTIONNEL]


def liste_essai():
    return M.entrees(formulations(), repetitions=MF.REPETITIONS_V1)


def controler(liste=None):
    """Anomalies sans modèle : 30 entrées, 3 graines par formulation, consigne figée, T1 inchangée."""
    liste = liste_essai() if liste is None else liste
    anomalies = M.verifier_statique(liste, attendu_total=30, formulations=formulations(),
                                    repetitions=MF.REPETITIONS_V1)
    if M.sha(T2a_consigne()) != T2.SHA256_CONSIGNE:
        anomalies.append("consigne T2a différente de l'empreinte figée")
    return anomalies


def T2a_consigne():
    return T2.consigne_t2a(M.contexte_r0()[1])


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--statique", action="store_true")
    parseur.add_argument("--reel", action="store_true", help="appelle Qwen3:8b via Ollama (30 appels)")
    parseur.add_argument("--reprendre", action="store_true")
    args = parseur.parse_args()
    liste = liste_essai()
    anomalies = controler(liste)
    print(f"{len(liste)} exécutions ; anomalies : {anomalies or 'aucune'}")
    if anomalies or not args.reel:
        sys.exit(1 if anomalies else 0)
    M.executer(liste, M.appel_ollama, SORTIE, M.infos_ollama(), args.reprendre,
               fabrique_consigne=T2.consigne_t2a, version=T2.VERSION)
    print(M.resume(SORTIE))


if __name__ == "__main__":
    main()
