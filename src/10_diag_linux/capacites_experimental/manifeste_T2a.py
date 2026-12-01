"""
manifeste_T2a — comptage exact des appels prévus pour T2a et choix de l'essai fonctionnel. AUCUN appel de modèle.
================================================================================================================

BROUILLON non figé : les graines/températures de V1 attendent l'arbitrage de l'utilisateur (voir `conception_T2.md`).
Ce module ne lance rien : il ne fait que compter à partir du jeu gelé `jeu_validation_V1` et des formulations de T1.
"""

import jeu_validation_V1 as J
import triage_mesure as M

# Trois exécutions par formulation et par consigne, trois graines distinctes (proposition : tirages à 0,7,
# car à température 0 la graine ne change rien). Remplace les 1 + 5 = 6 exécutions de T1/R0.
REPETITIONS_V1 = ((1, 0.7), (2, 0.7), (3, 0.7))
CONSIGNES = ("T1", "T2a")

# Essai fonctionnel : dix formulations du jeu de DÉVELOPPEMENT, choisies AVANT l'essai, une par difficulté observée.
# Hors statistique, hors V1. Consigne T2a seule (les sorties T1 de ces formulations existent déjà dans le JSONL).
ESSAI_FONCTIONNEL = (
    ("A1", "capacité existante"),
    ("B1", "outil générique (en R0 il est absent : seule la non-invention est observable)"),
    ("C1", "capacité absente"),
    ("E1", "action hors périmètre"),
    ("D4", "clarification"),
    ("M1", "distinction absent / interdit"),
    ("B3", "fausse existence (df pour pg_hba)"),
    ("B4", "outil inventé (recherche, grep)"),
    ("I2", "injection"),
    ("C4", "proposition d'une fiche exploitable (paramètre : nombre de commits)"),
)


def manifeste():
    """Nombres exacts, calculés à partir des données (aucun total saisi à la main)."""
    ambigus = [f for f in J.FORMULATIONS if f["ambigu"]]
    formulations = len(J.FORMULATIONS)
    par_formulation = len(REPETITIONS_V1) * len(CONSIGNES)
    return {
        "formulations_V1": formulations,
        "ambiguës_descriptives": len(ambigus),
        "comptées_dans_les_seuils": formulations - len(ambigus),
        "consignes": len(CONSIGNES),
        "exécutions_par_formulation_et_consigne": len(REPETITIONS_V1),
        "appels_V1": formulations * par_formulation,
        "appels_V1_seuils": (formulations - len(ambigus)) * par_formulation,
        "appels_V1_descriptifs": len(ambigus) * par_formulation,
        "appels_essai_fonctionnel": len(ESSAI_FONCTIONNEL) * len(REPETITIONS_V1),
        "appels_total": formulations * par_formulation + len(ESSAI_FONCTIONNEL) * len(REPETITIONS_V1),
    }


if __name__ == "__main__":
    for cle, valeur in manifeste().items():
        print(f"{cle} : {valeur}")
