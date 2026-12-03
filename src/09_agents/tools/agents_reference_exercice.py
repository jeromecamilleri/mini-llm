"""
09_agents — leçon 06.5 : solution de référence de l'exercice de reconstruction
==============================================================================

L'exercice (`scripts/065c_exercice_agent.py`) demande d'écrire soi-même huit briques avec des signatures
précises. Ce module expose ces mêmes signatures en s'appuyant sur les modules du chapitre : il sert
UNIQUEMENT à vérifier que les tests de l'exercice sont justes (`065d_tests_exercice.py --reference`).
Ne le lis qu'APRÈS avoir tenté l'exercice.

Chaque nom ci-dessous est la solution de l'étape indiquée.
"""

from agents_assemble import Agent as _Agent
from agents_boucle_controlee import _executer
from agents_boucle_etat import executer as _executer_boucle
from agents_boucle_etat import lire_action_etat as lire_action                       # étape 1
from agents_boucle_etat import reprendre as _reprendre_boucle
from agents_controles import Budget, PanneTransitoire
from agents_etat import Etat                                                          # étape 3
from agents_experience_position import contexte_position_c as construire_contexte     # étape 4
from agents_verification import verifier


def _par_nom(fonction):
    """Reconnaît une panne passagère à son nom, comme l'énonce l'exercice."""
    def appel(argument):
        try:
            return fonction(argument)
        except Exception as erreur:
            if type(erreur).__name__ == "PanneTransitoire":
                raise PanneTransitoire(str(erreur)) from erreur
            raise
    return appel


def executer_outil(nom, argument, outils, max_argument=300):                          # étape 2
    etape = {}
    outils = {n: _par_nom(f) for n, f in outils.items()}
    observation = _executer(nom, argument, outils, Budget(max_argument=max_argument), {}, etape)
    return etape["statut"], observation


def executer(etat, consigne, outils, appeler, max_pas=8, budget_contexte=6000):       # étape 5
    return _executer_boucle(etat, consigne, outils, appeler, budget=Budget(max_pas=max_pas),
                            budget_contexte=budget_contexte, fabrique=construire_contexte)


def reprendre(etat, reponse_utilisateur, consigne, outils, appeler, max_pas=8, budget_contexte=6000):   # étape 6
    return _reprendre_boucle(etat, reponse_utilisateur, consigne, outils, appeler, budget=Budget(max_pas=max_pas),
                             budget_contexte=budget_contexte, fabrique=construire_contexte)


def verifier_reponse(question, reponse, observations):                                # étape 7
    trace = [{"outil": o, "argument": a, "statut": "ok", "observation": c} for o, a, c in observations]
    return list(verifier(question, reponse, trace, controle_observe=False).codes)


class Agent(_Agent):                                                                  # étape 8
    def __init__(self, appeler, outils, consigne, verifier=True):
        super().__init__(appeler, outils, consigne, "souple" if verifier else None)
