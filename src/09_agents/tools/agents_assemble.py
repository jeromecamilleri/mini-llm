"""
09_agents — leçon 06.5 : l'agent assemblé
=========================================

Les leçons 01 à 06 ont chacune testé UNE pièce. Ce module les assemble en un agent qu'on peut lancer,
lire et reconstruire. Il ne contient presque aucune logique nouvelle : c'est de la COLLE entre des
modules existants (voir `plan_06_5_agent_assemble.md` et `VUE_ENSEMBLE.md`).

    demande ──► Etat ──► construction du contexte ──► Qwen ──► action
                 ▲        (position C, leçon 05)                  │
                 │                                                ├─ outil ───► observation ─┐
                 └────────────────────────────────────────────────┤                          │
                                                                  ├─ clarification ──► SUSPENSION ──► reprise
                                                                  └─ réponse ──► vérification ──► réponse | arrêt « rejet »

Pièces réutilisées, et statut de chacune (voir la fiche 06.5 pour les preuves) :
- boucle à état, budgets, arrêts, suspension/reprise : `agents_boucle_etat` (adoptée, tests) ;
- contexte : `agents_experience_position.contexte_position_c`. ATTENTION : la position C n'est PAS le défaut
  de la boucle (`contexte_structure`, position A, 1/15) ; elle est passée EXPLICITEMENT ici
  (retenue : 15/15, petit échantillon) ;
- outils `chercher` (recherche simulée sur le corpus inventé) et `calculer` (calcul borné) ;
- vérification : `agents_verification`, variante SOUPLE, appliquée à la réponse finale (EXPLORATOIRE : choisie
  après coup sur 8 tâches). Pas de correction automatique (`max_corrections = 0` : non retenue, leçon 06) ;
- pas de planification (leçon 04 : non retenue).

Sorties de `Agent` (toujours un couple) : ("reponse", texte), ("clarification", question), ("arret", raison).
L'« abstention » du schéma est ici un ARRÊT MOTIVÉ décidé par le programme (rejet, limite de pas, budget...),
jamais un jugement de Qwen. Limite à connaître : si Qwen répond « je ne trouve pas » à une question qui
demande une unité, la règle `unite_absente` le refuse : le vérificateur peut punir une abstention honnête.

L'ASSEMBLAGE n'a jamais été mesuré : aucune de ces pièces ne prouve que leur combinaison est meilleure.
"""

from agents_boucle_etat import executer, reprendre
from agents_controles import Budget, calculer_borne
from agents_etat import Etat
from agents_experience_position import contexte_position_c
from agents_taches import recherche_simulee
from agents_verification import verifier

CONSIGNE = """Tu aides un utilisateur. À chaque pas, tu écris UNE SEULE ligne JSON, rien d'autre.
Pour chercher un passage : {"outil": "chercher", "argument": "rayon Zorax"}
Pour calculer : {"outil": "calculer", "argument": "17*23"}
Pour poser UNE question à l'utilisateur : {"clarification": "ta question"}
Pour répondre : {"reponse": "ta réponse courte"}
Outils :
- chercher : renvoie les passages du corpus qui partagent des mots avec ta requête.
- calculer : évalue une expression arithmétique.
Si une information indispensable manque, pose une question précise au lieu de deviner. Si la demande est complète, ne pose aucune question."""

OUTILS = {"chercher": recherche_simulee, "calculer": calculer_borne}
BUDGET = Budget(max_pas=8)
BUDGET_CONTEXTE = 6000
VERIFICATIONS = {None: None, "souple": False, "stricte": True}     # valeur de `controle_observe`


# ---- la colle : état -> vérificateur ---------------------------------------------------------------------

def trace_depuis_etat(etat):
    """Le vérificateur lit une TRACE (liste d'étapes) ; l'état contient des observations. Seules les
    observations réussies entrent dans l'état : elles correspondent au filtre `statut == "ok"`.
    Le vérificateur voit TOUTES les observations, Qwen seulement celles que le contexte retient."""
    return [{"outil": o.outil, "argument": o.argument, "statut": "ok", "observation": o.contenu}
            for o in etat.observations]


def question_complete(etat):
    """La demande plus les réponses de clarification : l'unité précisée par l'utilisateur compte."""
    return " ".join([etat.demande] + [reponse for _, reponse in etat.clarifications_obtenues])


def refuser(etat, codes):
    """Une réponse rejetée n'est PAS présentée : l'état passe de `terminee` à `arretee`, avec une trace."""
    etat.raison_arret = "rejet"
    etat.historique.ajouter("arret", "rejet : " + ", ".join(codes), "programme", etat.pas)
    etat.changer_statut("arretee", etat.pas)


# ---- l'agent ---------------------------------------------------------------------------------------------

class Agent:
    """Un agent = un modèle (`appeler`), des outils, une consigne, et les contrôles du harnais.
    `appeler(messages) -> str` : Qwen, ou un faux modèle. `verification` : "souple" (défaut, exploratoire),
    "stricte" (négative en leçon 06) ou None (aucun contrôle de la réponse)."""

    def __init__(self, appeler, outils=None, consigne=CONSIGNE, verification="souple", budget=BUDGET,
                 budget_contexte=BUDGET_CONTEXTE):
        if verification not in VERIFICATIONS:
            raise ValueError(f"verification inconnue : {verification!r}")
        self.appeler, self.outils, self.consigne = appeler, OUTILS if outils is None else outils, consigne
        self.verification = verification
        self.options = {"budget": budget, "budget_contexte": budget_contexte, "fabrique": contexte_position_c}
        self.codes_rejet = []              # codes du dernier rejet, vide sinon

    def demarrer(self, demande):
        """Crée l'état de la tâche et le fait avancer. Renvoie (état, résultat)."""
        etat = Etat(demande)
        return etat, self._conclure(etat, executer(etat, self.consigne, self.outils, self.appeler, **self.options))

    def reprendre(self, etat, reponse_utilisateur):
        """Reprend une tâche suspendue sur une clarification. Renvoie le résultat."""
        sortie = reprendre(etat, reponse_utilisateur, self.consigne, self.outils, self.appeler, **self.options)
        return self._conclure(etat, sortie)

    def _conclure(self, etat, sortie):
        """Point unique où une réponse est contrôlée avant d'être présentée."""
        self.codes_rejet = []
        genre, valeur = sortie
        controle = VERIFICATIONS[self.verification]
        if genre != "reponse" or controle is None:
            return sortie
        verdict = verifier(question_complete(etat), valeur, trace_depuis_etat(etat), controle)
        if verdict.ok:
            return sortie
        self.codes_rejet = list(verdict.codes)
        refuser(etat, self.codes_rejet)
        return "arret", "rejet"
