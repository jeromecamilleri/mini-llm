"""
09_agents — leçon 06.5 : EXERCICE — reconstruire l'agent assemblé, brique par brique
======================================================================================

C'est TON fichier : tu l'écris, les tests le jugent. Le but n'est pas de remplir des trous, mais de
comprendre CE QUI CIRCULE entre les briques d'un agent, puis de les brancher toi-même.

    .venv/bin/python src/09_agents/scripts/065d_tests_exercice.py            # tous les tests de CE fichier
    .venv/bin/python src/09_agents/scripts/065d_tests_exercice.py Etape3     # une seule étape
    .venv/bin/python src/09_agents/scripts/065d_tests_exercice.py --reference   # vérifier les tests (solution du chapitre)

Règles du jeu
- N'importe PAS les modules `agents_*` : écris le code toi-même (bibliothèque standard seulement). Ils sont
  la solution ; relis-les APRÈS chaque étape pour comparer tes choix aux leurs.
- Pas besoin de GPU ni d'Ollama : les tests utilisent un faux modèle qui rejoue des sorties écrites d'avance.
- Les tests décrivent des COMPORTEMENTS (entrée → sortie), pas ta façon de les obtenir. Tu es libre de la
  structure interne ; seules les interfaces ci-dessous sont imposées.
- Avance dans l'ordre : chaque étape sert l'étape suivante.

L'agent complet, vu comme un flux (c'est le schéma de `VUE_ENSEMBLE.md`) :

    demande ─► Etat ─► construire_contexte ─► appeler (Qwen) ─► lire_action ─┬─ outil ─► executer_outil ─► Etat
                ▲                                                             ├─ clarification ─► suspension ─► reprendre
                └─────────────────────────────────────────────────────────────┴─ réponse ─► verifier_reponse ─► réponse | arrêt

Ce qui circule entre les briques (les INTERFACES) :

| Brique (étape)             | Reçoit                                  | Renvoie                                              |
|----------------------------|-----------------------------------------|------------------------------------------------------|
| 1 lire_action              | texte brut de Qwen                      | (genre, valeur) : voir plus bas                      |
| 2 executer_outil           | nom, argument, dict d'outils            | (statut, observation texte)                          |
| 3 Etat                     | résultats d'outils, clarifications      | mémoire de la tâche, avec provenance                 |
| 4 construire_contexte      | Etat, consigne, budget en caractères    | liste de messages {"role", "content"} pour Qwen      |
| 5 executer                 | Etat, consigne, outils, appeler         | ("reponse", t) / ("clarification", q) / ("arret", m) |
| 6 reprendre                | Etat suspendu + réponse de l'utilisateur| même chose que executer                              |
| 7 verifier_reponse         | question, réponse, observations         | liste de codes de refus (vide = acceptée)            |
| 8 Agent                    | appeler, outils, consigne               | état + résultat ; rejet = ("arret", "rejet")         |

`appeler(messages) -> str` est Qwen (ou un faux modèle). `outils` est un dict nom → fonction(str) → str.
"""

import json  # noqa: F401  (utile dès l'étape 1)
import math
import re
import unicodedata
from dataclasses import dataclass

LIMITE_OBSERVATION = 1500    # caractères conservés d'une observation (étape 2)


# ═══ ÉTAPE 1 — lire ce que dit le modèle ═════════════════════════════════════════════════════════════════
# Objectif : séparer ce que DIT le modèle de ce que le PROGRAMME accepte. Un texte mal formé n'est jamais
# exécuté : il est refusé avec un CODE stable (pour pouvoir le compter et le renvoyer au modèle).
#
# Accepté : exactement UN objet JSON, rien autour :
#   {"reponse": "texte"}                          -> ("reponse", "texte")
#   {"outil": "nom", "argument": "texte"}         -> ("outil", ("nom", "texte"))
#   {"clarification": "question"}                 -> ("clarification", "question")   (question non vide)
# Refusé -> ("erreur", code) avec :
#   "aucun_json"        aucune accolade dans le texte
#   "json_invalide"     JSON tronqué ou cassé
#   "texte_autour"      un JSON valide existe mais du texte l'entoure
#   "mauvais_type"      une valeur n'est pas une chaîne (ou clarification vide)
#   "reponse_et_outil"  « reponse » mélangée à « outil »/« argument »
#   "cles_inattendues"  tout autre jeu de clés
def lire_action(texte):
    debut = texte.find("{")
    if debut < 0:
        return "erreur", "aucun_json"
    try:
        objet, fin = json.JSONDecoder().raw_decode(texte, debut)
    except json.JSONDecodeError:
        return "erreur", "json_invalide"
    if texte[:debut].strip() or texte[fin:].strip():
        return "erreur", "texte_autour"

    cles = set(objet)
    if "reponse" in cles and cles & {"outil", "argument"}:
        return "erreur", "reponse_et_outil"
    if cles == {"reponse"}:
        genre = "reponse"
    elif cles == {"clarification"}:
        genre = "clarification"
    elif cles == {"outil", "argument"}:
        genre = "outil"
    else:
        return "erreur", "cles_inattendues"

    if genre == "outil":
        if not (isinstance(objet["outil"], str) and isinstance(objet["argument"], str)):
            return "erreur", "mauvais_type"
        return "outil", (objet["outil"], objet["argument"])
    valeur = objet[genre]
    if not isinstance(valeur, str) or (genre == "clarification" and not valeur.strip()):
        return "erreur", "mauvais_type"
    return genre, valeur


# ═══ ÉTAPE 2 — exécuter un outil, sans jamais faire confiance ════════════════════════════════════════════
# Objectif : le modèle propose, le programme dispose. Un outil inconnu, un argument vide ou démesuré,
# une panne : aucune exception ne doit sortir d'ici.
#
# executer_outil(nom, argument, outils, max_argument=300) -> (statut, texte)
#   "inconnu"            nom absent de `outils`
#   "argument_invalide"  argument vide (ou que des espaces) ou plus long que max_argument
#   "vide"               l'outil n'a rien renvoyé (texte vide ou espaces)
#   "panne"              l'outil a levé une exception ; le texte commence par « L'outil a échoué »
#   "ok"                 sinon ; l'observation est TRONQUÉE si elle dépasse 1500 caractères
# Une panne passagère (exception de nom PanneTransitoire) est réessayée UNE fois avant de compter comme panne.
def executer_outil(nom, argument, outils, max_argument=300):
    if nom not in outils:
        return "inconnu", f"Outil inconnu : {nom!r}. Outils disponibles : {', '.join(sorted(outils))}."
    if not argument.strip() or len(argument) > max_argument:
        return "argument_invalide", f"Argument invalide : il doit contenir de 1 à {max_argument} caractères."

    for tentative in (1, 2):
        try:
            resultat = outils[nom](argument)
            break
        except Exception as erreur:
            if type(erreur).__name__ == "PanneTransitoire" and tentative == 1:
                continue
            return "panne", f"L'outil a échoué : {erreur}"

    texte = "" if resultat is None else str(resultat)
    if not texte.strip():
        return "vide", "L'outil n'a rien renvoyé."
    if len(texte) > LIMITE_OBSERVATION:
        texte = texte[:LIMITE_OBSERVATION] + " […tronqué]"
    return "ok", texte


# ═══ ÉTAPE 3 — l'état : la mémoire de travail d'UNE tâche ════════════════════════════════════════════════
# Objectif : ne perdre aucune preuve et savoir D'OÙ elle vient. Une observation est un résultat d'outil ;
# ce n'est pas une affirmation du modèle.
#
# class Etat(demande)          ValueError si la demande est vide
#   .demande                   la demande de départ
#   .statut                    "en_cours" au départ ; puis "en_attente_clarification", "terminee", "arretee"
#   .reponse                   None tant que la tâche n'est pas terminée
#   .raison_arret              None au départ
#   .pas                       0 au départ (compteur que ta boucle fait avancer)
#   .observations              tuple d'Observation, dans l'ordre d'arrivée
#   .clarifications_obtenues   tuple de (question, réponse_utilisateur)
#   .ajouter_observation(contenu, outil, argument, pas) -> Observation
#       Observation : .identifiant "O1", "O2"... .contenu .outil .argument .pas
#   .noter_clarification(question, reponse, pas)
#   .changer_statut(statut, pas)    ValueError si le statut est inconnu
#   .terminer(reponse, pas)         enregistre la réponse et passe à "terminee"
# Ce dont ta boucle (étapes 5 et 6) a besoin pour SURVIVRE à une suspension doit aussi vivre dans l'état :
# ajoute tes propres attributs (historique des messages, compteurs, question en attente...).
@dataclass(frozen=True)
class Observation:
    identifiant: str
    contenu: str
    outil: str
    argument: str
    pas: int


STATUTS = ("en_cours", "en_attente_clarification", "terminee", "arretee")


class Etat:
    def __init__(self, demande):
        if not isinstance(demande, str) or not demande.strip():
            raise ValueError("la demande ne peut pas être vide")
        self.demande = demande
        self.statut = "en_cours"
        self.reponse = None
        self.raison_arret = None
        self.pas = 0
        self._observations = []
        self._clarifications = []          # (question, réponse de l'utilisateur, pas)
        self.transitions = [(0, "en_cours")]
        # État de la boucle : doit survivre à une suspension (étapes 5 et 6)
        self.question_en_attente = None
        self.clarifications_posees = 0     # une seule par tâche
        self.erreurs_format = 0            # consécutives : remises à zéro par toute action valide
        self.refus_repetition = 0          # cumulés sur toute la tâche
        self.appels_vus = set()            # (outil, argument) déjà exécutés
        self.dernier_echange = None        # (sortie du modèle, message du programme) du pas précédent

    @property
    def observations(self):
        return tuple(self._observations)

    @property
    def clarifications_obtenues(self):
        return tuple((question, reponse) for question, reponse, _ in self._clarifications)

    def ajouter_observation(self, contenu, outil, argument, pas):
        observation = Observation(f"O{len(self._observations) + 1}", contenu, outil, argument, pas)
        self._observations.append(observation)
        return observation

    def noter_clarification(self, question, reponse, pas):
        self._clarifications.append((question, reponse, pas))

    def changer_statut(self, statut, pas):
        if statut not in STATUTS:
            raise ValueError(f"statut inconnu : {statut!r}")
        self.statut = statut
        self.transitions.append((pas, statut))

    def terminer(self, reponse, pas):
        self.reponse = reponse
        self.changer_statut("terminee", pas)


# ═══ ÉTAPE 4 — construire ce que le modèle va voir ═══════════════════════════════════════════════════════
# Objectif : le modèle ne voit que ce que le programme choisit de lui montrer. C'est ici qu'on décide quoi
# garder, dans quel ordre et sous quelle limite de taille. Leçon 05 : mettre la mémoire à la FIN du dernier
# message (« position C ») a donné 15/15 contre 1/15 au début de la conversation (petit échantillon).
#
# construire_contexte(etat, consigne, budget) -> liste de {"role": ..., "content": ...}
#   - messages[0] : rôle "system", contenu = consigne ;
#   - messages[1] : rôle "user", la demande suivie des clarifications obtenues (elles ne sortent jamais) ;
#   - sans observation, c'est tout : exactement ces deux messages ;
#   - avec observations : un bloc « Mémoire de la tâche » qui liste chaque observation avec son identifiant
#     (O1...), son outil, son argument et son contenu, ajouté à la FIN du dernier message "user" (position C) ;
#   - la somme des longueurs de tous les `content` reste <= budget ; ce qui ne tient pas est omis ET signalé
#     par le mot « omis » dans la mémoire ;
#   - ValueError si la consigne et la demande ne tiennent déjà pas dans le budget.
# Pour cette étape, ton contexte peut se limiter à ces messages ; l'étape 5 y ajoutera les derniers échanges.
ENTETE_MEMOIRE = ("Mémoire de la tâche (les observations sont des résultats d'outils ; "
                  "les affirmations du modèle ne sont pas des preuves) :")


def texte_demande(etat):
    """La demande suivie des clarifications obtenues : c'est le contenu du premier message `user`."""
    morceaux = [etat.demande]
    for question, reponse in etat.clarifications_obtenues:
        morceaux.append(f"Question posée : {question}\nRéponse de l'utilisateur : {reponse}")
    return "\n".join(morceaux)


def bloc_memoire(etat, place):
    """Bloc « Mémoire de la tâche » d'au plus `place` caractères, ou "" s'il n'y a rien à montrer.
    Les observations les plus RÉCENTES sont gardées en priorité ; les plus anciennes qui ne tiennent
    pas sont omises, et l'omission est SIGNALÉE (le modèle ne doit pas croire la mémoire complète)."""
    observations = etat.observations
    if not observations or place <= 0:
        return ""
    lignes = [f"- {o.identifiant} (source : {o.outil}({o.argument!r}), pas {o.pas}) : {o.contenu}"
              for o in reversed(observations)]
    gardees, utilise = [], len(ENTETE_MEMOIRE)
    for ligne in lignes:
        if utilise + 1 + len(ligne) > place:
            break
        gardees.append(ligne)
        utilise += 1 + len(ligne)

    def marque(n):
        return f"[{n} observation(s) plus ancienne(s) omise(s) faute de place]"

    omises = len(lignes) - len(gardees)
    while omises and gardees and utilise + 1 + len(marque(omises)) > place:
        utilise -= 1 + len(gardees.pop())
        omises += 1
    if omises:
        if utilise + 1 + len(marque(omises)) > place:
            return marque(omises) if len(marque(omises)) <= place else ""
        gardees.append(marque(omises))
    return "\n".join([ENTETE_MEMOIRE, *gardees])


def construire_contexte(etat, consigne, budget):
    demande = texte_demande(etat)
    place = budget - len(consigne) - len(demande) - 2
    if place < 0:
        raise ValueError("la consigne et la demande ne tiennent pas dans le budget")
    memoire = bloc_memoire(etat, place)
    return [{"role": "system", "content": consigne},
            {"role": "user", "content": demande + ("\n\n" + memoire if memoire else "")}]


# ═══ ÉTAPE 5 — la boucle : décider, agir, observer, recommencer ═════════════════════════════════════════
# Objectif : l'orchestrateur TERMINE TOUJOURS (réponse, clarification ou arrêt) et chaque arrêt a une raison.
#
# executer(etat, consigne, outils, appeler, max_pas=8, budget_contexte=6000) -> (genre, valeur)
# À chaque pas : construire le contexte (étape 4, plus les deux derniers échanges : sortie du modèle et
# observation/message du programme), appeler le modèle, lire l'action (étape 1), puis :
#   - réponse        -> etat.terminer(...) ; renvoyer ("reponse", texte)
#   - clarification  -> une seule par tâche : statut "en_attente_clarification", renvoyer
#                       ("clarification", question) SANS rappeler le modèle ; une seconde est refusée avec un
#                       message au modèle (pas un arrêt immédiat) ;
#   - outil          -> étape 2 ; si "ok", ajouter l'observation à l'état ; sinon le message d'erreur est
#                       montré au modèle au pas suivant (il doit nommer le problème : « inconnu » pour un
#                       outil inconnu) ;
#   - position C dans la boucle : le message `user` d'indice 1 reste la demande PROPRE (jamais de bloc
#     « Mémoire » dedans) ; l'observation du pas et le bloc « Mémoire de la tâche » arrivent dans le DERNIER
#     message `user` envoyé au modèle ;
#   - erreur de format -> message explicatif au modèle ; 3 erreurs de format CONSÉCUTIVES -> arrêt ;
#   - un appel d'outil identique à un précédent n'est PAS réexécuté : refus ; 2 refus -> arrêt.
# Arrêts, avec ces raisons exactes : "erreurs de format", "répétition", "limite de pas" (max_pas appels du
# modèle au plus), "panne du modèle" (l'appel lève une exception). Un arrêt met le statut à "arretee" et
# renseigne `etat.raison_arret`.
# Rappelé sur un état suspendu ou fini : renvoie le même résultat, SANS appeler le modèle.
MAX_ERREURS_FORMAT = 3     # consécutives
MAX_REFUS_REPETITION = 2   # cumulés sur la tâche


def arreter(etat, raison):
    etat.raison_arret = raison
    etat.changer_statut("arretee", etat.pas)
    return "arret", raison


def messages_du_pas(etat, consigne, budget):
    """Position C : la demande reste PROPRE ; le dernier échange (sortie du modèle, puis retour du programme)
    suit, et la mémoire est ajoutée à la FIN du dernier message `user`."""
    if etat.dernier_echange is None:
        return construire_contexte(etat, consigne, budget)
    sortie, retour = etat.dernier_echange
    demande = texte_demande(etat)
    place = budget - len(consigne) - len(demande) - len(sortie) - len(retour) - 2
    memoire = bloc_memoire(etat, place)
    return [{"role": "system", "content": consigne},
            {"role": "user", "content": demande},
            {"role": "assistant", "content": sortie},
            {"role": "user", "content": retour + ("\n\n" + memoire if memoire else "")}]


def executer(etat, consigne, outils, appeler, max_pas=8, budget_contexte=6000):
    if etat.statut == "en_attente_clarification":
        return "clarification", etat.question_en_attente
    if etat.statut == "terminee":
        return "reponse", etat.reponse
    if etat.statut == "arretee":
        return "arret", etat.raison_arret

    while True:
        if etat.pas >= max_pas:
            return arreter(etat, "limite de pas")
        messages = messages_du_pas(etat, consigne, budget_contexte)
        etat.pas += 1
        try:
            sortie = appeler(messages)
        except Exception:
            return arreter(etat, "panne du modèle")

        genre, valeur = lire_action(sortie)

        if genre == "erreur":
            etat.erreurs_format += 1
            if etat.erreurs_format >= MAX_ERREURS_FORMAT:
                return arreter(etat, "erreurs de format")
            etat.dernier_echange = (sortie, f"Format refusé ({valeur}). Réponds par UNE seule ligne JSON : "
                                            "réponse, outil avec argument, ou clarification.")
            continue
        etat.erreurs_format = 0

        if genre == "reponse":
            etat.terminer(valeur, etat.pas)
            return "reponse", valeur

        if genre == "clarification":
            if etat.clarifications_posees >= 1:
                etat.dernier_echange = (sortie, "Tu as déjà posé ta question : utilise un outil ou réponds.")
                continue
            etat.clarifications_posees += 1
            etat.question_en_attente = valeur
            etat.dernier_echange = None
            etat.changer_statut("en_attente_clarification", etat.pas)
            return "clarification", valeur

        nom, argument = valeur
        if (nom, argument) in etat.appels_vus:
            etat.refus_repetition += 1
            if etat.refus_repetition >= MAX_REFUS_REPETITION:
                return arreter(etat, "répétition")
            etat.dernier_echange = (sortie, "Appel déjà effectué : relis la mémoire au lieu de le répéter.")
            continue
        statut, texte = executer_outil(nom, argument, outils)
        if statut in ("ok", "vide", "panne"):
            etat.appels_vus.add((nom, argument))
        if statut == "ok":
            etat.ajouter_observation(texte, nom, argument, etat.pas)
            texte = "Observation : " + texte
        etat.dernier_echange = (sortie, texte)


# ═══ ÉTAPE 6 — suspendre, puis reprendre au même endroit ═════════════════════════════════════════════════
# Objectif : pendant que l'utilisateur réfléchit, le programme n'appelle PAS le modèle ; quand il répond,
# la tâche repart de l'état exact où elle s'était arrêtée.
#
# reprendre(etat, reponse_utilisateur, consigne, outils, appeler, max_pas=8, budget_contexte=6000)
#   - ValueError si l'état n'est pas en attente de clarification, ou si la réponse est vide ;
#   - enregistre la réponse (etat.noter_clarification), repasse en "en_cours", puis relance `executer`.
# Les pas déjà consommés restent consommés : la reprise ne remet pas le compteur à zéro.
def reprendre(etat, reponse_utilisateur, consigne, outils, appeler, max_pas=8, budget_contexte=6000):
    if etat.statut != "en_attente_clarification":
        raise ValueError(f"rien à reprendre : statut {etat.statut!r}")
    if not isinstance(reponse_utilisateur, str) or not reponse_utilisateur.strip():
        raise ValueError("la réponse de l'utilisateur ne peut pas être vide")

    etat.noter_clarification(etat.question_en_attente, reponse_utilisateur.strip(), etat.pas)
    etat.question_en_attente = None
    etat.changer_statut("en_cours", etat.pas)
    return executer(etat, consigne, outils, appeler, max_pas, budget_contexte)


# ═══ ÉTAPE 7 — vérifier la réponse sans connaître la bonne ═══════════════════════════════════════════════
# Objectif : refuser une réponse suspecte sans jamais voir la réponse attendue. Version RÉDUITE de la
# leçon 06 : deux règles seulement.
#
# verifier_reponse(question, reponse, observations) -> liste de codes ([] = acceptée)
#   observations : liste de (outil, argument, contenu)
#   "reponse_vide"          la réponse est vide
#   "unite_absente"         la question demande une réponse « en mètres / kilomètres / kilogrammes /
#                           tonnes / heures / minutes » et la réponse n'a pas cette unité APRÈS un chiffre
#                           (m, mètre(s), km, kilomètre(s)... ; « km » n'est pas « m », « m² » non plus)
#   "nombre_contradictoire" un calcul réussi a donné un résultat, mais AUCUN nombre de la réponse ne
#                           l'utilise (lire « 6 100 000 » comme 6100000 ; virgule décimale ; espaces)
# Limite voulue (c'est la variante « souple » de la leçon 06) : un nombre inventé qui ne contredit aucun calcul
# n'est PAS détecté.
def sans_accents(texte):
    decompose = unicodedata.normalize("NFD", texte)
    return "".join(c for c in decompose if not unicodedata.combining(c)).lower()


# unité -> (mots qui la DEMANDENT dans la question, jetons qui la SATISFONT dans la réponse)
UNITES = {
    "mètre": (r"metres?", r"m|metres?"),
    "kilomètre": (r"kilometres?", r"km|kilometres?"),
    "kilogramme": (r"kilogrammes?", r"kg|kilogrammes?"),
    "tonne": (r"tonnes?", r"t|tonnes?"),
    "heure": (r"heures?", r"h|heures?"),
    "minute": (r"minutes?", r"min|minutes?"),
}


def nombres(texte):
    """Nombres écrits dans un texte : espaces de milliers et virgule décimale tolérés."""
    texte = re.sub(r"(?<=\d)[ \u202f\u00a0](?=\d{3}(?!\d))", "", texte)
    return [float(n.replace(",", ".")) for n in re.findall(r"-?\d+(?:[.,]\d+)?", texte)]


def unite_absente(question, reponse):
    question, reponse = sans_accents(question), sans_accents(reponse)
    demandees = [satisfait for demande, satisfait in UNITES.values() if re.search(rf"\b(?:{demande})\b", question)]
    if not demandees:
        return False
    return not any(re.search(rf"\d\s*(?:{satisfait})(?![\w²³/])", reponse) for satisfait in demandees)


# jeton d'unité -> (famille, facteur vers l'unité voisine de la même famille : km/m, t/kg, h/min)
ECHELLE = {"km": 1000, "kilometre": 1000, "m": 1000, "metre": 1000, "kg": 1000, "kilogramme": 1000,
           "t": 1000, "tonne": 1000, "h": 60, "heure": 60, "min": 60, "minute": 60}
ANNONCE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*(kilometres?|kilogrammes?|metres?|minutes?|heures?|tonnes?|km|kg|min|m|h|t)"
                     r"(?![\w²³/])")


def sans_milliers(texte):
    return re.sub(r"(?<=\d)[ \u202f\u00a0](?=\d{3}(?!\d))", "", texte)


def valeurs_annoncees(reponse):
    """Les nombres que la réponse ANNONCE comme mesures : un nombre directement suivi d'une unité.
    Les nombres sans unité (« selon la source 2 », « en 3 étapes ») sont accessoires et ignorés."""
    return [(abs(float(n.replace(",", "."))), unite) for n, unite in ANNONCE.findall(sans_accents(sans_milliers(reponse)))]


def proche(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def nombre_contradictoire(question, reponse, observations):
    calculs = [contenu for outil, _, contenu in observations if outil == "calculer"]
    attendus = [abs(n) for n in nombres(calculs[-1])] if calculs else []   # le DERNIER calcul réussi fait référence
    if not attendus:
        return False
    # 1. la réponse doit utiliser le résultat (au signe près : « dépasse de 3 700 » pour 2400-6100)
    if not any(proche(abs(d), a) for d in nombres(reponse) for a in attendus):
        return True
    # 2. chaque valeur annoncée doit être le résultat, son changement d'unité (x ou / 1000, 60), ou un nombre
    #    déjà présent dans la question, une observation ou un argument de calcul (opérande cité)
    connus = [abs(n) for texte in [question, *[a for o, a, _ in observations if o == "calculer"],
                                   *[c for _, _, c in observations]] for n in nombres(texte)]
    for valeur, unite in valeurs_annoncees(reponse):
        echelle = ECHELLE[unite.rstrip("s")]
        derives = [a * f for a in attendus for f in (1, echelle, 1 / echelle)]
        if not any(proche(valeur, v) for v in derives + connus):
            return True
    return False


def verifier_reponse(question, reponse, observations):
    if not reponse.strip():
        return ["reponse_vide"]
    codes = []
    if unite_absente(question, reponse):
        codes.append("unite_absente")
    if nombre_contradictoire(question, reponse, observations):
        codes.append("nombre_contradictoire")
    return codes


# ═══ ÉTAPE 8 — assembler ═════════════════════════════════════════════════════════════════════════════════
# Objectif : brancher les briques dans le bon ordre, avec UN seul point où une réponse est contrôlée.
#
# class Agent(appeler, outils, consigne, verifier=True)
#   .demarrer(demande) -> (etat, résultat)       crée l'état et appelle `executer`
#   .reprendre(etat, reponse_utilisateur) -> résultat
#   .codes_rejet                                 codes du dernier rejet ([] sinon)
# Si `verifier` est vrai et que le résultat est ("reponse", t) : appeler `verifier_reponse` avec la question
# COMPLÈTE (la demande plus les réponses de clarification) et les observations de l'état. Refus -> l'état passe
# à "arretee" (raison_arret "rejet") et le résultat devient ("arret", "rejet") : la réponse n'est PAS présentée.
class Agent:
    def __init__(self, appeler, outils, consigne, verifier=True):
        self.appeler = appeler
        self.outils = outils
        self.consigne = consigne
        self.verifier = verifier
        self.max_pas = 8                    # réglables par attribut, sans toucher à la signature
        self.budget_contexte = 6000
        self.codes_rejet = []

    def demarrer(self, demande):
        self.codes_rejet = []
        etat = Etat(demande)
        resultat = executer(etat, self.consigne, self.outils, self.appeler, self.max_pas, self.budget_contexte)
        return etat, self._conclure(etat, resultat)

    def reprendre(self, etat, reponse_utilisateur):
        self.codes_rejet = []
        resultat = reprendre(etat, reponse_utilisateur, self.consigne, self.outils, self.appeler,
                             self.max_pas, self.budget_contexte)
        return self._conclure(etat, resultat)

    def _conclure(self, etat, resultat):
        """Unique point de contrôle : seule une réponse finale passe par le vérificateur."""
        if not self.verifier or resultat[0] != "reponse":
            return resultat
        observations = [(o.outil, o.argument, o.contenu) for o in etat.observations]
        # question complète = la demande + les réponses de l'UTILISATEUR (l'unité qu'il précise compte). Les
        # questions du modèle en sont exclues : il pourrait élargir lui-même les unités acceptées.
        question = " ".join([etat.demande] + [reponse for _, reponse in etat.clarifications_obtenues])
        self.codes_rejet = verifier_reponse(question, resultat[1], observations)
        if not self.codes_rejet:
            return resultat
        # `etat.reponse` est CONSERVÉE (comme dans la référence) pour l'audit : seul le statut "arretee" et le
        # résultat ("arret", "rejet") disent qu'elle n'a pas été acceptée. Un appelant doit lire le résultat.
        etat.raison_arret = "rejet"
        etat.changer_statut("arretee", etat.pas)
        return ("arret", "rejet")
