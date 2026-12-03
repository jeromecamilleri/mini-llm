"""
09_agents — leçon 05 : l'état d'une tâche, son historique et les contextes qu'on en tire
=========================================================================================

Quatre notions, volontairement SÉPARÉES :

- HISTORIQUE : le journal des événements, en ajout seul. Chaque événement est figé et chaîné par une
  empreinte (comme un registre de comptabilité) : modifier le passé se détecte. Il ne sert jamais
  directement de contexte.
- OBSERVATIONS : résultats d'outils, chacun avec sa PROVENANCE (outil, argument, événement, pas).
  Ce sont les seules choses qui peuvent établir un fait.
- ÉTAT : où en est la tâche (demande, statut, budgets, observations, faits, hypothèses, contradictions).
- CONTEXTE : ce que le modèle voit à un instant donné, fabriqué À LA DEMANDE depuis l'état et
  l'historique, avec un budget en caractères. Deux fabriques :
    * `contexte_recent` : les derniers événements qui tiennent dans le budget ;
    * `contexte_structure` : les observations utiles d'abord (preuves, contradictions), puis les
      plus récentes, les hypothèses étiquetées « non prouvées », et les deux derniers échanges.

Règle d'or : une affirmation du modèle n'est JAMAIS une preuve. Elle devient une HYPOTHÈSE.
Un FAIT exige au moins une observation existante qui le contient (et, si une valeur est donnée,
cette valeur doit figurer dans l'observation citée). Deux observations qui se contredisent sont
toutes deux conservées et signalées ; un fait ne peut pas s'appuyer sur l'une d'elles tant que la
contradiction n'est pas tranchée explicitement.

Un fait dont une preuve est contredite plus tard devient CONTESTÉ ; une observation écartée par un
arbitrage ne peut plus servir de preuve.

Limite assumée : le chaînage d'empreintes détecte une modification partielle, pas une réécriture complète
de la chaîne (n'importe qui peut recalculer les empreintes). Une vraie protection ancrerait la dernière
empreinte hors de l'objet.

Aucun état global : chaque tâche a son propre état et son propre historique, donc pas de contamination.
Cette mémoire de travail ne modifie pas les poids de Qwen ; rien n'est conservé entre deux tâches.
"""

import hashlib
import json
import re
from dataclasses import dataclass

from agents_taches import nombres

GENRES_EVENEMENT = frozenset({"demande", "sortie_modele", "observation", "retour_outil", "clarification_demandee",
                    "clarification_recue", "reponse", "statut", "hypothese", "fait", "contradiction",
                    "arbitrage", "arret", "contestation"})
PREFIXE_FINALE = "réponse finale : "
STATUTS = frozenset({"en_cours", "en_attente_clarification", "terminee", "arretee"})


class BudgetInsuffisant(ValueError):
    """Le budget de contexte ne suffit pas même pour la consigne et la demande."""


# ---- historique --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Evenement:
    numero: int
    genre: str
    contenu: str
    source: str          # qui parle : « utilisateur », « modèle », « outil:chercher », « programme »
    pas: int
    empreinte: str


def _empreinte(precedente, numero, genre, contenu, source, pas):
    charge = json.dumps([precedente, numero, genre, contenu, source, pas], ensure_ascii=False)
    return hashlib.sha256(charge.encode()).hexdigest()


def verifier_chaine(evenements):
    """Vrai si les numéros se suivent et si chaque empreinte correspond au contenu et au précédent."""
    precedente = ""
    for rang, e in enumerate(evenements, 1):
        if e.numero != rang or e.empreinte != _empreinte(precedente, e.numero, e.genre, e.contenu, e.source, e.pas):
            return False
        precedente = e.empreinte
    return True


class Historique:
    """Journal en ajout seul. Aucune méthode ne modifie ni ne supprime un événement passé."""

    def __init__(self):
        self._evenements = []

    def ajouter(self, genre, contenu, source, pas=0):
        if genre not in GENRES_EVENEMENT:
            raise ValueError(f"genre d'événement inconnu : {genre}")
        precedente = self._evenements[-1].empreinte if self._evenements else ""
        numero = len(self._evenements) + 1
        evenement = Evenement(numero, genre, str(contenu), source, pas,
                              _empreinte(precedente, numero, genre, str(contenu), source, pas))
        self._evenements.append(evenement)
        return evenement

    @property
    def evenements(self):
        return tuple(self._evenements)

    def verifier(self):
        return verifier_chaine(self._evenements)

    def __len__(self):
        return len(self._evenements)


# ---- observations, faits, hypothèses -----------------------------------------------------------

@dataclass(frozen=True)
class Observation:
    identifiant: str     # O1, O2...
    contenu: str
    outil: str
    argument: str
    evenement: int       # numéro de l'événement de l'historique qui l'a produite
    pas: int
    cle: str = ""        # grandeur décrite (ex. « rayon Zorax »), pour détecter les contradictions
    valeur: str = ""     # valeur de cette grandeur, telle que lue

    @property
    def provenance(self):
        return f"{self.outil}({self.argument!r}), événement {self.evenement}, pas {self.pas}"


@dataclass(frozen=True)
class Hypothese:
    identifiant: str     # H1, H2...
    texte: str
    source: str          # qui l'affirme (« modèle »)
    pas: int


@dataclass(frozen=True)
class Fait:
    identifiant: str     # F1, F2...
    texte: str
    preuves: tuple       # identifiants d'observations


# ---- état --------------------------------------------------------------------------------------

class Etat:
    """État d'UNE tâche. Les observations, faits et hypothèses ne se modifient que par les méthodes."""

    def __init__(self, demande):
        if not demande.strip():
            raise ValueError("demande vide")
        self.demande = demande
        self.historique = Historique()
        self._statut = "en_cours"
        self._reponse = None
        self.pas = 0
        self.secondes = 0.0
        self.config = None
        self._clarifs = []                 # [(question, réponse)] : fait partie de la demande, jamais oublié
        self.erreurs_format = 0
        self.refus_repetition = 0
        self.clarifications = 0
        self.deja_faits = {}
        self.question_en_attente = None
        self.raison_arret = None
        self._observations, self._hypotheses, self._faits = {}, {}, {}
        self._contradictions = []          # [id_a, id_b, résolue (None ou id retenu)]
        self._utiles = set()
        self._ecartees = set()             # observations perdantes d'un arbitrage
        self._contestes = set()            # faits dont une preuve est contredite
        self.historique.ajouter("demande", demande, "utilisateur")

    # -- lecture
    @property
    def statut(self):
        return self._statut

    @property
    def reponse(self):
        return self._reponse

    @property
    def clarifications_obtenues(self):
        return tuple(self._clarifs)

    def fait_conteste(self, identifiant):
        return identifiant in self._contestes

    def ecartee(self, identifiant):
        return identifiant in self._ecartees

    @property
    def observations(self):
        return tuple(self._observations.values())

    @property
    def hypotheses(self):
        return tuple(self._hypotheses.values())

    @property
    def faits(self):
        return tuple(self._faits.values())

    @property
    def contradictions(self):
        return tuple((a, b, resolue) for a, b, resolue in self._contradictions)

    def observation(self, identifiant):
        return self._observations[identifiant]

    def ids_utiles(self):
        """Observations à garder en priorité : preuves de faits, contradictoires, marquées utiles."""
        ids = set(self._utiles)
        for fait in self._faits.values():
            ids.update(fait.preuves)
        for a, b, _ in self._contradictions:
            ids.update((a, b))
        return ids

    # -- écriture
    def changer_statut(self, statut, pas=0):
        if statut not in STATUTS:
            raise ValueError(f"statut inconnu : {statut}")
        self._statut = statut
        self.historique.ajouter("statut", statut, "programme", pas)

    def terminer(self, reponse, pas=0):
        """Enregistre la réponse finale. Elle reste une AFFIRMATION du modèle : une hypothèse, jamais un fait."""
        self.historique.ajouter("reponse", reponse, "modèle", pas)
        self._reponse = reponse
        self.noter_hypothese(f"{PREFIXE_FINALE}{reponse}", "modèle", pas)
        self.changer_statut("terminee", pas)

    def noter_clarification(self, question, reponse, pas=0):
        self.historique.ajouter("clarification_recue", reponse, "utilisateur", pas)
        self._clarifs.append((question, reponse))

    def ajouter_observation(self, contenu, outil, argument, pas, cle="", valeur=""):
        """Enregistre un résultat d'outil (événement + observation). Renvoie l'observation."""
        evenement = self.historique.ajouter("observation", contenu, f"outil:{outil}", pas)
        identifiant = f"O{len(self._observations) + 1}"
        obs = Observation(identifiant, contenu, outil, argument, evenement.numero, pas, cle, valeur)
        if cle and not str(valeur).strip():
            raise ValueError("une clé d'observation exige une valeur non vide")
        if cle:
            for ancienne in self._observations.values():
                if ancienne.cle == cle and _normaliser(ancienne.valeur) != _normaliser(valeur):
                    self._contradictions.append([ancienne.identifiant, identifiant, None])
                    self.historique.ajouter("contradiction", f"{ancienne.identifiant} / {identifiant} : {cle}",
                                            "programme", pas)
                    for fait in self._faits.values():
                        if {ancienne.identifiant, identifiant} & set(fait.preuves) and fait.identifiant not in self._contestes:
                            self._contestes.add(fait.identifiant)
                            self.historique.ajouter("contestation", f"{fait.identifiant} contesté : preuve contredite",
                                                    "programme", pas)
        self._observations[identifiant] = obs
        return obs

    def marquer_utile(self, identifiant):
        if identifiant not in self._observations:
            raise KeyError(f"observation inconnue : {identifiant}")
        self._utiles.add(identifiant)

    def noter_hypothese(self, texte, source="modèle", pas=0):
        """Une affirmation non prouvée. Aucune validation, aucune promotion automatique."""
        identifiant = f"H{len(self._hypotheses) + 1}"
        self._hypotheses[identifiant] = Hypothese(identifiant, texte, source, pas)
        self.historique.ajouter("hypothese", texte, source, pas)
        return self._hypotheses[identifiant]

    def contradiction_ouverte(self, identifiant):
        return any(not resolue and identifiant in (a, b) for a, b, resolue in self._contradictions)

    def etablir_fait(self, texte, preuves, valeur):
        """Établit un fait SEULEMENT à partir d'observations existantes, sans contradiction ouverte
        et non écartées. `valeur` (obligatoire) doit figurer dans l'une des observations citées, hors de
        l'argument de l'outil (un outil qui répète la question du modèle ne prouve rien)."""
        preuves = tuple(preuves)
        if not str(valeur).strip():
            raise ValueError("un fait exige une valeur à retrouver dans la preuve")
        if not preuves:
            raise ValueError("un fait exige au moins une observation comme preuve")
        for identifiant in preuves:
            if identifiant not in self._observations:
                raise ValueError(f"preuve inconnue : {identifiant} (une affirmation n'est pas une observation)")
            if identifiant in self._ecartees:
                raise ValueError(f"{identifiant} a été écartée par un arbitrage")
            if self.contradiction_ouverte(identifiant):
                raise ValueError(f"{identifiant} est en contradiction non tranchée")
        if not any(_contient_valeur(_sans_argument(self._observations[i]), valeur) for i in preuves):
            raise ValueError(f"la valeur {valeur!r} ne figure dans aucune observation citée")
        identifiant = f"F{len(self._faits) + 1}"
        self._faits[identifiant] = Fait(identifiant, texte, preuves)
        self.historique.ajouter("fait", f"{identifiant} : {texte} (preuves {', '.join(preuves)})", "programme", self.pas)
        return self._faits[identifiant]

    def trancher(self, id_a, id_b, retenue, raison):
        """Résout explicitement une contradiction. Aucune observation n'est supprimée."""
        for contradiction in self._contradictions:
            if {contradiction[0], contradiction[1]} == {id_a, id_b} and not contradiction[2]:
                if retenue not in (id_a, id_b):
                    raise ValueError("l'observation retenue doit être l'une des deux")
                contradiction[2] = retenue
                self._ecartees.add(id_b if retenue == id_a else id_a)
                self.historique.ajouter("arbitrage", f"{id_a}/{id_b} : {retenue} retenue ({raison})", "programme", self.pas)
                return
        raise ValueError("aucune contradiction ouverte entre ces deux observations")


def _sans_argument(obs):
    return obs.contenu.replace(obs.argument, " ") if obs.argument.strip() else obs.contenu


def _normaliser(valeur):
    texte = str(valeur).strip().replace(" ", "").replace(",", ".")
    try:
        return float(texte)
    except ValueError:
        return str(valeur).strip().lower()


def _contient_valeur(contenu, valeur):
    texte = str(valeur).strip()
    if not texte:
        return False
    try:
        return float(texte.replace(" ", "").replace(",", ".")) in nombres(contenu)
    except ValueError:
        return re.search(r"(?<!\w)" + re.escape(texte.lower()) + r"(?!\w)", contenu.lower()) is not None


# ---- contextes ---------------------------------------------------------------------------------

def taille(messages):
    return sum(len(m["content"]) for m in messages)


def _message(evenement):
    """Événement -> message de conversation, ou None s'il n'a pas sa place dans une conversation."""
    if evenement.genre == "hypothese" and evenement.contenu.startswith(PREFIXE_FINALE):
        return None                                                  # déjà dans la sortie du modèle
    if evenement.genre in ("sortie_modele", "hypothese"):          # ce que le modèle a dit reste dans la conversation
        return {"role": "assistant", "content": evenement.contenu}
    if evenement.genre == "observation":
        return {"role": "user", "content": f"Observation : {evenement.contenu}"}
    if evenement.genre == "retour_outil":
        return {"role": "user", "content": f"Message du programme : {evenement.contenu}"}
    return None          # les clarifications vivent dans la demande (voir `_demande`)


def _demande(etat):
    """La demande suivie des clarifications obtenues : elles ne sortent jamais de la fenêtre."""
    texte = etat.demande
    for question, reponse in etat.clarifications_obtenues:
        texte += f"\nQuestion posée : {question}\nRéponse de l'utilisateur : {reponse}"
    return texte


def _base(etat, consigne, budget):
    messages = [{"role": "system", "content": consigne}, {"role": "user", "content": _demande(etat)}]
    if taille(messages) > budget:
        raise BudgetInsuffisant(f"{taille(messages)} caractères nécessaires pour la consigne et la demande, budget {budget}")
    return messages


def contexte_recent(etat, consigne, budget):
    """Consigne, demande, puis les derniers messages de l'historique qui tiennent dans le budget
    (messages entiers, du plus récent au plus ancien, remis dans l'ordre)."""
    base = _base(etat, consigne, budget)
    restant, gardes = budget - taille(base), []
    for evenement in reversed(etat.historique.evenements):
        message = _message(evenement)
        if message is None:
            continue
        if len(message["content"]) > restant:
            break
        gardes.append(message)
        restant -= len(message["content"])
    return base + list(reversed(gardes))


def _blocs_memoire(etat):
    """(priorité, identifiant, texte) : 0 = preuves, faits et contradictions, 1 = hypothèses étiquetées,
    2 = autres observations (récentes d'abord)."""
    utiles, blocs = etat.ids_utiles(), []
    for obs in reversed(etat.observations):
        marque = " [CONTRADICTION OUVERTE]" if etat.contradiction_ouverte(obs.identifiant) else ""
        marque += " [ÉCARTÉE]" if etat.ecartee(obs.identifiant) else ""
        texte = f"- {obs.identifiant}{marque} (source : {obs.provenance}) : {obs.contenu}"
        blocs.append((0 if obs.identifiant in utiles else 2, obs.identifiant, texte))
    for fait in etat.faits:
        etiquette = "FAIT CONTESTÉ (preuve contredite)" if etat.fait_conteste(fait.identifiant) else "FAIT établi"
        blocs.append((0, fait.identifiant, f"- {fait.identifiant} {etiquette} par {', '.join(fait.preuves)} : {fait.texte}"))
    for h in etat.hypotheses:
        blocs.append((1, h.identifiant, f"- {h.identifiant} NON PROUVÉE (affirmée par {h.source}) : {h.texte}"))
    return sorted(blocs, key=lambda b: b[0])      # tri stable : à priorité égale, plus récent d'abord


def contexte_structure(etat, consigne, budget, derniers=2):
    """Consigne, puis la demande suivie d'une mémoire structurée (observations utiles d'abord,
    étiquettes FAIT / NON PROUVÉE / CONTRADICTION OUVERTE), puis les `derniers` derniers messages.
    Ce qui ne tient pas est omis ET signalé. Taille toujours <= budget."""
    base = _base(etat, consigne, budget)
    gardes = [m for m in map(_message, etat.historique.evenements) if m][-derniers:] if derniers else []
    while gardes and taille(base) + taille(gardes) + 200 > budget:
        gardes = gardes[1:]                               # réserve réduite si le budget est serré
    entete = "\n\nMémoire de la tâche (les observations sont des résultats d'outils ; les affirmations du modèle ne sont pas des preuves) :\n"
    place = budget - taille(base) - taille(gardes)
    blocs = _blocs_memoire(etat)
    complet = "\n".join(texte for _, _, texte in blocs)
    if not blocs:
        return [base[0], base[1]] + gardes
    if len(entete) + len(complet) <= place:
        return [base[0], {"role": "user", "content": base[1]["content"] + entete + complet}] + gardes

    def marqueur(omises):
        return f"(omis faute de place : {len(omises)} élément(s), dont {', '.join(omises[:3])})"
    reserve = len(marqueur(["O99999"] * 3)) + 5                # marqueur de taille bornée (+ chiffres du compteur)
    while len(entete) + reserve > place and gardes:
        place += len(gardes.pop(0)["content"])                      # on sacrifie d'abord les derniers messages
    if len(entete) + reserve > place:
        raise BudgetInsuffisant(f"le budget {budget} ne permet pas de signaler les omissions de la mémoire")
    disponible = place - len(entete) - reserve
    gardees, omises = [], []
    for _, identifiant, texte in blocs:
        cout = len(texte) + 1
        if cout <= disponible:
            gardees.append(texte)
            disponible -= cout
        else:
            omises.append(identifiant)
    memoire = entete + "\n".join(gardees + [marqueur(omises)])
    return [base[0], {"role": "user", "content": base[1]["content"] + memoire}] + gardes
