"""
09_agents — leçon 02 : l'appel au modèle, et un faux modèle pour vérifier sans GPU
==================================================================================

Le harnais ne dépend pas d'Ollama : il reçoit une fonction `appeler(messages, dernier)` qui renvoie
le texte du modèle. Deux réalisations :
- `appeler_modele` : le vrai appel HTTP (même requête que `harnais.appeler_modele` de la leçon 01) ;
- `ModeleScripte` : un faux modèle qui rejoue des sorties enregistrées, pour vérifier la boucle
  sans Qwen, sans GPU et de façon reproductible.
"""

import json
import time
import urllib.request

OLLAMA_CHAT = "http://localhost:11434/api/chat"


def appeler_modele(messages, modele, dernier=False, longueur=200):
    """Envoie la conversation au modèle et renvoie son texte (identique à la leçon 01)."""
    corps = {"model": modele, "stream": False, "think": False, "messages": messages,
             "options": {"temperature": 0, "seed": 0, "num_predict": longueur}}
    if dernier:
        corps["keep_alive"] = 0
    requete = urllib.request.Request(OLLAMA_CHAT, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(requete, timeout=300) as reponse:
        return json.load(reponse)["message"]["content"]


class ModeleScripte:
    """Faux modèle : renvoie les sorties données, dans l'ordre. Garde les conversations reçues
    (`vus`) pour vérifier ce que le harnais lui a réellement envoyé."""

    def __init__(self, sorties):
        self.sorties = list(sorties)
        self.vus = []

    def __call__(self, messages, dernier=False):
        if len(self.vus) >= len(self.sorties):
            raise RuntimeError("le faux modèle n'a plus de sortie enregistrée")
        self.vus.append([dict(m) for m in messages])
        return self.sorties[len(self.vus) - 1]


class ModeleCompteur:
    """Appelle le vrai modèle et cumule le coût : appels, tokens lus (`prompt_eval_count`), tokens
    écrits (`eval_count`) et secondes. Même requête que `appeler_modele`, plus les compteurs."""

    def __init__(self, modele, longueur=200, temperature=0, graine=0):
        self.modele, self.longueur = modele, longueur
        self.temperature, self.graine = temperature, graine
        self.appels = self.tokens_lus = self.tokens_ecrits = 0
        self.secondes = 0.0

    def __call__(self, messages, dernier=False, longueur=None):
        corps = {"model": self.modele, "stream": False, "think": False, "messages": messages,
                 "options": {"temperature": self.temperature, "seed": self.graine,
                                "num_predict": longueur or self.longueur}}
        if dernier:
            corps["keep_alive"] = 0
        requete = urllib.request.Request(OLLAMA_CHAT, json.dumps(corps).encode(), {"Content-Type": "application/json"})
        debut = time.monotonic()
        with urllib.request.urlopen(requete, timeout=300) as reponse:
            donnees = json.load(reponse)
        self.secondes += time.monotonic() - debut
        self.appels += 1
        self.tokens_lus += donnees.get("prompt_eval_count", 0)
        self.tokens_ecrits += donnees.get("eval_count", 0)
        return donnees["message"]["content"]

    @property
    def tokens(self):
        return self.tokens_lus + self.tokens_ecrits
