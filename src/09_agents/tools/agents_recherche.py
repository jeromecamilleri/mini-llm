"""
09_agents — leçon 02 : l'outil « chercher »
============================================

À la leçon 01, `chercher` vivait dans le script et lisait des variables globales. Ici il est fabriqué
par `creer_chercheur(passages, vecteurs, encoder)` : les données et la fonction qui transforme une
requête en vecteur sont des PARAMÈTRES. On peut donc le vérifier avec de petits vecteurs inventés,
sans Ollama.

`vecteurs` doit déjà être normalisé (norme 1 par ligne) : `normaliser` le fait.
Le format renvoyé est celui de la leçon 01 : « [i] titre : 400 premiers caractères ».
"""

import json
import urllib.request

import numpy as np

OLLAMA_EMBED = "http://localhost:11434/api/embed"


def normaliser(vecteurs):
    return vecteurs / np.maximum(np.linalg.norm(vecteurs, axis=1, keepdims=True), 1e-9)


def encoder_bge_m3(requete):
    """Vecteur de la requête par bge-m3 via Ollama (même requête que la leçon 01)."""
    corps = {"model": "bge-m3", "input": [requete], "keep_alive": "2m"}
    envoi = urllib.request.Request(OLLAMA_EMBED, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(envoi, timeout=120) as reponse:
        return np.array(json.load(reponse)["embeddings"][0], dtype=np.float32)


def creer_chercheur(passages, vecteurs, encoder=encoder_bge_m3, k=3, longueur=400):
    """Renvoie la fonction `chercher(requete)` : les k passages les plus proches, en texte."""
    def chercher(requete):
        v = np.asarray(encoder(requete), dtype=np.float32)
        meilleurs = np.argsort(-(vecteurs @ (v / np.linalg.norm(v))))[:k]
        return "\n".join(f"[{i}] {passages[n]['titre']} : {passages[n]['texte'][:longueur]}"
                         for i, n in enumerate(meilleurs, 1))
    return chercher
