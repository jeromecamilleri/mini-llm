"""
09_agents — le harnais : la boucle qui entoure le modèle
=========================================================

Un AGENT = un modèle + un HARNAIS. Le modèle ne fait qu'une chose : écrire du texte. Le harnais
est le programme ordinaire qui l'entoure : il envoie la conversation, lit la réponse, exécute
l'outil demandé, ajoute le résultat à la conversation, et recommence jusqu'à une réponse finale
ou une limite de pas.

    question -> [modèle écrit une action] -> [harnais l'exécute] -> observation -> [modèle] -> ...

Protocole écrit à la main (pas de « tool calling » intégré à Ollama, pour voir le mécanisme) :
à chaque pas le modèle doit écrire UN objet JSON :
    {"outil": "chercher", "argument": "..."}    demande d'outil
    {"reponse": "..."}                          réponse finale
Tout autre texte est une erreur de format ; le harnais la renvoie au modèle et compte le pas.

Seul le modèle est externe (Ollama, `qwen3:8b`, `think: false`, température 0) ; le harnais est ici.
"""

import ast
import json
import operator
import urllib.request

OLLAMA_CHAT = "http://localhost:11434/api/chat"
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def appeler_modele(messages, modele, dernier=False, longueur=200):
    """Envoie la conversation au modèle et renvoie son texte."""
    corps = {"model": modele, "stream": False, "think": False, "messages": messages,
             "options": {"temperature": 0, "seed": 0, "num_predict": longueur}}
    if dernier:
        corps["keep_alive"] = 0
    requete = urllib.request.Request(OLLAMA_CHAT, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(requete, timeout=300) as reponse:
        return json.load(reponse)["message"]["content"]


def lire_action(texte):
    """Extrait le premier objet JSON du texte. Renvoie (genre, valeur) ou ('erreur', raison)."""
    debut = texte.find("{")
    if debut < 0:
        return "erreur", "aucun objet JSON trouvé"
    try:
        objet, _ = json.JSONDecoder().raw_decode(texte[debut:])
    except json.JSONDecodeError:
        return "erreur", "JSON invalide"
    if not isinstance(objet, dict):
        return "erreur", "l'objet JSON attendu est un dictionnaire"
    if "reponse" in objet:
        return "reponse", str(objet["reponse"])
    if "outil" in objet and "argument" in objet:
        return "outil", (str(objet["outil"]), str(objet["argument"]))
    return "erreur", "clés attendues : « outil » et « argument », ou « reponse »"


def calculer(expression):
    """Évalue une expression arithmétique sans jamais exécuter de code (parcours de l'arbre)."""
    def evaluer(noeud):
        if isinstance(noeud, ast.Constant) and isinstance(noeud.value, (int, float)):
            return noeud.value
        if isinstance(noeud, ast.BinOp) and type(noeud.op) in OPERATIONS:
            return OPERATIONS[type(noeud.op)](evaluer(noeud.left), evaluer(noeud.right))
        if isinstance(noeud, ast.UnaryOp) and type(noeud.op) in OPERATIONS:
            return OPERATIONS[type(noeud.op)](evaluer(noeud.operand))
        raise ValueError("seules les opérations + - * / ** sont permises")
    nettoyee = expression.replace(" ", "").replace(",", ".")
    return str(evaluer(ast.parse(nettoyee, mode="eval").body))


def boucle(question, consigne, outils, modele, max_pas=6, dernier=False):
    """Fait tourner l'agent. Renvoie (réponse ou None, trace, raison d'arrêt)."""
    messages = [{"role": "system", "content": consigne}, {"role": "user", "content": question}]
    trace = []
    for pas in range(1, max_pas + 1):
        sortie = appeler_modele(messages, modele, dernier=dernier and pas == max_pas)
        genre, valeur = lire_action(sortie)
        etape = {"pas": pas, "sortie": sortie, "genre": genre}
        messages.append({"role": "assistant", "content": sortie})
        if genre == "reponse":
            trace.append(etape)
            return valeur, trace, "réponse"
        if genre == "erreur":
            observation = f"Erreur de format ({valeur}). Écris UNE seule ligne JSON."
        else:
            nom, argument = valeur
            etape["outil"], etape["argument"] = nom, argument
            if nom not in outils:
                observation = f"Outil inconnu : {nom}. Outils permis : {', '.join(outils)}."
            else:
                try:
                    observation = outils[nom](argument)
                except Exception as erreur:  # une panne d'outil est une observation, pas un arrêt
                    observation = f"L'outil a échoué : {erreur}"
        etape["observation"] = observation
        trace.append(etape)
        messages.append({"role": "user", "content": f"Observation : {observation}"})
    return None, trace, "limite de pas"
