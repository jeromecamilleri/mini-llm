"""
09_agents — leçon 02 : la boucle, avec le modèle fourni de l'extérieur
=======================================================================

Même logique que `harnais.boucle` (leçon 01, laissée intacte), avec une seule différence :
le modèle n'est plus un nom passé à une fonction globale, mais une fonction `appeler(messages,
dernier)` fournie par l'appelant. C'est ce qui permet de rejouer des sorties enregistrées avec
`agents_modele.ModeleScripte`. Le protocole, les messages d'erreur, la trace et les raisons d'arrêt
sont ceux de la leçon 01.
"""

from agents_protocole import lire_action


def boucle(question, consigne, outils, appeler, max_pas=6, dernier=False):
    """Fait tourner l'agent. `outils` : dictionnaire nom -> fonction.
    Renvoie (réponse ou None, trace, raison d'arrêt)."""
    messages = [{"role": "system", "content": consigne}, {"role": "user", "content": question}]
    trace = []
    for pas in range(1, max_pas + 1):
        sortie = appeler(messages, dernier=dernier and pas == max_pas)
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
