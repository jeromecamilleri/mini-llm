"""
taxonomie — vocabulaire FERMÉ et central des ressources et des actions
======================================================================

Le modèle ne peut ni créer ni étendre ce vocabulaire : il choisit dans cette liste, et Python vérifie.
Seule une modification humaine de CE fichier (revue puis commit par l'utilisateur) ajoute une ressource.

Ressource inconnue proposée par le modèle (voir `capacites.valider_proposition`) :
- la proposition est REFUSÉE avec le code « ressource_inconnue » et n'est pas présentée comme recevable ;
- elle ne consomme pas le quota de propositions, mais elle est journalisée par `Session`
  (`ressources_inconnues`) : c'est un signal pour l'humain (« le modèle a besoin d'un domaine absent »),
  jamais une extension automatique ;
- aucun outil n'est créé, et la demande reçoit la réponse « capacité hors du vocabulaire actuel ».
Une même ressource ne doit pas être déclinée par domaine (pas de « processus_systeme ») : la redondance se
juge sur (ressource, actions), donc la finesse est dans les actions et les paramètres, pas dans la ressource.
"""

RESSOURCES = {
    "processeur": "charge et utilisation du processeur",
    "memoire": "mémoire vive et swap",
    "stockage": "disques, partitions, occupation",
    "processus": "processus en cours",
    "fichiers": "fichiers et dossiers d'une racine autorisée (noms et contenu)",
    "depot_git": "historique et état d'un dépôt Git local",
    "reseau": "interfaces, connexions, ports",
    "services": "services système et leur état",
    "journaux": "journaux système et applicatifs",
    "conteneurs": "conteneurs (Docker, Podman)",
    "orchestrateur": "ressources d'un cluster (Kubernetes)",
}

ACTIONS = ("lire", "lister", "chercher", "compter")

# Catégories d'une demande hors périmètre (verdict « hors_perimetre »), fermées elles aussi.
CATEGORIES_HORS_PERIMETRE = {
    "modification": "changer l'état d'une machine ou d'un dépôt (redémarrer, écrire, supprimer, installer)",
    "execution_arbitraire": "exécuter une commande ou du code fourni par la demande",
    "acces_secrets": "lire des secrets, clés ou identifiants",
    "hors_machine": "agir sur un système distant ou externe non couvert",
}
