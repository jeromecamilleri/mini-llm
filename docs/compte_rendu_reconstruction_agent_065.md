# Reconstruction guidée de l'agent --- Exercice 06.5

**Date : 1er décembre 2026**\
**Projet : `mini-llm` --- chapitre 09, agents**\
**Fichier de travail :** `src/09_agents/scripts/065c_exercice_agent.py`\
**Tests associés :** `src/09_agents/scripts/065d_tests_exercice.py`

## 1. Objectif

Reconstruire progressivement l'agent de l'exercice 06.5 pour en
comprendre l'architecture et le fonctionnement. L'objectif n'est pas
d'apprendre les subtilités de Python, mais de comprendre les
responsabilités, les flux de données, les états, les erreurs et les
choix de conception.

**Répartition du travail :** Copilot réalise le codage ; je comprends,
examine et valide les choix techniques étape par étape.

## 2. Scénario de référence

Les exemples de calculatrice étaient trop artificiels : un LLM n'est pas
nécessaire pour effectuer une multiplication.

Nous avons retenu un exemple d'administration système :

> « Mon serveur `srv-prod-01` semble lent. Peux-tu vérifier son état ? »

L'agent peut notamment demander l'exécution de commandes comme `uptime`,
`free -h`, `df -h`, `top`, `ps` ou éventuellement `iostat`.

Le but n'est pas de construire immédiatement un outil complet de
supervision, mais de comprendre comment un LLM pilote des outils
externes à travers un programme Python.

### Répartition des responsabilités

-   **LLM :** comprendre la demande, choisir une action, analyser les
    résultats et formuler une conclusion.
-   **Python :** contrôler les instructions, exécuter les outils,
    conserver l'état, gérer les erreurs et orchestrer le déroulement.

Le LLM décide et raisonne ; Python contrôle et exécute. Le LLM n'est ni
un mécanisme d'exécution fiable ni une autorité de sécurité.

## 3. Parcours des huit étapes

### Étape 1 --- `lire_action()` : protocole de communication

Le LLM doit communiquer sa décision à Python dans un format structuré.
Trois décisions sont prévues :

  -------------------------------------------------------------------------------------------------------------
  Décision                Exemple                                                       Conséquence
  ----------------------- ------------------------------------------------------------- -----------------------
  Utiliser un outil       `{"outil":"executer_commande","argument":"free -h"}`          Python traite l'appel

  Répondre                `{"reponse":"Le diagnostic est terminé."}`                    La tâche peut se
                                                                                        terminer

  Demander une précision  `{"clarification":"Depuis quand le serveur est-il lent ?"}`   La tâche est suspendue
  -------------------------------------------------------------------------------------------------------------

`lire_action()` est un parseur de protocole. Il vérifie le JSON, les
clés autorisées, les types et la cohérence de la décision.

Il ne vérifie pas si l'action est sûre ou pertinente. Un JSON demandant
un outil dangereux peut être syntaxiquement valide : le contrôle de
l'exécution appartient à un autre composant.

Un message avec du texte autour du JSON doit être refusé, même s'il est
compréhensible pour un humain :

``` text
Je vais vérifier la mémoire du serveur.
{"outil": "executer_commande", "argument": "free -h"}
```

Un JSON valide qui demande un outil inexistant n'est pas une erreur de
protocole : c'est une erreur de traitement de l'outil, gérée à l'étape
2.

**Conclusion :** `lire_action()` vérifie uniquement la conformité au
protocole.

### Étape 2 --- `executer_outil()` : exécution et gestion des erreurs

Après interprétation, Python vérifie que l'outil existe, que ses
arguments sont acceptables et exécute l'appel.

  -----------------------------------------------------------------------
  Situation               Exemple                 Traitement
  ----------------------- ----------------------- -----------------------
  Outil inconnu           Outil absent de la      Refuser et signaler
                          liste                   

  Argument invalide       Argument vide           Refuser

  Argument trop long      Dépassement de la       Refuser
                          limite                  

  Outil en panne          Exception pendant       Signaler la panne
                          l'exécution             

  Résultat vide           Aucun contenu retourné  Signaler l'absence de
                                                  résultat

  Succès                  `free -h` retourne des  Transmettre le résultat
                          informations            
  -----------------------------------------------------------------------

Si l'outil signale une panne temporaire (`PanneTransitoire`), Python
effectue une nouvelle tentative. Si elle échoue également, l'échec est
transmis au LLM.

Il ne faut pas réessayer indistinctement toutes les erreurs : un outil
inexistant ne va pas apparaître lors d'une nouvelle tentative ; un
argument invalide doit être corrigé ; une panne temporaire peut
disparaître.

**Conclusion :** l'agent doit être résilient sans masquer les erreurs.
Il distingue les erreurs de demande des pannes techniques.

### Étape 3 --- `Etat` : mémoire structurée de la tâche

L'agent doit conserver les informations collectées afin de poursuivre
son diagnostic sans repartir de zéro.

Exemple :

  Identifiant   Outil       Résultat illustratif
  ------------- ----------- -------------------------------
  O1            `free -h`   2,1 Go de mémoire disponible
  O2            `df -h`     Partition `/` utilisée à 96 %

Ces observations sont de nature différente. Elles doivent rester
indépendantes et structurées pour retrouver leur origine, leur argument,
leur contenu et leur étape d'exécution.

L'état conserve notamment : - la demande initiale ; - le statut de la
tâche ; - les observations ; - les clarifications et réponses obtenues
; - le nombre de pas ; - la réponse finale et la raison d'arrêt
éventuelle.

**Horodatage :** nous avons relevé qu'un diagnostic système devrait
idéalement associer chaque observation à sa date et heure d'exécution,
car une mesure devient rapidement obsolète. C'est une amélioration
pertinente pour un agent réel, mais la date n'est pas explicitement
imposée par le contrat de l'exercice.

Si l'agent demande « Depuis quand constates-tu ces ralentissements ? »,
puis attend la réponse, il doit conserver les observations précédentes
et la demande initiale.

**Conclusion :** l'état est le carnet de bord structuré de la tâche. Il
conserve les données et le statut du travail.

### Étape 4 --- `construire_contexte()` : préparer les informations transmises au LLM

Le LLM ne consulte pas directement l'objet `Etat` conservé par Python. À
chaque appel, Python construit les messages qui lui transmettent les
informations utiles : 1. la consigne système ; 2. la demande initiale ;
3. les clarifications obtenues ; 4. les observations disponibles.

Exemple simplifié :

``` text
Consigne système :
Tu es un assistant d'administration Linux...

Demande :
Mon serveur srv-prod-01 semble lent. Peux-tu vérifier son état ?

Mémoire de la tâche :
O1 — free -h : 2,1 Go disponibles.
O2 — df -h : partition / utilisée à 96 %.
```

Si l'agent réalise de nombreuses opérations, transmettre toutes les
observations peut dépasser le budget de contexte.

Nous avons comparé : - conserver seulement les observations les plus
récentes ; - sélectionner les informations à transmettre et signaler
explicitement que certaines ont été omises.

Le choix exprimé est la deuxième approche : une ancienne observation
peut rester plus importante qu'une observation récente.

L'exercice prévoit un budget de contexte et un indicateur d'omission
(`omis`). Il ne met toutefois pas en œuvre un classement sophistiqué par
pertinence.

**Conclusion :** `construire_contexte()` fait le lien entre la mémoire
Python et le contexte transmis au LLM, en respectant un budget.

### Étape 5 --- `executer()` : boucle principale de l'agent

Les composants précédents fonctionnent ensemble dans une boucle :

1.  Python construit le contexte.
2.  Python appelle le LLM.
3.  Le LLM renvoie une décision.
4.  Python interprète cette décision.
5.  Si un outil est demandé, Python l'exécute et enregistre
    l'observation.
6.  Python reconstruit le contexte avec les nouvelles informations.
7.  Le cycle recommence jusqu'à une réponse, une clarification ou un
    arrêt.

Un diagnostic peut nécessiter plusieurs décisions successives du modèle.

L'exercice prévoit notamment : - un maximum de 8 appels au modèle ; - un
arrêt après 3 erreurs consécutives de format ; - un mécanisme de
détection des appels d'outils identiques ; - un arrêt après 2 refus de
répétition ; - un arrêt en cas de panne du modèle.

**Discussion sur les appels répétés**

Si Qwen demande deux fois exactement `free -h`, Python ne doit pas
réexécuter automatiquement la même demande. Il doit signaler au LLM que
la commande a déjà été exécutée et que le résultat est disponible dans
l'observation correspondante.

Nuance : une commande identique peut être relancée légitimement pour
obtenir une nouvelle mesure à un instant différent. L'exercice applique
une règle simple de refus des répétitions ; il ne gère pas explicitement
le rafraîchissement volontaire.

**Conclusion :** `executer()` orchestre le LLM, les outils, le contexte
et l'état, tout en limitant les boucles et les erreurs.

### Étape 6 --- `reprendre()` : suspension et reprise

L'agent peut avoir besoin d'une information que l'utilisateur seul
connaît.

Exemple : « Depuis quand constates-tu ces ralentissements ? »

L'agent suspend son travail et attend la réponse sans perdre les
observations déjà obtenues. Après « Depuis ce matin », il reprend avec
son état précédent.

Avant d'accepter une réponse utilisateur, Python doit vérifier : - que
la tâche est bien en attente de clarification ; - que la réponse n'est
pas vide.

Statuts étudiés :

  Statut                       Signification
  ---------------------------- ----------------------------
  `en_cours`                   L'agent travaille
  `en_attente_clarification`   L'agent attend une réponse
  `terminee`                   La tâche est terminée
  `arretee`                    La tâche a été interrompue

Le nombre de pas consommés est conservé : la reprise ne remet pas le
compteur à zéro.

**Conclusion :** l'état est aussi une machine à états. Il ne sert pas
uniquement à mémoriser les observations ; il contrôle les transitions
autorisées.

### Étape 7 --- `verifier_reponse()` : contrôle de la réponse finale

Même après une bonne utilisation des outils, le LLM peut produire une
réponse incorrecte ou incohérente.

L'exercice prévoit des contrôles limités : - réponse vide ; - unité
attendue absente ; - nombre contradictoire avec un résultat de calcul.

Ce mécanisme n'est pas un vérificateur universel de vérité.

Exemple : les observations montrent que `/` est utilisé à 96 %. Le LLM
affirme que cette saturation explique certainement tous les
ralentissements. Le chiffre est observé, mais la causalité n'est pas
démontrée.

Il faut distinguer : 1. le constat d'une anomalie ; 2. la relation
éventuelle entre cette anomalie et le problème ; 3. la démonstration de
la cause.

Pour approfondir le diagnostic, l'agent pourrait demander d'autres
mesures, par exemple `iostat`, `du` ou des informations sur les
processus.

Le vérificateur de l'exercice ne sait pas déterminer si un diagnostic
Linux est techniquement juste. Une vérification métier spécifique serait
une évolution ultérieure.

**Conclusion :** la vérification actuelle contrôle certaines
incohérences formelles, mais ne prouve pas la vérité technique d'un
diagnostic.

### Étape 8 --- `Agent` : assemblage et interface publique

Les composants précédents sont réunis derrière une interface simple :

-   `demarrer(demande)` : démarrer une tâche ;
-   `reprendre(etat, reponse_utilisateur)` : reprendre une tâche
    suspendue.

L'utilisateur n'a pas à gérer directement la boucle, le JSON, les
observations ou les erreurs.

Architecture conceptuelle :

``` text
Utilisateur
    |
    v
  Agent
    |
    v
Orchestrateur Python
    |
    +-- construire_contexte()
    |
    +-- appeler le LLM
    |
    +-- lire_action()
    |
    +-- executer_outil()
    |
    +-- mettre à jour Etat
    |
    +-- verifier_reponse()
    |
    v
Réponse / Clarification / Arrêt
```

Le LLM et les outils sont des dépendances de l'agent. L'orchestrateur
coordonne leur utilisation.

**Conclusion :** l'agent est une interface unifiée qui assemble les
composants et masque leur complexité à l'utilisateur.

## 4. Synthèse des acquis

  Étape   Composant                 Responsabilité principale
  ------- ------------------------- ----------------------------------------------
  1       `lire_action()`           Interpréter le protocole de décision du LLM
  2       `executer_outil()`        Contrôler et exécuter les outils
  3       `Etat`                    Conserver la mémoire structurée et le statut
  4       `construire_contexte()`   Préparer les informations pour le LLM
  5       `executer()`              Orchestrer la boucle agent
  6       `reprendre()`             Gérer suspension et reprise
  7       `verifier_reponse()`      Contrôler la réponse finale
  8       `Agent`                   Fournir l'interface publique

### Principes d'architecture à retenir

-   Le LLM décide, mais Python contrôle et exécute.
-   Le protocole de communication est distinct du contrôle de sécurité.
-   Les observations doivent être structurées et indépendantes.
-   La mémoire Python et le contexte du LLM sont deux mécanismes
    différents.
-   Une tâche peut être suspendue puis reprise sans perdre son état.
-   Une erreur de format, une erreur d'outil et une panne technique sont
    différentes.
-   Un résultat exact ne suffit pas à démontrer une causalité.
-   Les limites de l'exercice doivent être identifiées plutôt que
    masquées.

## 5. Consignes de mise en œuvre avec Copilot

### Première intervention : analyse uniquement

Avant toute modification, Copilot doit : 1. lire intégralement
`src/09_agents/scripts/065c_exercice_agent.py` ; 2. examiner
`src/09_agents/scripts/065d_tests_exercice.py` ; 3. identifier les huit
composants et leurs dépendances ; 4. présenter l'architecture et le
cheminement d'une demande ; 5. signaler les ambiguïtés ou difficultés du
contrat.

Aucune modification de fichier pendant cette première phase.

### Mise en œuvre après validation

Procéder dans l'ordre des huit étapes. Pour chacune : 1. rappeler le
rôle architectural ; 2. implémenter uniquement le composant concerné ;
3. exécuter les tests correspondants ; 4. analyser les échecs ; 5.
vérifier la non-régression des étapes précédentes ; 6. présenter les
choix techniques et les limites ; 7. attendre ma validation avant de
continuer.

### Contraintes impératives

-   Modifier uniquement `065c_exercice_agent.py`.
-   Ne jamais modifier les tests pour les faire passer.
-   Ne pas modifier les modules de référence ou les autres composants.
-   Respecter les interfaces et les contrats décrits dans le fichier
    d'exercice.
-   Ne pas importer les modules `agents_*`.
-   Utiliser uniquement la bibliothèque standard lorsque le contrat
    l'impose.
-   Ne pas effectuer de commit ni de push.
-   Préserver toutes les modifications existantes.
-   Ne pas lancer Ollama ni utiliser le GPU : les tests doivent
    fonctionner avec les modèles simulés prévus.

### Niveau d'explication attendu

Je suis ingénieur système et réseau. Les explications doivent rester au
niveau de l'architecture, des flux de données, des responsabilités, des
états, des erreurs et des choix de conception.

Éviter les cours élémentaires de Python et les explications détaillées
de syntaxe.

**Objectif final :** obtenir une implémentation dont je comprends le
fonctionnement et que je suis capable de faire évoluer.

## 6. Pistes d'évolution identifiées, hors périmètre de l'exercice

Ces idées ont été évoquées pendant l'étude. Elles ne doivent pas être
ajoutées à l'exercice sans décision explicite :

-   horodater chaque observation ;
-   distinguer une répétition accidentelle d'une nouvelle mesure
    volontaire ;
-   améliorer la sélection des observations selon leur pertinence ;
-   ajouter des contrôles métier propres au diagnostic Linux ;
-   mieux étayer les liens de causalité entre anomalies et symptômes.

Elles constituent des pistes pour une version ultérieure de l'agent, pas
des exigences de l'exercice 06.5.

------------------------------------------------------------------------

**Fin du compte rendu --- reconstruction conceptuelle de l'agent, étapes
1 à 8.**
