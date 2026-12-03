# 09 — Vue d'ensemble du chapitre agents

## L'essentiel en 30 secondes

**État au 1ᵉʳ décembre 2026.** Les leçons 00 à 06 et la leçon 06.5 (agent assemblé et exercice de reconstruction) sont faites ; les leçons 07, 08 et 09 sont planifiées, sans code. La 06.5 est le socle concret de 07 à 09 : voir [son plan](plan_06_5_agent_assemble.md) et [sa fiche](fiches/065_agent_assemble.md). Le but final est la leçon 09 : comparer, sur 20 dossiers photovoltaïques de confirmation, quelques configurations d'agent à modèle identique (Qwen3 8B). Il manque encore, de façon indispensable : les permissions (07), les trois rôles et l'orchestrateur (08), le générateur de dossiers et le protocole (09), et une décision sur la vérification (06 est restée indécise).

Ce document **résume** ; il ne remplace ni le [README](README.md), ni le [plan](plan_lecons_02_08.md), ni les fiches. En cas de divergence, les fiches et les journaux de `logs/09_agents/` font foi.

**Agent = modèle + harnais + outils + état + mécanismes de contrôle.** Le modèle propose ; le **harnais** (programme ordinaire, écrit à la main) exécute, mémorise et contrôle.

## 1. Schéma général d'un agent

![Architecture générale d'un agent](../../img/agents_architecture.png)

Lecture du schéma, de bas en haut :

1. L'**orchestrateur** (la boucle) reçoit la demande ou une précision de l'utilisateur.
2. La **construction du contexte** assemble ce que le modèle va voir : consigne, demande, état et mémoire.
3. Le **LLM** raisonne et décide : c'est la seule partie non déterministe.
4. La décision « quelle action ? » prend l'une de quatre formes :
   - **utiliser un outil** : exécution, puis observation du résultat, rangée dans l'état et la mémoire, qui alimentent le prochain contexte ;
   - **répondre** : la réponse passe d'abord par la **vérification**, puis devient la réponse finale ;
   - **impossible / incertain** : **abstention** explicite, qui devient aussi une réponse finale ;
   - **demander une précision** : la question revient à l'utilisateur, et la boucle reprend avec sa réponse.

**Écarts entre ce schéma et le code (leçon 06.5)** — le schéma est une vue conceptuelle ; il ne montre pas tout :

- Qwen n'a que **trois** actions dans le code : outil, réponse, clarification. L'**abstention** n'est pas une action de Qwen : c'est un **arrêt motivé décidé par le programme** (rejet, limite de pas, erreurs de format, répétition, panne). Si Qwen dit « je ne trouve pas » dans une réponse, c'est une réponse comme une autre, que le vérificateur peut même rejeter (démonstration D4).
- Le schéma montre « vérification → réponse finale » : le **rejet** (réponse refusée, arrêt `rejet`, rien n'est présenté) en est la seconde issue, non dessinée.
- Les **budgets et arrêts** sont dans l'orchestrateur ; les **outils** sont validés et bornés avant exécution ; ni l'un ni l'autre n'est dessiné.
- Le bloc « Utilisateur : demande » du bas désigne l'utilisateur qui reçoit la réponse finale ; la **demande initiale** entre par l'orchestrateur.
- La **suspension** d'une clarification (aucun appel au modèle pendant l'attente) est implicite dans la flèche « Question utilisateur ».

## 2. Rôle de chaque brique

| Brique | Rôle | Garantit | Ne garantit pas | Code principal |
|---|---|---|---|---|
| Orchestrateur / boucle | Enchaîne les pas, applique budgets, arrêts et reprises | Terminaison, traces | Qualité des décisions | `harnais.py`, `agents_boucle*.py` |
| Construction du contexte | Choisit quoi montrer au modèle, dans quel ordre, avec quelle limite | Isolation, plafond de taille | Que le modèle lise ce qu'on lui montre | `agents_etat.py`, `agents_boucle_etat.py` |
| LLM (Qwen3 8B) | Raisonne, choisit l'action | — | Exactitude, obéissance au format | `agents_modele.py` |
| Registre et exécution des outils | Associe nom, description et fonction ; valide les arguments | Pas d'outil inconnu ou annoncé sans fonction | Pertinence de l'appel | `agents_registre.py`, `agents_protocole.py`, `agents_recherche.py`, `agents_calcul.py`, `agents_controles.py` |
| Observation | Résultat d'un outil, rendu identifiable et borné | Preuve rattachée à une source | Qu'elle soit utile | `agents_etat.py` |
| État et mémoire | Observations identifiées, sous-objectifs, statut, budgets (mémoire de travail uniquement) | Pas de contamination entre tâches | Que le modèle s'en serve | `agents_etat.py`, `agents_trace_etat.py` |
| Vérification | Contrôle déterministe d'une réponse candidate avant de la présenter | Règles appliquées toujours de la même façon | Vérité factuelle | `agents_verification.py` |
| Abstention / clarification | Refuser de conclure ou poser une question | Arrêt explicite | Que le modèle choisisse de s'abstenir | `agents_controles.py`, `agents_etat.py` |
| Permissions *(07, à faire)* | Autoriser ou refuser une action par le code | Zéro effet non autorisé | Arguments corrects, résultat vrai | — |
| Évaluateur | Juge les résultats avec la vérité terrain, **jamais montrée à l'agent** | Mesure comparable | Généralisation | `agents_taches.py`, `agents_evaluateur.py`, `agents_experience_*.py` |

## 3. Lien entre leçons et architecture

| Leçon | Brique travaillée | Question posée |
|---|---|---|
| 00 | Environnement du LLM | Quel contexte, quel débit, quelle concurrence ? |
| 01 | Orchestrateur, outils, observation | Une boucle minimale fonctionne-t-elle ? |
| 02 | Registre d'outils | Peut-on ajouter un outil sans toucher la boucle ? |
| 03 | Contrôles de l'orchestrateur | Que fait la boucle quand quelque chose échoue ? |
| 04 | Décision (plan) | Un plan court aide-t-il à enchaîner les outils ? |
| 05 | État, mémoire, contexte, clarification | Que conserver, et où le placer dans le message ? |
| 06 | Vérification (et rejet) | Peut-on refuser une réponse fausse avant de la présenter ? |
| 07 | Permissions | Qu'est-ce qui empêche une action interdite ? |
| 08 | Orchestrateur multi-rôles | Trois rôles à contextes séparés rendent-ils le dossier plus fiable ? |
| 09 | Évaluateur | Quelle configuration est meilleure, à quel coût ? |

## 4. État réel des leçons

| Leçon | État | Détail |
|---|---|---|
| 00 mesures Ollama | **Terminée** | Parallélisme NP=3 retenu comme gain modeste |
| 01 boucle minimale | **Terminée** | `harnais.py` et leçon 01 inchangés depuis |
| 02 registre | **Terminée** | Extraction sans divergence de parcours |
| 03 robustesse | **Terminée** | Comparaison Qwen abandonnée |
| 04 planification | **Terminée** | Résultat négatif |
| 05 mémoire et état | **Terminée** | Mémoire structurée retenue ; leçon close |
| 06 vérification | **Code terminé, conclusion ouverte** | Stricte négative ; souple exploratoire ; trois défauts techniques corrigés le 1ᵉʳ décembre (sans nouvelle mesure) |
| 06.5 agent assemblé | **Terminée (assemblage non mesuré)** | `agents_assemble.py` ; 62 tests `065b` ; 4 démonstrations à un essai (D3 : Qwen ne clarifie pas ; D1 et D4 rejetées par le vérificateur) ; exercice de reconstruction en 8 étapes (`065c`, tests `065d`) |
| 07 permissions | **À faire** | Plan validé, aucun code |
| 08 multi-agents | **À faire** | Plan validé, aucun code |
| 09 évaluation PV | **À faire** | Plan validé ; générateur de dossiers, protocole et graines à écrire |

## 5. Décisions et résultats importants

### Décisions de cadrage

- Modèle fixe : Qwen3 8B via Ollama, `think: false`, température 0, graine 0 ; recherche bge-m3 sur les 28 377 passages existants ; mini-GPT non utilisé comme agent ; aucun framework.
- `harnais.py` et la leçon 01 restent intacts ; les responsabilités sont extraites au fil des leçons.
- Trois rôles (Documentaliste, Analyste, Contrôleur) et un orchestrateur qui est un programme, pas un quatrième agent.
- 20 dossiers de développement pour sélectionner, 20 de confirmation pour évaluer une seule fois ; règles de décision écrites avant chaque mesure ; relecture indépendante par Claude Opus 5.5 pour tout protocole expérimental (règle inscrite dans `.github/copilot-instructions.md`).

### Résultats, y compris négatifs

| Leçon | Résultat | Verdict |
|---|---|---|
| 00 | Parallélisme NP=3 : gain modeste | Retenu, modeste |
| 03 | 0 erreur de format sur 14 questions : rien à comparer | Abandonné (sondage sans erreur) |
| 04 | Plan : 0 gain, 1 régression, surcoût 90 % | **Négatif** |
| 05 | Mémoire récente 2/10 contre structurée 7/10 | Retenu |
| 05 | Clarification spontanée de Qwen : 1/9 | **Négatif** |
| 05 | Position de la mémoire : en fin de message, 15/15 contre 1/15 en position actuelle | Retenu (C et D) |
| 05 | Consigne de clarification : ne change pas la détection | Indécis |
| 05 | Position C sur dix scénarios (120 essais) : 27/45 → 42/45 | Retenu |
| 05 | M09 : l'échec venait du critère (0 fabrication sur 20, 13 rejets à tort), pas de Qwen | Critère à corriger |
| 06 stricte | `nombre_non_observe` refuse les 6 réponses justes (Qwen convertit de tête) ; tokens +158 % | **Négatif** |
| 06 souple | Rejet : 6 justes, 0 fausse, 2 aucune ; correction : 7 / 1 / 0 ; surcoût +29 % | Rejet : critère atteint a posteriori (exploratoire) ; correction **indécise** |
| 06.5 | Démonstrations de l'agent assemblé (4 cas, un essai chacun, **pas une mesure**) : D1 rejeté (réponse en km), D3 sans clarification, D4 abstention rejetée | Illustratif, aucune statistique |

Points à ne pas oublier sur la leçon 06 :

- La variante souple a été choisie **après** avoir vu la mesure stricte ; elle se réduit à un contrôle d'unité. Elle n'est pas confirmée.
- Huit tâches, un seul tirage : les intervalles sont larges.
- Une divergence de trajectoire est apparue sur B3 entre `sans` et `correction` (requête de recherche différente).
- Le `decider` préenregistré est asymétrique ; `decider_equitable` et `transitions` sont des propositions **non préenregistrées**.
- Corrigé le 1ᵉʳ décembre : vérificateur et évaluateur n'ont plus de code commun ; l'évaluateur strict lie nombre et unité. Le rejeu hors ligne des journaux redonne exactement les résultats d'origine (`06c`).
- Limites restantes : réponses qui hésitent encore acceptées, « 3 150 » lu 3150, nombres en lettres non lus, spécification des nombres écrite deux fois mais commune.

## 6. Ce qui reste strictement nécessaire pour l'objectif final

1. **Décider du sort de la vérification (06).** Le Contrôleur de 08 et la configuration « avec Contrôleur » de 09 en dépendent. Un protocole de re-mesure, ou le choix explicite de n'utiliser que le contrôle d'unité, est à définir **avec relecture Opus** avant toute nouvelle mesure.
2. **Leçon 07 — permissions** : liste d'outils autorisés, confirmation humaine, refus journalisé, outil factice, faux ordre dans une observation. Invariant : zéro effet non autorisé.
3. **Leçon 08 — trois rôles et orchestrateur** : `agents_roles.py`, `agents_orchestrateur.py`, missions et rapports, reprise bornée, contextes isolés ; vérifications avec faux modèle d'abord.
4. **Leçon 09 — données** : `agents_dossiers_pv.py` (générateur à graine, vérité terrain calculée par le programme, dossiers piégés), cache dans `datasets/agents_pv/` (déjà ignoré par Git).
5. **Leçon 09 — protocole** : configurations à une variable, règle de sélection écrite avant la mesure sur les 20 dossiers de développement, puis confirmation unique sur 20 autres graines ; analyse appariée descriptive. Relecture Opus obligatoire.
6. **Leçon 09 — exécution et rapport** : conclusion par famille de dossier ; « non démontré » si l'écart est insuffisant.

Aucune mesure Qwen n'est lancée sans accord explicite, et aucun commit sans votre demande.

## 7. Approfondissements facultatifs (hors chemin critique)

- Relecture de la réponse par Qwen (06) : comparaison distincte, avec la réserve que le même modèle n'est pas un juge indépendant.
- Plus de tâches de vérification (06) pour resserrer les intervalles, y compris un jeu de tâches plus large que les 8 actuelles.
- Lecture des nombres en lettres et des réponses qui hésitent dans l'évaluateur.
- Résumé généré comme mémoire (05), en essai séparé.
- Clarification spontanée : nouvelles formulations de consigne (05, déjà indécis).
- Option parallèle des spécialistes (08 et 09), seulement si une mesure de bout en bout montre un gain utile.
- Mémoire persistante entre sessions : hors périmètre du plan actuel.
- Vérification de la justification factuelle d'une source citée (« source présente » ne prouve pas « source qui implique la réponse »).

## Ce qu'on en déduit

- La boucle, les outils, l'état et la vérification existent, avec des mesures honnêtes : plusieurs résultats négatifs ou indécis.
- Les leçons 07 à 09 sont entièrement à écrire ; la leçon 09 est la seule qui conclut sur l'objectif.
- Le point ouvert le plus important avant d'avancer est la leçon 06, parce que le Contrôleur de 08 et de 09 en dépend.
