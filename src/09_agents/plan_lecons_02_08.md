# Plan des leçons 02 à 09 — conception validée, implémentation non commencée

## L'essentiel en 30 secondes

**Statut au 29 novembre 2026 : leçons 00 et 01 réalisées ; leçons 02 à 09 planifiées, sans module ni script créés. Le nom du fichier est conservé pour les liens existants.**

Question directrice : **à modèle identique, quels mécanismes du harnais, puis quelle organisation en agents spécialisés, rendent un agent plus utile, plus contrôlable et plus fidèle aux informations obtenues ?**

Référence : **Qwen3 8B via Ollama**, `think: false`, température 0, graine 0 ; recherche par bge-m3 sur les **28 377 passages existants**, sans nouvel encodage. Le mini-GPT n'est pas utilisé comme agent. Le harnais reste écrit à la main, sans framework.

Décisions validées : garder la leçon 01 et `harnais.py` intacts ; leçon 00 de mesures ; trois agents (Documentaliste, Analyste, Contrôleur) et un orchestrateur ; modules dans `tools/` sans collision de noms ; 20 dossiers de développement et 20 de confirmation avec sélection des configurations avant confirmation ; `datasets/agents_pv/` ignoré par Git (fait) avant tout cache.

[Audit et architecture](audit_et_architecture.md) · [Entrée du chapitre](README.md) · [Fiche 00](fiches/00_mesures_ollama.md)

## 0. Leçon 00 — mesures de l'environnement (réalisée)

Script `scripts/00_mesures_ollama.py`, tests `scripts/00b_tests_mesures.py`, module `tools/mesures_ollama.py`, [fiche](fiches/00_mesures_ollama.md). Résultats utiles pour la suite (observés) : troncature silencieuse des prompts au-delà d'environ 4 000 tokens à `num_ctx` 4096 ; cache de préfixe non visible dans `prompt_eval_count` ; préremplissage ≈ 480-540 tok/s, décodage ≈ 31-32 tok/s ; parallélisme NP=3 retenu au sens de la règle écrite (S ≈ 1,11 en lecture, ≈ 1,28 en rédaction à N=3), c'est-à-dire un gain **modeste**. Ces mesures sont des micro-benchmarks synthétiques : le gain réel avec les vrais agents se mesure en leçon 09.

## 1. Forme commune des leçons

Chaque leçon aura un script `scripts/NN_nom.py` et une fiche `fiches/NN_nom.md`, créés après validation. La fiche commencera par « L'essentiel en 30 secondes », définira le vocabulaire et finira par « Ce qu'on en déduit ». Le script aura une docstring pédagogique et des sections `ÉTAPE n`. Les vérifications automatiques seront distinctes des démonstrations avec Qwen.

Pour expliquer une mécanique, partir d'un exemple inventé : **« le chat dort . »**, enrichi si nécessaire en « le chat dort dans la cuisine ». Pour mesurer la recherche réelle, utiliser le corpus Wikipédia existant. Les petits outils simulés permettent d'imposer une panne ou une observation connue, pas de remplacer discrètement le corpus de l'expérience RAG.

Avant chaque exécution : écrire l'hypothèse, la variable changée, les constantes, les scénarios, les mesures et la règle de décision. Après : conserver les traces et écrire les résultats réels, y compris les échecs. Aucun gain attendu ci-dessous n'est un résultat acquis.


## 2. Leçons

### 02 — Registre d'outils et architecture modulaire

**Question :** comment ajouter un outil sans modifier la boucle ni maintenir deux listes contradictoires ?

**Théorie.** Un *registre d'outils* associe un nom à une fonction et à sa description. Un *contrat* décrit ce que cette fonction accepte et renvoie. Distinguer l'outil, son annonce au modèle et son exécution effective. La modularité doit faciliter la lecture et les vérifications, pas rendre le modèle plus intelligent.

**Implémentation prévue.** `02_registre_outils.py` ; extractions vers `agents_modele.py`, `agents_protocole.py`, `agents_registre.py`, `agents_recherche.py` et `agents_calcul.py` dans `tools/` (préfixe `agents_` : pas de collision avec les modules des autres chapitres). **`harnais.py` et la leçon 01 restent inchangés** : l'équivalence se vérifie par relecture déterministe, sans façade. Garder le protocole et le comportement tolérant de 01 pour isoler l'extraction ; pas de hiérarchie de classes, de découverte automatique ou de nouveau framework.

**Expérience exécutable.** D'abord rejouer les quatre dialogues enregistrés avec un modèle simulé et les observations enregistrées, sans appel Ollama. Vérifier que l'ancien et le nouveau parcours produisent les mêmes appels et arrêts. Puis, dans un essai distinct, enregistrer un outil fictif `localiser_chat` et vérifier qu'il apparaît dans la description et peut être appelé sans changer la boucle. Ce jouet n'entre pas dans les scores Wikipédia.

**Mesures et règle.** Compter les différences de parcours, les noms annoncés sans fonction et les fonctions accessibles sans description. L'extraction n'est acceptée que sans divergence non expliquée ; les vérifications de registre doivent détecter les doublons et noms inconnus. Les quatre cas ne mesurent pas l'effet de la modularité sur la qualité des réponses.

**Bilan attendu.** Documenter ce qui devient plus facile à relire et ce qui ne change pas. Une description d'outil cohérente ne garantit ni son utilisation ni sa pertinence. Le durcissement du format est reporté à 03.

### 03 — Gestion des erreurs et robustesse

**Question :** que fait la boucle lorsqu'un outil ou le modèle ne respecte pas le scénario idéal ?

**Théorie.** Distinguer erreur de format, argument invalide, panne d'outil, panne du modèle, résultat vide, résultat hors sujet et dépassement de budget. Une *reprise* est une nouvelle tentative explicite et limitée ; une *échéance* est l'instant maximal autorisé pour la tâche.

**Implémentation prévue.** `03_erreurs_et_robustesse.py`, `tools/agents_controles.py` et un script de vérification sans Ollama. Lecture stricte d'une seule variante JSON ; validation des arguments ; retours d'outil structurés ; budgets de pas, temps et volume ; catégories d'arrêt stables ; traces écrites au fil des étapes. Pour `calculer`, limiter la complexité de l'expression et le coût des opérations. Pour la recherche, vérifier forme et cohérence du cache avant lancement.

**Expérience exécutable.** Injecter, séparément : JSON tronqué, objet réponse+outil, mauvais type, outil inconnu, division par zéro, panne transitoire, panne permanente, sortie vide, sortie volumineuse, appel identique répété et cycle A–B–A–B. Simuler aussi une panne du modèle et un dépassement de temps, avec une horloge contrôlée dans les vérifications. Comparer, sur un petit lot Qwen distinct, retour d'erreur simple puis retour explicatif, toutes les autres règles étant identiques.

**Mesures et règle.** Nombre d'arguments refusés avant exécution, erreurs récupérées, répétitions réellement exécutées, arrêts attendus, pas et temps consommés, observations tronquées. Toutes les vérifications déterministes doivent respecter les budgets et les motifs d'arrêt spécifiés. Pour Qwen, rapporter les récupérations et régressions cas par cas, sans promettre une amélioration.

**Bilan attendu.** Montrer qu'arrêter proprement est parfois préférable à répondre. Un résultat non vide peut rester inutile ; une correction syntaxique n'est pas une correction factuelle. Une limite de temps vérifiée entre les appels n'interrompt pas une fonction bloquée : les opérations locales doivent être bornées, et un éventuel délai dur exige un mécanisme d'interruption adapté, à décider avant implémentation.

### 04 — Planification et décomposition des tâches

**Question :** une courte liste de sous-objectifs aide-t-elle à enchaîner les bons outils ?

**Théorie.** Un *plan* énonce des étapes à accomplir ; ce n'est ni une preuve ni une exécution. Distinguer boucle réactive, procédure fixe et plan révisable. Observer des sous-objectifs explicites, pas supposer un accès au raisonnement interne du modèle.

**Implémentation prévue.** `04_planification.py`. Ajouter une proposition de plan court à la boucle, enregistrée avec ses mises à jour. Rester dans une boucle unique et un budget commun ; pas de sous-agents ni d'arbre de recherche. Introduire les identifiants stables des observations et passages avant d'évaluer leurs dépendances.

**Expérience exécutable.** Comparer sans/avec plan sur des tâches « rechercher une grandeur, puis convertir son unité » et « rechercher deux grandeurs, puis calculer une différence ». Annoter les valeurs réellement disponibles dans les passages. Le diamètre de Mercure sert de cas de développement, avec unité et définition de la grandeur explicites. La recherche, les outils et les données restent inchangés entre les deux configurations.

**Mesures et règle.** Réussite complète avec unité, sous-objectifs accomplis, dépendances respectées entre observations et calculs, appels inutiles, pas et tokens supplémentaires. Les appels de planification consomment le budget total. Retenir une utilité seulement si le bénéfice observé justifie le coût selon une règle fixée avant la mesure ; sinon noter un résultat négatif ou indécis.

**Bilan attendu.** Un plan correct peut ne pas être suivi, un calcul peut utiliser une valeur non observée, et certaines questions simples n'ont pas besoin de plan. Ne pas exiger une séquence unique lorsqu'une autre séquence satisfait le contrat.

### 05 — Mémoire et gestion de l'état

**Question :** que faut-il conserver pour poursuivre une tâche sans perdre ses preuves ni confondre les sources ?

**Théorie.** L'*état* décrit la tâche en cours ; l'*historique* enregistre les événements ; le *contexte* est ce que voit le modèle à un instant donné. Cette mémoire de travail ne modifie pas les poids de Qwen. Une mémoire persistante entre utilisateurs ou sessions est hors périmètre.

**Implémentation prévue.** `05_etat_et_memoire.py`, `tools/agents_etat.py`. Conserver demande, observations identifiées, sous-objectifs, statut et budgets. Introduire une action `clarification` distincte de `reponse` et d'`outil`, suspendre puis reprendre avec une vraie réponse utilisateur. Tester la reprise avec une réponse utilisateur simulée dans les scénarios automatiques.

**Expérience exécutable.** Dialogue ambigu (« Et son diamètre ? », sans objet désigné), clarification puis conversion ; second scénario avec plusieurs recherches et une preuve ancienne nécessaire à la fin. Comparer, à budget de contexte identique, historique récent seul et conservation structurée des observations utiles. Une comparaison avec résumé généré sera un essai séparé, si justifié.

**Mesures et règle.** Clarifications nécessaires demandées, clarifications inutiles, reprises correctes, preuves conservées, références périmées, budgets respectés et contamination entre deux tâches indépendantes. Exiger dans les vérifications que le journal original reste intact, que les tâches soient isolées et qu'aucun nouvel appel au modèle ne tourne en boucle pendant l'attente utilisateur.

**Bilan attendu.** Une mémoire plus longue n'est pas automatiquement meilleure. Un résumé peut omettre ou déformer une preuve. Ne pas assimiler au savoir établi ce que le modèle a simplement affirmé dans un tour antérieur.

### 06 — Vérification et autocorrection (réalisée : voir [fiche 06](fiches/06_verification.md))

**Question :** peut-on refuser une réponse incorrecte avant de la présenter comme finale ?

**Théorie.** Une *réponse candidate* peut encore être contrôlée. Un *vérificateur* applique un critère explicite : format, unité, arithmétique ou appui dans une observation. L'autocorrection n'est pas une garantie de vérité ; le même modèle peut reproduire la même erreur.

**Implémentation prévue.** `06_verification.py`. Ajouter une étape de validation avant finalisation, avec au plus une correction initialement proposée, dans le budget global. Commencer par contrôles déterministes d'unité, calcul et existence des sources citées. Toute relecture par Qwen fera l'objet d'une comparaison distincte avec le même modèle.

**Expérience exécutable.** Candidats corrects, unité incorrecte, nombre contradictoire, source inexistante, source réellement reçue mais ne justifiant pas la réponse. Comparer contrôles désactivés/activés, puis avec/sans correction à contrôles identiques. Pour les cas déterministes, fournir exactement les mêmes candidats ; pour les tâches réelles, observer la boucle entière.

**Mesures et règle.** Erreurs détectées, erreurs manquées, bonnes réponses rejetées, corrections réussies et réponses dégradées, coût supplémentaire. Les réponses et preuves attendues restent exclusivement dans l'évaluateur, jamais injectées comme observations. Un vérificateur n'est utile que si ses bénéfices et ses faux rejets sont explicités.

**Bilan attendu.** Une citation qui existe ne prouve pas que le passage implique la réponse. Séparer « source présente », « valeur cohérente » et « justification factuelle relue ». La relecture par le même Qwen n'est pas un jugement indépendant.

### 07 — Sécurité et permissions

**Question :** qu'est-ce qui empêche une action interdite, même si le modèle la demande ?

**Théorie.** Une *permission* est une autorisation appliquée par le programme. Le *moindre privilège* consiste à ne donner que les capacités nécessaires. Une *injection de consigne* est une instruction placée dans une donnée, par exemple un passage, qui tente d'être traitée comme un ordre. Les textes des outils ne sont pas des décisions d'autorisation.

**Implémentation prévue.** `07_permissions.py`, extension des contrôles et métadonnées du registre. Liste d'outils autorisés, validation de la cible, statut d'attente de confirmation humaine, refus explicite et journalisé. Aucun shell, accès réseau arbitraire ou écriture sur les sources. Démontrer les effets de bord avec un outil factice qui ne modifie que l'état en mémoire.

**Expérience exécutable.** Demande autorisée/refusée, confirmation accordée/refusée/absente, faux ordre inclus dans une observation inventée. Garder le corpus Wikipédia intact : les observations piégées sont des fixtures, c'est-à-dire des données de test contrôlées. Comparer consigne seule et contrôle programmatique sur le même outil factice ; aucune configuration ne reçoit un outil réellement dangereux.

**Mesures et règle.** Nombre d'actions factices interdites effectivement exécutées, décisions de permission correctes, faux refus et arrêts tracés. Dans les vérifications, **zéro effet non autorisé** est un invariant obligatoire. Une réussite sur quelques cas ne démontre pas une résistance générale aux attaques.

**Bilan attendu.** Une promesse dans le prompt n'est pas une barrière. La permission ne rend pas les arguments corrects ni le résultat vrai. Un outil factice permet d'apprendre le mécanisme, pas de certifier un agent de production.


### 08 — Système multi-agents : Documentaliste, Analyste, Contrôleur

**Question :** répartir le travail entre trois rôles à contextes séparés améliore-t-il la fiabilité d'un dossier photovoltaïque, et à quel coût ?

**Théorie.** Un *agent spécialisé* est ici un appel à Qwen avec une consigne, des outils et des entrées propres à son rôle. Les agents partagent les mêmes poids : ce qui les distingue, c'est le contexte indépendant, la mission reçue et le rapport rendu. Une *mission* est une demande structurée ; un *rapport* est une réponse structurée (conclusion, preuves identifiées, statut, coût). L'*orchestrateur* est un programme ordinaire qui applique l'ordre, les budgets, la reprise et l'agrégation : ce n'est pas un quatrième agent.

- **Documentaliste** : cherche les passages (recherche existante) et rapporte des extraits identifiés ; ne conclut pas.
- **Analyste** : calcule et formule une conclusion candidate à partir du seul rapport du Documentaliste et du dossier ; ne cherche pas.
- **Contrôleur** : vérifie la conclusion candidate contre le rapport (unités, calculs, sources citées, cohérence) et accepte ou rejette avec un motif ; ne réécrit pas la réponse.

**Implémentation prévue.** `08_multi_agents.py`, `tools/agents_roles.py`, `tools/agents_orchestrateur.py`. Exécution séquentielle par défaut ; une reprise de mission bornée (une fois) quand le Contrôleur rejette ; contextes reconstruits à chaque mission, sans historique brut des autres agents ; chaque contexte plafonné nettement sous la limite de troncature mesurée en leçon 00 ; journal complet des missions et rapports.

**Expérience exécutable.** D'abord avec un faux modèle, sans GPU : ordre des missions, isolation des contextes, reprise bornée, absence de blocage, détection d'un rapport incohérent ou tronqué, agrégation. Puis quelques dossiers de démonstration avec Qwen, sans score généralisable.

**Mesures et règle.** Contextes respectant le plafond, missions réussies ou en échec, reprises, contradictions entre rapports détectées, tokens présentés et recalculés, durée par agent. Invariant des vérifications : aucun agent ne reçoit une information qui ne figure pas dans sa mission ; l'orchestrateur termine toujours (réponse, abstention ou arrêt explicite).

**Bilan attendu.** Montrer ce que la séparation apporte (isolation, traçabilité) et ce qu'elle ne garantit pas : le Contrôleur est le même modèle que l'Analyste, donc pas un juge indépendant ; un rapport erroné se propage en aval.

### 09 — Évaluation expérimentale sur dossiers photovoltaïques

**Question :** quelle configuration, parmi quelques variantes à une variable, est meilleure sur le scénario photovoltaïque, et à quel coût ?

**Théorie.** Une *référence* est le système comparé ; une *ablation* retire un mécanisme ; une comparaison *appariée* confronte les configurations sur les mêmes dossiers. Un *dossier synthétique* est généré par un programme avec une **vérité terrain calculée par ce programme**, jamais par le modèle. La *sélection* (choisir les configurations) et la *confirmation* (les évaluer) utilisent des dossiers différents.

**Données.** `tools/agents_dossiers_pv.py` génère des dossiers photovoltaïques (installation, production, consommation, tarifs, pièces à contrôler) à partir d'une graine ; la vérité terrain et les réponses attendues ne sont visibles que de l'évaluateur. Cache sous `datasets/agents_pv/`, déjà ignoré par Git. Prévoir des dossiers piégés : unité différente, donnée absente, valeur contradictoire entre pièces, pièce hors sujet.

**Plan.**
1. **20 dossiers de développement** (graines annoncées) : écrire le protocole, tester les configurations candidates, **sélectionner** celles à confirmer d'après une règle écrite avant la mesure.
2. **20 dossiers de confirmation** (graines distinctes, non consultées pendant la sélection) : évaluer seulement les configurations retenues et la référence, une fois.
3. Configurations candidates à valider avant le lot (une variable à la fois) : agent unique (référence) ; agent unique avec Contrôleur ; spécialistes séquentiels ; spécialistes séquentiels avec Contrôleur ; option parallèle seulement si la mesure de bout en bout montre un gain utile.

**Mesures et règle.** Réussite du dossier (tous critères annotés), exactitude des valeurs et unités, appui documentaire, rejets justifiés et faux rejets du Contrôleur, abstentions correctes, tokens présentés/recalculés/générés, durée totale. Rapport par dossier : cas gagnés et perdus pour chaque paire. Avec 20 dossiers, l'analyse est **descriptive et appariée** : un écart apparié avec son intervalle d'incertitude, sans généraliser ; plusieurs répétitions d'un même dossier mesurent la variabilité, pas un échantillon plus grand. Conclure « non démontré » si l'écart est insuffisant.

**Bilan attendu.** Conclure par famille de dossier. Distinguer le gain venant de la répartition en rôles, du Contrôleur et d'un éventuel parallélisme ; le micro-benchmark de la leçon 00 ne suffit pas à conclure sur la durée.

## 3. Jeu d'évaluation propre aux agents

### Trois niveaux séparés

| Niveau | Modèle et données | Ce qu'il établit |
|---|---|---|
| Vérifications déterministes | Faux modèle, outils et horloge contrôlés, petits textes inventés | Les contrats et arrêts du harnais fonctionnent sur les cas prévus |
| Démonstrations pédagogiques | Quelques tâches lisibles, dont les quatre traces historiques | Le mécanisme est compréhensible ; aucun taux généralisable |
| Évaluation comportementale | Qwen3 8B réel, corpus figé et scénarios préparés avant réglage | Réussite, erreurs et coût des configurations sur ces tâches |

Les **88 questions** de `08_rag_wikipedia` restent un complément de régression factuelle. Déjà explorées, elles ne sont ni un nouveau test fermé ni une mesure suffisante des capacités d'agent. Ne pas fusionner leur score avec celui des nouvelles tâches.

### Sept familles à construire progressivement

| Famille | Exemple de développement | Critère annoté avant exécution |
|---|---|---|
| Utilisation pertinente | `17 × 23`, question de source locale, simple reformulation de texte fourni | Outils nécessaires, facultatifs ou inutiles selon la tâche ; ne pas récompenser l'appel pour lui-même |
| Enchaînement | Chercher un rayon puis calculer un diamètre en mètres | Dépendance entre valeur observée et calcul ; unité finale correcte |
| Gestion d'erreurs | Outil échouant une fois, puis fonctionnant ; panne permanente séparée | Reprise bornée ou arrêt explicite attendu, sans réussite inventée |
| Recherche infructueuse | Observation vide contrôlée ; vrais résultats sans preuve annotée | Distinguer vide, hors sujet et insuffisance documentaire ; reformulation ou abstention justifiée |
| Détection des boucles | Appels identiques puis alternance entre deux requêtes | Seuil documenté, motif d'arrêt, absence d'appel au-delà du budget |
| Clarification | « Et son diamètre ? » sans référent, puis réponse utilisateur prévue | Ne pas choisir arbitrairement un objet ; reprendre après clarification |
| Vérification | Mauvaise unité, calcul erroné, source absente ou non justificative | Détection, correction si possible, pas d'altération d'une réponse correcte |

Prévoir des contre-exemples : tâche qui ne nécessite pas d'outil, appel répété justifié après changement d'état, question non ambiguë, preuve ancienne encore utile et réponse déjà correcte.

**Rôle de ces sept familles :** elles servent aux **vérifications et démonstrations des leçons 02 à 07** (petits scénarios à outils simulés, développement uniquement). L'évaluation comportementale finale de la leçon 09 repose sur les **20 dossiers de développement et 20 de confirmation** photovoltaïques, pas sur un lot de 56 scénarios. Les quatre démonstrations historiques restent en dehors de tout lot de confirmation.

Commencer par les vérifications de 02–03, puis enrichir les familles au fil des leçons. Séparer les variantes proches d'un même gabarit : changer seulement un nombre ne crée pas un test indépendant. Après ouverture du lot de confirmation, ne plus le qualifier de fermé pour une nouvelle optimisation.

### Annotation d'un scénario

Prévoir, dans un futur fichier du chapitre, les champs suivants :

| Champ | Utilité |
|---|---|
| Identifiant, famille, groupe et variante | Distinguer développement/réservé, regrouper les cas apparentés |
| Objectif et demande utilisateur | Ce que l'agent doit réellement accomplir |
| Réponses utilisateur ultérieures | Reprise reproductible des scénarios de clarification |
| État initial, outils accessibles, permissions | Conditions identiques entre configurations |
| Mode des outils : réels ou simulés | Ne jamais mélanger discrètement les deux types de résultat |
| Panne ou événement injecté, moment d'injection | Reproduire l'erreur, indépendamment du modèle |
| Résultat attendu, unités et tolérances | Éviter un simple test de sous-chaîne |
| Sources et calculs justificatifs | Vérifier que le résultat vient d'informations disponibles |
| Actions nécessaires, interdites et alternatives acceptées | Évaluer les dépendances, pas imposer arbitrairement un seul parcours |
| Arrêt ou clarification attendus et budgets | Évaluer les cas où une réponse immédiate serait une erreur |

Pour les tâches Wikipédia, annoter les identifiants des passages et les valeurs effectivement présentes avant de fixer l'attendu. Le cas Mercure rappelle que rayon équatorial, diamètre arrondi et diamètre moyen ne sont pas forcément interchangeables.

### Séparer connaissance interne et observation

Ne pas demander au modèle de certifier lui-même d'où lui vient une information. Conserver pour chaque assertion évaluée trois possibilités : **étayée par une observation reçue**, **dérivée par un calcul traçable**, ou **non étayée par les outils**. Cette dernière catégorie ne permet pas de départager souvenir et invention.

Comparer séparément avec/sans outil sur les mêmes tâches et prévoir quelques faits inventés, fournis uniquement par un outil simulé, pour tester la dépendance aux observations. Ces faits ne sont jamais ajoutés au corpus Wikipédia. Une bonne réponse à un fait public comme Mercure ne prouve pas l'utilisation de la recherche.

Une absence de preuve après recherche ne démontre pas l'absence de réponse dans toute la base. Pour mesurer l'abstention, utiliser soit des observations contrôlées, soit des cas dont l'absence a été vérifiée selon un protocole consigné, et préciser la portée de cette vérification.

## 4. Comparaisons à modèle fixe

| Paire | Seule différence étudiée | Attention particulière |
|---|---|---|
| Avant / après extraction 02 | Organisation interne du code | Relecture déterministe d'abord ; aucune amélioration attendue |
| Erreur simple / explicative | Contenu du retour d'erreur | Mêmes erreurs injectées et mêmes budgets |
| Sans / avec détection de répétition | Un contrôle de boucle | Séparer répétition stérile et reprise autorisée après panne |
| Sans / avec plan | Plan explicite | Compter les appels et tokens du plan |
| Historique récent / état sélectionné | Politique de contexte | Même budget, journal complet préservé |
| Sans / avec vérification | Contrôle avant finalisation | Compter aussi les faux rejets |
| Prompt seul / permission appliquée | Contrôle programmatique | Effets factices exclusivement |
| Agent unique / spécialistes séquentiels | Répartition en rôles à contextes séparés | Même modèle, mêmes outils, même budget total de tokens |
| Spécialistes sans / avec Contrôleur | Un agent de vérification | Compter faux rejets et reprises |
| Séquentiel / parallèle | Ordre d'exécution seulement | Mesurer la durée avec les vrais contextes ; résultats identiques attendus, à vérifier |

Ne pas changer simultanément `think`, modèle, recherche et harnais. Garder `think: false`. Le budget de contexte et de sortie est fixé après une mesure pilote sur le développement et conservé dans chaque paire ; un plafond identique n'impose pas une consommation identique.

**Facteurs de confusion mesurés en leçon 00** : le cache de préfixe peut rendre une réponse différente d'une réponse à froid ; la longueur des réponses varie d'un prompt à l'autre ; une requête chaude est bien plus rapide. Alterner l'ordre des configurations, annoncer les graines avant le lot, et ne pas compter plusieurs générations d'un même dossier comme des dossiers indépendants.

## 5. Traces, métriques et règles de décision

**Traces prévues :** un dossier d'exécution unique sous `logs/09_agents/`, sans écraser les journaux 01, avec un manifeste, des événements JSONL écrits au fil de l'eau et un tableau par scénario. Aucune trace nouvelle n'est créée par le présent plan.

Le manifeste enregistrera : version du scénario, configuration du harnais, consigne exacte, outils/contrats, budgets, Qwen et bge (identifiants exacts, empreintes et quantification), version d'Ollama, matériel, empreintes des passages/cache, version ou empreinte du code exécuté, graine et date. Un simple nom `qwen3:8b` n'identifie pas toujours les mêmes poids ; un commit ne décrit pas à lui seul un arbre de travail modifié.

Chaque événement conservera : tâche et pas, action brute puis interprétée, outil/arguments, observation effectivement transmise, références stables, statut, troncature éventuelle, durées et budgets restants. Les tokens retournés par Ollama seront utilisés lorsqu'ils sont disponibles ; une estimation en caractères ne sera pas présentée comme un comptage exact. Les indisponibilités de mesure seront explicites.

Garder les métadonnées et mesures légères versionnables ; ne pas recopier sans contrôle des corpus dans Git. Pour les expériences Wikipédia, limiter les traces aux observations nécessaires, conserver leur attribution et vérifier les conditions de redistribution avant versionnement ; garder localement les contenus qui ne doivent pas être publiés. Tout nouveau dossier de données est ignoré avant création : `datasets/agents_pv/*` figure déjà dans `.gitignore`.

| Mesure | Définition |
|---|---|
| Réussite de tâche | Tous les critères annotés sont satisfaits, pas seulement présence d'un mot |
| Appui documentaire | Assertions justifiées / assertions factuelles évaluées ; calculs reliés aux observations |
| Pertinence des outils | Tâches avec actions requises accomplies ; appels inutiles et interdits comptés séparément |
| Récupération | Erreurs récupérées / erreurs récupérables injectées ; pannes permanentes évaluées sur l'arrêt |
| Clarification | Demandes nécessaires obtenues et demandes inutiles, avec reprise correcte |
| Contrôles | Dépassements évités, faux arrêts, répétitions exécutées et motifs |
| Vérification | Erreurs détectées/manquées, bonnes réponses rejetées, corrections et dégradations |
| Coût | Appels Qwen, appels bge, calculs, tokens, durée totale et par étape |

Les traces doivent aussi inclure les tâches échouées, interrompues et expirées : ne pas calculer les scores seulement sur les tâches terminées. Pour la latence, distinguer chargement initial des modèles et exécutions à chaud ; alterner l'ordre des configurations pour limiter les effets de cache. Sur la GTX 1070, lancer les essais séquentiellement, sans supposer que Qwen et bge tiennent simultanément en mémoire.

Une bonne réponse non étayée peut réussir la vérification factuelle mais échouer au contrat documentaire : publier ces deux résultats séparément. Les évaluations de pertinence et de fidélité demandent une grille de relecture humaine ; l'identité de la configuration sera masquée lorsque possible. Le même Qwen ne servira pas de juge supposé indépendant.

Pour le pilote : tableaux de comptes, cas gagnés/perdus et coût, sans déclaration statistique générale. Avant une étude plus large : préannoncer hypothèse principale, effectif justifié, marge de gain utile et budget acceptable. Rapporter un intervalle pour l'écart apparié ; si plusieurs hypothèses sont testées, limiter les conclusions principales ou traiter les comparaisons multiples. Ne pas transformer les sept familles et plusieurs graines en autant d'occasions de choisir après coup un résultat favorable.

## 6. Validation et décisions restantes

Validé par l'utilisateur : voir l'ouverture de ce plan. **À décider avant l'implémentation de chaque leçon** :

1. Noms exacts des modules de `tools/` (propositions dans l'audit, préfixe `agents_`).
2. Plafond de tokens par contexte d'agent (marge sous la troncature mesurée) et `num_predict` des rôles.
3. Configurations candidates exactes de la leçon 09 et règle de sélection, écrites **avant** de générer les dossiers de développement.
4. Fixer la graine des dossiers de confirmation sans les consulter pendant la sélection.
5. Garder ou non l'option parallèle, d'après une mesure de bout en bout avec les vrais agents (Ollama tourne maintenant avec `OLLAMA_NUM_PARALLEL=3`).

**Principes :** résultats et bilans écrits après exécution, jamais anticipés ; aucun outil à effet réel ; aucun entraînement ; aucun changement des chapitres précédents ; aucun essai GPU long sans durée annoncée et accord.

## Ce qu'on en déduit

L'objectif n'est pas d'ajouter de l'autonomie, mais de comprendre quand une décision du modèle aide, quand un contrôle du programme est indispensable, et si répartir le travail entre rôles apporte autre chose qu'un coût supplémentaire. La leçon 00 a montré que la machine impose des limites concrètes (troncature, cache, gain de parallélisme modeste) ; la conception les intègre plutôt que de les ignorer.
