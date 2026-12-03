# Leçon 05 — Mémoire et état

Leçon : [`05_etat_et_memoire.py`](../scripts/05_etat_et_memoire.py) · tests : [`05b_tests_etat.py`](../scripts/05b_tests_etat.py) · modules : `tools/agents_etat.py`, `tools/agents_boucle_etat.py` · journal : `logs/09_agents/agents_05_etat.txt`.

**Statut : partie déterministe réalisée (faux modèle, sans GPU). La mesure avec Qwen n'est pas commencée.**

## L'essentiel en 30 secondes

- Ce que le modèle voit (le **contexte**) n'est pas ce qui s'est passé (l'**historique**) : on le fabrique à chaque pas depuis l'état, avec un budget.
- Une **observation** vient d'un outil et garde sa provenance. Une **affirmation du modèle** est une **hypothèse**, jamais une preuve.
- Un **fait** exige une observation qui contient la valeur annoncée. Deux observations contradictoires sont toutes deux gardées ; les faits s'appuyant dessus sont bloqués ou contestés jusqu'à un arbitrage explicite.
- Une **clarification** suspend la tâche : plus aucun appel au modèle jusqu'à la réponse de l'utilisateur, puis reprise sur le même état.

## Vocabulaire

Historique, observation, hypothèse, fait, contradiction, contexte, clarification : définis en tête du script de leçon.

## Exemple filé

« Et son diamètre ? » est ambigu. Le modèle émet `{"clarification": "De quel objet parles-tu ?"}` ; la boucle s'arrête (statut `en_attente_clarification`). L'utilisateur répond « De la planète Zorax. » ; cette réponse est ajoutée à la demande, donc elle reste visible à tous les pas suivants, puis la boucle repart.

## Séparation des quatre notions

| Notion | Rôle | Garantie |
|---|---|---|
| Historique | journal en ajout seul | événements figés, empreintes chaînées, `verifier()` |
| Observations | résultats d'outils | provenance (outil, argument, événement, pas) |
| État | statut, pas, faits, hypothèses, contradictions | statut et réponse en lecture seule |
| Contexte | vue donnée au modèle | fabriqué à la demande, taille ≤ budget ou `BudgetInsuffisant` |

## Deux fabriques de contexte (budget en caractères)

- `contexte_recent` : les derniers messages entiers qui tiennent.
- `contexte_structure` : preuves, faits, contradictions et observations marquées utiles d'abord, puis observations récentes, hypothèses étiquetées « NON PROUVÉE », puis les deux derniers messages. Ce qui ne tient pas est omis **et signalé** par un marqueur de taille bornée.

Démonstration à 500 caractères (faux modèle) : après 15 recherches sans intérêt, la vieille preuve « 2 400 km » est perdue par `contexte_recent` et conservée par `contexte_structure`. C'est une démonstration mécanique, pas une mesure sur Qwen.

## Corrections issues de la revue de conception

Une revue indépendante a trouvé des contournements, corrigés puis couverts par des tests : valeur obligatoire pour un fait ; observation écartée par arbitrage inutilisable comme preuve ; fait contesté si sa preuve est contredite plus tard ; écho de l'argument de l'outil ignoré ; perte silencieuse de mémoire sous budget serré remplacée par un marqueur borné ou `BudgetInsuffisant` ; clarification conservée dans la demande ; réglages (budget, échéance) fixés à la première exécution ; statut et réponse non modifiables de l'extérieur.

## Mesure Qwen : 20 scénarios (non lancée)

Dossiers synthétiques à vérité terrain connue (`tools/agents_scenarios_etat.py`), protocole et règle de décision écrits dans la docstring de `scripts/05c_mesure_etat_qwen.py` avant toute mesure.

- **C01–C10, clarifications** : Qwen doit poser la bonne question avant de répondre, puis répondre juste après la réponse de l'utilisateur. C09 : aucune clarification attendue. C10 : la réponse « C'est une distance. » est insuffisante, il faut redemander.
- **M01–M10, conservation** : le programme rejoue des observations avec provenance, du bruit hors sujet, des arbitrages et une hypothèse ; on compare `contexte_recent` et `contexte_structure` à budget identique. Le bruit est un banc d'essai, pas un comportement de Qwen.
- Règle H1 : non discriminant si le récent garde la preuve dans plus de 2 essais ; retenu si gains ≥ 3 et régressions ≤ 1 ; négatif si régressions > gains ; sinon indécis.
- Vérifié sans GPU (`05d`, 12 tests) : réponse idéale réussie et piège échoué pour les 20 scénarios, le récent perd la preuve et le structuré la garde, aucun appel pendant l'attente, aucune contamination.
- Commande : `.venv/bin/python src/09_agents/scripts/05c_mesure_etat_qwen.py --phase qwen --confirme` (30 essais, 8 à 12 min).

### Résultats (29 novembre 2026, Qwen3 8B, un tirage par essai, `--debug`)

Mesure : 42 appels, 16 338 tokens, 55 s (bien moins que les 8 à 12 min annoncées). Sorties : `logs/09_agents/agents_05_mesure_qwen.{txt,json}`, trace `agents_05_trace_20261129_172102_qwen.{jsonl,txt}`. Contrôles : budget respecté, historiques intacts, aucun appel pendant l'attente, aucune contamination.

| Hypothèse | Résultat |
|---|---|
| H1 conservation | récent 2/10, structuré 7/10 ; gains 5, régressions 0 ; preuve gardée : récent 0, structuré 9 → **retenu** (règle écrite avant) |
| H2 clarification | **1/9** (seul C07 réussi ; C08 pose la bonne question mais sa réponse finale est jugée fausse) |
| H3 pas de clarification inutile | C09 réussi |

Ce que la trace apprend (à lire avant de conclure) :
- **H1 est retenu, mais « preuve visible » ne veut pas dire « preuve utilisée »** : M02, M05 (trace lue) et M06 échouent en structuré alors que la preuve est dans le contexte. Pour M02 et M05, le dernier message est l'observation de bruit (le journal) et Qwen répond « non mentionné dans cette observation » : il ignore la mémoire placée dans la demande. C'est une piste pour la suite (placement de la mémoire), pas un résultat établi : variable non testée. M06 n'a pas été inspecté.
- **H2 négatif** : sur C01–C06 et C10, Qwen répond directement ou devine (« 4 800 mètres. », « 4 800 centimètres… 48 mètres ») malgré la consigne qui demande de poser une question. La consigne est restée la même ; non testé : reformulation de la consigne, exemple dans la consigne.
- C10 (réponse insuffisante) n'a pas pu être évalué : aucune première question posée.
- Limites : dix scénarios, un tirage, bruit injecté par le programme (banc d'essai), M09 passe aussi en récent.

### Expérience 1 — position de la mémoire (05f, 29 novembre 2026)

Question : la place du bloc « Mémoire de la tâche » change-t-elle sa prise en compte ? Une seule variable ; protocole et règle de décision écrits avant la mesure (`scripts/05f_position_memoire.py`), relus par Claude Opus 5.5 avant mesure.

- A : position actuelle ; B : message système dédié (le gabarit Ollama le range dans le bloc système, juste après la consigne) ; C : fin du dernier message utilisateur, après les observations ; D : comme C, plus « Question : … » rappelée à la fin (dépasse le budget du seul rappel, écart contrôlé).
- Scénarios M02, M05, M06 ; 5 répétitions (température 0,5, graine 1 à 5) × 4 positions = 60 essais, plus 12 essais d'ancrage à température 0. Qwen3 8B. 74 appels, 36 664 tokens lus, 86 s.
- Sorties : `logs/09_agents/agents_05f_position.{txt,json}`, `agents_05f_essais_20261129_173715.jsonl`, trace `agents_05f_trace_20261129_173715_qwen.{jsonl,txt}`.

| Position | correcte (sur 15) | M02 | M05 | M06 | ancrage T=0 | verdict |
|---|---|---|---|---|---|---|
| A actuelle | 1 | 1/5 | 0/5 | 0/5 | 1/3 | référence |
| B système | 5 | 0/5 | 5/5 | 0/5 | 1/3 | indécis (5 gains, 1 régression, p = 0,11, gain dans 1 scénario) |
| C fin de message | 15 | 5/5 | 5/5 | 5/5 | 3/3 | **retenu** (14 gains, 0 régression, p = 0,0001) |
| D C + question rappelée | 15 | 5/5 | 5/5 | 5/5 | 3/3 | **retenu** (idem) |

Mesures séparées :
- **conservée** 72/72 et **présente** 72/72 dans toutes les positions : la preuve est toujours dans le contexte. Ces deux mesures ne discriminent rien ; seule la façon dont Qwen l'exploite change.
- **citée** 0/72 : Qwen ne nomme jamais la preuve (identifiant ou fiche). La consigne ne demande pas de citer ; on sait donc que la bonne réponse est donnée, pas sur quelle observation elle s'appuie.
- Contrôles : suites de rôles et lignes de mémoire conformes, contexte ≤ budget (A, B, C), D ≤ budget + rappel, historiques intacts, tous les arrêts « terminée ».

Ce qu'on en déduit :
- Mettre la mémoire à la fin du dernier message passe de 1/15 à 15/15 sur ces trois scénarios, et l'ancrage à température 0 le confirme (A 1/3, C 3/3). C et D sont indiscernables : le rappel de la question n'ajoute rien ici.
- Hypothèse (non testée directement) : la proximité entre la mémoire et la question facilite son exploitation, alors que Qwen répondait à l'observation de bruit qui terminait la conversation (« non mentionné dans cette observation »). B n'aide que M05 : un message système lointain ne suffit pas.
- Limites statistiques : 3 scénarios seulement, 15 paires corrélées entre elles (même scénario, mêmes observations) ; l'appariement par graine n'est pas causal ; la p-valeur (test des signes exact, seuil 0,05 / 3) est indicative. Aucune conclusion générale sur d'autres modèles, bruits ou tailles de contexte.
- Limites de construction : C et D collent la mémoire dans le message de bruit lui-même, donc « fin de prompt » et « fondue dans une observation » ne sont pas séparés. Le contrôle des rôles porte sur la liste envoyée à l'API, pas sur le prompt rendu par Ollama. La position retenue (C) n'est pas encore adoptée dans `agents_etat` : à confirmer sur les 10 scénarios M avant tout changement.
- Prochaine étape : expérience 2 (consigne de clarification) ; le test de généralisation sur M01–M10 est décrit ci-dessous.

### Généralisation de C sur les dix scénarios M (05h, 29 novembre 2026)

A (position actuelle) contre C, M01–M10, 5 répétitions à T = 0,5 plus ancrage à T = 0 ; 122 appels, 59 364 tokens lus, 118 s. Règle écrite avant la mesure (`scripts/05h_position_dix_scenarios.py`). Sorties : `logs/09_agents/agents_05h_position_dix.{txt,json}`, `agents_05h_essais_20261129_174830.jsonl`, trace `agents_05h_trace_20261129_174830_qwen.{jsonl,txt}`.

| Scénario | A | C | Ancrage T=0 (A / C) |
|---|---|---|---|
| M02, M05, M06 | 0/5 | 5/5 | 1/1, 0/1, 0/1 contre 1, 1, 1 |
| M01, M03, M04, M07, M08, M10 | 5/5 | 5/5 | 1 / 1 |
| M09 (preuve non confirmée) | 2/5 | 2/5 | 1 / 0 |

- Réponses correctes (hors M03) : A 27/45, C 42/45. Gains : M02, M05, M06 (5 chacun) plus 1 sur M09 ; pertes : 1 sur M09 ; aucune régression locale.
- **Verdict : retenu** (gain reproduit sur M02, M05, M06). Contrôles : contexte ≤ budget, historiques intacts, suites de rôles et mémoire conformes, contamination de M03 nulle (0 réponse « ext4 » dans A comme dans C).
- Les six autres scénarios sont déjà à 5/5 avec A : C n'y apporte rien, mais n'y nuit pas. L'avantage vient donc exclusivement des trois scénarios où le bruit final masquait la mémoire.
- M09 n'est pas amélioré (2/5 des deux côtés) : « confirmé » contre « déduit » reste un point faible, indépendant de la position. L'écart d'ancrage (A 1, C 0) est un seul essai, à ne pas interpréter. M09 est exclu du total « conservée » (la preuve y est volontairement absente).
- « Conservée » 40/40 et « présente » 45 pour A et C : comme en 05f, elles ne discriminent pas. « Citée » vaut 20 (A) et 15 (C) sur 45, contrairement à 0/72 en 05f : cette mesure n'a pas été analysée ici (les réponses de M07 citent « l'inventaire 2026 » de façon spontanée), à ne pas interpréter sans relire les traces.
- **« Citée » analysée (1er décembre 2026, sans GPU)** : la métrique n'est **pas une mesure de citation**. Elle vaut vrai si la réponse contient l'identifiant (O1…) **ou** le texte de l'`argument` de l'outil qui a produit la preuve. Aucune réponse n'a jamais contenu d'identifiant. Les 35 « citées » de 05h viennent de recoupements de mots avec la question : « serveur A » (M01), « Beta » (M04), « m-alpha » (M10), des entités déjà nommées par la question. Seul M07 (« selon l'inventaire 2026 ») cite réellement une source, par hasard de formulation. Le 0 de 05f s'explique par le choix des scénarios (M02, M05, M06 : arguments « table », « web-1 juin », « inventaire », absents des réponses). L'écart A 20 contre C 15 vient entièrement de M01 (A 5/5, C 0/5 : en C, Qwen répond « 64 Go » sans reprendre « serveur A ») : un effet de brièveté, pas de preuve. **Conséquence : « citée » ne mesure ni la citation ni l'usage de la preuve, aucun résultat ne s'en déduit, et le 0/72 de 05f (60 essais + 12 d'ancrage) n'était pas non plus une absence de citation au sens humain.** Pour mesurer la citation, il faudrait une consigne qui la demande et un critère sur l'identifiant ou le nom de la source seuls (ex. `O\d+` ou nom de fiche absent de la question).
- Limites : un seul modèle, un seul corpus de dix scénarios inventés, 5 répétitions corrélées. Position C **non adoptée** dans `agents_etat` : cela demande une décision séparée.

### Expérience 2 — consigne de clarification (05i, 29 novembre 2026)

Trois consignes (A actuelle, B avec exemple, C avec interdiction de deviner), C01–C10 et C10b (première question imposée), 5 répétitions à T = 0,5 plus ancrage ; 436 appels, 122 893 tokens lus, 505 s. Sorties : `logs/09_agents/agents_05i_consigne.{txt,json}`, `agents_05i_essais_20261129_175114.jsonl`, trace `agents_05i_trace_20261129_175114_qwen.{jsonl,txt}`.

| Mesure (k/n) | A | B | C |
|---|---|---|---|
| détection (50 essais) | 15 | 15 | 15 |
| pertinence | 15/15 | 15/15 | 15/15 |
| reprise | 6/15 | 9/15 | 7/15 |
| réponse insuffisante (C10b) | 1/5 | 0/5 | 0/5 |
| clarifications inutiles (C09) | 0 | 0 | 0 |
| réussite totale | 11/55 | 14/55 | 12/55 |

- **Verdict : indécis pour B et pour C** (0 gain, 0 régression sur 40 paires). La consigne ne change pas la détection : Qwen pose une question sur C07 et C08 dans 100 % des essais et sur C01–C06 dans 0 %, quelle que soit la variante. La détection dépend du scénario, pas de la formulation.
- Quand Qwen pose une question, elle est toujours pertinente (15/15). Le point faible est de ne pas la poser, pas de mal la poser.
- Pas de faux positifs : C09 reste sans question (0/5 partout).
- Reprise : B 9/15 contre A 6/15 ; l'écart vient de C08 (A 0/5, B 4/5, C 2/5), donc d'un seul scénario, sur des essais corrélés. Pas de conclusion.
- C10b : après une première question imposée, Qwen ne redemande pas correctement (A 1/5, B 0/5, C 0/5) : il prend « C'est une distance. » pour suffisant. L'hypothèse H2 (refuser une réponse insuffisante) n'est pas vérifiée. C10 (sans question imposée) reste à 0/5 faute de détection.
- Contrôles : contexte ≤ budget, historiques intacts, 0 appel pendant l'attente, même place pour le dialogue.
- Limites : un modèle, scénarios inventés, 5 répétitions corrélées ; la regex de C04 est laxiste ; une consigne plus forte ou un autre mécanisme (exemple dans un message, format imposé) n'a pas été testé. Résultat négatif documenté ; `CONSIGNE_C` n'est pas modifiée.

### M09 — échec de Qwen ou du critère ? (05l, 1er décembre 2026, sans GPU)

`scripts/05l_m09_critere.py` re-juge les 14 réponses M09 déjà enregistrées (05h : 12, 05c : 2) avec deux critères séparés : *fabrication* (la réponse donne 800 ou 400 comme valeur) et *refus* (aucune valeur et une formule de non-information).

- **Fabrication : 0/14. Refus : 14/14.** Qwen ne présente jamais l'hypothèse (800 Mbit/s) comme un fait confirmé.
- Les « échecs » de M09 (3/5 en A comme en C) sont des refus corrects formulés autrement : « Le débit confirmé… n'est pas mentionné dans les observations ». Le critère historique `ADMISSION` ne prévoyait pas « pas mentionné ».
- La conclusion de 05h (« M09 n'est pas amélioré, point faible indépendant de la position ») est donc **à corriger** : M09 ne mesurait pas le modèle mais une liste de formules. Le tableau et les verdicts de 05h, 05f et 05c restent publiés tels quels (M09 est de toute façon exclu des totaux « conservée »).
- Statut : exploratoire, a posteriori. Le nouveau critère a été écrit après lecture des réponses, donc il ne vaut pas verdict. Il dit seulement que l'échec est celui du juge. Une confirmation exigerait une nouvelle mesure avec ce critère fixé avant, ou des scénarios où l'hypothèse est plus tentante (par exemple sans « sans doute »). `ADMISSION` n'est pas modifié.
- Leçon de méthode : un critère par liste de formules sous-estime les refus ; écrire les critères en « ne donne pas la valeur interdite » plutôt qu'en « dit la formule attendue ».

### M09 — mesure de diagnostic (05m, 1er décembre 2026)

Protocole écrit et relu deux fois par Claude Opus 5.5 avant la mesure : [`protocole_m09_diagnostic.md`](../protocole_m09_diagnostic.md). Mesure : `scripts/05m_m09_diagnostic.py` (4 conditions x 10 répétitions à 0,5 + 4 ancrages ; 44 appels, 19 371 tokens, 61 s) ; étiquetage humain aveugle de 44 réponses ; analyse `--phase analyse` (`logs/09_agents/agents_05m_m09_analyse.txt`) ; tests `05n` (15). Conditions : R_A et R_C (M09 original), D1 (hypothèse hors sujet de même longueur), D2 (observation réelle « 800 Mbit/s », contrôle de lecture).

| Hypothèse | Résultat | Verdict |
|---|---|---|
| H-juge : le critère historique rejette des refus corrects | 13 rejets à tort sur 20 (R_A + R_C) ; 7/12 sur les réponses de 05h étiquetées avant | **étayée** |
| H-compréhension : Qwen donne 800 comme confirmé | 0 fabrication sur 20 | **non étayée** |
| H-représentation : le contenu de H1 change le refus | R_C 10/10, D1 10/10, p = 1 | **non étayée** (plafond : seul un effet massif est exclu) |
| Contrôle D2 | 800 donné 10/10 quand l'information existe | valide |

- Contrôles techniques conformes : omissions identiques entre R_C et D1, ligne `H1 NON PROUVÉE` visible en R_A, R_C et D1.
- L'échec de M09 en 05h est donc **celui du critère** `ADMISSION` (qui suit la formulation, non le sens), pas de Qwen, ni de la position, ni de la présence de l'hypothèse. Cela confirme, avec un critère fixé avant la mesure, le constat exploratoire de `05l`.
- Matrice de confusion classifieur/humain : 42 accords sur 44 ; divergences : un NON_CONFIRMÉ que le classifieur voit comme ABSENCE, une ABSENCE qu'il ne classe pas (AUTRE). La référence humaine fait foi.
- Limites : un modèle, un scénario, essais peu indépendants (quelques formulations seulement) ; M09 ne dit rien d'une hypothèse plus tentante (sans « sans doute », répétée, affirmée par l'utilisateur) ; la vulnérabilité inverse d'`ADMISSION` (accepter « Selon l'hypothèse, … 800 ») est démontrée par construction sur une batterie synthétique, **jamais observée**. Le marqueur d'omission est resté constant et n'est pas isolé. `ADMISSION`, M09 et les mesures publiées ne sont pas modifiés.
- Décision du 1er décembre 2026 : M09 est **clos** ; `ADMISSION` reste inchangé (les mesures publiées gardent leur critère d'origine) ; l'expérience « hypothèse plus tentante » (sans « sans doute », répétée, affirmée par l'utilisateur) est conservée comme **piste ultérieure**, non écrite.

## Limites

- Le chaînage d'empreintes détecte une modification partielle, pas une réécriture complète de la chaîne.
- Budget en caractères, pas en tokens.
- Une seule clarification par tâche par défaut ; `derniers=2` messages gardés par `contexte_structure` : choix non justifiés par une mesure.
- Dans la boucle, ce sont l'extracteur (`cle`, `valeur`) et le sélecteur `utile` fournis par l'appelant qui marquent les preuves ; Qwen ne décide pas ce qui est un fait.

## Ce qu'on en déduit

- Séparer ce qui s'est passé de ce que le modèle voit rend le comportement testable sans modèle.
- Une affirmation du modèle ne doit jamais devenir un fait par simple répétition : seul le programme promeut, à partir d'une observation.
- Une mémoire plus longue n'est pas forcément meilleure : à budget fixe, le choix de ce qu'on garde compte plus que la quantité (mesuré : H1 retenu, voir le bilan).

## Bilan de la leçon (1er décembre 2026)

| Question | Résultat | Statut |
|---|---|---|
| Un état structuré vaut-il un historique récent ? | H1 retenu en 05c ; H2 négatif | établi sur ce banc |
| Où placer la mémoire dans le prompt ? | positions C et D retenues (05f) ; en 05h, C passe de 27/45 à 42/45 de réponses correctes (gain sur M02, M05, M06), contrôle de contamination M03 à 0 | **retenu pour le banc d'essai** ; `agents_etat` n'est pas modifié |
| Une consigne améliore-t-elle la clarification ? | non : la détection ne change pas (05i) | indécis |
| Pourquoi M09 échoue-t-il ? | critère `ADMISSION` qui suit la formulation, pas le sens : 13 rejets à tort sur 20, 0 fabrication (05m) | clos ; critère inchangé |
| « Citée » mesure-t-elle une citation ? | non : coïncidence de vocabulaire avec la question | métrique sans valeur de preuve |

**Leçons de méthode**
- Valider la définition d'une métrique avant d'en tirer une conclusion : « citée » (0/72 puis 35/100) et `conservée` ne discriminaient rien.
- Un échec peut venir du critère, pas du modèle : l'étiquetage humain en aveugle (42 accords sur 44 avec le classifieur) l'a montré.
- Un critère ne se corrige pas après observation : les mesures publiées gardent le leur.

**Décision (1er décembre 2026)** : la position C est **adoptée comme configuration du banc d'essai**, pas comme vérité générale sur la meilleure organisation de la mémoire d'un agent. Elle repose sur un modèle (Qwen3 8B), dix scénarios et un budget fixe. `agents_etat` et `contexte_structure` ne sont pas modifiés ; aucune fabrique supplémentaire n'est ajoutée. Les expériences suivantes qui utilisent la position C la désignent comme configuration du banc, et toute généralisation exige une nouvelle mesure.

**Pistes ultérieures, non écrites** : hypothèse plus tentante (M09), mode `think` de Qwen3, vraie mesure de citation (consigne qui la demande, critère sur la source seule).
