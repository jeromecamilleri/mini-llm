# Leçon 4 — Évaluer la recherche

## L'essentiel en 30 secondes

La leçon 03 montrait des résultats « plausibles ». Ici on **mesure** : pour des questions écrites à l'avance, la recherche place-t-elle un passage qui **contient la preuve** parmi les premiers résultats ?

Le GPT n'intervient pas. On sépare ainsi deux erreurs que le RAG complet mélangerait : « la recherche n'a pas trouvé la source » et « le modèle n'a pas su s'en servir ».

[Script](../scripts/04_evaluer_recherche.py) · [Questions annotées](../questions_wikipedia.json) · [Module de mesure](../tools/evaluation.py) · [Vérifications](../scripts/04b_tests_evaluation.py) · [Journal](../../../logs/08_rag_wikipedia/rag_04_evaluer_recherche.txt) · [Parcours](../README.md)

## 1. Les questions, écrites avant la mesure

| Groupe | Répondables | Sans réponse dans la base | Rôle |
|---|---|---|---|
| Développement | 73 (en trois lots) | 5 | Régler et comprendre |
| Test | 30 | 10 | Comparaison finale, **fermé** |

Les articles du développement et du test sont disjoints. Cette leçon ne lit **que le développement** : si on regardait le test avant de régler la recherche, on réglerait la recherche sur le test et la comparaison finale ne prouverait plus rien.

Exemple sur le fil rouge : la question « Où dort le chat ? » aurait pour preuve le passage « le chat dort dans la cuisine », pas simplement un passage contenant « chat ».

## 2. Qu'est-ce qu'une preuve ?

Pour chaque question répondable, le fichier indique un article et une ou plusieurs **phrases de preuve** copiées du texte. Un passage est **justificatif** s'il appartient à cet article et contient l'une de ces phrases. Exemple : « La Seine se jette dans la Manche » justifie la question sur la mer de la Seine.

Pour les questions **sans réponse**, on note des mots qui doivent être absents de tous les passages (« Oulan-Bator » pour la capitale de la Mongolie), cherchés comme mots entiers : un premier essai avait pris « Oulan » dans « déroulant » et « Python » pour le serpent, et ces deux questions ont été corrigées.

## 3. Les mesures

**Le rang** est la position d'un résultat dans le classement : rang 1 = meilleur score, rang 2 = suivant, etc. **« Au rang k »** signifie « parmi les k premiers résultats ».

Exemple : pour « Dans quelle mer la Seine se jette-t-elle ? », si le passage « La Seine se jette dans la Manche » est le 2e résultat, la preuve est au rang 2. C'est un échec au rang 1, mais une réussite au rang 3 et au rang 10.

**k est le nombre de résultats qu'on accepte de regarder.** On le fait varier pour trois usages :

| k | Question posée | Pourquoi |
|---|---|---|
| 1 | La bonne phrase est-elle tout en haut du classement ? | Le contexte du mini-GPT est court : à la leçon 05, il ne recevra qu'un seul passage, le premier |
| 3 | Est-elle dans les 3 premiers ? | Cas intermédiaire, si le contexte permettait quelques passages |
| 10 | Est-elle dans les 10 premiers ? | Un humain peut encore parcourir 10 résultats ; cela mesure l'utilité de la recherche pour une personne |

Plus k est grand, plus la réussite est facile : les chiffres montent forcément avec k. Pour le GPT, **k = 1 est le chiffre qui compte**.

- **Réussite au rang k** : un passage justificatif figure parmi les k premiers résultats (k = 1, 3, 10).
- **Bon article** : un résultat vient du bon article, preuve ou non. L'écart avec la mesure précédente montre ce qu'un bon titre ne garantit pas.
- **Réponse en clair** : une réponse acceptée est écrite dans un des k passages. Mesure large, qui peut se tromper (« Lune » apparaît partout) : elle sert à repérer une annotation trop stricte.
- **Hasard** : tirer k passages au hasard parmi 28 377. L'espérance se calcule exactement : `1 - C(N-m, k) / C(N, k)`, avec m passages justificatifs.

## 4. Résultats sur le développement (73 questions)

| Rang k | Preuve annotée | Bon article | Réponse en clair | Hasard |
|---|---|---|---|---|
| 1 | 34/73 (47 %) | 57/73 (78 %) | 43/73 (59 %) | 0,00 % |
| 3 | 47/73 (64 %) | 66/73 (90 %) | 60/73 (82 %) | 0,01 % |
| 10 | 59/73 (81 %) | 73/73 (100 %) | 71/73 (97 %) | 0,04 % |

**Les questions ont été ajoutées en trois lots, et les lots ne se valent pas.**

| Lot | Questions | Rang 1 | Rang 3 | Rang 10 |
|---|---|---|---|---|
| D01–D15 (première mesure) | 15 | 3 | 5 | 8 |
| D21–D35 (ajoutées ensuite) | 15 | 7 | 8 | 12 |
| D36–D78 (ajoutées ensuite) | 43 | 24 | 34 | 39 |

Au rang 1, on passe de 20 % (premier lot) à 47 % (deuxième) puis 56 % (troisième). Deux explications se mélangent. D'abord le hasard d'échantillonnage, avec peu de questions par lot. Ensuite un **biais d'écriture** : les premières questions étaient plus variées et plus générales (« Quel gaz les plantes absorbent-elles ? »), alors que les dernières ont été écrites à partir d'une phrase précise contenant un nombre ou un nom propre (« Combien de lunes connaît-on à Uranus ? »), donc plus faciles à retrouver par mots-clés. Le chiffre global de 47 % n'est donc **pas** la vraie qualité de BM25 : il dépend du style des questions. Il sert de **référence pour comparer avant et après**, pas de score absolu.

**Lecture.**
- Le hasard est négligeable : BM25 retrouve bien quelque chose.
- Le bon article est presque toujours là, mais la bonne preuve n'est au rang 1 que 34 fois sur 73. **Retrouver un document n'est pas retrouver la phrase qui répond.**
- L'écart entre « preuve annotée » (47/73) et « réponse en clair » (60/73) au rang 3 vient de deux causes mêlées. Parfois l'annotation est trop stricte : pour la mer Rouge, trois passages citent le canal de Suez sans figurer dans la liste de preuves. Parfois la recherche se trompe vraiment : pour « Quelle sorte d'étoile est notre Soleil, selon sa couleur ? », le premier résultat est un passage sur le maïs, attiré par « quelle » et « couleur ».
- Les mots de la question (« quels », « comment ») pèsent encore trop : « Quels astres provoquent les marées ? » ramène en tête un passage de James Webb dont le seul lien est le mot « quels ».

## 4 bis. Le détail des 73 questions

Rang du premier passage justificatif (rang 1 = meilleur résultat ; « >10 » = absent des 10 premiers).

| Id | Article | Question | Rang |
|---|---|---|---|
| D01 | Soleil | Quelle sorte d'étoile est notre Soleil, selon sa couleur ? | >10 |
| D02 | Photosynthèse | Quel gaz les plantes absorbent-elles pendant la photosynthèse ? | >10 |
| D03 | Mont Blanc | Quelle est l'altitude officielle du plus haut sommet des Alpes ? | 1 |
| D04 | Ours blanc | De quelle région du globe l'ours polaire est-il originaire ? | >10 |
| D05 | Fourmi | Comment appelle-t-on les colonies de fourmis ? | >10 |
| D06 | Everest | Quelle altitude atteint le plus haut sommet du monde ? | >10 |
| D07 | Pollinisation | Quels animaux assurent la majorité de la pollinisation des plantes à fleurs ? | >10 |
| D08 | Marée | Quels astres provoquent les marées ? | >10 |
| D09 | Olivier | Quel produit alimentaire majeur extrait-on des olives ? | 1 |
| D10 | Koala | De quelles feuilles le koala se nourrit-il presque exclusivement ? | 6 |
| D11 | Seine | Dans quelle mer la Seine se jette-t-elle ? | 2 |
| D12 | Pomme de terre | Dans quelle région du monde la pomme de terre cultivée est-elle native ? | 3 |
| D13 | Mer Rouge | Quel canal permet de relier la mer Rouge à la Méditerranée ? | 5 |
| D14 | Galaxie d'Andromède | À quelle distance de nous se trouve la galaxie d'Andromède ? | 9 |
| D15 | Manchot empereur | Sur quel continent vivent les manchots empereurs ? | 1 |
| D21 | Baleine bleue | De quel petit crustacé la baleine bleue se nourrit-elle surtout ? | 1 |
| D22 | Big Bang | Qui a proposé le concept du Big Bang en 1927 ? | 1 |
| D23 | Uranus (planète) | Combien de lunes connaît-on à Uranus ? | 5 |
| D24 | Neptune (planète) | Quelle sonde spatiale a survolé Neptune en 1989 ? | >10 |
| D25 | Loire | Quelle est la longueur de la Loire ? | 1 |
| D26 | Sahara | Sur combien de kilomètres le Sahara s'étend-il d'ouest en est ? | 6 |
| D27 | Antarctique | Quel pourcentage de la surface de l'Antarctique est recouvert de glace ? | 8 |
| D28 | Mer Noire | Avec quelle mer la mer Noire communique-t-elle par le détroit du Bosphore ? | 1 |
| D29 | Faucon pèlerin | Pour quelle capacité le faucon pèlerin est-il réputé ? | >10 |
| D30 | Pluton (planète naine) | Quel astronome américain a découvert Pluton en 1930 ? | 2 |
| D31 | Tournesol | Quelle part de la graine de tournesol est de l'huile ? | 5 |
| D32 | Lion | Quel félidé est plus grand que le lion ? | 1 |
| D33 | Cordillère des Andes | Quel est le point culminant de la cordillère des Andes ? | >10 |
| D34 | Mer Baltique | Quel chroniqueur allemand cite pour la première fois le nom de mer Baltique ? | 1 |
| D35 | Orque | De quelle famille l'orque est-elle la plus grande espèce ? | 1 |
| D36 | Cheval | Quel est le nom du plus vieux cheval connu ? | 1 |
| D37 | Âne commun | Comment appelle-t-on le petit de l'ânesse ? | >10 |
| D38 | Tigre | Combien pesait le tigre de Sibérie abattu en 1950 qui détient le record de masse ? | 1 |
| D39 | Léopard | Quelle vitesse atteint le léopard lors d'un sprint ? | 1 |
| D40 | Canis lupus | Combien de chromosomes compte le génome du loup ? | 1 |
| D41 | Cerf élaphe | Comment s'appelle la femelle du cerf élaphe ? | >10 |
| D42 | Rhinocéros blanc | Quand est mort Sudan, le dernier mâle du rhinocéros blanc du Nord ? | 1 |
| D43 | Éléphant de savane d'Afrique | Combien pèse environ un éléphant de savane d'Afrique mâle ? | 8 |
| D44 | Oryctolagus cuniculus | En quelle année le lapin de garenne a-t-il été introduit en Australie ? | >10 |
| D45 | Lièvre d'Europe | Quel est le poids moyen d'un lièvre d'Europe adulte ? | 3 |
| D46 | Écureuil roux | Quelle masse moyenne a l'écureuil d'Eurasie ? | 2 |
| D47 | Erinaceus europaeus | Jusqu'à quelle fréquence le hérisson d'Europe entend-il les ultrasons ? | 3 |
| D48 | Physeteroidea | Combien d'espèces vivantes de cachalots existe-t-il ? | 1 |
| D49 | Aigle royal | Quelle est l'envergure de l'aigle royal ? | 3 |
| D50 | Canard colvert | Quel poids moyen a un canard colvert mâle ? | 3 |
| D51 | Chouette hulotte | De combien la femelle de la chouette hulotte est-elle plus lourde que le mâle ? | 1 |
| D52 | Cygne tuberculé | Comment appelle-t-on la bosse sur le bec du cygne tuberculé ? | 1 |
| D53 | Chlorophylle | En quelle année le mot chlorophylle a-t-il été composé ? | 2 |
| D54 | Arbre | Combien d'espèces d'arbres compte la planète, selon les estimations ? | 1 |
| D55 | Plante | Quel botaniste crée la base du système moderne de classification scientifique ? | 1 |
| D56 | Fleur | Quel gène est nécessaire à la mise en place des ovules ? | 1 |
| D57 | Sanglier | Vers quelle année le mot sanglier est-il attesté ? | 1 |
| D58 | Kangourou roux | Comment appelle-t-on les petites bandes de kangourous roux ? | 2 |
| D59 | Rouge-gorge familier | Quel poids a un rouge-gorge familier ? | 6 |
| D60 | Tursiops truncatus | Quel autre nom donne-t-on au grand dauphin ? | 6 |
| D61 | Ours brun | Quelle masse peut atteindre un ours brun ? | 3 |
| D62 | Lutra lutra | À quelle famille appartient la loutre d'Europe ? | 1 |
| D63 | Année-lumière | Combien de kilomètres représente environ une année-lumière ? | 1 |
| D64 | Ceinture de Kuiper | Entre quelles distances s'étend la ceinture de Kuiper ? | 3 |
| D65 | Nuage de Oort | À quelle distance le nuage de Oort est-il situé ? | 1 |
| D66 | Rotation de la Terre | Combien de temps dure en moyenne la rotation de la Terre sur son axe ? | 1 |
| D67 | James Webb (télescope spatial) | À quelle date le télescope spatial James Webb a-t-il été lancé ? | >10 |
| D68 | Asie | Quelle superficie de terres couvre l'Asie ? | 8 |
| D69 | Europe | Quelle est la population de l'Europe, dans son acception la plus commune ? | 1 |
| D70 | Océan | Quelle est la profondeur moyenne des océans ? | 1 |
| D71 | Système solaire | Quelle part de sa surface la Terre recouvre-t-elle d'eau liquide ? | 5 |
| D72 | Naine blanche | Quel pourcentage des étoiles de notre galaxie finiront en naines blanches ? | 1 |
| D73 | Étoile à neutrons | Combien d'étoiles à neutrons étaient connues en 2019 ? | 1 |
| D74 | Supernova | En quelle année a été observée la dernière supernova de la galaxie d'Andromède ? | 3 |
| D75 | Voie lactée | Quel astronome élabore en 1750 un modèle de la Galaxie ? | 1 |
| D76 | Ceinture d'astéroïdes | Entre les orbites de quelles planètes se trouve la ceinture d'astéroïdes ? | 1 |
| D77 | Télescope | Quel diamètre avait le télescope de l'observatoire du Mont Wilson ? | 1 |
| D78 | Unité astronomique | Quelle est la vitesse de la lumière dans le vide ? | 1 |

## 4 ter. Combien de questions faut-il ?

Il n'y a pas de nombre magique, mais on peut le calculer. Un score sur peu de questions est une estimation : l'**intervalle de confiance à 95 %** (formule de Wilson) donne la plage où se trouve probablement la vraie valeur.

| Mesure | Observé | Plage probable |
|---|---|---|
| Rang 1, 15 premières questions | 3/15 | 7 % à 45 % |
| Rang 1, 30 questions | 10/30 | 19 % à 51 % |
| Rang 1, 73 questions | 34/73 | 36 % à 58 % |
| Rang 3, 73 questions | 47/73 | 53 % à 74 % |
| Rang 10, 73 questions | 59/73 | 70 % à 88 % |
| Rang 1, 300 questions (même proportion) | 100/300 | 28 % à 39 % |

À 30 questions, on ne pouvait dire que « entre un cinquième et la moitié » ; à 73, la plage se resserre (36 % à 58 % au rang 1), mais elle reste large, et elle ne corrige pas le biais d'écriture décrit plus haut.

**Pour comparer avant et après**, on garde les mêmes questions : seules comptent celles qui **changent d'état**. Le **test des signes** suppose que la modification n'a aucun effet (chaque question qui change tombe d'un côté ou de l'autre comme à pile ou face) et calcule la probabilité de l'écart observé. Avec ces questions, une modification n'est retenue que si elle atteint :

| Questions perdues | Questions gagnées au minimum | Probabilité si aucun effet |
|---|---|---|
| 0 | 6 | 0,031 |
| 1 | 8 | 0,039 |
| 2 | 10 | 0,039 |
| 3 | 12 | 0,035 |

Un gain de 1 à 3 questions ne se distingue pas du hasard et ne justifie aucun réglage. Avec 73 questions, plus de questions peuvent changer d'état, donc on détecte des gains plus modestes (de l'ordre de 10 à 15 questions gagnées pour 2 ou 3 perdues, soit 15 à 20 points). Sous cet ordre de grandeur, il faut encore plus de questions.

## 5. Questions sans réponse

Leur meilleur score BM25 va de 11,4 à 14,5. Pour les questions répondables, il va de 12,4 à 63,5 (médiane 23,4), et trois sont sous 14,5. C'est encourageant pour une future **abstention** (ne pas répondre si rien ne convient), mais ce cas est facile : les cinq questions portent sur des sujets absents, avec des mots absents. Une question proche d'un article de la base mais dont la réponse manque serait plus difficile. Aucun seuil n'est choisi ici.

## 6. Limites

- Avec 73 questions, une question vaut 1,4 point. Les lots n'ont pas la même difficulté : le chiffre global est une référence de comparaison, pas un score absolu.
- Les preuves sont une liste choisie à la main : les scores sont plutôt **pessimistes**.
- La question sur la photosynthèse a été vue à la leçon 03 ; elle est donc au développement, jamais au test.
- Le test n'a pas été ouvert. Un seul essai a été fait (section 7) : il n'a rien changé.

## Ce qu'on en déduit

Sur ce développement, BM25 trouve le bon article mais pas toujours le bon passage : **un contexte fourni au GPT contiendrait la preuve dans 64 % des cas au rang 3 et 47 % au rang 1**. Ce taux au rang 1 pose un problème pour la leçon 05, où un seul passage court sera fourni.

## 7. Essai 1 : retirer les mots interrogatifs

**Hypothèse.** « Quelle », « combien », « comment »… ne décrivent pas le passage cherché et attirent des passages hors sujet. Les retirer de la question devrait faire monter la bonne preuve.

**Protocole.** Une seule modification : la liste de 16 mots est écrite dans [`tools/requete.py`](../tools/requete.py) avant la mesure, sans être ajustée ensuite. Mêmes passages, même index, mêmes réglages. On compare « avant » et « après » sur les 73 questions avec le test des signes ([script](../scripts/04c_essai_mots_interrogatifs.py), [journal](../../../logs/08_rag_wikipedia/rag_04c_essai_mots_interrogatifs.txt)).

**Résultat.** Aucune question gagnée, aucune perdue : 34/73, 47/73 et 59/73 avant comme après. Le nettoyage change pourtant le premier résultat de 4 questions et les 10 premiers de 22 (D01 : « Maïs » disparaît), mais la preuve ne change jamais de rang.

**Ce qu'on en déduit.** L'hypothèse est **réfutée sur ce développement** : ces mots ne sont pas la cause principale des échecs. Ils pèsent peu parce que BM25 leur donne déjà un poids faible quand ils sont fréquents. Les échecs viennent plutôt des mots de la réponse absents de la question (la question dit « couleur », le passage dit « naine jaune »), un défaut de la recherche par mots qu'une recherche par le sens (leçon 08) traitera. On garde le résultat négatif tel quel. Le filtre n'est pas retenu dans la chaîne : il ne nuit pas, mais n'apporte rien.

## 8. Essai 2 : réordonner les 10 premiers par meilleure phrase

**Hypothèse.** La bonne preuve est dans les 10 premiers pour 81 % des questions, mais pas en tête. Regarder la meilleure phrase de chaque passage (au lieu du passage entier) devrait la faire monter.

**Protocole.** Les 10 premiers de BM25 sont reclassés selon le nombre de mots de la question (plus de 2 lettres) présents dans une même phrase ; BM25 départage les égalités. Règles écrites dans [`tools/reordonner.py`](../tools/reordonner.py) avant la mesure ([script](../scripts/04d_essai_reordonner.py), [journal](../../../logs/08_rag_wikipedia/rag_04d_essai_reordonner.txt)). Les mêmes 10 passages restent : le rang 10 ne peut pas changer.

**Résultat.** Rang 1 : 34/73 → 32/73 (3 gagnées, 5 perdues, p = 0,73). Rang 3 : 47/73 → 49/73 (3 gagnées, 1 perdue, p = 0,63). Écart non distinguable du hasard.

**Ce qu'on en déduit.** Non retenu. Reclasser n'aide pas quand le passage cherché n'emploie pas les mots de la question.

## 9. Essai 3 : écrire le titre de l'article devant chaque passage

**Hypothèse.** Un passage dit « Il mesure 3 m » sans répéter le sujet que la question nomme (« la girafe »). Si l'index lit « Girafe. Il mesure 3 m », le mot devient un indice de plus. Le titre est une métadonnée de la page : il existe avant toute question et ne contient aucune réponse.

**Protocole.** Seul le texte indexé change ; l'évaluation cherche toujours la preuve dans le texte d'origine ([script](../scripts/04e_essai_titre.py), [journal](../../../logs/08_rag_wikipedia/rag_04e_essai_titre.txt)). Après une première mesure juste sous le seuil (rang 1 : 34 → 40, 7 gagnées pour 1 perdue, p = 0,070), 20 questions neuves (C01–C20, articles tirés au hasard, graine 2026) ont servi de confirmation.

**Résultat.** Développement : rang 1 47 % → 55 %, rang 3 64 % → 75 %. Confirmation : rang 1 14/20 → 15/20 (1 gagnée, 0 perdue). Ce lot est trop facile (70 % sans titre) : il ne laissait que 6 questions à gagner.

**Ce qu'on en déduit.** Gain cohérent aux trois rangs, coût nul, mais seuil du rang 1 non atteint. **Adopté à titre provisoire**, à confirmer sur le test fermé.

## 10. Essai 4 : ajouter la section après le titre

**Hypothèse.** La section (« Description / Corps / Biométrie ») précise le sujet du passage, comme le titre.

**Protocole.** Texte indexé « titre. section. passage » contre « titre. passage », décision fixée avant la mesure : test des signes au rang 1 sur 93 questions ([script](../scripts/04f_essai_section.py), [journal](../../../logs/08_rag_wikipedia/rag_04f_essai_section.txt)).

**Résultat.** Rang 1 : 55/93 → 59/93 (4 gagnées, 0 perdue, p = 0,125). Rang 3 : 73/93 → 69/93 (0 gagnée, 4 perdues). Rang 10 inchangé.

**Ce qu'on en déduit.** La règle ne la valide pas. **Adoptée par choix** (coût nul, aucune perte au rang 1) en assumant l'écart avec la règle, à confirmer sur le test fermé ; réserve : 4 pertes au rang 3.

## 11. Bilan de la leçon 4

| Réglage de la recherche | Rang 1 sur 93 questions | Statut |
|---|---|---|
| BM25 sur le passage seul | 48/93 = 52 % *(34/73 = 47 % sur le développement seul)* | référence de départ |
| + titre | 55/93 = 59 % | adopté provisoirement |
| + titre + section | 59/93 = 63 % | adopté par choix |
| Sans mots interrogatifs, réordonnancement des 10 premiers | sans effet | écartés |

Le rang 1 plafonne autour de 60 % avec des moyens par mots. Le défaut restant est le **vocabulaire** : la question dit « couleur », le passage dit « naine jaune ». Seule la recherche par le sens (leçon 08) peut y répondre. Le test fermé reste intact pour la comparaison finale.
