# Suivi des expériences — `08_rag_wikipedia`

## L'essentiel en 30 secondes

**28 novembre 2026 : leçons 01 et 02 exécutées.** L'export ciblé de Wikipédia fournit 196 articles et 28 377 passages ; aucun index de recherche n'est encore construit. La capacité du GPT à répondre à partir de la source n'est pas démontrée.

[Plan et parcours](README.md) · [Fiche de la leçon 01](fiches/01_question_et_document.md)

## 01 — Un document écrit à la main

**Question :** l'ajout de « le chat dort dans la cuisine. » permet-il au modèle de répondre « dans la cuisine. » à « Où dort le chat ? »

| Réglage | Valeur |
|---|---|
| Checkpoint | `livres_P4_theatre_meilleur.pt`, inchangé |
| Tokenizer | `bpe_4000.json`, 4 612 tokens |
| Modèle | 17 836 800 paramètres ; contexte de 256 tokens |
| Exécution | CPU, 2 threads ; PyTorch `2.14.1+cu126` |
| Génération | 24 nouveaux tokens, choix glouton, sans filtre |
| Variable modifiée | Présence de la ligne source |
| Variables conservées | Poids, tokenizer, question, consigne et règle de génération |
| Données | Un exemple écrit à la main, aucun texte Wikipédia |
| Trace | [Sortie complète, prompts et empreintes des fichiers](../../logs/08_rag_wikipedia/rag_01_question_et_document.txt) |

**Résultat :** 56 tokens d'entrée sans document, 71 avec. Les totaux avec le budget de réponse sont respectivement 80 et 95 tokens : aucun dépassement du contexte et aucun token inconnu. Le modèle répète « Je ne sais pas » dans les deux conditions, sans donner le lieu attendu.

**Interprétation :** cette démonstration n'apporte pas de gain de réponse. Elle ne permet pas d'attribuer l'échec à une cause interne précise ni de mesurer une capacité d'abstention. La source était disponible et n'a pas été tronquée. Le contrôle de dimensions du BPE réussit, mais le checkpoint ancien ne certifie pas l'identité historique de ce tokenizer.

**Décision :** conserver l'essai tel quel, sans réglage opportuniste de la consigne. Poursuivre la préparation documentaire et l'évaluation séparée de la recherche ; ne pas lancer d'affinage à partir de cette seule observation.

## 02 — Export ciblé de Wikipédia français

**Objectif :** constituer des passages locaux, lisibles et reliés à leurs sources, sans charger le GPT.

| Réglage | Valeur |
|---|---|
| Sélection | [200 titres](articles_fr.txt) : animaux, plantes/biologie, astronomie et géographie |
| Acquisition | API Wikipédia français, TextExtracts en texte brut, une page par requête ; collecte séquentielle |
| Export local | `datasets/wikipedia_fr/pilote_200_v1/`, ignoré par Git avant création |
| Découpage | Sections et phrases ; cible de 600 caractères, phrases longues conservées |
| Provenance | Titre, page, révision observée, dates, URL, historique, licence et empreinte de l'archive |
| Licence déclarée par le site | Creative Commons Attribution-ShareAlike 4.0 |
| SHA-256 de la sélection archivée | `8ddc8807f9798babd35b4679dc744ea79808834f03e5e019c936ffb0f1fb4c59` |
| Trace de l'export | [Journal complet](../../logs/08_rag_wikipedia/rag_02_preparation_2026-11-28.txt) |

**Résultats :** 196 articles retenus, 28 377 passages à identifiants uniques, 176 passages dépassant la cible et 5 doublons intra-article retirés. Quatre exclusions consignées : `Hippopotame commun` absent, `Morse`, `Racine` et `Fruit` homonymes. Les titres exclus ne sont pas remplacés dans cet export.

**Inspection :** les premiers passages de Chat, Photosynthèse, Soleil et France sont lisibles. Des énumérations restent présentes dans les passages longs, notamment un passage de 3 684 caractères dans Espagne. On ne revendique donc pas un nettoyage parfait ni une adéquation de chaque passage au contexte du GPT.

**Reproductibilité :** la [relecture avec réseau bloqué](../../logs/08_rag_wikipedia/rag_02_relecture_locale.txt) laisse les 206 fichiers inchangés. Les empreintes des sources et les identifiants des passages sont vérifiés. Six vérifications automatisées sur des textes inventés couvrent les principaux garde-fous de préparation.

**Limites :** sélection non représentative ; rendu TextExtracts partiellement opaque ; découpage heuristique ; possibles listes aplaties ; doublons entre articles conservés. La révision est observée, pas certifiée comme celle du texte mis en cache. Les caractères ne sont pas les tokens du modèle. Aucun score de recherche ou de réponse n'est mesuré ici.

**Décision :** conserver cet export comme référence pour la leçon 03 (BM25), sans chercher à augmenter le nombre d'articles. La fenêtre BPE réelle sera contrôlée lors de l'assemblage du contexte.

## 03 — Recherche BM25

**Objectif :** retrouver des passages par recherche lexicale, avec un score explicable mot par mot, sans GPT ni entraînement.

| Réglage | Valeur |
|---|---|
| Données | `preparation_v1/passages.jsonl` : 28 377 passages, texte seul indexé |
| Normalisation | Minuscules, accents retirés ; ni racinisation ni suppression de mots vides |
| Score | BM25 écrit à la main, `k1 = 1,5`, `b = 0,75` (réglages usuels, non optimisés) |
| Trace | [Journal](../../logs/08_rag_wikipedia/rag_03_bm25.txt) |

**Résultats :** 65 716 mots distincts, longueur moyenne 55,6 mots, index construit en environ 2 s, requêtes en 30 à 65 ms. Huit vérifications sur textes inventés réussies, dont un score recalculé à la main.

**Cas lus (4 questions, pas un taux) :** l'article Chat est trouvé mais pas le passage sur l'habitat ; Photosynthèse n'est que 3e derrière Nébuleuse, car « absorbent », « gaz » et « elles » pèsent plus que « photosynthèse » ; Soleil est 2e, à 0,08 point de Pluton ; « sert » ramène un passage sur le léopard avant Arbre.

**Limites :** aucune annotation, donc aucune mesure de qualité ; formes interrogatives et mots de la question non filtrés ; pas de synonymes ; les scores ne se comparent pas entre questions.

**Décision :** ne pas ajuster les paramètres ni la liste de mots à partir de ces quatre cas. La leçon 04 fixera d'abord des questions annotées, puis comparera BM25 à un tirage aléatoire.

## 04 — Évaluer la recherche (développement)

**Objectif :** mesurer, sans GPT, si BM25 place un passage contenant la preuve parmi les premiers résultats.

| Réglage | Valeur |
|---|---|
| Questions | [118 questions](questions_wikipedia.json) : développement 73 répondables + 5 sans réponse (en trois lots : D01–D15, D21–D35, D36–D78) ; test 30 + 10 ; articles disjoints |
| Annotation | Article et phrases de preuve copiées du texte ; pour les questions sans réponse, mots entiers absents de la base |
| Recherche | BM25 de la leçon 03, `k1 = 1,5`, `b = 0,75`, aucun réglage essayé |
| Référence | Hasard, espérance exacte (sans simulation) |
| Test | **Non ouvert** ; réservé à la comparaison finale |
| Trace | [Journal](../../logs/08_rag_wikipedia/rag_04_evaluer_recherche.txt) |

**Résultats (73 questions de développement ; la première mesure sur 15 donnait 3/15, 5/15, 8/15) :**

| Rang k | Preuve annotée | Bon article | Réponse en clair | Hasard |
|---|---|---|---|---|
| 1 | 34/73 | 57/73 | 43/73 | 0,00 % |
| 3 | 47/73 | 66/73 | 60/73 | 0,01 % |
| 10 | 59/73 | 73/73 | 71/73 | 0,04 % |

Par lot, au rang 1 : 3/15 (D01–D15), 7/15 (D21–D35), 24/43 (D36–D78). Les derniers lots, écrits à partir d'une phrase avec un nombre ou un nom propre, sont plus faciles : le chiffre global est une référence pour comparer avant/après, pas un score absolu. Les questions sans réponse ont un meilleur score de 11,4 à 14,5 ; trois des 73 questions répondables sont sous 14,5.

**Interprétation :** le hasard est négligeable, le bon article est presque toujours retrouvé, mais pas la bonne phrase. L'annotation stricte est pessimiste (mer Rouge : trois passages citent Suez sans figurer dans les preuves) ; la recherche se trompe aussi réellement (Soleil : un passage sur le maïs en tête, attiré par « quelle » et « couleur »). Onze vérifications automatisées contrôlent les calculs et l'intégrité des questions.

**Limites :** 73 questions (une vaut 1,4 point) de difficulté inégale selon le lot ; preuves choisies à la main ; séparation des questions sans réponse faite sur un cas facile (sujets et mots absents) ; la question photosynthèse, vue en leçon 03, est au développement.

**Règle de décision :** une modification n'est retenue que si le test des signes la valide sur les 73 questions (6 gagnées pour 0 perdue, 8 pour 1, 10 pour 2, 12 pour 3). Plages à 95 % : rang 1 de 36 % à 58 %, rang 10 de 70 % à 88 %. Onze vérifications automatisées.

**Décision :** ne pas ouvrir le test. Tester une seule amélioration sur le développement, comparer avant/après, puis ouvrir le test une seule fois pour la comparaison finale.

### Essai 1 — retirer les mots interrogatifs (28 novembre 2026)

| Élément | Valeur |
|---|---|
| Modification | Liste fixe de 16 mots interrogatifs ([`tools/requete.py`](tools/requete.py)), écrite avant la mesure ; rien d'autre ne change |
| Mesure | 73 questions de développement, test des signes ([script](scripts/04c_essai_mots_interrogatifs.py), [journal](../../logs/08_rag_wikipedia/rag_04c_essai_mots_interrogatifs.txt)) |
| Résultat | **0 gagnée, 0 perdue** : rang 1 34/73, rang 3 47/73, rang 10 59/73, avant comme après |
| Effet constaté | Premier résultat modifié pour 4 questions, 10 premiers pour 22 ; aucune preuve ne change de rang |
| Conclusion | Hypothèse réfutée : ces mots ne sont pas la cause principale. Test fermé, non ouvert |

**Décision :** le filtre n'est pas retenu dans la chaîne (aucun gain démontré, il ne nuit pas non plus).

### Essai 2 — réordonner les 10 premiers par meilleure phrase (28 novembre 2026)

| Élément | Valeur |
|---|---|
| Modification | Les 10 premiers de BM25 sont reclassés selon le nombre de mots distincts de la question (plus de 2 lettres) présents dans leur meilleure phrase ; égalité : ordre BM25 ([`tools/reordonner.py`](tools/reordonner.py), règles écrites avant la mesure) |
| Mesure | 73 questions de développement, test des signes ([script](scripts/04d_essai_reordonner.py), [journal](../../logs/08_rag_wikipedia/rag_04d_essai_reordonner.txt)) |
| Résultat rang 1 | 34/73 → 32/73 : 3 gagnées (D30, D46, D74), 5 perdues (D42, D51, D66, D70, D78), p = 0,727 |
| Résultat rang 3 | 47/73 → 49/73 : 3 gagnées, 1 perdue, p = 0,625 |
| Rang 10 | inchangé (59/73) : ce sont les mêmes 10 passages |
| Conclusion | Écart non distinguable du hasard, et au rang 1 le total baisse. Hypothèse non démontrée, non retenue. Test fermé, non ouvert |

**Piste suivante :** fournir 2 ou 3 passages au GPT (rang 3 : 64 %), ou recherche par le sens (leçon 08).

### Essai 3 — écrire le titre devant chaque passage (28 novembre 2026)

| Élément | Valeur |
|---|---|
| Modification | Le texte indexé devient « titre. passage » ; passages, réglages BM25 et évaluation inchangés ; seul le titre, pas la section ([script](scripts/04e_essai_titre.py), [journal](../../logs/08_rag_wikipedia/rag_04e_essai_titre.txt)) |
| Résultat rang 1 | 34/73 → 40/73 (47 % → 55 %) : 7 gagnées (D41, D46, D50, D53, D58, D59, D61), 1 perdue (D25), **p = 0,070** |
| Résultat rang 3 | 47/73 → 55/73 (64 % → 75 %) : 8 gagnées, 0 perdue, p = 0,008 |
| Résultat rang 10 | 59/73 → 61/73 : 2 gagnées, 0 perdue, p = 0,5 |
| Conclusion | Au rang 1, critère fixé avant la mesure (8 gagnées pour 1 perdue) manqué de justesse : **non démontré**. Le rang 3 passe le seuil, mais ce n'était pas le critère choisi ; on ne le change pas après coup |

**Lecture :** le sens du gain est cohérent aux trois rangs et le coût est nul, mais le seuil du rang 1 n'est pas atteint. Pour trancher sans changer de règle, il faudrait de nouvelles questions (non vues) ou le test fermé à la comparaison finale. Le titre reste un candidat sérieux, non adopté officiellement.

**Confirmation sur 20 questions neuves (C01–C20)**, 20 articles jamais utilisés, tirés au hasard (graine 2026) et pris dans l'ordre du tirage ; décision fixée avant la mesure : test des signes au rang 1.

| Lot | Rang 1 avant → après | Gagnées / perdues | p |
|---|---|---|---|
| Développement (73) | 34 → 40 | 7 / 1 | 0,070 |
| Confirmation (20) | 14 → 15 | 1 / 0 (C17) | 1,0 |

Rang 3 : 18 → 18 (1 gagnée, 1 perdue). Rang 10 : 19 → 20.

**Conclusion : non démontré, et non réfuté.** Ce lot est trop facile (70 % au rang 1 sans titre) : seules 6 questions sont encore à gagner, donc même un effet réel ne pouvait presque pas atteindre le seuil (6 gagnées pour 0 perdue). Les questions de ce tirage portent presque toutes sur un fait chiffré ou un nom propre, et la question répète souvent déjà le sujet. Le titre n'apporte donc rien là où le sujet est dans la question. Il aide plutôt les questions qui ne nomment pas le sujet (D41, D46, D50…), plus rares dans ce lot.

**Décision (28 novembre 2026) :** le titre est **adopté comme réglage provisoire** : il ne coûte rien, le gain va dans le même sens aux trois rangs sur les deux lots, et aucun lot n'indique une perte. Il reste **à confirmer** par la comparaison finale sur le test fermé (ou un lot de questions qui ne nomment pas le sujet). Statut : adopté, non démontré.

### Essai 4 — ajouter la section après le titre (28 novembre 2026)

| Élément | Valeur |
|---|---|
| Modification | Texte indexé « titre. section. passage » au lieu de « titre. passage » ; rien d'autre ne change ([script](scripts/04f_essai_section.py), [journal](../../logs/08_rag_wikipedia/rag_04f_essai_section.txt)) |
| Décision fixée avant la mesure | Test des signes au rang 1 sur les 93 questions (73 de développement + 20 de confirmation), p < 0,05 |
| Rang 1 | 55/93 → 59/93 : 4 gagnées (D25, D30, D49, C04), 0 perdue, **p = 0,125** |
| Rang 3 | 73/93 → 69/93 : 0 gagnée, 4 perdues, p = 0,125 |
| Rang 10 | 81/93 → 81/93, inchangé |
| Conclusion | **Non démontré par la règle.** Le rang 1 monte de 4 questions sans en perdre, mais le rang 3 en perd 4 : la section déplace des passages |

**Décision de l'utilisateur (28 novembre 2026) :** la section est **adoptée quand même**, car elle ne coûte rien et ne fait perdre aucune question au rang 1. La règle des signes est volontairement stricte (peu de puissance sur 93 questions) ; on assume de s'en écarter ici. Statut : adopté par choix, non démontré, **à confirmer sur le test fermé** ; réserve : 4 questions perdues au rang 3, à surveiller (les leçons 05 et 06 fourniront 1 à 3 passages).

**Référence actuelle pour la suite :** BM25 sur « titre. section. passage » (rang 1 : 63 % sur 93 questions ; 59 % sur les 73 de développement). Ancienne référence, « titre. passage » : 59 % sur 93.

## 05 — Construire le contexte

| Élément | Valeur |
|---|---|
| Modèle et tokenizer | `livres_P4_theatre_meilleur.pt` (T_max = 256) et `bpe_4000.json`, sans génération ([script](scripts/05_construire_contexte.py), [outil](tools/contexte.py), [journal](../../logs/08_rag_wikipedia/rag_05_construire_contexte.txt)) |
| Budget | 24 tokens réservés à la réponse ; place pour la source : 142 à 166 tokens selon la question |
| Passages | Le premier passage fait 19 à 213 tokens ; il tient en entier pour 73 questions sur 93 ; 17 premiers passages contiennent un caractère inconnu du BPE (`<inc>`) |
| Mesure | 93 questions (développement + confirmation) : la phrase de preuve est-elle dans le contexte ? |
| Plafonds de la recherche | 59/93 au rang 1, 69/93 dans les 3 premiers |
| `debut` | 49/93 = 53 % |
| `phrases_1` (meilleures phrases du premier passage) | 51/93 = 55 % ; contre `debut` : 2 gagnées, 0 perdue, p = 0,5 |
| `phrases_3` (meilleures phrases des 3 premiers) | 56/93 = 60 % ; contre `phrases_1` : 7 gagnées, 2 perdues, p = 0,18 |

**Conclusion :** aucun écart n'atteint le seuil des signes ; la tendance va dans le sens attendu. Le contexte ne peut pas dépasser le plafond de la recherche (59/93 avec un passage, 69/93 avec trois), mais il perd aussi des preuves déjà retrouvées. On ne sait pas encore si le GPT lit la phrase une fois présente : leçon 06. Test fermé non ouvert.

### Diagnostic 05b — les 13 preuves perdues (28 novembre 2026)

[Script](scripts/05b_diagnostic_pertes.py) · [Journal](../../logs/08_rag_wikipedia/rag_05b_diagnostic_pertes.txt) · [Explication](fiches/05_construire_contexte.md)

La trace reproduit exactement les 93 contextes officiels de `phrases_3` et vérifie
leur budget ainsi que l'absence de tokens inconnus. Les annotations ne sont
consultées qu'après sélection pour expliquer les rejets. Recherche, stratégie,
tokenizer et consigne inchangés ; aucun entraînement ni génération.

| Rejet observé | Nombre de questions | Identifiants |
|---|---|---|
| Apostrophe typographique inconnue `’` | 7 | D12, D21, D22, D25, D69, D77, C19 |
| Tiret cadratin inconnu `—` | 1 | D73 |
| Transcription phonétique inconnue `ɔ`, `ʁ`, `ˈ` | 1 | D65 |
| Budget consommé par des phrases examinées avant la preuve | 4 | D13, D41, D47, C04 |

Aucune des 13 phrases utiles ne dépasse seule le budget selon le comptage actuel ;
aucun doublon textuel normalisé parmi les phrases retenues de ces contextes.
D12 cumule deux obstacles : apostrophe inconnue et seulement 21 tokens restants
pour un coût actuel de 45. Les 7 rejets liés aux apostrophes ne prédisent donc pas
7 gains après remplacement.

**Essais A et B, mesurés (28 novembre 2026)** : voir le [journal](../../logs/08_rag_wikipedia/rag_05c_essais_contexte.txt) et la [fiche 05, section 6](fiches/05_construire_contexte.md).

| Essai | Résultat sur 93 questions (référence 56) | Gagnées / perdues | p | Statut |
|---|---|---|---|---|
| A — apostrophe `’` → `'` | 62 | 6 / 0 | 0,031 | Retenu (démontré) ; appliqué dans la leçon 05 |
| B — à score égal, phrase courte d'abord | 57 | 1 / 0 | 1,000 | Retenu par la règle « gratuit », mais fragile |
| A + B | 63 | 8 / 1 (D61 perdue) | 0,039 | Seulement +1 par rapport à A seul |

B ne règle que D41 seul ; combiné à A, il récupère D12 mais fait perdre D61, dont la phrase de preuve est longue (55 tokens) : le tri favorise les phrases courtes, pas les phrases utiles. **Décision de l'utilisateur (28 novembre 2026) : A adopté, B écarté.** A est actif dans `05_construire_contexte.py` (nouvelle référence : debut 55, phrases_1 57, phrases_3 62 sur 93 ; journal `rag_05_construire_contexte.txt` régénéré). B reste codé et désactivé. Essais conçus d'après les 13 pertes de ces 93 questions : à confirmer sur le test fermé, toujours non ouvert. Options `apostrophes_simples` et `egalite_courte` de `tools/contexte.py` désactivées par défaut (la mesure d'origine 56/93 reste reproductible).

## 06 — Comparer les réponses (28 novembre 2026)

[Script](scripts/06_comparer_reponses.py) · [Journal](../../logs/08_rag_wikipedia/rag_06_comparer_reponses.txt) · [Fiche](fiches/06_comparer_reponses.md)

Même checkpoint (P4 + théâtre), génération gloutonne de 24 tokens, 88 questions comparables sur 93 (5 exclues : phrase de preuve absente ou trop longue pour le budget : D01, D14, D64, D65, D73). Critère et règles d'interprétation écrits dans le docstring avant la mesure.

| Situation | Réponse acceptée dans la suite | « ne sais pas » | Réponse dans la source |
|---|---|---|---|
| sans document | 0/88 | 57 | 0 |
| phrase de preuve (contexte idéal) | 0/88 | 14 | 88 |
| RAG (leçon 05, A actif) | 1/88 (D11) | 7 | 75 |

Aucun écart démontré (au mieux 1 gagnée, 0 perdue). **Résultat négatif net : même avec la phrase de preuve dans le contexte, le GPT ne reformule pas la réponse.** Le goulot est le modèle (petit, entraîné sur des livres, sans apprentissage de la consigne), pas la recherche. Corollaire : améliorer BM25 ou le contexte ne changera pas la réponse tant que le GPT ne sait pas lire une source. Le seul succès (D11) est probablement fortuit.

## 07a — Exemples d'apprentissage « source → question → réponse » (28 novembre 2026)

[Script](scripts/07a_fabriquer_exemples.py) · [Journal](../../logs/08_rag_wikipedia/rag_07a_fabriquer_exemples.txt) · [Fiche](fiches/07_apprendre_a_lire_une_source.md)

Fabriqués automatiquement (questions à trou), sans entraînement : 3 000 exemples d'apprentissage (20 % sans réponse) et 300 de validation, sur 73 articles non cités par les 138 questions. Fichiers dans `datasets/wikipedia_fr/pilote_200_v1/lecture_v1/` (ignoré par Git). Garde-fous vérifiés : 0 fuite de preuve, 0 article commun apprentissage/validation, 0 caractère inconnu. ≈ 0,59 M de tokens, dix fois moins que le théâtre. Entraînement non lancé ; plan : courbe de volume 500 / 1 500 / 3 000, puis PIAF si le résultat reste nul.

## 07b/07c — Fine-tuning et transfert (28 novembre 2026)

[Script 7b](scripts/07b_fine_tuning.py) · journaux `rag_07b_fine_tuning_n*.txt` et `rag_06_comparer_reponses_n*.txt` · [Fiche](fiches/07_apprendre_a_lire_une_source.md)

Départ P4 + théâtre (inchangé), batch 16, 3 époques, LR 1e-4 → 1e-5 ; seule variable : 500, 1 500 ou 3 000 exemples. Règles écrites avant dans les docstrings.

| Exemples | Réponse exacte (val.) | Perte livres (3,010 avant) | Sans document | Phrase de preuve | RAG |
|---|---|---|---|---|---|
| 500 | 17,3 % | +0,113 | 0/88 | 5/88 (p = 0,062) | 7/88 (p = 0,016) |
| 1 500 | 26,0 % | +0,161 (oubli) | 0/88 | 7/88 (p = 0,016) | 6/88 (p = 0,031) |
| 3 000 | 39,3 % | +0,206 (oubli) | 0/88 | 6/88 (p = 0,031) | 6/88 (p = 0,031) |

La tâche à trou progresse avec le volume, pas le transfert aux questions naturelles (plat à 5-7/88). « Sait lire » démontré à 1 500 et 3 000, mais faible (6-8 %), avec oubli notable des livres. Piste : vraies questions (PIAF) à volume égal.

### 07d/07e — PIAF contre à trous (N = 2 500)

| Jeu | Rép. exacte | Oubli livres | Phrase de preuve | RAG |
|---|---|---|---|---|
| à trous | 35,3 % | +0,186 | 7/88 | 8/88 |
| PIAF | 14,0 % | +0,350 | 10/88 | 6/88 |

Test des signes : p = 0,508 (preuve), 0,727 (RAG). Nature des exemples non démontrée comme facteur ; PIAF plus difficile et plus oublieux. Journaux : `rag_07b_fine_tuning_*n2500.txt`, `rag_07e_comparer_jeux.txt`.

### 07f — Cumul des deux jeux (2 500 + 2 500, mélangés)

Règles écrites avant la mesure (`07f_comparer_cumul.py`) : utile si >= 14/88, p < 0,05 contre chaque jeu seul, oubli < +0,35.

| Checkpoint | Phrase de preuve | RAG | Oubli des livres |
|---|---|---|---|
| à trous 2 500 | 7/88 | 8/88 | +0,186 |
| PIAF 2 500 | 10/88 | 6/88 | +0,350 |
| cumul 5 000 | 16/88 | 6/88 | +0,460 |

Contre à trous : p = 0,022 ; contre PIAF : p = 0,109 (non significatif). Oubli > +0,35. **Décision : cumul non démontré, et oubli le plus fort.** 16 réussites ~ somme 17, mais seulement 4 questions communes aux deux jeux seuls : 7 réussites sont nouvelles. Le cumul double aussi les pas d entrainement (variable confondue). Le RAG ne progresse pas. Journaux : `rag_07b_fine_tuning_mixte_n5000.txt`, `rag_07f_comparer_cumul.txt`.

**Correction de la formulation 07f (28 novembre) :** « non démontré » était trop sévère. La règle initiale (p < 0,05 contre chaque jeu, oubli < +0,35) a été jugée excessive par l utilisateur (priorité : savoir répondre ; l oubli est toléré). Règle révisée APRÈS la mesure, donc rétrospective (voir docstring de `07f`) : sous cette règle, le cumul (16/88, +6 sur PIAF, p = 0,022 contre à trous, 8 gagnées pour 2 perdues contre PIAF) est « utile », mais le doublement des pas reste une variable confondue.

### 07g — Contrôles du cumul (règles écrites avant la mesure)

| Essai | Pas | Phrase de preuve | RAG | Oubli des livres |
|---|---|---|---|---|
| cumul de référence | 939 | 16/88 | 6/88 | +0,460 |
| A pas égaux (1,5 époque) | 470 | 10/88 | 6/88 | +0,300 |
| B LR 3e-5 (3 époques) | 939 | 8/88 | 4/88 | +0,165 |

A : 10/88, soit le niveau de PIAF seul : **le gain du cumul vient surtout du nombre de pas, pas du mélange** (contre la référence : 1 gagnée, 7 perdues, p = 0,070). B : le gain disparaît (p = 0,008), l oubli baisse de +0,46 à +0,165 : un LR plus petit coûte la capacité de répondre. Conclusion : avec ce modèle, plus d entraînement (pas élevés, LR 1e-4) améliore la lecture, au prix de l oubli. Piste suivante, une variable : davantage de pas (ex. 6 époques) ou davantage d exemples.

### 07g/07h/07i — Relecture des réussites, plus de pas, plus d exemples

**Relecture du cumul (16 réussites, phrase de preuve), sorties complètes lues à la main :** 10 vraies lectures (bonne valeur en première ligne : C14, C15, D11, D23, D39, D40, D44, D47, D48, D74), 2 partielles (C05 « 1996 » pour « 7 août 1996 » ; D31 « 40 % de son territoire »), 4 accidentelles (D08, D21, D30, D62 : la réponse n apparaît qu après une mauvaise première ligne ou un refus). La mesure « mot entier dans 24 tokens » surestime donc d environ 4 sur 16. Le modèle recopie la valeur de la phrase puis déraille (« Concours », « Source : »).

Exemples à trous v2 : `07h_fabriquer_plus_exemples.py` (7 999 exemples, dossier `lecture_v2`, validation v1 recopiée, 1 exemple écarté pour phrase de preuve, 0 fuite d article).

Règles écrites avant la mesure (`07i_plus_de_pas_plus_d_exemples.py`) :

| Essai | Pas | Phrase de preuve | RAG | Oubli des livres | Rép. exacte (valid.) |
|---|---|---|---|---|---|
| cumul 5 000, 3 ép. (réf. C) | 939 | 16/88 | 6/88 | +0,460 | 25,8 % |
| C : même cumul, 6 ép. | 1 878 | 18/88 | 8/88 | +0,762 | 30,8 % |
| à trous v1 3 000 (réf. D) | 564 | 6/88 | 6/88 | +0,206 | 39,3 % |
| D : à trous v2 7 999, 1,128 ép. | 564 | 12/88 | 7/88 | +0,238 | 45,3 % |

C : 18/88, **ambigu** (5 gagnées, 3 perdues, p = 0,727) : le gain s aplatit, et l oubli explose (+0,76). D : **plus d exemples distincts aident à pas constants** (12 contre 6 ; 7 gagnées, 1 perdue, p = 0,070 ; règle >= 10 atteinte, mais p > 0,05) pour presque le même oubli. Conclusion provisoire : à budget de pas égal, la diversité des exemples vaut mieux que les répéter. Piste : cumuler plus d exemples à trous (v2) et PIAF avec ~940 pas.

### 07j — Conclusion : quel réglage garder (règle écrite avant la mesure)

| Réglage | Pas | Phrase de preuve | Oubli des livres |
|---|---|---|---|
| à trous v1, 3 000 | 564 | 6/88 | +0,206 |
| à trous v2, 7 999 | 564 | 12/88 | +0,238 |
| PIAF 2 500 | 471 | 10/88 | +0,350 |
| cumul 5 000, 3 ép. | 939 | 16/88 | +0,460 |
| cumul 5 000, 6 ép. | 1 878 | 18/88 | +0,762 |
| cumul v2 10 564, 1,424 ép. | 940 | 15/88 | +0,379 |

Essai cumul v2 contre cumul 5 000 : 15/88 contre 16/88 (4 gagnées, 5 perdues, p = 1,0) : **ambigu**, plus d exemples distincts n améliorent pas le cumul. Règle de choix (le plus de réussites, finalistes à <= 2 du meilleur, oubli seulement à égalité) : finalistes = cumul 5 000 à 3 et à 6 époques ; **gardé : cumul 5 000, 3 époques** (16/88, oubli +0,46 ; le 6 époques coûte +0,30 d oubli pour 2 réussites de plus, dans le bruit).

Lecture pratique (hors règle) : le cumul v2 (15/88, oubli +0,379, 38 % de réponse exacte) est à égalité statistique avec le cumul 5 000 et oublie moins ; l à trous v2 seul (12/88 en 564 pas, oubli +0,238) est le meilleur rapport capacité/oubli. Au-delà d environ 940 pas, ou de 5 000 exemples, aucun gain net : le plafond est celui du modèle (17,8 M de paramètres, T_max = 256), pas celui des données. Une relecture montre que ces chiffres surestiment d environ un quart.

## 08 — Recherche vectorielle (28 novembre 2026)

Vecteurs du GPT P4 + théâtre (moyenne des tokens, 384 dimensions, cosinus) contre BM25 sur 73 questions de développement (règles dans le docstring, écrites avant la mesure). BM25 reproduit 34/47/59 (rangs 1/3/10).

| Méthode | Rang 1 | Rang 3 | Rang 10 |
|---|---|---|---|
| statique | 7 | 13 | 21 |
| statique centrée | 7 | 14 | 22 |
| contextuelle | 2 | 7 | 11 |
| contextuelle centrée | 1 | 3 | 8 |

Contrôle : 200/200 passages se retrouvent eux-mêmes. Contre BM25 au rang 3 : 1 gagnée pour 34-45 perdues (p < 0,001) ; union 48/73. **Décision : les vecteurs du GPT ne servent pas à chercher ; BM25 est gardé.** Le test fermé reste fermé. Journal : `rag_08_recherche_vectorielle.txt`.

## 09 — Bilan : ouverture unique du test fermé

Règles dans le docstring de `09_bilan_rag.py`, écrites avant. BM25 sur 30 questions répondables : preuve @1 10, @3 14, @10 21. Première ligne : base sans document 0/30, base + RAG 0/30, ajusté sans document 0/30, **ajusté + RAG 2/30**, ajusté + phrase de preuve 5/27. Abstention sur 10 questions sans réponse : ajusté sans document 7/10, avec RAG 5/10. Test des signes ajusté sans doc → RAG : 2 gagnées, 0 perdue, p = 0,5. **Verdict : Wikipédia aide un peu, non démontré.** Développement 6/88 contre test 2/30 : cohérent. Le test est ouvert : aucun réglage à partir de lui. Journaux : `rag_09_bilan_rag.txt`, `rag_09_sorties_test.json`, `rag_09_ouverture_test.json`. Outil libre : `09b_questions_interactives.py`.

## 10 — Plafond avec modèles ouverts (Ollama, 28 novembre 2026)

Mêmes 88 questions et mêmes contextes que la leçon 06, règles écrites avant dans le docstring de `10_plafond_modeles_ouverts.py` ; température 0, 48 tokens, réflexion de Qwen désactivée, mesure « première ligne ».

| Situation | mini-GPT ajusté | llama3.2:3b | qwen3:8b |
|---|---|---|---|
| sans document | 0/88 | 14/88 | 28/88 |
| RAG | 6/88 | 66/88 | 72/88 |
| phrase de preuve | 16/88 | 74/88 | 84/88 |

La réponse est dans la source du RAG pour 75/88 questions. RAG contre mini-GPT : 60 et 66 gagnées, 0 perdue (p < 0,001). **Décision : le maillon faible était la capacité de lecture du modèle ; avec le même BM25, un modèle plus grand lit. Le plafond passe à la recherche (13 questions sans la bonne phrase).** Réserves : mesure par mot accepté stricte (« sud du Pérou » compté faux), modèles en Q4, pas de relecture à la main. Journal : `rag_10_plafond_modeles_ouverts.txt`.

## 11 — BM25 contre bge-m3 (29 novembre 2026)

Règles écrites avant dans le docstring de `11_bm25_contre_bge.py` ; 73 questions de développement (décision), 20 de confirmation (contrôle). Encodage de 28 377 passages (« titre. section. texte ») par `bge-m3` via Ollama : 1 254 s ; cache `embeddings_bge_m3.npy` (ignoré par Git).

| Méthode | Rang 1 | Rang 3 | Rang 10 |
|---|---|---|---|
| BM25 | 34 | 47 | 59 |
| bge | 44 | 60 | 70 |
| hybride (RRF, k = 60) | 42 | 59 | 64 |

bge contre BM25 au rang 3 : 16 gagnées, 3 perdues, p = 0,004 ; hybride 12 gagnées, 0 perdue. Confirmation : 18 / 19 / 19 sur 20 au rang 3. **Décision : bge remplace BM25 pour la recherche** (hybride non meilleur que bge). Non mesuré : l'effet sur la réponse finale. Coût : de l'ordre de deux semaines de GPU en extrapolation pour Wikipédia français entier. Journal : `rag_11_bm25_contre_bge.txt`.

## 10b — Lecture avec les passages choisis par bge (29 novembre 2026)

Règles écrites avant dans le docstring de `10b_rag_avec_bge.py`. Une seule variable change par rapport à la leçon 10 : la recherche (bge-m3 au lieu de BM25) ; mêmes 88 questions, même contexte « phrases_3 » (256 tokens), même prompt, température 0. Côté BM25, relecture des sorties de la leçon 10.

| Modèle | BM25 | bge | Gagnées / perdues | p |
|---|---|---|---|---|
| llama3.2:3b | 66/88 | 72/88 | 13 / 7 | 0,263 |
| qwen3:8b | 72/88 | 76/88 | 7 / 3 | 0,344 |

Réponse présente dans la source : 80/88 avec bge contre 75/88 avec BM25. **Verdict : NON DÉMONTRÉ** (sens favorable, gain de 4 à 6 questions, très inférieur aux 13 questions de gain de recherche de la leçon 11). Le test fermé n'est pas utilisé. Journaux : `rag_10b_rag_avec_bge.txt`, `rag_10b_sorties_*.json`.
