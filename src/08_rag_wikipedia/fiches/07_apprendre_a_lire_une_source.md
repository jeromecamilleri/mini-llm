# Leçon 7 — Apprendre au GPT à lire une source

## L'essentiel en 30 secondes

La leçon 06 a montré que le GPT ne répond pas, même avec la bonne phrase sous les yeux (0/88). On va donc lui **apprendre le format** « source → question → réponse » : c'est un **fine-tuning**. Trois étapes : 7a fabriquer les exemples, 7b fine-tuner (500, 1 500 puis 3 000 exemples), 7c refaire la mesure de la leçon 06. Résultat : le GPT **apprend la tâche d'entraînement** (réponse exacte 0 % → 39 %) et la phrase de preuve passe de **0/88 à 6-7/88** avec un seul jeu ; **16/88 avec le réglage retenu** (cumul de 2 500 exemples à trous et 2 500 PIAF, 3 époques), au prix d'un oubli des livres de +0,46. Une relecture montre que ces chiffres surestiment d'environ un quart ; le modèle recopie la bonne valeur, puis déraille.

[Script 7a](../scripts/07a_fabriquer_exemples.py) · [Script 7b](../scripts/07b_fine_tuning.py) · [Outil](../tools/exemples_lecture.py) · [Sortie](../../../logs/08_rag_wikipedia/rag_07a_fabriquer_exemples.txt) · [Parcours](../README.md)

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/07a_fabriquer_exemples.py
```

## 1. Qu'est-ce que le fine-tuning ?

**Le fine-tuning (« ajustement fin »)** reprend un modèle déjà entraîné et poursuit son entraînement sur un petit jeu d'exemples d'une tâche précise.

| | Préentraînement (leçon 04, chapitre 06) | Fine-tuning (cette leçon) |
|---|---|---|
| Départ | poids au hasard | poids de P4 + théâtre |
| Données | 71 M de tokens de livres | ≈ 0,6 M de tokens d'exemples |
| Pas d'apprentissage | 6e-4 → 6e-5 | beaucoup plus petit (à fixer avant la mesure) |
| Mécanisme | même perte, même rétropropagation, même optimiseur | idem |

Analogie : un lecteur qui a lu beaucoup de romans (préentraînement) à qui l'on apprend en une après-midi à remplir un formulaire (fine-tuning). Il garde ce qu'il sait ; on lui montre un format. Rien de nouveau dans le code : seuls changent le point de départ, les données et le pas.

**Risque : l'oubli.** Un pas trop grand efface le préentraînement. On le surveillera en mesurant aussi la perte sur les livres, comme pour le théâtre.

## 2. Un exemple

Fil rouge : « le chat dort dans la cuisine. » On masque un groupe de mots (nombre ou nom propre) ; la source contient la phrase entière et une ou deux phrases voisines ; la réponse est le groupe masqué.

```
Source : Il est originaire de l'Arctique et des zones subarctiques environnantes. ...
Question : Complète la phrase : « Il est originaire de l'___ et des zones ... »
Réponse : Arctique
```

20 % des exemples sont « sans réponse » : la source vient d'un autre article et la réponse est « Je ne sais pas. ». Sinon le GPT apprendrait à toujours inventer.

## 3. Ce qui a été fabriqué (graine 0)

| | Apprentissage | Validation |
|---|---|---|
| Exemples | 3 000 (807 nombres, 1 593 noms propres, 600 sans réponse) | 300 |
| Articles | 68 | 5 (distincts de l'apprentissage) |
| Tokens | ≈ 0,59 M (le théâtre : 4,7 M) | |

**Garde-fous mesurés :** 123 articles cités par une question annotée sont exclus (test fermé compris) ; 0 phrase de preuve dans les exemples ; 0 article commun entre apprentissage et validation ; aucun caractère inconnu du BPE ; prompt + réponse ≤ 256 tokens. Rejets : 196 pour caractère inconnu, 936 pour manque de place.

Les 500, 1 500 puis 3 000 premiers exemples du fichier forment les trois tailles de la courbe de volume.

## 4. Limites connues avant d'entraîner

- **Questions artificielles :** « Complète la phrase » n'est pas « Quelle sorte d'étoile est notre Soleil ? ». Le transfert vers les questions de la leçon 06 est incertain ; si le résultat reste nul, essai suivant avec de vraies questions (PIAF, 3 835 questions ; licence à vérifier).
- **Peu de variété :** 68 articles et 5 en validation ; les thèmes de validation sont peu nombreux.
- **« nom_propre » inclut aussi des chiffres romains** (XVIIe) : étiquette approximative.
- **Volume :** 0,59 M de tokens, dix fois moins que le théâtre ; on ne sait pas si c'est assez, d'où la courbe 500 / 1 500 / 3 000.

## 5. Fine-tuning (7b) : le GPT apprend-il la tâche ?

Même départ (P4 + théâtre, inchangé : SHA identique), mêmes réglages (batch 16, 3 époques, LR 1e-4 → 1e-5), seul le nombre d'exemples change. Journaux : `rag_07b_fine_tuning_n{500,1500,3000}.txt`. Durée : 0,3 à 1,4 minute chacun sur la GTX 1070.

| Exemples | Perte réponse (validation) | Réponse exacte (validation) | dont sans réponse | Perte livres (avant : 3,010) |
|---|---|---|---|---|
| 0 (départ) | 3,196 | 0 % | | |
| 500 | 1,196 | 17,3 % | 36/60 | 3,123 (+0,113) |
| 1 500 | 1,014 | 26,0 % | 39/60 | 3,170 (+0,161) |
| 3 000 | 0,809 | 39,3 % | 48/60 | 3,215 (+0,206) |

- **La courbe monte encore à 3 000** : le volume n'est pas saturé.
- **Règle « tâche apprise » (> 50 %) : non** pour les trois tailles.
- **Oubli :** le seuil de +0,15 sur les livres est dépassé à 1 500 et 3 000. Le fine-tuning coûte une partie du préentraînement.
- **Écart apprentissage/validation :** la perte d'apprentissage descend à 0,29 alors que la validation s'arrête à 0,81 : début de mémorisation.

## 6. Transfert aux questions naturelles (7c)

On refait la leçon 06 (88 questions, glouton, 24 tokens) avec chaque checkpoint. Journaux : `rag_06_comparer_reponses_n{500,1500,3000}.txt`.

| Exemples | Sans document | Phrase de preuve | RAG | sans doc. → preuve | sans doc. → RAG |
|---|---|---|---|---|---|
| 0 (leçon 06) | 0/88 | 0/88 | 1/88 | 0 / 0 | 1 / 0 |
| 500 | 0/88 | 5/88 | 7/88 | 5 / 0, p = 0,062 | 7 / 0, p = 0,016 |
| 1 500 | 0/88 | 7/88 | 6/88 | 7 / 0, p = 0,016 | 6 / 0, p = 0,031 |
| 3 000 | 0/88 | 6/88 | 6/88 | 6 / 0, p = 0,031 | 6 / 0, p = 0,031 |

**Règles écrites avant :** « le GPT sait lire » si phrase de preuve > sans document avec p < 0,05 ; échec si la phrase de preuve reste sous 5/88.
- **Verdict :** « sait lire » pour 1 500 et 3 000 (p = 0,016 et 0,031), pas à 500 (p = 0,062). Aucun échec au sens de la règle (5 à 7 sur 88).
- **Mais le gain est faible :** 6 à 8 % des questions. Il reste 80 questions sur 88 sans réponse.
- **Le transfert ne suit pas le volume.** La tâche d'entraînement progresse (17 → 39 %), pas les questions naturelles (5, 7, 6). Les exemples à trou n'enseignent qu'en partie la lecture de vraies questions.
- **RAG ≈ phrase de preuve** (écarts non démontrés, p = 0,6 à 1) : une fois le GPT capable de lire un peu, le contexte de la leçon 05 vaut la phrase idéale sur ces questions.
- **Le « Je ne sais pas » augmente sans document** (57 → 68 à 75) : le GPT a appris à refuser sans source.

## 7. Ce qu'on en déduit

- Le fine-tuning **fonctionne mécaniquement** (le GPT suit le format) mais le **transfert est mince** : 0 → 6-7 réponses sur 88.
- **Le volume seul ne suffit pas** : la courbe des questions naturelles est plate pendant que celle de la tâche à trou monte. C'est le signal que la **nature des exemples** limite, pas leur nombre.
- Avec 1 500 exemples et plus, **l'oubli des livres dépasse le seuil** : ce coût compte si on veut un GPT généraliste.
- **Ce que ça ne prouve pas :** on n'a pas vérifié si les 6-7 réussites sont de vraies lectures ou des recopies fortuites ; le 0/88 sans document borne le hasard mais ne l'exclut pas.

## 8. Essai PIAF (7d, 7e) : vraies questions à volume égal (2 500)

PIAF (3 835 questions, licence MIT d'après sa fiche Hugging Face) donne 2 565 exemples utilisables ; les deux jeux sont donc comparés à 2 500 exemples (règles écrites avant la mesure dans `07e_comparer_jeux.py`).

| Jeu | Réponse exacte (validation) | Oubli des livres | Phrase de preuve | RAG |
|---|---|---|---|---|
| à trous | 35,3 % | +0,186 | 7/88 | 8/88 |
| PIAF | 14,0 % | +0,350 | 10/88 | 6/88 |

Phrase de preuve : 6 questions gagnées, 3 perdues, p = 0,508 (RAG : p = 0,727). **Décision : la nature des exemples n'est pas démontrée comme facteur** (88 questions ne détectent qu'un gros écart). PIAF est plus difficile (14 % contre 35 % : ces deux pourcentages portent sur des validations différentes, 240 questions avec réponse + 60 sans, et ne se comparent pas ; seule la mesure sur les 88 questions communes compare) et fait plus oublier les livres. Les deux jeux restent loin de lire correctement : les sorties répètent des motifs (« Sitka », « C'est la mer »), le goulot reste la taille du modèle.

## 9. Cumuler, contrôler, relire (7f à 7j)

Chaque essai change une variable ; règles de décision écrites avant la mesure dans le docstring du script.

| Réglage | Pas | Phrase de preuve | RAG | Oubli des livres |
|---|---|---|---|---|
| à trous v1, 3 000 | 564 | 6/88 | 6/88 | +0,206 |
| à trous v2, 7 999 (plus d'exemples distincts) | 564 | 12/88 | 7/88 | +0,238 |
| PIAF, 2 500 | 471 | 10/88 | 6/88 | +0,350 |
| **cumul 2 500 + 2 500, 3 ép. (retenu)** | 939 | **16/88** | 6/88 | +0,460 |
| cumul, mêmes exemples, 1,5 ép. (contrôle à pas égaux) | 470 | 10/88 | 6/88 | +0,300 |
| cumul, LR 3e-5 (contre l'oubli) | 939 | 8/88 | 4/88 | +0,165 |
| cumul, 6 ép. | 1 878 | 18/88 | 8/88 | +0,762 |
| cumul v2, 10 564 exemples, 1,42 ép. | 940 | 15/88 | 6/88 | +0,379 |

- **Le cumul additionne presque** (16 ≈ 7 + 10) : seules 4 questions sont communes aux deux jeux seuls.
- **Mais le contrôle à pas égaux** (7g) retombe à 10/88 : le gain vient surtout du **nombre de pas**, pas du mélange.
- **Un LR plus petit** réduit l'oubli, mais fait disparaître le gain : on a choisi de tolérer l'oubli, la capacité de répondre prime.
- **Plus de pas** (6 ép.) : 18/88, dans le bruit, pour un oubli de +0,76 : plateau. **Plus d'exemples distincts** à pas constants aident seuls (6 → 12), pas dans le cumul (15 contre 16).
- **Règle initiale et règle révisée :** la règle du cumul (p < 0,05 contre chaque jeu, oubli < +0,35) a été jugée trop sévère par le lecteur et révisée après la mesure ; elle est donc rétrospective (docstring de `07f`).
- **Relecture des 16 réussites du cumul :** 10 vraies lectures, 2 partielles, 4 accidentelles.
- **Réglage retenu :** cumul 5 000, 3 ép., LR 1e-4 (`models/checkpoints/lecture_mixte_n5000.pt`). Alternative à meilleur rapport capacité/oubli : à trous v2 seul (12/88, +0,238).

## 10. Ce qu'on retient

Le fine-tuning apprend au GPT à recopier la bonne valeur d'une source, ce qu'il ne faisait jamais (0/88), mais il déraille ensuite et le plafond (16-18/88) dépend du modèle (17,8 M de paramètres, T_max = 256), pas des données. Le test fermé n'a pas été ouvert.
