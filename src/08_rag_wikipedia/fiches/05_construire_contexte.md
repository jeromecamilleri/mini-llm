# Leçon 5 — Construire le contexte

## L'essentiel en 30 secondes

**Le GPT ne lit que 256 tokens à la fois.** Dans ces 256 tokens il faut loger la consigne, la source, la question **et** la place de sa réponse. Il reste environ **160 tokens pour la source**, soit à peine plus qu'un passage Wikipédia moyen (116 tokens). Trois passages ne tiennent jamais en entier.

La leçon mesure une seule chose : **la phrase de preuve est-elle encore dans le contexte** une fois qu'on a rempli cette place ? Résultat : 62 questions sur 93 (67 %) avec les 3 premiers passages et l'apostrophe corrigée, contre 56 sur 93 (60 %) avant correction et 55 sur 93 en gardant seulement le début du premier passage (49 avant correction). Aucune génération : le GPT est testé à la leçon 06.

[Script](../scripts/05_construire_contexte.py) · [Outil](../tools/contexte.py) · [Parcours](../README.md) · [Sortie complète](../../../logs/08_rag_wikipedia/rag_05_construire_contexte.txt)

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/05_construire_contexte.py
```

## 1. Le budget, avec notre exemple

### Pourquoi cette étape entre la recherche et la réponse ?

Le **contexte** est le texte fourni au GPT pour répondre : la consigne, la source
et la question. Trouver un bon passage ne suffit pas : il faut conserver sa partie
utile lorsqu'on le raccourcit pour le faire tenir.

Imaginons la question « Que fait le chat ? » et un long passage dont la dernière
phrase est « le chat dort . ». La recherche trouve le bon passage, mais garder
seulement son début peut supprimer précisément la réponse.

| Leçon | Question qu'on vérifie |
|---|---|
| 04 — recherche | Avons-nous trouvé le passage utile ? |
| 05 — contexte | Avons-nous conservé la phrase utile dans le texte envoyé au GPT ? |
| 06 — réponse | Le GPT sait-il répondre à partir de cette phrase ? |

**62/93 ne signifie pas 62 bonnes réponses du GPT.** Cela signifie que, pour
62 questions, le texte préparé contient la preuve. Le GPT n'a encore rien généré.
Séparer ces étapes permet de distinguer une erreur de recherche, une perte lors
de la sélection du texte et une erreur de réponse du modèle.

### Combien de place reste-t-il ?

Un **token** est un morceau de texte. Le budget est une soustraction :

| Poste | Tokens |
|---|---|
| Fenêtre du GPT (`T_max`) | 256 |
| Place réservée à la réponse | − 24 |
| Consigne + « Source : » + question + « Réponse : » | − environ 70 |
| **Place pour la source** | **142 à 166** |

Pour « le chat dort . », la source tient en quelques tokens. Un passage Wikipédia dépasse : le premier passage trouvé fait de 19 à 213 tokens et ne tient en entier que pour 73 questions sur 93.

On **refuse** (erreur) tout contexte qui dépasse, ou qui contient un caractère inconnu du BPE. Le BPE a appris sur des livres : **17 premiers passages sur 93 contiennent un caractère qu'il ne connaît pas** (`<inc>`). Ces phrases sont sautées plutôt que déformées.

## 2. Trois façons de remplir la place

Choisies avant la mesure, sans jamais lire la preuve annotée :

| Stratégie | Ce qu'on met |
|---|---|
| `debut` | Les premières phrases du premier passage, dans l'ordre du texte |
| `phrases_1` | Les phrases du premier passage qui partagent le plus de mots avec la question |
| `phrases_3` | Idem, mais parmi les phrases des 3 premiers passages |

## 3. Résultats (93 questions : développement + confirmation)

| | Avant correction (`’` inconnue) | **Retenu : apostrophe simple** |
|---|---|---|
| Plafond : preuve dans le premier passage | 59/93 = 63 % | 59/93 = 63 % |
| Plafond : preuve dans l'un des 3 premiers | 69/93 = 74 % | 69/93 = 74 % |
| `debut` | 49/93 = 53 % (43 % – 63 %) | 55/93 = 59 % (49 % – 69 %) |
| `phrases_1` | 51/93 = 55 % (45 % – 65 %) | 57/93 = 61 % (51 % – 71 %) |
| `phrases_3` | 56/93 = 60 % (50 % – 70 %) | **62/93 = 67 % (57 % – 75 %)** |

La colonne de droite est la version actuelle du script (apostrophe corrigée, voir section 6) ; la colonne de gauche est la mesure initiale de la leçon.

Test des signes (version actuelle) : `debut` → `phrases_1` : 2 gagnées, 0 perdue (p = 0,5) ; `phrases_1` → `phrases_3` : 7 gagnées, 2 perdues (p = 0,18). **Aucun écart entre stratégies n'atteint le seuil** de 0,05 : la tendance va dans le sens attendu, elle n'est pas démontrée.

## 4. Un contexte complet (question C06)

Le prompt fait 225 tokens, plus 24 de réponse : 249 sur 256. La phrase sur Pelé (« avoir gagné la Coupe du monde trois fois ») y figure, mais une phrase sur le football féminin la suit, hors sujet : elle a rempli la place restante.

## 5. Pourquoi perd-on 13 preuves pourtant retrouvées ?

Le [diagnostic 05b](../scripts/05b_diagnostic_pertes.py), exécuté le 28 novembre
2026 ([journal](../../../logs/08_rag_wikipedia/rag_05b_diagnostic_pertes.txt)),
reproduit exactement les 93 contextes de `phrases_3`, sans changer la stratégie.
Il examine ensuite les **69 − 56 = 13 pertes**. Les preuves annotées servent à
expliquer les rejets, jamais à sélectionner les phrases.

| Cause du rejet | Questions | Nombre |
|---|---|---|
| Apostrophe typographique `’` inconnue du BPE | D12, D21, D22, D25, D69, D77, C19 | 7 |
| Tiret cadratin `—` inconnu | D73 | 1 |
| Caractères de transcription phonétique `ɔ`, `ʁ`, `ˈ` inconnus | D65 | 1 |
| D'autres phrases ont déjà pris la place | D13, D41, D47, C04 | 4 |

**Ce n'est pas la même chose qu'une phrase trop longue.** Les 13 phrases utiles
tiennent chacune seules dans le budget, selon le comptage actuel. Pour les quatre
rejets par manque de place, c'est leur position dans le classement qui les pénalise :

| Question | Coût de la phrase utile, séparation comprise | Place restante lors de son examen |
|---|---|---|
| D13 — canal entre mer Rouge et Méditerranée | 101 tokens | 97 |
| D41 — femelle du cerf élaphe | 16 tokens | 11 |
| D47 — fréquence entendue par le hérisson | 87 tokens | 70 |
| C04 — étamines du pêcher | 30 tokens | 7 |

D13 et D47 passent après une phrase de même score située dans un passage mieux
classé. D41 et C04 partagent moins de mots avec la question que les phrases
retenues. Le score mesure donc une ressemblance lexicale, pas la présence de la réponse.

**Les causes peuvent se cumuler :** D12 est rejetée pour son apostrophe, mais
il ne reste aussi que 21 tokens pour une phrase coûtant 45 tokens dans le comptage
actuel. Remplacer l'apostrophe ne garantit donc pas de récupérer cette question.
Il n'y a **aucun doublon textuel normalisé parmi les phrases retenues de ces
13 contextes** ; cela n'exclut pas des phrases différentes disant presque la même chose.

**Premier essai proposé :** convertir seulement `’` en `'` dans les
textes candidats au contexte. Le BPE connaît déjà l'apostrophe simple ; il ne faut
ni le réentraîner ni changer la recherche. La mesure des preuves uniformise déjà
ces deux apostrophes. Sept rejets concernés ne signifient pas sept gains : les phrases
concurrentes peuvent elles aussi devenir admissibles. Le tiret et les caractères
phonétiques restent hors de cet essai pour ne changer qu'une variable. Résultat dans
la section suivante.

## 6. Deux essais indépendants : apostrophe (A) et phrase courte (B)

[Script](../scripts/05c_essais_contexte.py) · [Journal](../../../logs/08_rag_wikipedia/rag_05c_essais_contexte.txt). Même recherche, même consigne, même budget ; une seule variable par essai, chacune comparée à la référence `phrases_3` (56/93). Règles de décision écrites avant la mesure : **retenu** si p < 0,05 ; **retenu par choix** si 0 perdue et au moins 1 gagnée ; sinon écarté.

| Essai | Ce qui change | Preuves dans le contexte | Gagnées / perdues | p | Règle |
|---|---|---|---|---|---|
| Référence | rien | 56/93 = 60 % | | | |
| **A** | `’` remplacée par `'` dans le texte donné au GPT | **62/93 = 67 %** | 6 / 0 (D21, D22, D25, D69, D77, C19) | **0,031** | **Retenu (démontré)** |
| **B** | à score égal, la phrase la plus courte d'abord | 57/93 = 61 % | 1 / 0 (D41) | 1,000 | Retenu par choix, non démontré |
| A + B (mesuré parce que les deux sont retenus) | les deux | 63/93 = 68 % | 8 / 1 (D12, D41 en plus ; D61 perdue) | 0,039 | Combinaison au moins aussi bonne que A seul |

**Essai A : solide.** Six des sept cibles sont récupérées, aucune question perdue. D12 reste perdue : sa phrase coûte 45 tokens pour 21 restants.

**Essai B : fragile.** Il ne récupère que D41 (la phrase de 16 tokens). Il n'aide pas D13, D47 ni C04. Surtout, **avec A il fait perdre D61** : les phrases courtes passent d'abord et la phrase de preuve (55 tokens) n'a plus de place. Le mécanisme est un échange, pas un gain gratuit : il favorise les phrases courtes, qu'elles contiennent la réponse ou non. Sa contribution nette dans la combinaison est de +1 question (D12 et D41 gagnées, D61 perdue), dans le bruit de 93 questions.

**Limite essentielle :** les deux pistes viennent du diagnostic des 13 pertes, fait sur ces mêmes 93 questions. Ces gains sont mesurés « sur les données qui ont inspiré l'essai ». Seul le test fermé, ouvert une seule fois à la comparaison finale, pourra les confirmer. Ils mesurent aussi la présence de la preuve, pas la réponse du GPT (leçon 06).

**Décision (28 novembre 2026) : A adopté, B écarté.** A est désormais actif dans `05_construire_contexte.py`. B reste codé dans `tools/contexte.py`, désactivé : il passe la règle « gratuit » seul, mais pas en combinaison, et son gain ne vaut pas le risque de privilégier des phrases courtes hors sujet. La recherche et la mesure d'origine (56/93) restent reproductibles avec `apostrophes_simples=False`.

## 7. Ce qu'on en déduit

- **Le contexte ne peut jamais dépasser la recherche.** Avec un seul passage, au plus 59 questions sur 93 ont la preuve ; `phrases_1` en garde 57 une fois l'apostrophe corrigée (51 avant).
- **Donner 3 passages aide un peu** (62 contre 57) : on gagne des preuves du rang 2 et 3, mais sans dépasser le plafond de 69 ; il faut sacrifier des phrases pour que ça tienne.
- **Un caractère inconnu coûte cher :** remplacer `’` par `'` rend 6 preuves sans en perdre aucune (56 → 62). C'était la première cause de perte.
- **Il reste des pertes distinctes** : 24 questions sans preuve dans les trois passages retrouvés, puis 7 preuves perdues en construisant le contexte (place, tiret, phonétique). Améliorer la recherche n'est donc pas la seule piste.
- **Ce qu'on ne sait pas encore :** si le GPT sait lire la phrase une fois qu'elle est là (leçon 06), et si le gain de A tient sur le test fermé.

## Limites

- On mesure la présence de la preuve, pas la compréhension du GPT.
- Les phrases sont choisies par mots communs avec la question : un défaut lexical comme en BM25.
- Le test fermé n'a pas été ouvert ; les 93 questions ont servi aux réglages de la leçon 04.
