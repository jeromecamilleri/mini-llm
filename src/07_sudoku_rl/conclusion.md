# Conclusion de `07_sudoku_rl` : pourquoi on en reste là

**28 novembre 2026 — Bilan d'étape : arrêt des essais à ce stade, pas abandon définitif du sujet.**

[Documentation et état du parcours](../../README.md)

## L'essentiel en 30 secondes

Nous avons construit un agent qui apprend à mieux jouer au Sudoku **avec une aide qui refuse ses erreurs**. Nous n'avons pas obtenu un joueur capable de résoudre régulièrement une grille sans cette aide.

On en reste là parce que prolonger les réglages ne répondrait pas, à lui seul, à la question devenue centrale : **comment passer de bonnes propositions assistées à des décisions autonomes dont il faut assumer les conséquences ?**

L'objectif de résolution n'est pas atteint. L'objectif pédagogique, lui, a produit un résultat important : comprendre pourquoi une amélioration mesurée ne démontre pas toujours la compétence que l'on recherchait.

## Ce que nous avons construit et mesuré

Le chapitre comprend un environnement de jeu, un réseau à convolutions qui attribue des probabilités aux coups, un entraînement par récompenses, des diagnostics et deux évaluations distinctes.

Un **masque d'actions** interdit les coups contraires aux règles locales : case remplie, chiffre déjà présent dans la ligne, la colonne ou le bloc. Le réseau n'apprend donc pas ces règles : elles lui sont imposées par le code.

### Avec oracle : un apprentissage réel, dans un jeu assisté

L'**oracle** connaît la solution. Il accepte un bon chiffre, mais refuse un mauvais chiffre sans changer la grille. C'est comme un exercice où le professeur efface immédiatement chaque erreur et laisse l'élève essayer de nouveau.

Sur l'évaluation A de référence, sur CPU :

| Agent | Nombre moyen de coups par grille |
|---|---|
| Hasard plat : une action légale tirée uniformément | 91,4 |
| Hasard factorisé : une case uniforme, puis un chiffre légal uniforme | 82,8 |
| Réseau entraîné, quatre graines d'entraînement | 80,1 ± 1,0 |
| MRV : choisir une case ayant le moins de chiffres légaux, puis tirer un chiffre | 56,1 |

Le réseau améliore bien ses résultats par rapport à son départ au hasard plat. Mais une autre manière de tirer au hasard obtient déjà une grande partie de ce gain **sans apprentissage**. MRV est une référence algorithmique externe, jamais une cible enseignée au réseau.

### Sans oracle : la résolution autonome n'est pas acquise

Dans l'évaluation B, tout chiffre localement légal est inscrit. Un mauvais choix peut conduire plus tard à une case sans aucun chiffre possible : la partie échoue. Aucun retour arrière n'est fourni.

Les quatre checkpoints de référence obtiennent :

- **1 succès sur 8 192 parties** avec tirage des actions ;
- **0 succès sur 2 048 parties** en choisissant toujours le coup le plus probable.

Ces parties réutilisent les mêmes **512 grilles réservées à l'évaluation**, avec plusieurs réseaux et tirages ; ce ne sont pas 8 192 grilles différentes. Les résultats de A et B ne sont pas agrégés.

Les réseaux placent davantage de cases correctes que le hasard avant l'échec. Cela laisse place à des compétences partielles, mais ne constitue pas une résolution fiable.

## Pourquoi ne pas simplement entraîner plus longtemps ?

**Les essais ont déjà exploré cette direction.** Augmenter la durée, changer la taille des lots ou faire décroître le taux d'apprentissage a donné des gains limités ou non confirmés sur l'évaluation. Certains essais historiques avec les refus visibles ont même divergé. Cela ne prouve pas qu'aucun meilleur réglage n'existe ; cela réduit l'intérêt de continuer à les chercher sans nouvelle hypothèse.

**Le changement d'environnement est plus profond qu'un réglage.** Dans A, le réseau ne joue jamais sur une grille où l'oracle a accepté un chiffre faux. Dans B, il rencontre rapidement les conséquences de ses propres erreurs. Plus d'entraînement dans A ne garantit pas de le préparer à ces situations.

**L'objectif appris ne récompense pas explicitement l'anticipation lointaine dans la référence retenue.** Avec `gamma = 0`, chaque action est jugée sur sa récompense immédiate. Cela n'interdit pas d'apprendre des choix utiles, mais ne suffit pas à établir une capacité de planification.

**La répétition d'un mauvais coup n'est pas toujours une panne d'apprentissage.** Si l'oracle refuse le coup sans changer la grille, un réseau qui choisit toujours son action la plus probable revoit exactement la même situation et recommence. Ce comportement découle aussi du contrat du jeu.

Pour un laboratoire pédagogique, le bon critère n'est donc pas « continuer jusqu'à gagner », mais **« la prochaine expérience nous apprendrait-elle quelque chose de suffisamment nouveau ? »** À ce stade, on choisit de conserver ce résultat plutôt que de multiplier les entraînements pour obtenir un meilleur chiffre.

## Ce que cet arrêt signifie — et ne signifie pas

**On arrête les essais à ce stade ; on conserve le code, les checkpoints disponibles, les mesures et les explications.** On ne présente pas l'agent comme un solveur autonome.

Ce n'est pas une preuve que les réseaux neuronaux ou l'apprentissage par renforcement sont incapables de résoudre le Sudoku. Les résultats portent sur les configurations et environnements expérimentés, pas sur toutes les méthodes possibles.

La [variante D](specifications/variante_D.md) est implémentée mais non entraînée. Elle reste une possibilité de reprise pour isoler l'effet de la distribution des actions, **pas un entraînement engagé ni une promesse de résolution**. Les feuilles de route antérieures restent des pistes de reprise, pas des étapes obligatoires.

Une reprise devrait annoncer une question précise, une variable principale, un budget et un critère d'arrêt, en respectant le [guide de décision](regles_et_decisions.md). Elle ne doit pas réintroduire implicitement des labels experts ou une mémoire des refus.

## Ce qu'on en déduit pour la suite

Le passage du mini-GPT au Sudoku nous a appris à distinguer **apprendre un signal**, **réussir dans un environnement** et **transférer une compétence ailleurs**. Il a aussi montré pourquoi les références sans apprentissage et les évaluations indépendantes font partie de l'expérience, pas seulement de sa présentation.

**Suite retenue pour le plan du parcours, le 28 novembre 2026 : [`08_rag_wikipedia`](../08_rag_wikipedia/README.md).** La question devient : « Wikipédia peut-elle rendre notre mini-GPT plus utile sans augmenter sa taille ? » Le plan sépare la capacité à retrouver un passage de celle à l'utiliser pour répondre. Il reprend ainsi la leçon du Sudoku : une aide disponible n'est pas une compétence démontrée. Aucun import ni entraînement n'est lancé.

Avant ce choix, trois autres constructions avaient été proposées ; elles restent des alternatives historiques, pas des étapes du parcours engagé :

| Proposition | Ce qu'on découvrirait |
|---|---|
| **Un petit billard qui apprend sa physique** | Apprendre à prévoir une trajectoire, puis chercher un tir dans ce modèle appris avant de le jouer réellement : prévision et planification. |
| **Une créature numérique qui pousse cellule par cellule** | Apprendre une règle locale commune pour former un dessin, puis étudier sa stabilité et sa réparation après un dommage. |
| **Une machine qui dessine en retirant du bruit** | Construire un petit modèle de diffusion : apprendre à retirer du bruit pour générer des images simples, autrement qu'en ajoutant des tokens. |

Le billard avait été la première piste proposée, mais il n'a pas été retenu pour la suite actuelle, qui revient aux LLM et à la recherche documentaire.

## Pour retrouver les preuves et les leçons

- [Parcours et fonctionnement du chapitre](README.md).
- [Journal chronologique des expériences](suivi_experiences.md), avec réglages, graines, prédictions et limites.
- [Résultats détaillés avec oracle](../../logs/07_sudoku_rl/sudoku_reference_A_sortie.txt) et [sans oracle](../../logs/07_sudoku_rl/sudoku_reference_B_sortie.txt).
