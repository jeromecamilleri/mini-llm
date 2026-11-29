# Spécification — Variante D (politique plate corrigée par −log k_c)

> **Auteur : Claude Sonnet 5.5 (`claude-sonnet-5.5`)**, via GitHub Copilot CLI, le 14 novembre 2026.
> Origine : guide `src/07_sudoku_rl/regles_et_decisions.md` (§5, §8 Phase 2) et contre-expertise `src/07_sudoku_rl/audits/2026-11-13_contre_expertise_sonnet.md` (§4).
> **Statut au 28 novembre 2026 : code et vérifications réalisés ; entraînement non lancé.** Cette expérience reste une possibilité de reprise, pas une prochaine étape engagée. Voir la [conclusion](../conclusion.md) ; tout entraînement nécessite un accord préalable.

## 1. Question et variable modifiée

**Question.** Le gain du réseau plat entraîné (hasard 91,4 → 80,1 coups) vient-il, en partie, de la correction d'un biais de la politique plate : elle visite les cases en proportion de leur nombre de chiffres légaux `k_c`, donc privilégie les cases les moins contraintes ?

**Seule variable modifiée.** La distribution initiale des cases, par un terme `−log k_c` ajouté aux scores. Tout le reste est identique à la référence A (plate).

## 2. Définition

`k_c` = nombre de chiffres légaux de la case `c`, calculé depuis le masque courant (règles seules : jamais la solution, aucun candidat de solveur, aucun label).

Pour une action légale `(c, d)` : `score'(c, d) = score(c, d) − log k_c`, puis masque et softmax comme avant (`reseau.py`, `ReseauSudoku.forward`, option `correction_k`).

| | Plate (A) | D |
|---|---|---|
| Avec scores nuls : p(case c) | k_c / Σ k | 1 / (nombre de cases jouables) |
| Avec scores nuls : p(chiffre ∣ c) | 1 / k_c | 1 / k_c |
| Paramètres | 301 898 | 301 898 (aucun ajouté) |

Le terme est **permanent** et dépend de l'état (il n'est pas une initialisation de poids) : c'est une variante de politique, documentée comme telle (guide §5).

**Ce que D n'est pas** : pas de label, pas de cible MRV (D ne force aucune case ; il neutralise seulement le biais en `k_c`), pas de mémoire des refus, pas de nouvelle tête, pas de changement de récompense, d'algorithme ou d'environnement.

## 3. Validation mathématique (faite, avant tout entraînement)

`scripts/06g_tests_variante_D.py`, 8 tests, tous validés, sur les 512 grilles de test :
- aucun paramètre ajouté (le drapeau est un tampon sauvegardé dans le checkpoint) ;
- plate au départ : `p(c) = k_c / Σk`, `p(d ∣ c) = 1 / k_c` ; D au départ : `p(c)` uniforme sur les cases jouables, `p(d ∣ c) = 1 / k_c` ;
- probabilité nulle hors masque, somme 1, aucun NaN, y compris masque entièrement faux ;
- probabilité d'un premier coup correct : plate 0,2925, D 0,3321 (valeurs de la contre-expertise) ;
- le gradient passe ; la variante survit à la sauvegarde ; un ancien checkpoint se charge comme plate ;
- **D non entraîné joue comme le hasard factorisé : 82,79 contre 82,83 coups** (plate non entraînée : 91,37). Le biais initial isolé vaut 8,6 coups.

**Non-régression** : les logits et valeurs des 4 checkpoints de référence sont strictement identiques avant et après la modification de `reseau.py`. Le défaut (`correction_k` faux) ne change rien.

## 4. Protocole d'entraînement (à lancer sur autorisation)

Identique à la référence (essai 10) : grilles complètes (`--vides 0`), horizon 150, lot 64, `lr` 3e-3, `GAMMA` 0, 500 itérations, Adam, mini-pool, sans refus, sans bonus d'entropie. Seul ajout : `--correction-k`.

```
.venv/bin/python src/07_sudoku_rl/scripts/06_reinforce.py --iterations 500 --vides 0 --horizon 150 --lot 64 --lr 3e-3 --gamma 0 --appareil cuda --graine <0..3> --correction-k --nom sudoku_varianteD_g<0..3>
```

- **Graines appariées avec la référence (vérifié dans le code le 14 novembre 2026)** :
  - Les **grilles** viennent de `np.random.default_rng(graine)` (`06_reinforce.py`, fonction `tirer`), appelée exactement une fois par itération quel que soit le jeu du réseau : 256 grilles de test d'entraînement, puis 64 par itération. Empreintes mesurées identiques entre deux calculs et différentes entre graines 0 à 3. Aucun modèle ne touche ce générateur : **les grilles sont identiques entre A et D à graine égale**.
  - Les **poids initiaux** viennent de `torch.manual_seed(graine)` suivi de la création du réseau : poids strictement identiques entre plate et D pour les graines 0 à 3 (le tampon `correction_k` ne consomme aucun tirage).
  - Les **actions** (`torch.multinomial`, `generateur=None` dans `reinforce.py:jouer_lot`) et la permutation des paquets (`torch.randperm`, `pas_reinforce`) utilisent le **générateur global de PyTorch** (celui du GPU), distinct du générateur NumPy des grilles. Les deux se partagent le même flux ; sa consommation dépend de la longueur des parties.
  - **Limite** : l'appariement fixe les grilles et les poids de départ, **pas les trajectoires**. D et la plate jouent des coups différents dès la première itération, et même deux entraînements identiques de la plate ont divergé dès l'itération 6 (ancien essai 10 contre `sudoku_reference_g0`, non-déterminisme du GPU). L'appariement réduit donc la variance sans l'éliminer.
  - **Séparation des générateurs : non recommandée maintenant.** Les grilles sont déjà isolées. Séparer les flux des actions et des permutations changerait les nombres tirés de tous les entraînements, donc la référence ne serait plus reproductible avec le même code. À reconsidérer pour une expérience future, avec une nouvelle référence.
- Coût estimé (non mesuré pour D) : ≈ 6 min par graine seule sur le GPU, ≈ 25 à 30 min pour quatre en parallèle.
- Suivi de l'entropie dans le CSV (voir §4 bis).
- Évaluation après entraînement, sans réentraîner, avec des **fichiers de sortie distincts** pour ne pas écraser ceux de la référence (les scripts écrivent par défaut `logs/07_sudoku_rl/sudoku_reference_A_par_grille.csv` et `logs/07_sudoku_rl/sudoku_reference_B_par_grille.csv`) :
  - A : `06f_references_A.py sudoku_varianteD_g0 … g3 --csv logs/07_sudoku_rl/sudoku_varianteD_A_par_grille.csv`, sortie dans `logs/07_sudoku_rl/sudoku_varianteD_A_sortie.txt` ;
  - B : `07_evaluation_B.py sudoku_varianteD_g0 … g3 --csv logs/07_sudoku_rl/sudoku_varianteD_B_par_grille.csv`, sortie dans `logs/07_sudoku_rl/sudoku_varianteD_B_sortie.txt`.
  Mêmes 512 grilles, mêmes graines de tirage (0 à 3) que pour la référence. A et B ne sont jamais agrégés.

## 4 bis. Entropie : définition et alerte

**Formule exacte** (`reinforce.py:pas_reinforce`) : pour chaque décision jouée, `H = −Σ_a p(a) · max(ln p(a), −30)`, avec `p = softmax` des 729 scores après masque (les actions interdites ont `p = 0` et ne contribuent pas). Le nombre loggé dans le CSV est la **moyenne de H sur toutes les décisions actives de l'itération** (toutes parties et tous tours confondus), calculée avec les poids qui ont servi à jouer, avant le pas d'Adam.

- **Unité** : nats (logarithme népérien). `exp(H)` = nombre d'actions équiprobables équivalent.
- **Intervalle** : pour une décision, `0 ≤ H ≤ ln(nombre d'actions légales)` ; au plus `ln 729 = 6,59`, en pratique ≤ 5,4 (maximum observé de `ln(actions légales)`). Pour la moyenne loggée : entre 0 et ≈ 3,9 au départ.
- **Dépend de la politique et de la partie** : les décisions à une seule action légale ont `H = 0` ; la moyenne n'est donc pas comparable à `ln k` d'une case.
- **Valeurs de départ mesurées (réseau non entraîné, lot de 64, graine 0)** : plate **3,94** (CSV de la référence : 3,93) ; **D : 3,85**. La baisse de D vient de parties plus courtes (82,2 coups contre 91,0), donc d'une moyenne différente, pas d'une politique plus ou moins hésitante. **On ne compare pas les niveaux d'entropie de A et de D comme une mesure d'apprentissage** ; on regarde la trajectoire de chaque bras.
- **Seuil 0,3** : **repère empirique, non théorique**, fixé après les essais 14 et 15 : `exp(0,3) ≈ 1,35`, soit une politique presque déterministe. Les références restent à une entropie glissante de 0,94 à 1,05 (essai 11, lot 256 : 0,77) ; les essais qui ont divergé passent sous 0,3 (essai 14 à l'itération 196, essai 15 à l'itération 256, moyennes glissantes de 50 itérations). C'est un **garde-fou de surveillance**, pas un objectif ni un critère de qualité.

**Alerte (règle opérationnelle précisée)** : calculée **après coup** sur les CSV (le script d'entraînement n'arrête rien tout seul), avec des moyennes glissantes de 50 itérations :
- **alerte de divergence** si l'entropie glissante est **< 0,3 ET** la part glissante de grilles résolues est **< 0,9**, simultanément ;
- l'entropie seule sous 0,3 est un **signal à surveiller** (politique déterministe), pas une alerte : une politique parfaite aurait une entropie proche de 0 avec 100 % de grilles résolues ;
- les grilles résolues seules sous 0,9 ne sont pas une alerte : la graine 1 de la référence passe à 0,89 sur la **première fenêtre de 50 itérations** (début d'entraînement) sans jamais s'effondrer.

**Calibrage sur les CSV existants (mesuré)** : la règle ne se déclenche pour **aucune** des 4 références ni pour les essais 10 et 11 ; elle se déclenche pour l'essai 14 (itération 196) et l'essai 15 (itération 256). Un entraînement D qui déclenche l'alerte est **compté comme échec de cette graine** et rapporté tel quel.

## 5. Prédiction et critères de décision (posés AVANT l'entraînement)

État de départ connu : D démarre à 82,8 coups (plate : 91,4) ; la référence plate finit à 80,1 ± 1,0.

| Résultat D après entraînement (4 graines, A) | Lecture |
|---|---|
| **≤ 77,1 coups** (gain ≥ 3 sur la plate, seuil proposé par la contre-expertise) | le biais en `k_c` limitait l'apprentissage : D est retenue comme politique plate de référence |
| entre 77,1 et 82,1 | pas d'effet démontré : la correction ne change pas l'apprentissage au-delà du bruit (≈ 2 coups avec 4 graines) |
| > 82,1 | le biais en `k_c` était utile à l'apprentissage ou D apprend moins bien ; D est écartée |

**Prédiction (hypothèse, non mesurée)** : D finit entre 77 et 82 coups (pas d'effet démontré). **Pourquoi** : D part de 82,8 et la plate a déjà appris à 80,1 ; la plate a seulement 3 coups d'avance sur le hasard factorisé, que D reproduit sans apprendre. Si l'apprentissage est additif, D pourrait aller plus bas, mais rien ne l'établit.

**Pour B (hypothèse, pas une conséquence mathématique)** : prédiction initiale de 0 % de succès pour les 4 graines de D, comme pour la plate. **Rien dans la variante D ne l'implique.** La correction `−log k_c` modifie la distribution des cases ; elle ne démontre ni n'exclut que l'apprentissage améliore le choix des chiffres, donc le succès sans oracle. D'ailleurs, un hasard factorisé non entraîné fait 0 % ; la prédiction repose seulement sur le fait que les 4 réseaux plats entraînés dans A font 0 % (1 partie sur 8 192 en tirage). Un succès non nul, ou une hausse des cases correctes avant la première erreur, serait un résultat à documenter, pas une anomalie.

### Comparaison A/D graine par graine (prévue avant l'entraînement)

- **Différences appariées** `d_s = D_s − A_s` pour s = 0 à 3, où `A_s` est le checkpoint `sudoku_reference_g<s>` (mêmes grilles d'entraînement et mêmes poids initiaux, §4) et les 512 grilles de test avec les mêmes 4 tirages d'évaluation. À rapporter **séparément pour A et pour B** : les 4 valeurs, leur moyenne, leur écart-type (n−1), le minimum et le maximum, et le nombre de graines où D fait mieux.
- La moyenne des 4 différences est égale à `moyenne(D) − moyenne(A)`, donc **le seuil de décision du tableau ci-dessus (≤ 77,1 coups, soit un gain ≥ 3 sur 80,1) reste inchangé** ; l'appariement apporte seulement le détail par graine et l'incertitude.
- Avec 4 graines, **aucune valeur p n'est présentée comme preuve** ; un intervalle de confiance à 95 % (loi de Student, 3 degrés de liberté, facteur 3,18) est donné à titre indicatif. L'appariement ne fixe pas les trajectoires (§4) : il réduit la variance sans l'éliminer.
- **Résultats détaillés conservés** : `logs/07_sudoku_rl/sudoku_varianteD_A_par_grille.csv` et `logs/07_sudoku_rl/sudoku_varianteD_B_par_grille.csv` (une ligne par agent, tirage et grille), avec les empreintes des checkpoints dans les sorties. Un script d'analyse appariée (jointure par graine, par grille et par tirage) est à écrire **après** les évaluations ; il ne modifiera ni les seuils ni les données.
- Si l'effet moyen tombe entre 1,5 et 3 coups, passer à 8 graines (consigne déjà posée) ; ce seuil de 1,5 est **indicatif** et reste à valider.

Le seuil de 3 coups est **indicatif** : il doit être validé par le porteur du projet avant les essais. Si l'effet observé tombe entre 1,5 et 3 coups, passer à 8 graines.

## 6. Limites connues

- Les hyperparamètres (`lr`, 500 itérations) ont été ajustés avec la plate : D en hérite sans réglage propre.
- 4 graines : la différence minimale détectable est ≈ 2,7 coups (estimation non mesurée).
- D ne dit rien de l'intérêt de la tête factorisée (variantes B et C du 2 × 2) ; elle isole seulement l'effet du changement de distribution initiale dans la politique plate.
- Pas de checkpoints intermédiaires : seuls les poids finaux sont sauvegardés (limite connue de `06_reinforce.py`).
