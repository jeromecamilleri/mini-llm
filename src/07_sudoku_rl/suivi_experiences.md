# Suivi Sudoku RL : choix et décisions

> **État au 28 novembre 2026 : essais arrêtés à ce stade.** Les évaluations A et B ont été réalisées ; la variante D est implémentée mais non entraînée. Les mentions « prochaine étape » des entrées anciennes décrivent les décisions de leur date, pas des travaux à lancer aujourd'hui. Lire la [conclusion](conclusion.md) pour comprendre pourquoi on en reste là.

Journal des choix du chapitre `07_sudoku_rl`. Chaque décision indique ce qui a été **mesuré** et ce qui est une **estimation**.

## Décision différée : `PEUT_ETRE` ou oracle binaire (13 novembre 2026)

**Question** : faut-il rétablir `PEUT_ETRE` (récompense −0,1 pour un coup légal mais faux) comme dans le cahier des charges ?

**Position actuelle** : on garde l'oracle **binaire** (`OUI` / `NON`) jusqu'à la leçon 06, où un premier entraînement court donnera des chiffres. La décision sera prise là, et testée comme **une seule variable**.

**Raisons de rester binaire pour l'instant**
- Le temps d'entraînement doit rester raisonnable (30 à 60 min, comme pour le GPT de `06_corpus`). Un signal plus fin n'est utile que s'il accélère la convergence, ce qu'on ne sait pas.
- Un chiffre légal mais faux est déjà puni (−1) ; `PEUT_ETRE` ne ferait que le punir moins. Rien ne prouve que cela aide.

**Mesures faites (CPU, un cœur, mini-dataset)**

| Mesure | Valeur |
|---|---|
| `step()` de l'environnement | environ 10 µs (96 000 par seconde) |
| `etat_encode()` (boucles Python) | environ 19 µs (53 000 par seconde), à vectoriser |
| Chiffres légaux par case vide (facile) | 3,3 en moyenne |
| Chiffres légaux par case vide (diabolique) | 3,55 en moyenne |
| Chance de tomber juste, case et chiffre légal au hasard | 35 % (facile), 31 % (diabolique) |
| Hasard sans masque, 729 actions | −155 par épisode, 0 grille résolue (100 grilles faciles) |

**Estimations (non mesurées)**
- Environ 30 000 à 50 000 coups par seconde avec 256 grilles en parallèle sur le GPU, soit 100 à 180 millions de coups par heure, du même ordre que le GPT. À confirmer à la leçon 06.
- Le nombre de coups nécessaires pour converger est **inconnu** : c'est l'incertitude principale.

**Effet du tirage aléatoire sur la convergence** : masquer les actions illégales divise l'espace de choix d'environ 100 (729 → environ 3 par case), gratuitement, car les règles du doublon n'ont plus à être apprises. C'est le levier le plus sûr pour garder un temps raisonnable.

**Autres leviers prévus** : commencer par des grilles presque finies (1 à 5 cases vides) puis en ajouter ; faire un essai de 5 min avant tout entraînement long.

## Leçon 03 : références sans apprentissage (13 novembre 2026)

Mesuré sur 200 grilles par niveau du mini-dataset, `n_coups_max` = 500 (voir `src/07_sudoku_rl/fiches/03_mesures.md`).

| Agent | Résolues | Retour (facile) | Coups pour finir (facile) |
|---|---|---|---|
| hasard, 729 actions | 0 % | −447,6 | — |
| hasard + masque | 100 % | +25,0 | 87 |
| case la plus contrainte | 100 % | +59,6 | 52 |
| parfait (calculé) | 100 % | +61,0 | 51 |

Constats qui alimentent la décision de la leçon 06 :
- **L'environnement est indulgent** : un coup faux ne change pas la grille. Avec le masque, le hasard finit toujours par résoudre ; la mesure utile est le nombre de coups, pas le taux de résolution.
- **Le masque fait presque tout** : d'un retour de −447 à +25 sans aucun apprentissage. Ce choix de conception devra être dit à chaque présentation de résultat.
- **Une règle humaine simple** atteint 91 à 97 % de coups justes, même sur « diabolique » : le plafond atteignable par un réseau qui apprend cette règle est proche du minimum.
- **La difficulté `rating`** ne change presque rien pour ces agents (87 à 94 coups pour le hasard + masque selon le niveau).
- Mesure retenue pour les essais : retour moyen et nombre de coups, `n_coups_max` fixé.
- `PEUT_ETRE` : toujours en attente (décision à la leçon 06).

## Leçon 05 : environnement par lots (13 novembre 2026)

Choix de structure de données : grille + trois tableaux de présence (ligne, colonne, bloc) sur tenseurs, au lieu de recalculer depuis la grille à chaque coup. `SudokuEnv` reste la référence de test.

Mesuré (lot de 256, hasard parmi les coups autorisés) :

| Montage | Coups/s |
|---|---|
| `SudokuEnv` + masque en boucle | 8 347 |
| `SudokuEnvLots` CPU | 49 726 |
| `SudokuEnvLots` GPU | 191 154 |

- Équivalence avec `SudokuEnv` : 0 écart (récompenses, fins, grilles, masques) sur 17 886 coups, avec 10 victoires et 246 timeouts (`n_coups_max` = 70). Avec 150, aucun timeout n'était exercé : test inutile pour cette règle.
- Le réseau (≈ 35 000 décisions/s en lecture) devient le goulot, plus l'environnement.
- Non isolé : la part du gain due à la structure de données seule, hors GPU.

## Leçon 06 : REINFORCE, essais et tâtonnements (13 novembre 2026)

Script `06_reinforce.py`, outil `reinforce.py`. Lot 64, Adam, GAMMA 0,99, masque gardé, `PEUT_ETRE` toujours en attente. Les chiffres ci-dessous sont des mesures, dans l'ordre où elles ont été faites. Les courbes de test n'ont pas été gardées (`logs/test_tmp.csv` supprimé) ; seuls ces chiffres restent.

| # | Essai | Résultat |
|---|---|---|
| 1 | CPU, 5 cases vides, 40 it. | Retour +15,0 et 5 coups dès l'itération 1, 100 % résolues : **rien à apprendre**. Avec 5 cases vides, chaque case n'a presque qu'un chiffre légal, donc le masque seul suffit. |
| 2 | CPU, 30 vides, horizon 60, 100 it. | Coups 35,7 → 35,8 (minimum 30), retour +34,3 → +34,2, entropie ≈ 2,78 : **aucun changement**. Vitesse 0,85 it/s (jeu 31 %, apprentissage 69 %). |
| 3 | GPU, même réglage, 300 it. | Rien non plus : coups 36,2 → 36,2. Vitesse **3,78 it/s** (jeu 42 %, apprentissage 58 %), soit ×4,4 contre le CPU, ≈ 140 coups joués/s par partie, ≈ 8 600 coups/s au total. |
| 4 | Diagnostic du signal | Retour moyen d'un coup **faux : 23,3** ; d'un coup **juste : 21,2**. Le signal est **inversé** : un coup faux arrive tôt dans la partie, donc ses récompenses futures sont plus nombreuses. Retour moyen par tour : 26,8 (tour 0), 25,7 (10), 21,4 (20), 14,8 (30). Écart-type global 5,4. |
| 5 | Correction : base de comparaison **par numéro de coup** (au lieu de la moyenne globale) | GPU, 300 it. : coups 36,2 → 35,9 (tirage), retour +33,8 → +34,1. **Toujours pas d'apprentissage visible** (différence dans le bruit). |
| 6 | Même chose avec `lr` = 3e-3 (×10), GPU, 300 it. | **Premier signe d'apprentissage** : entropie 2,78 → 1,46 (le réseau se décide), coups 36,2 → **34,9** (minimum 30), retour +33,8 → +35,1 sur les 256 grilles de test. Gain modeste (≈ 1,3 coup sur 6,2 d'excès), un seul essai, une graine : à confirmer. Glouton toujours mauvais (9 %). |
| 7 | `lr` 3e-3, 30 vides, **2 000 it.**, GPU (9 min, 3,87 it/s ; jeu 44 %, apprentissage 56 %) | Gain obtenu dès **≈ 300-500 itérations** (coups 35,9 → ≈ 34), puis **plateau** : 33,3 à 35 jusqu'à l'itération 2 000. Test final (256 grilles) : coups 36,2 → **34,9**, retour +33,8 → +35,1, entropie 2,78 → ≈ 1,4. Un creux à l'it. 900 (94 % résolues, entropie 0,86) : instabilité ponctuelle. **Les 1 500 dernières itérations n'ont presque rien apporté.** Courbe : `logs/07_sudoku_rl/sudoku_reinforce_v30_lr3e3.csv`, sortie : `logs/07_sudoku_rl/sudoku_reinforce_v30_lr3e3_sortie.txt`. |
| 8 | Même réglage, **GAMMA = 0** (chaque coup jugé sur sa seule récompense), 500 it., GPU (3,67 it/s) | **Mieux, et plus vite** : coups ≈ **32,4 à 33,5** aux it. 300-500 (contre ≈ 34-35 après 2 000 it. à GAMMA 0,99). Test final (256 grilles) : coups 36,2 → **33,9**, retour +33,8 → **+36,0**, entropie 2,78 → ≈ 0,5 (le réseau se décide beaucoup plus). **Instabilité à l'it. 100** : entropie 0,66, 92 % résolues, 37 coups (effondrement temporaire, rattrapé à l'it. 200). Glouton : 18 % résolues (toujours mauvais : répète un coup faux). Un essai, une graine. Sortie : `logs/07_sudoku_rl/sudoku_reinforce_v30_lr3e3_g0_sortie.txt`, courbe : `logs/07_sudoku_rl/sudoku_reinforce_v30_lr3e3_g0.csv`. |
| 9 | **Mémoire des coups refusés** (`memoire=True` dans `SudokuEnvLots` : un coup refusé est retiré du masque de cette grille), **évaluation seule** du checkpoint de l'essai 8, mêmes 256 grilles, `06b_memoire.py` | Sans mémoire : tirage 100 % / +36,0 / 33,9 coups ; meilleur coup **18 %** / −30,1 / 54,6 (retrouve exactement l'essai 8). **Avec mémoire** : tirage 100 % / **+38,3** / **31,7** coups ; meilleur coup **100 %** / **+38,4** / **31,6** coups (minimum 30). La mémoire corrige complètement le glouton et gagne ≈ 2 coups même au tirage, **sans réentraîner**. Non-régression : leçon 5 inchangée (0 écart sur 17 886 coups). Sortie : `logs/07_sudoku_rl/sudoku_memoire_g0_sortie.txt`. |
| 8b | Essai 8 répété, graines 1, 2, 3 (même réglage, 500 it.) | Coups avant → après (tirage) : g1 **35,8 → 33,7** ; g2 **35,7 → 33,1** ; g3 **35,8 → 33,0** (g0 : 36,2 → 33,9). Retour +34,2 → +36,3 / +36,8 / +37,0. Gain de **2,1 à 2,8 coups sur 4 graines sur 4** : l'effet de GAMMA = 0 est confirmé. Glouton toujours mauvais (22 %, 28 %, 23 %). Sorties : `logs/sudoku_reinforce_v30_lr3e3_g0_graine{1,2,3}_sortie.txt`. |
| 10 | **Grilles complètes** (≈ 50 vides, horizon 150), GAMMA 0, `lr` 3e-3, 500 it., GPU (**1,50 it/s**, 5,5 min ; jeu 48 %, apprentissage 52 %) | Test final (256 grilles) : coups **92,8 → 78,2** (minimum ≈ 50), retour **+23,4 → +38,0**, 100 % résolues. Courbe : coups ≈ 89 au départ, puis **plateau ≈ 80** : moyennes par 50 it. = 90,6 / 83,9 / 83,0 / 81,4 / 82,1 / 82,5 / 81,4 / 79,9 / 79,8 / 80,1 (erreur de mesure ≈ 0,4). **Correction** : ma première lecture (« encore en baisse », d'après quelques points isolés de 74 à 78) était fausse ; les moyennes montrent un plateau depuis l'it. ≈ 350. Entropie 3,9 → ≈ 1,06. Plusieurs creux (it. 25 : 94 % résolues, 90 coups). **Meilleur coup sans mémoire : 0 %** résolues (150 coups, retour −146,6). Une graine. Sortie : `logs/07_sudoku_rl/sudoku_reinforce_complet_lr3e3_g0_sortie.txt`, courbe : `logs/07_sudoku_rl/sudoku_reinforce_complet_lr3e3_g0.csv`. |
| 11 | **Lot 256** au lieu de 64 (une seule variable), grilles complètes, GAMMA 0, `lr` 3e-3, 500 it. | **Pourquoi** : l'essai 10 plafonne vers 80 coups (minimum ≈ 50) depuis l'it. ≈ 350. Deux explications possibles : (a) le gradient est encore trop bruité (64 parties par pas) ; (b) le plateau vient d'autre chose (`lr` trop grand pour se stabiliser, capacité du réseau). Un lot 4 fois plus grand divise le bruit par 2 : c'est le test le plus direct de (a). **Prédiction posée avant l'essai** : si (a), le plateau descend nettement sous 80 coups (par exemple ≤ 75) pour un temps ≈ 4 fois plus long par itération (≈ 22 min estimés, non mesuré) ; si le plateau reste ≈ 80, (a) est écartée et on teste `lr` ou le réseau. **Résultat (mesuré) : prédiction non confirmée sur la mesure de test.** Temps : **0,44 it/s** (≈ 19 min ; jeu 42 %, apprentissage 58 %), soit 3,4 fois plus lent par itération que le lot 64. Courbe d'entraînement, moyennes par 50 it. : lot 256 = 91,4 / 82,5 / 82,2 / 80,9 / 80,2 / 79,4 / 77,5 / 77,1 / 77,0 / **76,0**, contre lot 64 = … 79,9 / 79,8 / **80,1** : sur la courbe, le lot 256 finit ≈ 4 coups plus bas et descend encore un peu. **Mais le modèle final, évalué sur 4 × 256 grilles (`06b_memoire.py`, sans réentraîner)** : tirage seul **lot 64 : 78,4 coups** (100 % résolues) contre **lot 256 : 79,4 coups** (98-100 %, retour +35,6 contre +37,3) : **pas mieux, légèrement moins bien**. **Avec mémoire des refus** : lot 64 : **67,1 coups** (retour +48,7) ; lot 256 : **63,4 coups** (retour +52,3) : lot 256 mieux d'≈ 3,7 coups. Glouton sans mémoire : 0 % pour les deux. Sortie : `logs/07_sudoku_rl/sudoku_reinforce_complet_lot256_sortie.txt`, comparaison : `logs/07_sudoku_rl/sudoku_comparaison_lot64_lot256_sortie.txt`. **Lecture (hypothèses, non testées)** : (1) écart courbe/test : le `lr` de 3e-3 fait fluctuer la politique d'une itération à l'autre (par exemple 73,6 à l'it. 475 puis 77,9 à l'it. 500) ; le dernier pas n'est pas représentatif de la moyenne → piste : `lr` décroissant ou sauvegarde du meilleur modèle ; (2) lot 256 : entropie plus basse (0,70 contre 1,06) = réseau plus sûr de lui ; quand il se trompe il répète son erreur au tirage (mal), ce que la mémoire corrige (bien) → hypothèse (a) **non confirmée** par le tirage seul. Une graine d'entraînement par réglage. |
| 12 | **`lr` décroissant** de 3e-3 à 3e-4 (linéaire), lot 64, grilles complètes, GAMMA 0, 500 it. (une seule variable par rapport à l'essai 10) | **Pourquoi** : l'essai 11 suggère que `lr` 3e-3 fait fluctuer la politique (le dernier pas n'est pas représentatif). **Prédiction posée avant l'essai** : si c'est la cause, la fin de courbe est plus stable (moins de variations entre fenêtres) et le test final passe sous 78 coups (essai 10 : 78,4 sur 4 × 256 grilles). Sinon (plateau ≈ 80 inchangé), `lr` n'est pas la cause. Suivi en direct : notebook. **Résultat (mesuré, 1,48 it/s, ≈ 5,6 min) : prédiction non confirmée.** Moyennes par 50 it. : 95,2 / 85,0 / 82,7 / 83,3 / 83,0 / 82,1 / 79,7 / 78,7 / 78,2 / 79,0 (la fin est un peu plus basse que l'essai 10, ≈ 79 contre ≈ 80, mais la dernière itération remonte à 83,0). Test 4 × 256 grilles : tirage 81,3 coups (82,8 / 80,6 / 81,9 / 79,7), donc **moins bien** que l'essai 10 (78,4) ; avec mémoire 64,0 (essai 10 : 67,1 ; essai 11 : 63,4). Le test au tirage ne passe pas sous 78 : `lr` n'est pas la cause du plateau (au moins pas seule). Sorties : `logs/07_sudoku_rl/sudoku_reinforce_complet_lrdecroit_test_sortie.txt`. |
| 13 | **2000 itérations** (au lieu de 500), lot 64, `lr` 3e-3 constant, grilles complètes, GAMMA 0 (une seule variable par rapport à l'essai 10) | **Pourquoi** : c'est le seul test direct de « le plateau est-il définitif ? » ; les essais 10 et 12 sont plats vers 80, mais l'essai 11 (lot 256) descendait encore à la fin (76,0). **Prédiction posée avant l'essai** : si c'est un vrai plateau, les moyennes par 50 it. restent à ≈ 80 ± 1 après l'it. 500 et le test 4 × 256 reste ≈ 78 ; si c'est seulement lent, la courbe passe sous 77 avant l'it. 2000. **Résultat (mesuré, 1,05 it/s, ≈ 32 min, partagé avec l'essai 14) : prédiction tranchée en faveur de « plateau lent », sans percée.** Moyennes par 100 it. : 88,8 / 83,4 / 81,3 / 80,8 / 79,4 / 77,7 / 76,9 / 77,1 / 77,0 / 76,0 / 76,8 / 77,0 / 76,3 / 76,2 / 75,8 / 76,0 / 75,4 / 75,4 / 75,2 / 75,8. La courbe passe sous 77 vers l'it. 600-700 puis ne gagne qu'≈ 1 coup sur les 1 300 itérations suivantes ; entropie 1,33 (it. 100) → 0,71 (it. 2000). Test 4 × 256 grilles : tirage **77,4 coups** (78,6 / 77,0 / 76,1 / 77,8 ; 98-99 % résolues), avec mémoire 63,6 (63,2 à 64,1). Contre l'essai 10 : 78,4 et 67,1. **Gain de 4 fois plus d'itérations : ≈ 1 coup au test** (≈ 3,6 sur la courbe d'entraînement, qui est mesurée sur les grilles jouées par le réseau en train d'apprendre, donc un peu optimiste). Le plateau n'est pas définitif mais très lent : ce n'est pas la bonne voie pour gagner les ≈ 25 coups manquants. Sorties : `logs/07_sudoku_rl/sudoku_reinforce_complet_2000it_sortie.txt`, `logs/07_sudoku_rl/sudoku_reinforce_complet_2000it_test_sortie.txt`. |
| 14 | **Le réseau voit les coups refusés** (`--refus` : 9 canaux d'entrée en plus, 19 au total ; l'environnement ne retire rien du masque), 500 it., lot 64, `lr` 3e-3, grilles complètes, GAMMA 0 (une seule variable par rapport à l'essai 10) | **Pourquoi** : le diagnostic (06c) montre que 60 % des coups faux sont des répétitions, car le réseau revoit le même état après un coup refusé. Suggéré par la mémoire des refus (essai 9 : glouton 18 % → 100 %), mais ici c'est le réseau qui doit apprendre à les éviter. **Prédiction posée avant l'essai** : les répétitions tombent sous 20 % des coups faux (60 % avant, mesuré par 06c) et le test 4 × 256 au tirage **sans mémoire** passe sous 72 coups (essai 10 : 78,4 ; avec mémoire imposée par l'environnement : 67,1). Si les répétitions restent > 40 %, le réseau n'exploite pas l'information. Lancé en parallèle de l'essai 13 sur le même GPU : les it/s ne sont pas comparables. **Résultat (mesuré) : DIVERGENCE, premier essai qui s'effondre** (0,59 it/s). Prédiction **infirmée** : test final 0 % résolues, 150 coups, 149 répétitions sur 150 coups. Entropie sous 0,10 dès l'it. 218 (essai 10 : minimum 0,886), moins de 50 % de grilles résolues dès l'it. 218, entropie 0,000 dès l'it. 304 ; retour moyen −146,8 jusqu'à la fin. Étude de cas détaillée : section « Étude de cas : la divergence de l'essai 14 » ci-dessous. Sorties : `logs/07_sudoku_rl/sudoku_reinforce_complet_refus_sortie.txt`, `logs/07_sudoku_rl/sudoku_divergence_refus_sortie.txt` (script `06d_divergence.py`). |
| 15 | **Bonus d'entropie 0,02** (`--entropie 0.02`) sur l'essai 14 (refus visibles, 500 it., lot 64, `lr` 3e-3, grilles complètes, GAMMA 0) : une seule variable par rapport à l'essai 14 | **Pourquoi** : l'essai 14 s'est effondré parce que l'entropie est tombée à 0 (les scores ont explosé, le gradient s'est éteint). Le bonus récompense l'hésitation et retient la politique. J'avais d'abord jugé cette piste faible, car l'entropie de l'essai 10 restait vers 1,0 ; la divergence montre qu'elle est justifiée quand les refus sont visibles. **La valeur 0,02 est un choix a priori** (ordre de grandeur courant), sans mesure : si l'essai échoue, on ne saura pas si c'est la piste ou la valeur. **Prédiction posée avant l'essai** : plus de divergence : l'entropie reste > 0,3 pendant les 500 it. et jamais moins de 50 % de grilles résolues après l'it. 100 ; la part de répétitions parmi les coups faux (06c) passe sous 30 % (60 % dans l'essai 11). Si l'entropie s'effondre quand même, le bonus est trop faible ou ne suffit pas. **Résultat (mesuré, 0,76 it/s) : prédiction infirmée, divergence plus lente mais bien présente.** Moyennes par 50 it. : entropie 1,92 / 0,83 / 0,59 / 0,43 / 0,32 / 0,17 / 0,15 / 0,12 / 0,06 / 0,03 ; grilles résolues 92 / 94 / 93 / 86 / 88 / 80 / 81 / 69 / 56 / 48 % ; coups 91,0 / 81,4 / 79,4 / 82,3 / 80,3 / 85,3 / 84,0 / 94,2 / 104,3 / 110,4. Entropie sous 0,3 dès l'it. 170, sous 0,1 dès l'it. 210 (essai 14 : 218) ; grilles résolues sous 50 % dès l'it. 425 (creux ponctuels avant). **Pas de mort complète** à l'it. 500 (70 % résolues à la dernière it.) mais le test final est mauvais : tirage 83,6 coups, 83 % résolues ; meilleur coup 81 % résolues, 85,1 coups (en revanche, le glouton **fonctionne** : sans refus visibles il faisait 0 %, ici le réseau exploite l'information). Diagnostic 06c du checkpoint final (dégradé, donc peu représentatif) : 42 % de coups faux, dont 53 % de répétitions (`logs/07_sudoku_rl/sudoku_diagnostic_refus_entropie_sortie.txt`). Meilleure fenêtre de 20 it. : 75,3 coups (it. 236) ; ce n'est pas mieux que l'essai 10 (moyennes par 50 it. : 79-82) et ne doit pas être lu comme une réussite. **Lecture** : un bonus de 0,02 ne retient pas la politique ; la cause (explosion de l'échelle des scores) n'est pas traitée, seulement freinée. Comme la valeur 0,02 n'a pas été mesurée contre d'autres, on ne sait pas si un bonus plus fort suffirait. Sorties : `logs/07_sudoku_rl/sudoku_reinforce_complet_refus_entropie_sortie.txt`. |

**Diagnostic des erreurs (`06c_diagnostic.py`, mesuré, checkpoint de l'essai 11, 256 grilles, tirage sans mémoire)** : 20 532 coups, dont 6 939 faux (34 %). Sortie : `logs/07_sudoku_rl/sudoku_diagnostic_lot256_sortie.txt`.
- **60 % des coups faux sont des répétitions** d'un coup déjà refusé sur la même grille (4 137 sur 6 939 ; ≈ 16 par grille). Sans elles, il resterait ≈ 10,9 coups faux par grille.
- Selon le nombre k de chiffres légaux dans la case jouée : k = 1 → **0 % de faux** (7 782 coups, ≈ 30 par grille : le réseau a appris à les jouer) ; k = 2 → 53 % de faux (hasard : 50 %) ; k = 3 → 55 % (67 %) ; k = 4 → 54 % (75 %) ; k = 5 → 58 % (80 %). Dès qu'il faut **choisir entre plusieurs chiffres**, il est à peine meilleur que le hasard.
- Selon l'avancement : 54 % de faux dans les 20 % premiers pour cent de la partie, 8 % dans les derniers (les cases se resserrent) ; la part de répétitions reste ≈ 60 % partout.
- **Lecture** : le plateau ≈ 80 vient de deux causes distinctes : (1) le réseau ne **déduit** pas (k ≥ 2 ≈ hasard) ; (2) il **rejoue** ses erreurs, car il ne voit pas ses essais refusés. Le masque et la préférence pour les cases à un seul chiffre font déjà le reste. Plus de réglages de REINFORCE ne s'attaquent à aucune des deux ; l'essai 13 dira seulement si (1) progresse avec la durée.
- **Piste (non testée)** : donner au réseau en entrée les coups déjà refusés (canal supplémentaire), pour qu'il cesse de les rejouer sans que l'environnement les retire. Même réserve que la mémoire : elle suppose un oracle qui dit si le coup est faux (Phase 4 : question ouverte).

**Étude de cas : la divergence de l'essai 14** (premier effondrement du chapitre ; à reprendre dans la fiche 06). Tout ce qui suit est mesuré par `06d_divergence.py`, sauf mention « hypothèse ».

1. **Chronologie (essai 14, réseau qui voit les refus, contre essai 10 identique sans les refus).** Les trois premières itérations sont identiques (même graine : entropie 3,93, 100 % résolues, 89,3 coups). Ensuite : entropie à l'it. 30 : 0,80 contre 1,35 ; à l'it. 100 : 0,45 contre 1,14 ; à l'it. 200 : 0,11 contre 1,17. L'essai 10 garde une entropie ≥ 0,886 jusqu'au bout. Les grilles résolues passent de 100 % à 83 % dès l'it. 100 (essai 10 : 100 %). Premier creux sous 50 % à l'it. 218 (it. 225 : 44 %, 114 coups), puis rechutes (it. 282 : 44 %). **À partir de l'it. 300 : 5 % résolues, 145,7 coups, entropie 0,005**, et dès l'it. 304 : 0 %, 150 coups, entropie 0,003. Plus de reprise jusqu'à l'it. 500 (retour moyen −146,8 sur les it. 400-500). Le réseau divergeait donc par à-coups (creux aux it. 150, 225, 282), pas d'un coup.
2. **Ce que fait le réseau final** (grille n° 0 rejouée) : il joue **le même coup (action 118 : ligne 1, colonne 4, chiffre 2) 150 fois** ; le coup est faux (0 coup juste sur 150) ; 149 coups sur 150 sont la répétition d'un refus. Retour −146,8 en moyenne = 2 coups justes et 148 faux sur 150, ou à peu près.
3. **Il voit pourtant le refus.** Son score pour ce coup baisse (174 437 au coup 1, 153 158 aux coups suivants), mais l'écart avec le 2e meilleur coup reste de **153 158**. La probabilité du coup vaut 1,000000. L'information « refusé » arrive bien dans le réseau ; elle ne change plus rien.
4. **Cause directe : l'explosion de l'échelle des scores (logits).** Sur les mêmes 256 grilles de départ, les scores des coups autorisés vont de **−76 à +14** dans l'essai 10 (écart-type 23,6) mais de **−3 714 964 à +4 734 267** dans l'essai 14 (écart-type 1 117 306). Normes des poids comparables (blocs : 27,4 contre 28,9 ; tête : 1,1 contre 1,6) : ce n'est donc pas un poids énorme isolé, mais une amplification à travers les couches (hypothèse : empilement de blocs résiduels sans normalisation).
5. **Pourquoi c'est un piège sans retour (état absorbant).** p = softmax(scores). Le gradient de `−log p(coup joué) × avantage` sur le score du coup joué est proportionnel à (1 − p). Quand l'écart de scores dépasse ≈ 20, p = 1,000000 en float32, donc (1 − p) = 0 **exactement** : la récompense −1 à chaque coup ne produit plus aucun gradient. Le réseau ne peut plus changer ; c'est la raison pour laquelle l'entropie 0,000 est définitive. Et le coup joué ne change jamais la grille (un coup faux ne modifie rien), donc il rejoue la même situation.
6. **Pourquoi l'essai 10 n'a pas divergé (hypothèse, non testée).** Même réglage (`lr` 3e-3, Adam, GAMMA 0) mais l'entropie baisse moins vite. L'essai 12 (`lr` décroissant) n'a pas divergé non plus. Avec les refus, l'entropie baisse plus vite dès l'it. 5 (1,95 contre 2,69) ; une hypothèse est que les 9 canaux supplémentaires donnent au réseau plus de moyens de devenir sûr de lui trop tôt. Rien ne la prouve : il n'y a qu'un essai et une graine.
7. **Ce que cela enseigne** : (a) une courbe qui « remonte » après un creux n'est pas forcément un retour à la normale : ici les creux étaient des signes avant-coureurs ; (b) **l'entropie est un instrument de contrôle** : sous ≈ 0,1 le réseau n'explore plus (ici, c'est tombé en dessous de 0,1 environ 80 itérations avant la mort) ; (c) un réseau qui diverge se reconnaît à des scores énormes, pas seulement à de mauvais résultats ; (d) le gradient de REINFORCE s'éteint quand le réseau est très sûr de lui, même s'il a tort.
8. **Parades possibles (non testées)** : bonus d'entropie (essai 15 prévu, une seule variable par rapport à l'essai 14) ; borner les scores (par exemple `tanh` × constante, ou normalisation dans les blocs) ; limiter la norme du gradient ; sauvegarder le meilleur modèle (ici, il aurait suffi de l'it. ≈ 200 pour conserver un réseau à 80 % de grilles résolues) ; arrêter l'entraînement quand l'entropie passe sous un seuil.

**Décision (13 nov., d'après `src/07_sudoku_rl/archives/plan_reprise_initial.md`)** : la mémoire des refus visible par le réseau (essais 14 et 15) est **abandonnée** : elle ajoute une information propre à l'implémentation (9 canaux) et s'écarte d'un agent générique. Les essais 14 et 15 restent consignés (premiers cas de divergence) et le code `--refus` / `--entropie` reste disponible, mais on ne le développe plus. La mémoire des refus **dans le masque** (06b, essai 9) utilise le verdict de l'oracle : on ne la retient pas comme mesure officielle ; la mesure de référence est le **tirage sans mémoire**. Prochaine étape : Phase 1 du plan (référence reproductible), puis politique factorisée 81 + 9.

**Propositions contre le bruit (testées une à la fois)**

| # | Idée | Effet attendu sur le bruit | Coût | Statut |
|---|---|---|---|---|
| A | GAMMA = 0 : les coups futurs ne comptent plus dans la note | Supprime la source du bruit | Une option | **Fait (essai 8) : amélioration nette** (33,9 coups contre 34,9) |
| B | Plus de parties par itération (lot 64 → 256) | Bruit ÷ 2, mais 4 fois plus lent | Une option | **Fait (essai 11) : mitigé** (tirage seul 79,4 contre 78,4 ; avec mémoire 63,4 contre 67,1) ; 3,4 fois plus lent |
| C | Fonction de valeur (acteur-critique) | Compare à une estimation propre de la grille | Du code (leçon 07) | Si A + B insuffisants |

Règle de décision posée avant l'essai 8 : si A fonctionne, le bruit des coups futurs était bien un problème et B/C deviennent optionnels ; si A ne change rien, la cause est ailleurs (taille ou architecture du réseau) et on ne se lance pas dans C. Résultat : A fonctionne. Reste à confirmer sur plusieurs graines, et à traiter l'instabilité (it. 100) et le glouton.

**Mesure à garder en tête (glouton)** : jouer le « meilleur coup » (argmax) ne résout que 7 à 14 % des grilles (≈ 56 coups), contre 100 % avec tirage. Un coup faux ne change pas la grille, donc l'agent glouton répète le même coup faux jusqu'au timeout. Il faut évaluer avec tirage, ou changer la règle (pénaliser les répétitions).

**Leçons du tâtonnement**
- Un test qui ne bouge pas ne prouve pas que la méthode échoue : vérifier d'abord que le signal existe (essai 1) puis qu'il est du bon signe (essai 4).
- Le retour cumulé confond la qualité du coup et sa position dans la partie : la base de comparaison doit en tenir compte. La vraie solution est la fonction de valeur (leçon 7, acteur-critique).
- Pas encore testé (une variable à la fois) : plus d'itérations, `lr` encore plus grand (1e-2), bonus d'entropie, GAMMA plus bas, grilles complètes, autres graines.

## Phase 1 du plan : référence reproductible (13 novembre 2026)

Plan suivi : `src/07_sudoku_rl/archives/plan_reprise_initial.md` (agent générique, sans labels ni mémoire des refus). Phase 0 (audit) : constats (tête de valeur non utilisée par REINFORCE ; grilles de test dans le pool d'entraînement ; une seule graine pour les essais sur grilles complètes) faits dans la conversation, aucune modification.

**Protocole (`tools/protocole.py`, `scripts/06e_reference.py`)**
- **Jeu de test indépendant** : 512 grilles du dataset complet (200 000), 128 par difficulté, tirées hors des 1 000 grilles du pool d'entraînement (graine 12345). Identifiants : `logs/07_sudoku_rl/sudoku_test_ids.csv`.
- **Définitions** : *coups* = actions jouées (refusées comprises ; une partie non résolue compte l'horizon, 150) ; *faux* = coups refusés ; *répétitions* = coups faux déjà refusés sur la même grille ; *retour* = somme des récompenses. Chaque agent joue les 512 grilles avec 4 tirages (graines d'échantillonnage 0 à 3), **sans mémoire des refus**.
- **Référence entraînée** : essai 10 (plat, 729 actions, REINFORCE, lot 64, `lr` 3e-3 constant, GAMMA 0, grilles complètes, horizon 150, 500 it., GPU), pool d'entraînement = mini-dataset, 4 graines d'entraînement (0 à 3), noms `sudoku_reference_g0` à `g3`.

**Baselines (mesurées, 512 grilles, moyenne de 4 tirages)** : `logs/07_sudoku_rl/sudoku_reference_baselines_sortie.txt`

| Agent | Résolues | Coups | Faux | Répétitions | Retour |
|---|---|---|---|---|---|
| Hasard + masque | 100,0 % | 91,6 | 39,0 | 9,2 | +23,7 |
| MRV (case à moins de chiffres légaux, chiffre au hasard) | 100,0 % | **56,1** | 3,5 | 0,5 | +59,1 |

Par difficulté (coups) : hasard 85,2 / 93,2 / 94,2 / 93,7 (facile → diabolique) ; MRV 52,1 / 56,6 / 57,5 / 58,2. MRV est une référence externe, **jamais une cible d'apprentissage**. Le minimum théorique est le nombre de cases vides (≈ 50 à 53 selon la difficulté).

**Lecture** : le réseau des essais 10 à 13 (≈ 77-78 coups, ≈ 27 coups faux par grille d'après 06c) est bien meilleur que le hasard (91,6) mais loin de MRV (56,1) : l'écart à combler est de ≈ 20 coups. MRV ne fait presque aucune erreur parce qu'il joue d'abord les cases à un seul chiffre légal ; c'est ce que le diagnostic 06c montrait déjà (0 % d'erreur sur les cases à un seul candidat).

**Prédiction posée avant l'entraînement des 4 graines** : (1) la graine 0 retrouve l'essai 10 à quelques pour cent (mêmes réglages et même graine) ; (2) sur le test indépendant, les 4 graines donnent entre 78 et 84 coups au tirage (l'essai 10 donnait 78,4 sur des grilles du pool d'entraînement : on attend un petit écart de généralisation, pas de gain) ; (3) écart-type entre graines < 3 coups. **Résultat : mesuré** (`logs/07_sudoku_rl/sudoku_reference_sortie.txt`, 512 grilles, 4 tirages par checkpoint, sans mémoire).

| Graine | Résolues | Coups | Faux | Répétitions | Retour |
|---|---|---|---|---|---|
| 0 | 99,2 % | 81,7 | 29,3 | 16,4 | +33,1 |
| 1 | 99,6 % | 79,4 | 26,9 | 13,9 | +35,6 |
| 2 | 99,2 % | 80,0 | 27,6 | 15,0 | +34,7 |
| 3 | 99,6 % | 79,0 | 26,5 | 13,6 | +36,0 |
| **Moyenne ± écart-type** | **99,4 % ± 0,2** | **80,0 ± 1,2** | 27,6 ± 1,2 | 14,7 ± 1,3 | +34,8 ± 1,3 |

Par difficulté (coups, graine 0) : facile 76,1 / moyen 81,9 / difficile 84,3 / diabolique 84,5.

**Prédiction** : (1) graine 0 proche de l'essai 10 : **confirmée** (81,7 contre 78,4 sur le pool ; écart de 3 coups attribuable à la généralisation vers des grilles non vues) ; (2) moyenne entre 78 et 84 : **confirmée** (80,0) ; (3) écart-type < 3 : **confirmée** (1,2).

**Critères d'arrêt** : 1 (résolues ≥ 99 %) **atteint** ; 2 (≤ 65 coups) **non atteint** (80,0) ; 3 (stabilité) **atteint** ; la référence plate est donc stable mais loin du seuil. Position : hasard 91,6 > plat 80,0 > MRV 56,1 ; le plat comble ≈ 1/3 de l'écart hasard → MRV. Les répétitions (14,7 sur 27,6 coups faux, soit 53 %) restent la moitié des erreurs. Prochaine étape : Phase 2 (politique factorisée).

### Critère d'arrêt : quand le modèle est-il « un joueur » ?

Fixé le 13 novembre 2026, **avant** l'évaluation de la référence, pour ne pas ajuster les seuils aux résultats. Mesure : 512 grilles du test indépendant, tirage sans mémoire des refus, moyenne des 4 graines d'entraînement.

| # | Critère | Seuil | Repère |
|---|---|---|---|
| 1 | Grilles résolues | ≥ 99 % | atteint par l'essai 10 |
| 2 | Coups par grille | ≤ 65 (≈ 15 coups faux) | réseau actuel ≈ 77, MRV 56,1, hasard 91,6 |
| 3 | Stabilité | écart-type entre graines < 3 coups, pas de divergence d'entropie | essai 14 = contre-exemple |
| 4 | Bonus : grilles « diabolique » | meilleur que le hasard avec une marge nette (MRV : 58,2 coups) | à viser seulement si 1 à 3 sont atteints |

**Décision** : si les critères 1 à 3 sont atteints (Phase 2 ou 3), on arrête l'optimisation et on déclare le modèle prêt à jouer. Si la politique factorisée plafonne autour de 70 coups, on documente la limite de REINFORCE seul et on passe à l'actor-critic (Phase 5) au lieu de multiplier les essais, comme pour les essais 10 à 15.

**Entropie (garde-fou, pas un objectif)** : saine entre ≈ 0,9 et 1,2 avec ≈ 100 % de grilles résolues ; alerte si elle passe sous 0,3 ou si elle baisse en même temps que les grilles résolues.

## Références A détaillées (guide de décision, Phase 1 : évaluations)

Décision de départ : `src/07_sudoku_rl/regles_et_decisions.md` (deux évaluations distinctes : **A** avec oracle, **B** sans oracle). Cette étape ne concerne que **A** et ne touche pas à l'entraînement. Les chiffres du hasard factorisé et des diagnostics par k, d'abord obtenus par des commandes ponctuelles (contre-expertise de Sonnet), sont maintenant **reproduits par un script versionné** : `scripts/06f_references_A.py` (outils ajoutés à `tools/protocole.py`).

Commande : `.venv/bin/python src/07_sudoku_rl/scripts/06f_references_A.py hasard hasard_facto mrv sudoku_reference_g0 sudoku_reference_g1 sudoku_reference_g2 sudoku_reference_g3` (CPU, 512 grilles, 4 tirages ; commit `a0f577a` avec fichiers non commités ; empreintes des données et des checkpoints dans la sortie). Archives : `logs/07_sudoku_rl/sudoku_reference_A_sortie.txt`, `logs/07_sudoku_rl/sudoku_reference_A_par_grille.csv` (une ligne par agent, tirage et grille).

| Agent | Résolues | Coups | Faux | Répétitions |
|---|---|---|---|---|
| Hasard plat | 99,9 % | 91,4 | 38,8 | 9,1 |
| **Hasard factorisé** | 100,0 % | **82,8** | 30,2 | 5,6 |
| Réseau plat (4 graines) | 99,4 % ± 0,3 | **80,1 ± 1,0** | 27,7 ± 1,0 | 14,8 ± 1,1 |
| MRV | 100,0 % | 56,1 | 3,5 | 0,6 |

(Sur CPU ; le GPU donnait 91,6 / 80,0 ± 1,2 : les nombres tirés dépendent de l'appareil.)

**Diagnostics par k (mesurés, sans effet sur l'entraînement)**
- Faux avec k = 1 : **0 % pour tous les agents**, hasard compris : c'est le masque (et l'unicité de la solution) qui l'impose, pas un apprentissage.
- Probabilité de jouer une case à chiffre unique quand il en existe une : hasard plat 0,336 ; hasard factorisé 0,417 ; réseaux **0,384 ± 0,003** ; MRV 1,000. Une telle case existe dans ≈ 95 % des coups des réseaux.
- Taux de faux selon k (réseaux, g0 à g3) : k = 2 : 0,47 à 0,51 (hasard 0,50) ; k = 3 : 0,53 à 0,56 (hasard 0,67) ; k = 4 : 0,56 à 0,59 (0,75) ; k ≥ 5 : 0,59 à 0,69 (≈ 0,81). Le réseau fait moins d'erreurs que le hasard quand k ≥ 3, mais pas à k = 2. **Non conclu** : on ne sait pas encore si cela vient du choix des cases ou du choix des chiffres.
- Entropie jointe moyenne des réseaux : 0,952 ± 0,037.

**Limites** : l'appareil CPU change légèrement les chiffres ; les moyennes entre entraînements portent sur 4 graines seulement ; ces mesures ne disent rien de l'évaluation **B** (sans oracle), spécifiée dans `src/07_sudoku_rl/specifications/environnement_B.md` et **implémentée** (`tools/env_sans_oracle.py`, vérifiée par `scripts/07b_tests_env_sans_oracle.py` : 16 tests de la spécification, monotonie, bilan évaluateur ; tous passent). Fin d'épisode immédiate comptée comme échec par contradiction. Évaluation des checkpoints dans B : section suivante.

## Références B : première mesure d'autonomie (sans oracle)

Script `scripts/07_evaluation_B.py` (sans entraînement, CPU). Commande : `.venv/bin/python src/07_sudoku_rl/scripts/07_evaluation_B.py hasard hasard_facto mrv sudoku_reference_g0 sudoku_reference_g1 sudoku_reference_g2 sudoku_reference_g3`. Mêmes 512 grilles que A, `n_coups_max` 81, 4 tirages (réseaux aussi à l'argmax, 1 passage). Les 512 grilles ont une solution **unique** (vérifiée par le script). Archives : `logs/07_sudoku_rl/sudoku_reference_B_sortie.txt` (empreintes des données et des checkpoints incluses), `logs/07_sudoku_rl/sudoku_reference_B_par_grille.csv`. Les résultats de A et de B ne sont pas agrégés.

| Agent | Succès | Contradiction | Limite | Actions | Cases correctes | Part du travail | 1re erreur (rang) |
|---|---|---|---|---|---|---|---|
| Hasard plat | 0,0 % | 100 % | 0 % | 6,8 | 2,1 | 3,9 % | 1,4 |
| Hasard factorisé | 0,0 % | 100 % | 0 % | 6,9 | 2,4 | 4,5 % | 1,5 |
| MRV qui devine | **29,0 %** | 71,0 % | 0 % | 29,2 | 23,7 | 45,9 % | 6,8 |
| Réseaux plats (4 graines), tirage | **0,0 % ± 0,0** | 100 % | 0 % | 14,0 ± 0,2 | 5,8 ± 0,1 | 11,1 % ± 0,2 | 2,1 ± 0,1 |
| Réseaux plats, argmax | **0,0 % ± 0,0** | 100 % | 0 % | 15,0 ± 0,2 | 6,6 ± 0,1 | 12,5 % ± 0,2 | 2,3 ± 0,0 |

- **Mesuré** : la réussite autonome des checkpoints est presque nulle (1 partie réussie sur 8 192 en tirage : graine 2, niveau « facile » ; 0 sur 2 048 à l'argmax). MRV qui devine réussit 29,0 % (facile 66,4 % ; diabolique 10,7 %), ce qui confirme la mesure exploratoire de la spécification (§8).
- **Mesuré** : le réseau place ≈ 6 cases correctes avant de se contredire, le hasard ≈ 2. Il se trompe pour la première fois au rang ≈ 2 (hasard : 1,4 ; MRV : 6,8) : les chiffres du réseau ne sont presque jamais fiables sans oracle. La contradiction arrive ≈ 12 actions après la première erreur.
- **Mesuré** : aucune partie ne finit par la limite (81), comme prévu par la spécification.
- **Interprétation** : l'apprentissage dans A ne suffit pas à résoudre de façon autonome dans B. Les diagnostics de A montrent une sélection plus fréquente des cases à chiffre unique et des gains sur le hasard pour certains k ≥ 3, mais ne séparent pas l'effet du choix des cases de celui du choix des chiffres. L'absence de réussite régulière ne démontre donc pas l'absence de toute compétence partielle.
- **Limites** : une seule configuration d'entraînement (REINFORCE dans A), 4 graines ; les nombres de A (coups faux, répétitions) n'existent pas dans B et ne se comparent pas.

## Conclusion des expériences — 28 novembre 2026

**Les essais sont arrêtés à ce stade.** Le bilan est présenté dans une page dédiée : [Pourquoi on en reste là](conclusion.md). Elle explique les raisons de l'arrêt, les enseignements, les limites de nos conclusions et les pistes pour continuer à apprendre autrement. Ce journal conserve l'historique des mesures et décisions.
