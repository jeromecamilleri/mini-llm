# Fiche 06 — Peut-on refuser une réponse incorrecte avant de la présenter ?

Leçon : `scripts/06_verification.py`. Tests : `scripts/06b_tests_verification.py` (20). Modules : `tools/agents_verification.py` (règles), `tools/agents_experience_verification.py` (comparaison), option `verificateur` / `max_corrections` ajoutée à `tools/agents_boucle_controlee.py`. Journaux : `logs/09_agents/agents_06_verification.*` (stricte) et `agents_06_verification_souple.*`.

**Statut : réalisée en trois parties. 06.1 et 06.2 sans GPU ; 06.3 avec Qwen. Variante stricte : négatif (6 faux rejets). Variante souple, choisie après coup : critère du rejet atteint a posteriori (exploratoire, non confirmé), correction indécise. 8 tâches, un tirage : indicatif seulement.**

## L'essentiel en 30 secondes

- Une **réponse candidate** est la réponse du modèle avant qu'on la présente. Un **vérificateur** la contrôle avec des règles Python explicites : aucun appel au modèle.
- **06.1** : règles d'unité, de nombre (cohérent avec le calcul et les observations), de source citée (existe-t-elle ? contient-elle les nombres ?). Chaque refus a un code stable.
- **06.2** : si la candidate est refusée, la boucle ne présente **rien** (arrêt `rejet`) ou, en option, renvoie la raison au modèle pour **une** correction, dans le même budget de pas.
- **06.3** : mêmes 8 tâches avec et sans vérificateur. La réponse attendue reste dans l'évaluateur ; le vérificateur ne la voit jamais.
- Résultat honnête : une règle trop stricte refuse des réponses justes ; la même règle retirée, le vérificateur attrape les 2 erreurs sans faux rejet — mais ce réglage a été choisi sur les tâches qui l'ont motivé.

## Vocabulaire

- **Erreur détectée / manquée** : réponse fausse refusée / acceptée. **Faux rejet** : réponse juste refusée.
- **Source présente** (elle a été reçue), **valeur cohérente** (le nombre vient d'une observation ou d'un calcul), **justification relue** (le passage implique vraiment la réponse). Seuls les deux premiers niveaux sont contrôlés ici.

## Exemple filé

« Combien de minutes dort le chat ? » — réponse « 3 heures » : la règle d'unité la refuse sans rien comprendre au chat. Réponse « 3 minutes » alors que le calcul donnait 180 : refusée aussi (le calcul n'est pas respecté). Réponse fausse mais cohérente avec des observations hors sujet : **acceptée**.

## 06.1 — les règles (10 candidats écrits à la main, 10/10 verdicts conformes)

| Code | Se déclenche quand | Exemple |
|---|---|---|
| `reponse_vide` | rien d'écrit | `  ` |
| `unite_absente` | la question demande une unité absente de la réponse | « 4 800 000 km » pour « en mètres » |
| `nombre_contradictoire` | un calcul a eu lieu mais aucun de ses résultats n'est dans la réponse | « 4 800 m » après 4 800 000 |
| `nombre_non_observe` | un nombre ne vient ni de la question, ni d'une observation, ni d'un calcul | conversion « de tête » |
| `source_inexistante` | `[n]` ou `(source : Titre)` absent des observations reçues | `[7]` |
| `source_non_justificative` | source reçue, mais aucun nombre de la réponse (ni du calcul) n'y figure | `[3]` (Vandor) pour Zorax |

Deux cas montrent les limites : « 3 500 kg » (juste, conversion de tête) est **refusé** ; « 12 200 000 m » (faux : mauvaise planète, mais cohérent avec ce qui a été cherché) est **accepté**. Une citation qui existe ne prouve pas que le passage implique la réponse.

## 06.2 — rejet et correction (faux modèle)

| Scénario | Arrêt | Appels au modèle |
|---|---|---|
| Unité fausse, sans correction | `rejet` (rien présenté) | 3 |
| Unité fausse, une correction, réussie | `réponse` | 4 |
| Unité fausse, une correction, même erreur | `rejet` | 4 |

Le message de correction reprend la raison du refus tirée de la question et des observations ; il ne contient jamais la réponse attendue. La correction consomme le budget de pas (avec 3 pas, elle ne tient pas). Sans vérificateur, la boucle est inchangée (29 tests de la leçon 03 inchangés).

## 06.3 — mesure avec Qwen (8 tâches de la leçon 04, `sans` / `rejet` / `correction`)

`rejet` est le vérificateur appliqué au **même candidat** que `sans` (température 0, graine 0). `correction` est une vraie exécution ; son texte de premier candidat était identique à `sans` dans 8 cas sur 8, mais pas la trajectoire : pour B3 la requête de recherche diffère (« océan de Nimra profondeur » contre « océan Nimra profondeur »), à température 0 et graine 0, dans les deux exécutions. Le déterminisme n'est donc pas garanti ; `rejet` hors ligne reste valide (fonction pure appliquée au candidat de `sans`). Règle écrite avant : `rejet` retenu si ≥ 2 fausses évitées et ≤ 1 juste perdue ; `correction` retenue si ≥ 2 corrections réussies, ≤ 1 dégradée et surcoût en tokens < 50 %.

| | justes / fausses / aucune présentées | erreurs détectées | faux rejets | corrections réussies | tokens | verdict |
|---|---|---|---|---|---|---|
| `sans` | 6 / 2 / 0 | — | — | — | 4 574 | — |
| **stricte** `rejet` | 0 / 0 / 8 | 2/2 | **6** | — | 4 574 | négatif |
| **stricte** `correction` | 4 / 0 / 4 | | | 0 (2 dégradées) | 11 801 (+158 %) | négatif |
| **souple** `rejet` | 6 / 0 / 2 | 2/2 | 0 | — | 4 574 | critère atteint a posteriori (exploratoire) |
| **souple** `correction` | 7 / 1 / 0 | | | 1 (0 dégradée) | 5 897 (+29 %) | indécis |

- **Pourquoi la stricte échoue** : Qwen n'appelle pas spontanément `calculer` ici (une recherche, puis une réponse ; il l'appelle parfois après un refus). Ses nombres convertis de tête ne sont dans aucune observation : `nombre_non_observe` refuse donc 6 réponses justes. La correction ne rend pas ces réponses acceptables pour A1 et A3 (rejetées malgré une chance de corriger : 2 dégradées), tandis que B1–B4 redeviennent justes, pour environ 2,6 fois plus de tokens.
- **Variante souple** : on retire cette seule règle. Les deux erreurs réelles (A2 « 30 heures » pour des minutes, A4 « 3,5 tonnes » pour des kilogrammes) sont détectées par la règle d'unité. Avec correction, A4 est réparée (« 3500 kilogrammes ») ; A2 reste fausse : Qwen refait une recherche puis répond « 900 minutes » (le bon nombre est 1 800), que la variante souple **accepte** puisque l'unité est correcte — c'est précisément ce que la règle retirée aurait refusé. La variante a été décidée **après** avoir vu la stricte, sur les mêmes 8 tâches : elle montre ce que la règle coûtait, elle ne confirme pas le gain.

## Défauts du protocole (à ne pas reproduire)

*Relecture indépendante par Claude Opus 5.5 (rubber-duck) réalisée après coup ; ses objections sont intégrées ici. Chiffres et journaux vérifiés exacts.*

- **Seul le verdict « stricte : négatif » est préenregistré.** La variante souple a été décidée après avoir vu ce résultat, sur les mêmes tâches : « critère atteint a posteriori », jamais « retenu ».
- **La souple se réduit en pratique à un contrôle d'unité.** Dans `sans`, Qwen n'appelle jamais `calculer` et ne cite aucune source : seules `unite_absente` (et `reponse_vide`) peuvent se déclencher. Les 2 erreurs sont des conversions non faites, et l'évaluateur et le vérificateur exigent la même unité : le 2/2 découle de la nature des erreurs, pas d'une capacité de détection. Toute réponse à la bonne unité et au mauvais nombre passe (« 900 minutes », « 2 400 mètres [1] » pour A1).
- **Échantillon** : intervalles exacts à 95 % (Clopper-Pearson) : détection 2/2 de 16 % à 100 % ; faux rejets 0/6 de 0 % à 46 %. `gain_min = 2` égale le nombre d'erreurs observées : « retenu » exigeait 100 % de détection.
- **Règle `decider` asymétrique** : pour la correction, seules les corrections réussies comptent comme gain ; une erreur transformée en « aucune » ne compte pas (la correction stricte, 0 fausse présentée, est « négatif »). Le verdict préenregistré est conservé ; à symétriser avant la prochaine mesure.
- **Défauts corrigés après la revue (code seulement, mesure historique inchangée)** :
  - *Indépendance* : `agents_verification` n'importe plus `agents_taches` ; le juge strict vit dans `agents_evaluateur`, qui n'importe pas le vérificateur. Les deux extracteurs de nombres (spécification commune, écrite deux fois) sont comparés par un test différentiel et un test de mutation.
  - *Regex* : l'évaluateur strict lie le nombre à son unité (« kilomètres » ≠ « mètres », « minimum » ≠ « min », « m² » et « km/h » refusés, signe pris en compte). Dans le vérificateur, l'unité doit suivre un chiffre (« en mètres : 4 800 000 » est donc désormais refusé : changement de comportement assumé).
  - *Asymétrie de `decider`* : `decider` reste préenregistré et inchangé ; `transitions` (matrice 3×3) et `decider_equitable` sont ajoutés comme PROPOSITIONS non préenregistrées, à figer avant toute nouvelle mesure.
  - Vérifié sans Qwen par `06c_tests_evaluateur.py` (21 tests, dont le rejeu des journaux historiques : mêmes états, verdicts et décisions) ; `06b` (20), `03b`, `04b` et `05b/d/e/g/j` passent.
- **Limites restantes** : une réponse qui hésite (« 30 heures ou 1 800 minutes ») reste acceptée si un couple est bon (compteur d'audit `valeurs_dans_l_unite`) ; « 3 150 » est lu 3150 et « 1.234 » 1,234 ; « 8 h 30 » est lu comme couple (8, h) ; les nombres en lettres ne sont pas lus ; la spécification des nombres, écrite deux fois, garde ses angles morts communs ; 8 tâches, un tirage.
- `bilan` ne compare que le texte du premier candidat, pas la trajectoire qui y mène.

- Seulement 2 erreurs réelles sur 8 tâches, toutes d'unité : les règles de nombre et de source n'ont pas été éprouvées sur Qwen (la consigne de la leçon 01 ne demande pas de citer). Elles ne sont vérifiées que sur candidats écrits à la main.
- Un essai par tâche et configuration, un seul modèle, un corpus inventé.
- La règle `nombre_non_observe` supposait que Qwen utilise `calculer` ; la leçon 04 l'avait déjà montré (« conversion d'unité » faible, calcul de tête fréquent).

## Ce qu'on en déduit

- Un vérificateur n'est utile que si ses faux rejets sont mesurés : la règle la plus « prudente » a refusé les 6 réponses justes (6 faux rejets sur 6 ; 8 refus sur 8), et même « 3500 kilogrammes » (juste) après correction pour A4.
- L'unité demandée se contrôle de façon fiable avec des règles simples ; la **justification factuelle** reste hors de portée de règles qui ne lisent pas le sens.
- Corriger n'est pas garanti : le même modèle peut remplacer une erreur par une autre (A2 : « 900 minutes »), et chaque correction coûte des tokens.
- Prochaine étape utile, **non lancée** : de nouvelles tâches (non utilisées pour choisir la variante) où des erreurs de nombre, de source et de citation surviennent réellement ; la comparaison avec relecture par Qwen reste une expérience distincte.
