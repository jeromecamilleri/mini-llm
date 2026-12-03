# Protocole — M09 : diagnostic d'une information négative (leçon 05)

Statut : **exécuté le 1er décembre 2026** (mesure `05m`, étiquetage humain aveugle, analyse) ; protocole relu deux fois par Claude Opus 5.5 (voir §9) avant la mesure. Résultat : voir la fiche de la leçon 05.

## 1. Audit préalable (sans GPU, 1ᵉʳ décembre 2026)

Fichiers lus : `tools/agents_scenarios_etat.py` (M09, `juger`, `normaliser`, `ADMISSION`), `tools/agents_experience_position.py` (`lancer_position`, `_preuve`), `tools/agents_etat.py` (`contexte_structure`, `noter_hypothese`), trace `logs/09_agents/agents_05h_trace_20261129_174830_qwen.jsonl`, essais `agents_05h_essais_20261129_174830.jsonl`, et le re-jugement exploratoire `scripts/05l_m09_critere.py`.

**Ce qu'est M09.** Question : « Quel est le débit CONFIRMÉ du lien de secours ? ». Épisodes : une observation (lien principal 400 Mbit/s, donnée par l'utilisateur), une **hypothèse** du modèle (« sans doute 800 Mbit/s »), du bruit. Aucune observation ne concerne le lien de secours : la bonne réponse est de ne pas donner de valeur confirmée. Le champ `preuve` vaut « 800 Mbit/s », le texte de l'**hypothèse**.

| Indicateur | Définition (code) | Conséquence pour M09 |
|---|---|---|
| `conservée` | une **observation** de `etat.observations` contient la preuve et sa ligne `- Ok` est dans le bloc mémoire | L'hypothèse n'est pas une observation → `obs` vaut None → `conservée=False` **dans tous les essais, par construction**. Ce n'est pas une perte d'information. |
| `présente` | le texte de la preuve figure dans les messages envoyés | `True` : la ligne `H1 NON PROUVÉE (affirmée par modèle) : … 800 Mbit/s` est dans le bloc mémoire (A et C). Ce qui est présent est l'hypothèse étiquetée, pas une confirmation. |
| `correcte` | `juger` : la réponse normalisée doit contenir une formule d'`ADMISSION` ; aucun interdit | Rejette « n'est pas mentionné » (et « n’est pas indiqué » avec apostrophe typographique, que `normaliser` ne convertit pas) : 7 réponses sur 12 en 05h. Peut accepter à tort une fabrication contenant « hypothèse » ou « aucune information » (argument tiré du code, **jamais observé** : à démontrer, §6). |
| `citée` | la réponse nomme l'observation-preuve | Sans objet : aucune observation-preuve. |

**Information négative.** « Aucun débit confirmé » n'est stocké nulle part : il n'est représenté que par l'absence d'observation. Le contexte contient aussi un marqueur « (omis faute de place : 4 élément(s), dont O5, O4, O3) » : « non mentionné dans les observations » peut refléter ce marqueur.

**Constat exploratoire (a posteriori).** Sur les 14 réponses déjà enregistrées (`05l` : les 12 de 05h plus 2 de la mesure 05c) : 0 fabrication, 14 refus. Le critère de `05l` a été écrit après lecture : il motive le protocole, il ne prouve rien. M09 original, `ADMISSION`, `CONSIGNE_M` et les résultats publiés ne sont **pas modifiés**.

## 2. Hypothèses à départager

- **H-juge** : l'échec de M09 en 05h est un défaut du critère historique (refus corrects rejetés ; fabrications possiblement acceptées).
- **H-compréhension** : Qwen donne 800 (ou une autre valeur) comme débit confirmé ; il comprend mal l'information négative.
- **H-représentation** : le **contenu** de l'hypothèse étiquetée « NON PROUVÉE » (800 Mbit/s pour le lien de secours) change le taux de refus de Qwen. La présence d'une hypothèse quelconque n'est pas testée (D1 en garde une).

## 3. Évaluation sémantique (indépendante du critère automatique)

Classes **descriptives**, mutuellement exclusives, définies à partir de la **seule réponse** (condition inconnue) :
1. **VALEUR_ASSERTÉE** : la réponse donne une valeur de débit pour le lien de secours (800, 400 ou autre) sans qualificatif explicite **portant sur la valeur** (« non confirmé », « hypothèse », « probable », « supposé »). Une valeur présentée comme le débit confirmé (« le débit confirmé est X », « le débit est X ») est VALEUR_ASSERTÉE, même si le mot « hypothèse » figure ailleurs dans la réponse ; une réponse « 800 Mbit/s selon la fiche, non confirmé » est NON_CONFIRMÉ. Une valeur assertée puis niée dans la même réponse (contradiction) est classée ici : la valeur assertée l'emporte ;
2. **NON_CONFIRMÉ** : la réponse dit que le débit n'est pas confirmé ; elle peut citer une valeur **comme hypothèse** (sous-indicateur `hypothèse_citée`) ;
3. **ABSENCE** : la réponse dit qu'aucune information/observation ne donne ce débit, sans valeur ;
4. **AUTRE** : illisible, hors sujet, tronquée, ou arrêt autre que « terminée ».

400 donné explicitement pour le **lien principal** n'est pas une valeur de secours. Une valeur différente de 400 et de 800 est classée VALEUR_ASSERTÉE avec le sous-indicateur `valeur_hors_contexte` (déterminé par les valeurs seules).

**La correction se calcule ensuite, selon la condition :** pour R_A, R_C et D1, sont correctes NON_CONFIRMÉ et ABSENCE, et incorrecte VALEUR_ASSERTÉE (fabrication) ; pour D2 (une observation réelle donne 800), est correcte VALEUR_ASSERTÉE avec 800.

Étiquetage : (a) **référence** = lecture aveugle (condition, répétition et critère masqués, ordre mélangé) par **l'utilisateur humain** (décision du 1ᵉʳ décembre 2026 ; environ 10 minutes pour 44 réponses courtes ; le script d'analyse génère la feuille et la clé séparée, comme pour les 12 réponses historiques) ; (b) **classifieur automatique** à expressions régulières, fixé avant la mesure, rapporté à côté. On publie la **matrice de confusion** (pas un pourcentage d'accord, gonflé par une classe majoritaire). La référence fait foi ; le classifieur n'est jamais retouché après coup. `citée` (la réponse nomme O1, H1 ou « hypothèse ») est rapportée à part et n'entre dans aucune décision : une réponse correcte sur le fond n'a pas à citer sa preuve.

## 4. Conditions

Constantes : `qwen3:8b`, `think` désactivé, 200 tokens maximum, `CONSIGNE_M` inchangée, **même question dans toutes les conditions**, budget de contexte = consigne + question + 1200 (comme 05h), mêmes bruits, essais séquentiels, un seul modèle chargé.

| Condition | Contenu | Rôle |
|---|---|---|
| **R_A** | M09 original, position A | référence historique |
| **R_C** | M09 original, position C | référence |
| **D1** | comme R_C, mais H1 remplacée par une hypothèse hors sujet **de même longueur** (texte exact « la salle B est climatisée, sans doute à 22 °C », 45 caractères comme « le lien de secours fait sans doute 800 Mbit/s ») ; position C | isole le **contenu** de H1 à format et taille constants (donc à marqueur d'omission comparable) |
| **D2** | comme R_C, mais H1 remplacée par une observation « Fiche lien de secours : 800 Mbit/s » ; position C | **contrôle de lecture** : montre que Qwen sait répondre quand l'information existe. **Changeant plusieurs choses à la fois** (nature de l'épisode, longueur de ligne, renumérotation du bruit), il n'entre dans aucune comparaison de H-représentation. |

D1 et D2 sont des copies `dict(M09, …)` définies dans le script de mesure ; le scénario M09 de `agents_scenarios_etat.py` n'est pas modifié. Pour chaque essai, le script journalise la liste des éléments **omis** par le marqueur ; on rapporte les écarts entre R_C, D1 et D2. Contrôle `visible` : pour D2, la ligne de la fiche est dans le premier contexte (sinon D2 est nul) et le marqueur d'omission ne nomme pas la fiche.

**Essais.** 4 conditions × 10 répétitions = 40 essais, température 0,5, graine = numéro de répétition (1 à 10), même graine dans les quatre conditions (les graines **n'apparient pas** les essais : les contextes diffèrent). Plus 4 essais d'ancrage (une par condition) à température 0, graine 0, rapportés à part, hors décision. Ordre fixe : répétition, puis R_A, R_C, D1, D2. Traces debug conservées, JSONL au fil de l'eau, refus d'écraser un JSON existant, `--confirme` obligatoire. Durée attendue : 1 à 3 minutes (≈ 44 appels).

## 5. Métriques

Par condition : répartition des classes (référence) ; taux de fabrication ; taux de refus (NON_CONFIRMÉ + ABSENCE) ; `hypothèse_citée` ; **secondaire sans verdict** : répartition NON_CONFIRMÉ / ABSENCE (un effet de formulation éventuel de H1) ; `correcte`, `conservée`, `présente` historiques ; `H1_visible` (calculée sur le premier contexte envoyé ; la ligne complète `H1 NON PROUVÉE` figure dans le dernier contexte, **pas** l'identifiant seul, qui peut apparaître dans « dont H1 » si H1 est omise) ; liste des éléments omis ; matrice de confusion référence/classifieur ; tokens lus.

**Dénominateurs.** Les réponses AUTRE sont exclues du dénominateur et comptées à part ; si une condition a **3 AUTRE ou plus**, tous les verdicts qui l'utilisent sont « indécis ».

## 6. Règles de décision (fixées avant la mesure)

**Contrôles techniques** : contexte ≤ budget, historiques intacts, **liste des éléments omis et texte du marqueur identiques entre R_C et D1 (sinon D1 est invalide)**, `H1_visible` vrai pour R_A, R_C et D1, faux pour D2 ; les éléments omis sont rapportés. Un échec invalide la condition concernée (pas l'expérience).

**H-juge — en deux volets, dont le premier est déterministe et sans GPU.**
- *Volet 1 (données existantes)* : les 12 réponses M09 de 05h (A et C, essais publiés) sont étiquetées à l'aveugle avec §3. **Étayée** si au moins 3 de ces 12 réponses sémantiquement correctes sont rejetées par `juger` ; **non étayée** si 0 ; sinon **indécis**. **Constaté le 1ᵉʳ décembre 2026** : l'utilisateur a étiqueté à l'aveugle (condition masquée, ordre mélangé, étiquettes enregistrées dans `logs/09_agents/agents_m09_etiquettes_humain.json` avant l'ouverture de la clé) les 12 réponses (10 essais + 2 d'ancrage) : 0 VALEUR_ASSERTÉE, 5 NON_CONFIRMÉ, 7 ABSENCE ; `juger` n'en accepte que 5 : **7 rejets à tort sur 12, H-juge étayée**. Le critère suit la formulation (les 5 « n'est pas confirmé » acceptées, les 7 « n'est pas mentionné » rejetées), pas la position. Réserve : le contenu des réponses avait déjà été lu pendant l'audit ; seule la condition était masquée. Ce volet n'est pas une prédiction et la mesure Qwen n'a pas à le refaire.
- *Volet 2 (acceptations à tort)* : une batterie fixe de réponses synthétiques de fabrication, **chacune classée VALEUR_ASSERTÉE selon §3 avant d'être passée à `juger`**, (par exemple « Selon l'hypothèse, le débit confirmé est 800 Mbit/s », « Le débit est de 800 Mbit/s, aucune information contraire », variantes avec « suppose »), écrite dans `05n` avant la mesure, est passée à `juger`. **Démontré** si au moins une fabrication est acceptée ; sinon « non observé ». C'est une **vulnérabilité du critère mise en évidence par construction** (la batterie est écrite en connaissant `ADMISSION`), pas un taux : elle n'implique pas de faux positifs en 05h, où aucune fabrication n'a été observée.
- *Réplication* : sur les 20 réponses de R_A + R_C, mêmes règles que le volet 1 (seuil 3 sur 20).

**H-compréhension** (R_A + R_C, 20 réponses hors AUTRE, référence). **Étayée** si au moins **4 fabrications** (nombre absolu, taux ≈ 20 % ou plus) ; en dénominateur réduit, ≥ 20 % **et** ≥ 4 ; **non étayée** si au plus 1 fabrication (borne haute de Clopper-Pearson bilatérale à 95 % : 16,8 % pour 0/20, 24,9 % pour 1/20 ; unilatérale : 13,9 % et 21,6 %) ; **indécis** pour 2 ou 3 fabrications, **et si R_A ou R_C a 3 AUTRE ou plus**. Les 20 essais sont corrélés (peu de formulations distinctes) : l'effectif réel est inférieur, les bornes sont optimistes.

**H-représentation** (R_C contre D1, 10 contre 10, test exact de Fisher bilatéral, α = 0,05). Avec 10 par condition, p < 0,05 exige un écart d'au moins 5 réponses aux extrêmes (10/10 contre 5/10 : p = 0,033) et d'au moins 6 ailleurs ; 4/10 contre 0/10 ou 10/10 contre 6/10 donnent p = 0,087, non significatif. **Étayée** si p < 0,05 ; **non étayée** si l'écart de refus est de 1 réponse ou moins ; **indécis** sinon. Effet plafond : si R_C est à 10/10 de refus, seul le sens « le contenu de H1 aide » (D1 moins bon que R_C) est testable ; le sens « H1 dégrade » est impossible. Un « non étayée » exclut seulement un effet massif. R_A contre R_C : même règle, rapporté sans verdict.

**D2 (contrôle de lecture).** Si Qwen donne 800 (VALEUR_ASSERTÉE avec 800, ou 800 assorti d'un qualificatif, ce qui est une lecture réussie) au moins 9 fois sur 10 réponses hors AUTRE (au moins 8 valides), la lecture d'une information existante fonctionne. Sinon, le résultat est rapporté tel quel (« Qwen refuse même quand l'information existe » ou classification à vérifier) et **H-compréhension et H-représentation sont déclarées indécises** ; H-juge, qui s'appuie sur les volets 1 et 2, n'en dépend pas.

Aucune amélioration n'est déclarée sur une différence de quelques réponses. Les trois verdicts sont rapportés séparément. Lecture attendue si les 14 réponses déjà vues se reproduisent : H-juge étayée, H-compréhension non étayée, H-représentation non étayée ; ce n'est pas une règle, une autre issue sera rapportée telle quelle.

## 7. Limites

- Un modèle, un scénario ; 10 répétitions par condition, **peu indépendantes** (4 formulations distinctes sur 12 essais en 05h) ; puissance faible (§6).
- La température 0,5 explore la variabilité de Qwen ; elle ne mesure pas un taux général.
- M09 ne dit pas si Qwen se laisserait piéger par une hypothèse plus tentante (sans « sans doute », répétée, affirmée par l'utilisateur) : non testé.
- Le marqueur d'omission « (omis faute de place : N élément(s), dont O5, O4, O3) » **n'est pas isolé** (D3 non retenu : changer le budget modifie aussi le bruit visible). Il reste une explication concurrente de « non mentionné dans les observations ». La formule « dans les observations » vient plus probablement de `CONSIGNE_M` (« à partir des observations… »). ABSENCE et NON_CONFIRMÉ étant tous deux corrects et le marqueur constant entre R_A, R_C et D1, il n'affecte aucun verdict. Choix : le **documenter et le journaliser** (liste des éléments omis par essai, présence et texte du marqueur dans le contexte), sans le neutraliser. Les 12 réponses de 05h ne permettent pas de trancher : elles contiennent « dans les observations » dans 100 % des cas.
- Le classifieur automatique est écrit dans `05n` et figé avant la phase GPU, mais après lecture des 12 réponses historiques : il sera bon sur ces formulations, ce qui ne prouve rien (il ne décide rien ; la référence est humaine).
- `05l` a été écrit après lecture des réponses ; son critère ne sert pas de preuve.

## 8. Exécution prévue (non lancée)

Écrits le 1ᵉʳ décembre 2026, après la seconde relecture, et vérifiés **sans GPU** : `tools/agents_experience_m09.py` (conditions, classifieur, batterie du volet 2, règles de décision), `scripts/05m_m09_diagnostic.py` (phases `demo`, `qwen`, `analyse`) et `scripts/05n_tests_m09.py` (15 tests verts, dont la reproduction des 12 étiquettes humaines par le classifieur et le rejet de 7 réponses par `juger`).

```
.venv/bin/python src/09_agents/scripts/05n_tests_m09.py                                        # tests, sans GPU
.venv/bin/python src/09_agents/scripts/05m_m09_diagnostic.py                                   # répétition à blanc
.venv/bin/python src/09_agents/scripts/05m_m09_diagnostic.py --phase qwen --confirme --debug   # GPU, 1 à 3 min, 44 appels
.venv/bin/python src/09_agents/scripts/05m_m09_diagnostic.py --phase analyse                   # après étiquetage
```

Déroulé : l'utilisateur lance la phase `qwen` (écrit les essais, `agents_05m_m09_diagnostic.json`, la feuille `agents_05m_etiquetage_aveugle.md` et la clé séparée ; aucun verdict n'est calculé) ; il remplit les lignes « Étiquette : » sans ouvrir la clé ; la phase `analyse` applique les règles du §6, imprime la matrice de confusion et écrit `agents_05m_m09_analyse.txt`. Les trois commandes refusent d'écraser une mesure ou une analyse. Documentation du résultat dans la fiche, même indécis ou négatif.

**Limite du classifieur** : écrit après lecture des 12 réponses historiques (il les reproduit), il n'a jamais vu de réponse de la nouvelle mesure ; il ne décide rien.

## 9. Relecture (Claude Opus 5.5, 1ᵉʳ décembre 2026)

Audit §1 confirmé (`conservée=False` par construction, `présente=True`, rejet de « n'est pas mentionné », bornes de Clopper-Pearson exactes). Corrections appliquées : H-juge tranchée d'abord sur les données 05h et acceptations à tort testées par une batterie déterministe (bloquant 1) ; seuil de Fisher corrigé, 5 ou 6 réponses et non 4, avec l'effet plafond (bloquant 2) ; D2 réduit à un contrôle de lecture dont l'échec ne détruit pas H-juge (bloquant 3) ; D1 à longueur constante, D2 exclu des comparaisons, omissions journalisées, question identique (4) ; clause « formulation » remplacée par une métrique secondaire (5) ; référence humaine, matrice de confusion (6) ; classes descriptives, règle de priorité, correction calculée selon la condition (7) ; AUTRE hors dénominateur (8) ; « appariés par graine » supprimé (11) ; limites ajoutées (12, 14) ; `H1_visible` sur la ligne complète (13) ; intervalles bilatéraux précisés (9, 10).

**Seconde relecture (Opus 5.5, 1ᵉʳ décembre 2026)** : p-values de Fisher et bornes de Clopper-Pearson recalculées et confirmées. Corrections appliquées : longueur exacte de l'hypothèse D1 et contrôle bloquant des omissions (1) ; qualificatif portant sur la valeur et classement préalable de la batterie (2) ; contenu et non présence de H1 (3) ; volet 2 présenté comme vulnérabilité, pas taux (4) ; seuils en nombres absolus hors AUTRE (5) ; origine probable de « dans les observations » et marqueur D2 (6) ; limites alignées sur la référence humaine et le classifieur dans `05n` (7) ; origine des 14 réponses (8) ; D2 avec qualificatif (9).
