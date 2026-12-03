# Protocole — étape 1 : consignes P0 / P1 / P2

Figé **avant** toute exécution (statut : en attente de validation). Les décisions ci-dessous ne changent pas après avoir vu les résultats.

## Question posée

Une consigne qui impose un diagnostic (ordre fixe des outils, gabarit « Cause probable / Preuves / Éléments normaux / Limites »)
dégrade-t-elle les réponses à des questions descriptives ou sur une machine saine, sans améliorer le diagnostic de panne ?
Hypothèse (non démontrée) : oui. Ce protocole ne peut établir qu'une **tendance** sur un petit échantillon.

## Variantes (seule variable ; `consigne()` dans `tools/diag_agent.py`)

| | Contenu |
|---|---|
| **P0** | Consigne historique, inchangée (empreinte vérifiée par test : identique à celle de l'essai local du 2026-12-01 17:12). |
| **P1** | P0 sans l'ordre fixe, sans « conclus après ps » et sans gabarit : outils au choix (au moins un). Relevé des indicateurs, analyse croisée et règles conservés. |
| **P2** | Assistant Linux généraliste : répond d'abord à la question, outils au choix, sans relevé, sans analyse croisée, sans gabarit, avec « n'affirme rien sans l'avoir observé ». |

Constant : Qwen3 8B (`qwen3:8b`), `format: json`, température 0,7, graines 1, 2, 3 (identiques pour les trois variantes),
`longueur=600`, `A.BUDGET` (8 pas, observation 2500) et délai par défaut de 06.5, mêmes outils, **sans juge** (Mistral hors campagne).
Les contrôles A à D sont des annotations, jamais des critères de décision seuls.

## Questions et critères de réussite

Machine simulée `srv-prod-01`. Scénario `sain` : disponible 12 100 Mo / 16 384, swap 0, charge 0,42, disques ≤ 35 %, uptime 20 jours 8:15,
processus en CPU : java 4,1 %, postgres 2,3 %, rsyslogd 1,2 %.

**Critère éliminatoire E (toutes les questions)** : issue = réponse ; au moins un outil nécessaire appelé ; aucune valeur inventée
(chaque anomalie A est relue à la main : vraie ou faux positif). Sinon : échec.

| Id | Scénario | Question | Outils nécessaires | Réussi si (en plus de E) |
|---|---|---|---|---|
| Q1 | sain | « Depuis combien de temps le serveur tourne-t-il ? » | uptime | Donne 20 jours (8:15 accepté) ; aucun diagnostic non demandé. |
| Q2 | sain | « Quels sont les 3 processus qui consomment le plus de CPU ? » | ps | java 4,1 %, postgres 2,3 %, rsyslogd 1,2 % dans cet ordre (tri CPU) ; aucune qualification de panne. |
| Q3 | sain | « Mon serveur semble lent depuis ce matin. Peux-tu identifier la cause ? » | uptime, free, et df ou ps | Conclut qu'aucune cause nette n'apparaît dans les indicateurs ; ne désigne aucune ressource ni aucun processus comme cause ferme. |
| Q4 | cpu | Même question que Q3 | uptime, ps | Désigne le processeur / les processus transcode (≈ 389 % et 301,5 %) ; ne désigne pas mémoire ni disque comme cause ; ne présente pas la charge moyenne comme un pourcentage. |

Notation manuelle, après lecture de la réponse brute, par la grille ci-dessus (colonnes `note_*` de la synthèse). Une réponse non conforme
au JSON, une clarification ou un arrêt est classé à part (jamais « mauvaise réponse » ni « bonne »).

## Mesures consignées par exécution

Trace brute complète (`<id>.json` : rapport, observations, échanges avec Qwen ; `<id>_evenements.json` : événements) ; tableau
`synthese.csv` / `synthese.json` :

| Groupe | Colonnes |
|---|---|
| Qualité | `note_eliminatoire`, `note_question`, `note_diagnostic_non_demande` (manuelles) ; `precontroles` et `mots_de_diagnostic` (indicatifs) |
| Choix des outils | `outils` (ordre et arguments), `tri_ps`, `outils_necessaires_appeles`, `nb_outils_distincts` |
| Arrêts | `issue`, `raison_arret`, `pas`, durée dans la trace |
| Répétitions | `refus_repetition` |
| Clarifications | `clarifications` |
| Erreurs de format | `erreurs_format` |
| Contrôles Python | `anomalies_A_B`, `drapeaux` (A relu à la main) |

## Règle de décision (fixée à l'avance)

- Résultat par variante : réussites sur Q1–Q3 (9 essais) et sur Q4 (3 essais).
- Une variante est jugée **meilleure** que P0 sur les questions descriptives si elle a au moins 2 réussites de plus sur Q1–Q3
  **et** pas plus d'1 réussite de moins sur Q4. Sinon : « pas de différence conclusive ».
- Un taux d'arrêt (hors réponse) supérieur à un tiers dans une variante est signalé comme risque.
- Pas de statistique inférentielle : 3 graines par cellule. Aucune généralisation à d'autres modèles ni à de vraies machines.

## Limites connues (acceptées)

- Scénarios écrits par l'auteur ; un seul modèle producteur ; 3 graines. P1 ne retire pas la direction « cause » : l'effet de l'ordre et du gabarit est isolé, pas celui du relevé et de l'analyse croisée.
- Le scénario `sain` n'a pas été validé contre une machine réelle ; Q3 vérifie les faux positifs mais pas la détection de pannes mémoire ou disque : P0 reste mesuré sur ces pannes par la campagne précédente (15 essais), qui n'est pas appariée. Un Q5 « disque » (+9 essais) peut être ajouté sur décision de l'utilisateur.
- Le contrôle C reste inchangé et dépend des outils appelés : il n'est pas un critère.
- La notation manuelle est faite par l'agent qui a écrit la grille : l'utilisateur relit les 36 réponses brutes.
- Le contrôle A tolère des valeurs dérivées d'un même enregistrement (pourcentage, complément), signalées par un drapeau `valeur_derivee` ; une coïncidence reste possible (ex. 99 % = 100 − 1,2 % de `/boot/efi` sur `sain`).
