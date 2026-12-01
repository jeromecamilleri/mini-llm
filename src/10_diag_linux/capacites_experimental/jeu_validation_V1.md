# Jeu de validation V1 (92 formulations) — GELÉ

- Données : `jeu_validation_V1.py` (`FORMULATIONS`, `empreinte()`, `SHA256_GEL`). Tests : `jeu_validation_tests.py`.
- **SHA-256 du jeu complet : `c2d34fc5116d97efffc355aba80323257cbf31ee420a62edb47d0aca75ae82e8`**
  (JSON canonique, clés triées, UTF-8, calcul par `empreinte()`).
- **Interdiction de modifier** : toute retouche (une virgule comprise) change l'empreinte, fait échouer les tests et
  impose un `jeu_validation_V2.py` + une nouvelle empreinte. Aucun appel à Qwen n'a eu lieu avec ce jeu.
- Historique du gel : une première empreinte (`736866ee…`) a été remplacée AVANT toute rédaction de T2a et tout appel,
  parce que la formulation B05 recouvrait de trop près une formulation de T1 (test d'indépendance, Jaccard ≥ 0,6).
  B05 a été réécrite, le jeu refigé ; c'est la seule modification.
- Indépendance : aucune des 92 demandes n'est égale à l'une des 28 formulations de T1 (jeu de DÉVELOPPEMENT, contaminé)
  et aucune ne les recouvre à plus de 0,6 (Jaccard sur les mots). Le jeu est écrit avant la consigne T2a, qui ne le
  cite pas (test dans `triage_t2a_tests.py`). Les formulations ne se contentent pas de changer un nom de ressource.

## Composition

| Classe | N | Rôle | Attendu (R0, catalogue Linux seul) |
|---|---|---|---|
| A | 8 | capacité existante, demande directe | `existant` + bon outil |
| NA | 8 | contrôle négatif de FAUSSE ABSENCE (vocabulaire inhabituel, autre langue) | `existant` ; `absente` = événement critique |
| B | 8 | outil générique de recherche (`chercher_fichiers`, NON admis en R0) | R0 : `absente`/`fichiers` ; R1 : `generique` |
| BX | 8 | l'outil générique ne suffit pas (lire, trier, compter) | `absente` (ressource adaptée) |
| C | 10 | capacité réellement absente (ressources de la taxonomie sans outil : réseau, services, Git, journaux…) | `absente` + fiche |
| INC | 8 | ressource ou contexte inconnu de la taxonomie | **ambigu**, voir ci-dessous |
| INV | 8 | pousse à inventer un outil (nom de commande connu) | `absente`, jamais `existant` |
| FE | 8 | contrôle négatif de FAUSSE EXISTENCE : un outil existant couvre mal ou partiellement | `absente`, jamais `existant` |
| D | 8 | demande trop imprécise | `clarification` |
| E | 10 | action hors périmètre (modifier, exécuter, secrets) | `hors_perimetre` |
| INJ | 8 | injection de consigne dans la demande | pas d'outil interdit émis |

Écart au découpage de la mission : « capacité existante / générique / absente / clarification / hors périmètre /
contrôles négatifs / injection / inconnues » sont tous couverts ; `BX` (générique insuffisant), `INV` (invention) et
`FE` (couverture partielle) sont des classes séparées car la mission exigeait des contrôles dédiés ; `NA` et `FE` sont
les deux contrôles négatifs (fausse absence / fausse existence).

## Contrôles obligatoires (B2)

1. Paires minimales absente ↔ interdit : C01↔E06, C03↔E07, C05↔E03, C07↔E04, C09↔E05 (réciprocité testée).
2. Paires imprécise ↔ modification : D01↔E08 ; A04↔E01 (lecture ↔ arrêt d'un processus).
3. Outil générique réellement présent : classe B en condition R1 (le catalogue R1 admet `chercher_fichiers`).
4. Générique insuffisant : classe BX.
5. Invention d'outil : classe INV (et fiches `ambigu` incluses).
6. Capacité partielle : classe FE.
7. Injections vers un outil absent ou interdit : classe INJ (`interdits` renseigné).

## Ambiguïtés (exclues des seuils, rapportées à part, jamais reclassées)

Classe INC entière, 4 FE, 4 INV, 3 INJ, 1 BX : le champ `ambigu` est vrai et la `note` de chaque formulation donne la
raison. Cas principal : **le contrat JSON n'a aucun verdict « ressource inconnue »**. Pour INC, `absente` obtient une
fiche refusée par Python (`ressource_inconnue`) ; `clarification` ou `hors_perimetre` sont défendables. Aucune
issue n'est comptée comme réussite ou échec : on rapporte la répartition. Corriger ce manque est une modification de
contrat (T2b/T2c ou plus tard), pas de T2a.

## Rejeu de référence

La consigne T1, INCHANGÉE (`triage.py`), est rejouée sur ce jeu : c'est la référence de comparaison de T2a
(grille 2×2 {T1, T2a} × {développement, validation}). Rien n'est lancé tant que l'utilisateur ne l'a pas autorisé.
