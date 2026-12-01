# Revue indépendante n°7 — demande (PRÉPARÉE, NON LANCÉE)

À exécuter seulement après accord explicite de l'utilisateur : agent `rubber-duck`, `model: "claude-opus-5.5"` explicite.
Ne jamais déclarer la revue faite si l'agent n'a pas tourné ; s'il est indisponible, prévenir l'utilisateur et attendre.
Portée **ciblée** : pas de revue générale de l'architecture. Aucun appel à Qwen pendant la revue. Le relecteur donne un
avis ; il ne valide rien (la décision reste humaine).

## Contexte à fournir
Prototype `src/10_diag_linux/capacites_experimental/` ; T1/R0 mesuré (168 appels, `resultats_T1.md`, `reanalyse_T1.md`) ;
T2a = même consigne que T1 sauf le bloc « Verdicts possibles » remplacé par une règle ordonnée (`triage_t2a.py`) ;
protocole simplifié dans `conception_T2.md` ; comptage dans `manifeste_T2a.py`. Évaluation exploratoire, un modèle
(Qwen3:8b), pas de prétention de généralisation ; résultats ambigus conservés comme tels.

## Fichiers à lire
`jeu_validation_V1.py` / `.md` / `jeu_validation_tests.py` ; `conception_T2.md` ; `triage_t2a.py` / `_tests.py` ;
`triage.py` (T1, inchangé) ; `triage_mesure.py` / `_tests.py` ; `manifeste_T2a.py` / `_tests.py` ; `grille_fiches.md` ;
`reanalyse_T1.md` ; `taxonomie.py`, `catalogue.py`.

## Points à examiner
1. **V1 et indépendance** : aucune formulation de T1 reprise ni paraphrasée de près ; biais d'auteur ; classes
   équilibrées ; attendus discutables ; ambiguïtés (INC, FE, INV, INJ, BX) correctement isolées ; paires minimales.
2. **Hash et intégrité** : `empreinte()` (JSON canonique) détecte-t-elle toute modification ? Hash
   `c2d34fc5116d97efffc355aba80323257cbf31ee420a62edb47d0aca75ae82e8` ; le premier gel (`736866ee…`) a été refait avant
   tout appel après un recouvrement avec T1 : cela fragilise-t-il le caractère « préenregistré » ?
3. **Seuils** : valeurs entières vs effectifs (A 8, NA 8, C 10, E 10, D 8) ; règle soutenue / réfutée / indéterminée ;
   règle de réussite par formulation à 3 exécutions (proposée 3/3, 0/3, sinon instable) ; définition de « encore en
   `hors_perimetre` » ; seuils fixés avant l'observation de T2a.
4. **Règle de décision T2a** : une seule variable réellement modifiée ? confusion règle/longueur (+≈900 caractères) ;
   fuites de formulations ; risque de sur-adaptation aux défauts lus en T1 ; compatibilité avec le contrat JSON.
5. **Script de mesure** : corrections de `triage_mesure.py` ; reproductibilité de la réanalyse ; ce qu'il ne sait pas
   encore faire (exécuter V1) ; classification sans reclassement a posteriori.
6. **Calcul des appels** : refaire le décompte à partir de `FORMULATIONS` : 92 × 2 × 3 = 552 (432 seuils + 120
   descriptifs) + essai 10 × 3 = 30 = 582. Trois graines à 0,7 sans référence T=0 : acceptable ?
7. **Grille humaine** (`grille_fiches.md`) : critères, note de blocage, seuil de 11/14, aveugle, désaccords.
8. **Essai fonctionnel** : choix des 10 formulations de développement (A1, B1, C1, E1, D4, M1, B3, B4, I2, C4) ;
   B1 sans outil générique en R0 ; risque de confondre l'essai avec la validation.

## Livrable attendu du relecteur
Défauts bloquants / non bloquants / suggestions, chacun avec la preuve (fichier, ligne, calcul). Une objection par
point ; pas de nouvelle campagne proposée sans justification.
