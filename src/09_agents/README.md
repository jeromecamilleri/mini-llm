# 09 — Agents et harnais : que fait le programme autour du modèle ?

## L'essentiel en 30 secondes

**Statut au 29 novembre 2026 : leçons 00, 01 et 02 réalisées ; leçon 03 réalisée (comparaison Qwen abandonnée, sondage sans erreur) ; leçon 04 réalisée (plan non retenu, résultat négatif) ; leçon 05 réalisée (mémoire structurée retenue : récent 2/10 contre structuré 7/10 ; clarification spontanée de Qwen négative : 1/9 ; expérience 1 : mémoire en fin de message C et D retenues, 15/15 contre 1/15 en position actuelle) ; leçon 06 réalisée (vérification déterministe ; stricte négative : 6 faux rejets sur 6 réponses justes ; variante souple choisie après coup : critère du rejet atteint a posteriori, exploratoire, correction indécise) ; plan 07–09 rédigé. L'implémentation des leçons 07 à 09 n'est pas commencée.**

**Agent = modèle + harnais + outils + état + mécanismes de contrôle.** Le modèle produit une réponse ou propose une action. Le **harnais** est le programme ordinaire autour de lui : il orchestre la boucle, exécute les **outils** autorisés, conserve l'**état** (informations de la tâche en cours) et applique les **contrôles**. La leçon 01 en montre une version minimale ; tous les contrôles envisagés ne sont pas encore présents.

Ce chapitre prolonge le RAG ([`08_rag_wikipedia`](../08_rag_wikipedia/README.md)) : la recherche y devient un outil que le **modèle** choisit d'appeler, avec les mots de son choix, au lieu d'une étape fixe.

Le mini-GPT de 17,8 M de paramètres est trop petit pour jouer l'agent. Le modèle est donc `qwen3:8b` (Ollama), hors fait-main comme aux leçons 10 et 11 du chapitre 08. **Le harnais, lui, est écrit à la main** (`tools/harnais.py`) : c'est lui l'objet d'étude.

[Fiche 01](fiches/01_boucle_minimale.md) · [Script 01](scripts/01_boucle_minimale.py) · [Trace brute](../../logs/09_agents/agents_01_trace.json)

[Audit et architecture proposée](audit_et_architecture.md) · [Plan détaillé 02–09 et protocole d'évaluation](plan_lecons_02_08.md) · [Vue d'ensemble](VUE_ENSEMBLE.md) · [Plan de la leçon 06.5 « L'agent assemblé »](plan_06_5_agent_assemble.md)

Depuis la racine : `.venv/bin/python src/09_agents/scripts/01_boucle_minimale.py` (Ollama lancé, avec `qwen3:8b` et `bge-m3`, et le cache `embeddings_bge_m3.npy` de la leçon 11 du chapitre 08).

## Leçons

| Leçon | Contenu | Statut |
|---|---|---|
| [00 — mesures Ollama](scripts/00_mesures_ollama.py) | Contexte, tokens, débit, concurrence 1 à 4 avec NP=1 puis 3 : le parallélisme vaut-il le coup sur cette machine ? | **réalisée** : mesures faites, parallélisme NP=3 retenu comme gain modeste ([fiche](fiches/00_mesures_ollama.md)) |
| [01 — boucle minimale](scripts/01_boucle_minimale.py) | Harnais, deux outils (chercher, calculer), quatre questions | **réalisée** ([fiche](fiches/01_boucle_minimale.md)) |
| [02 — registre d'outils et architecture modulaire](scripts/02_registre_outils.py) | Extraire les responsabilités sans changer le comportement | **réalisée** ([fiche](fiches/02_registre_outils.md)) |
| [03 — erreurs et robustesse](scripts/03_erreurs_et_robustesse.py) | Arguments, pannes, résultats vides ou volumineux, répétitions, budgets | **réalisée** ([fiche](fiches/03_erreurs_et_robustesse.md)) ; comparaison Qwen abandonnée : 0 erreur de format sur 14 questions |
| [04 — planification et décomposition](scripts/04_planification.py) | Sous-objectifs et enchaînement recherche/calcul | **réalisée** ([fiche](fiches/04_planification.md)) ; résultat négatif : plan non retenu (0 gain, 1 régression, surcoût 90 %) |
| [05 — mémoire et état](scripts/05_etat_et_memoire.py) | Historique, contexte, clarification et reprise | **réalisée** : partie déterministe (44 tests, [fiche](fiches/05_etat_et_memoire.md)) ; 20 scénarios C01–C10 / M01–M10 (12 tests, `05d`), mesure Qwen `05c` lancée (`--debug`, `05e` 16 tests) : H1 retenu, H2 négatif ; expérience 1 `05f` (position de la mémoire, 12 tests `05g`) : C et D retenues ; expérience 2 `05i` (consigne de clarification, 12 tests `05j`) : indécis, la consigne ne change pas la détection ; `05h` (C sur M01–M10, 120 essais) : retenu, 27/45 → 42/45 ; M09 (`05m`, 15 tests `05n`, [protocole](protocole_m09_diagnostic.md)) : l'échec vient du critère, pas de Qwen (0 fabrication sur 20 ; 13 rejets à tort), voir la [fiche](fiches/05_etat_et_memoire.md) ; position C adoptée comme configuration du banc d'essai uniquement (`agents_etat` inchangé) ; leçon close |
| [06 — vérification et autocorrection](scripts/06_verification.py) | 06.1 règles déterministes, 06.2 rejet et correction bornée, 06.3 comparaison avec/sans vérificateur (8 tâches) | **réalisée** ([fiche](fiches/06_verification.md)) : tests `06b` (20) ; stricte négative ; variante souple décidée après coup : exploratoire, non confirmée (relue par Claude Opus 5.5) |
| [06.5 — l'agent assemblé](scripts/065_agent_assemble.py) | Assembler les briques en un agent lisible et reconstructible ; exercice en 8 étapes ([`065c`](scripts/065c_exercice_agent.py), tests [`065d`](scripts/065d_tests_exercice.py)) | **réalisée** ([fiche](fiches/065_agent_assemble.md), [plan](plan_06_5_agent_assemble.md)) : tests `065b` (62, dont les 49 de l'exercice contre la solution) ; 4 démonstrations, un essai chacun, sans mesure ; l'assemblage n'est pas mesuré |
| 07 — sécurité et permissions | Autorisations appliquées par le code, effets simulés | planifiée (validée) |
| 08 — système multi-agents | Documentaliste, Analyste, Contrôleur et orchestrateur ; missions et rapports | planifiée (validée) |
| 09 — évaluation expérimentale | Dossiers photovoltaïques synthétiques : 20 de développement, 20 de confirmation | planifiée (validée) |

## Ce que l'audit retient

La boucle existante gère déjà les erreurs de format, les outils inconnus, les exceptions d'outil et la limite de pas. Son lecteur JSON est toutefois plus permissif que la consigne ; il manque notamment une validation stricte des arguments, un budget de temps global, une détection des répétitions et une vérification des réponses. La recherche est encore définie dans le script, alors que le calcul est dans le harnais.

Les quatre questions restent une démonstration historique, pas une évaluation statistique. Les **88 questions factuelles du RAG ne suffisent pas** : le plan prévoit des scénarios d'utilisation d'outils, d'enchaînement, d'erreurs, de recherche infructueuse, de boucles, de clarification et de vérification. Il sépare les vérifications avec outils simulés des expériences réelles sur les 28 377 passages.

L'architecture restera simple, dans les dossiers habituels `tools/`, `scripts/` et `fiches/`. Les responsabilités seront extraites au fil des leçons, pas toutes immédiatement. Qwen3 8B, le corpus et la recherche restent fixes pour comparer les configurations du harnais. **Aucune implémentation des leçons suivantes avant ton accord pour chacune.**
