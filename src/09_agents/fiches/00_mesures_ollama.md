# Fiche 00 — Mesurer l'environnement Ollama avant de concevoir les agents

Leçon : [`scripts/00_mesures_ollama.py`](../scripts/00_mesures_ollama.py). Module : [`tools/mesures_ollama.py`](../tools/mesures_ollama.py). Vérifications : [`scripts/00b_tests_mesures.py`](../scripts/00b_tests_mesures.py). Journaux (à écrire par les mesures) : `logs/09_agents/ollama_00_*`.

**Statut : conception validée, mesures non lancées.** Aucun résultat n'existe encore. Les valeurs marquées **observé** ont été lues sur la machine ; celles marquées **estimation** viennent d'une formule et n'ont pas été mesurées.

## L'essentiel en 30 secondes

- **Question** : si l'on envoie plusieurs requêtes en même temps à Qwen3 8B, le temps total d'un même travail diminue-t-il sur cette machine, sans troncature ni perte de qualité ?
- **Qwen** est le modèle (les poids appris). **Ollama** est le serveur qui le fait tourner et répond aux requêtes HTTP. Les résultats vaudront pour **Qwen3 8B quantifié, servi par Ollama, sur cette machine**, pas ailleurs.
- La règle de décision (7 critères) est **écrite avant la mesure**, pour ne pas l'ajuster après avoir vu les chiffres.
- Trois verdicts possibles : **retenu**, **non retenu**, **non concluant**.
- Les mesures sont des **micro-benchmarks de charge** (prompts synthétiques), pas une mesure d'agent. La mesure de bout en bout viendra plus tard.
- Rien n'est lancé par l'assistant : c'est toi qui exécutes les commandes (section dédiée).

## Ce qui a été observé sur la machine (observé)

| Élément | Valeur observée |
|---|---|
| GPU | GTX 1070, 8192 MiB |
| Ollama | 0.40.16 |
| Modèle | `qwen3:8b`, quantification Q4_K_M, 5,2 Go ; contexte maximal 40 960 tokens |
| Lancement du serveur de calcul (journal du service) | `llama-server -c 4096 -np 1 --flash-attn auto -b 512 -ub 512 --context-shift --keep 4` |
| Couches sur GPU | 37 sur 37 |
| Cache KV | 576 MiB pour 4096 cellules, soit 147 456 octets par token |
| Variables `OLLAMA_NUM_PARALLEL` / `OLLAMA_CONTEXT_LENGTH` | aucune posée |
| VRAM occupée par le bureau au repos | 438 MiB |

Estimation : à 3 créneaux de 4096 tokens, le contexte total serait de 12 288 cellules, donc 12 288 × 147 456 octets = 1 728 MiB de cache KV (estimation, trois fois 576 MiB). Cette estimation s'ajoute aux poids du modèle et au bureau ; elle n'a pas été vérifiée.

## Vocabulaire

On garde le même exemple : « le chat dort . ».

- **Token** : morceau de texte que le modèle manipule (mot, bout de mot, ponctuation). « le chat dort . » vaut quelques tokens.
- **Prefill** : le serveur lit le prompt (le texte envoyé) en entier pour le préparer. Il se fait en bloc, sur tout le prompt.
- **Décodage** : le modèle génère la réponse token par token. C'est la partie lente par token.
- **Créneau (slot)** : une conversation que le serveur traite à la fois. `-np 3` = 3 créneaux.
- **`num_ctx`** : nombre de tokens qu'un créneau peut garder en mémoire (prompt + réponse). Ici 4096.
- **Cache KV** : mémoire où le modèle garde ce qu'il a déjà calculé sur les tokens précédents. Il occupe de la VRAM, proportionnellement au nombre de cellules (une cellule par token).
- **Cache de préfixe** : si le début d'un prompt a déjà été calculé, le serveur le réutilise au lieu de le recalculer. Pour l'éviter, chaque requête de la mesure commence par un texte différent. Sur Ollama 0.40.16, le serveur garde **plusieurs prompts** en mémoire vive (« cache state: 5 prompts ») et recharge celui dont le début commun est le plus long : un prompt déjà vu reste chaud même si un prompt sans rapport est passé entre-temps.
- **Troncature silencieuse (`--context-shift`)** : quand le contexte est plein, le serveur peut jeter d'anciens tokens et continuer, **sans erreur**. Le modèle répond alors sans avoir tout lu. D'où le repère secret ci-dessous.
- **Trois sortes de parallélisme** :
  - *logique* : plusieurs rôles ou appels indépendants dans la conception de l'agent, même s'ils s'exécutent l'un après l'autre ;
  - *de requêtes HTTP* : plusieurs requêtes envoyées en même temps au serveur ;
  - *matériel* : le GPU calcule réellement plusieurs choses à la fois. Envoyer des requêtes en même temps ne garantit pas du parallélisme matériel.
- **VRAM résidente** : tout le modèle est dans la mémoire du GPU. Ce n'est **pas** la même chose que « GPU utilisé à 100 % » : l'utilisation lue par `nvidia-smi` est un échantillon (part du temps où un noyau tournait à l'instant lu), pas une preuve de saturation.

## Trois quantités de tokens

| Quantité | Définition | Comment on l'obtient | Statut |
|---|---|---|---|
| **Annoncés** | tokens du prompt présentés au serveur | `prompt_eval_count` : **identique à froid et à chaud** (1 018 deux fois pour A), il ne reflète pas le cache | observé |
| **Recalculés** | tokens réellement traités en préremplissage | non fournis par l'API. **Mesure** : ligne `prompt eval time = X ms / N tokens` du journal du serveur. **Estimation** : `prompt_eval_duration` × débit à froid | mesure ou estimation, toujours dite |
| **Générés** | tokens de la réponse | `eval_count` | observé |
| **Préremplissage (durée)** | temps passé à lire le prompt | `prompt_eval_duration` : mélange le recalcul et les coûts du cache (rechargement, ≈ 30 ms au minimum pour 1 token) | observé |

- Le nombre de tokens **servis par le cache** n'est pas fourni : on le déduit en comparant « annoncés » et « recalculés (journal) ».
- L'estimation par la durée est **imparfaite** : le coût du cache en mémoire vive s'ajoute (≈ 90 ms de sauvegarde observés dans le journal). Elle surestime donc les tokens recalculés quand ils sont peu nombreux.
- Une ligne du journal n'est associée à une requête que si sa durée (arrondie à 0,01 ms) correspond à une seule requête ; sinon la phase écrit « ambigu » ou « absent », sans deviner.
- Le journal est une **mesure du serveur**, mais son format est interne à Ollama 0.40.16 : un autre format donnerait « absent », pas une valeur fausse.
- **`prompt_eval_count` n'est pas une preuve d'absence de troncature.** Le contrôle principal est le **repère secret** : chaque prompt commence par « Le code secret est KX-4821 » (un repère par requête) et demande de commencer la réponse par ce code. Si le début du prompt a été jeté, la réponse ne le contient plus. On le vérifie dans **chaque** réponse.

## Phases (durées en estimation)

| Phase | Contenu | Durée estimée |
|---|---|---|
| **P0** `environnement` | Lecture seule : `/api/ps`, mémoire GPU, contexte, journal | < 1 min |
| **P1** `comptage` | Tokens annoncés à froid ; calibrage de la taille des prompts ; cache multi-prompts (recalculés mesurés par le journal, estimés par la durée) | ≈ 3 min |
| **P2** `troncature` | Repère retrouvé à plusieurs tailles ; **témoin `num_ctx=8192` seul**, refusé si mémoire libre < 7 Gio, reporté sans forcer | ≈ 5 min |
| **P3** `debit` | Débits de prefill et de décodage, un seul créneau | ≈ 5 min |
| **P4** `concurrence`, NP=1 | Séquentiel contre concurrent, N = 1 à 4 | ≈ 40 min |
| **P5** `concurrence`, NP=3 | Idem, après passage à `-np 3` | ≈ 40 min |
| Total | | ≈ 1 h 40 de calcul (estimation) |

**Deux profils** (micro-benchmarks de charge) :

| Profil | Entrée | Sortie | Imite |
|---|---|---|---|
| `lecture` | 3 000 tokens | 48 | lire un long passage, répondre court |
| `redaction` | 1 000 tokens | 150 | recevoir peu, rédiger davantage |

**Protocole de la concurrence** : N = 1, 2, 3, 4 requêtes ; 5 répétitions ; pour chaque répétition, on exécute le **même travail** deux fois, en **séquentiel** (durée `T_seq`) puis en **concurrent** (durée `T_conc`), dans un **ordre mélangé** (graine fixe) pour que l'ordre ne favorise pas un mode. Une requête de **chauffe** est lancée avant et jetée. Chaque thread reçoit un **prompt distinct** (sinon le cache de préfixe fausserait la comparaison). Température 0, graine fixe, `think=False`.

L'**accélération** est S = `T_seq` / `T_conc`. S = 1 : aucun gain ; S > 1 : le concurrent est plus rapide.

## Règle de décision (écrite avant la mesure ; NP=3, N=3)

Le parallélisme est **retenu** seulement si les 7 critères sont vrais :

| # | Critère |
|---|---|
| 1 | S médian ≥ **1,25 pour la rédaction** et ≥ **1,05 pour la lecture** (S = T_séquence / T_simultané). Le seuil de la lecture est plus bas car les mesures du débit montrent que son gain est plafonné à ≈ 1,15 : préremplissage ≈ 6,3 s (484 tok/s, calcul qui ne se recouvre pas) contre décodage ≈ 1,5 s (31 tok/s) ; un seuil de 1,25 y était inaccessible. Modifié avant toute mesure de concurrence |
| 2 | S > 1 dans au moins 4 répétitions sur 5, pour chaque profil |
| 3 | Coefficient de variation < 10 % sur `T_conc` et sur `T_seq` (écart-type divisé par la moyenne : la mesure est stable) |
| 4 | Aucune erreur HTTP et repère retrouvé dans 100 % des réponses |
| 5 | `size_vram == size` dans `/api/ps`, avant **et** après chaque répétition (**contrôle principal** de résidence : le modèle est entièrement en VRAM) |
| 6 | Pic de VRAM ≤ 7,2 Gio (7 373 MiB) |
| 7 | `load_duration` ≤ 1 s dans chaque réponse (**indicateur complémentaire** : un rechargement du modèle serait lent) |

**Verdicts** :

- **retenu** : les 7 critères sont vrais ;
- **non retenu** : au moins un critère est faux ;
- **non concluant** : le journal du service ne confirme pas `-np 3` (on ne sait pas ce qui a été mesuré).

**NP=1** : S ≈ 1 est attendu (un seul créneau traite tout à la suite). C'est un **témoin de méthode** : si S s'en écartait nettement, la méthode serait suspecte.

**Si non retenu** : l'architecture des agents sera **multi-agents séquentielle**. Le parallélisme **logique** (rôles indépendants) sera quand même expliqué et mesuré, mais exécuté les uns après les autres.

## Commandes à exécuter par l'utilisateur

> Rien n'est lancé par l'assistant. Les commandes systemd ont été vérifiées en lecture seule (service géré par systemd, utilisateur `ollama`, journal lisible sans `sudo` pour le groupe `adm`). Chaque phase qui utilise le GPU affiche sa durée estimée et ne s'exécute qu'avec `--confirme`.

**Avant de commencer** : ferme le chat et toute application qui utilise la VRAM (navigateur avec accélération graphique, autre modèle Ollama…), pour que la mesure de pic ne soit pas faussée. La mémoire libre fluctue selon les autres processus du GPU : le témoin à 8192 est reporté si elle est inférieure à 7 Gio.

Depuis la racine du dépôt, une phase à la fois (`environnement` est en lecture seule) :

```bash
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase environnement
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase comptage --confirme
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase troncature --confirme
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase temoin --confirme       # seul, num_ctx = 8192
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase debit --confirme
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase concurrence --np-declare 1 --confirme   # P4
```

Pour réanalyser une mesure `comptage` déjà faite, sans GPU et sans toucher au journal brut (écrit `ollama_00_comptage_relecture.txt`) :

```bash
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase comptage --relecture
```

Le mode `--simulation` exécute le script avec un faux serveur, sans Ollama ni GPU (vérification du code seulement : ses chiffres n'ont aucune valeur de mesure).

**Passage à NP=3 (P5), via systemd.** Un seul réglage change : `OLLAMA_NUM_PARALLEL` (le `num_ctx` est déjà fixé par chaque requête). Un fichier `zz-ollama-models-location.conf` existe déjà (`OLLAMA_MODELS`) : il ne doit pas être touché.

```bash
sudo systemctl edit ollama
```

Dans l'éditeur, ajouter :

```ini
[Service]
Environment="OLLAMA_NUM_PARALLEL=3"
```

Puis :

```bash
sudo systemctl daemon-reload && sudo systemctl restart ollama
journalctl -u ollama --since "5 min ago" --no-pager | grep -o 'OLLAMA_NUM_PARALLEL:[0-9]*'
```

Lancer ensuite une requête de chauffe (la phase `concurrence` la fait), puis vérifier que le runner du modèle de langage a bien démarré avec 3 créneaux :

```bash
journalctl -u ollama --since "10 min ago" --no-pager | grep 'starting llama-server' | grep -o ' -c [0-9]* -np [0-9]*'
```

Attendu : ` -c 12288 -np 3`. (Une ligne `--embedding` concerne bge-m3 : à ignorer.) Sinon, **ne pas conclure** : le verdict sera « non concluant ». Le script relit lui-même ce journal et refuse de lancer les mesures si `-np` diffère de `--np-declare`.

```bash
.venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase concurrence --np-declare 3 --confirme
```

`--np-declare` indique au script la valeur que tu as configurée ; il ne la modifie pas.

**Retour à l'état initial** : supprimer seulement la surcharge, puis redémarrer. N'utilise pas `systemctl revert ollama` : il supprimerait aussi `zz-ollama-models-location.conf` et Ollama ne retrouverait plus les modèles.

```bash
sudo rm /etc/systemd/system/ollama.service.d/override.conf
sudo systemctl daemon-reload && sudo systemctl restart ollama
```

Vérifier avec le journal que `-np 1` est revenu. Pour décharger le modèle à tout moment : `ollama stop qwen3:8b`.

## Limites et risques

- Les durées, la taille du cache à NP=3 et la formule de contexte sont des **estimations, non mesurées**.
- La documentation d'Ollama a été lue sur la **branche principale**, pas sur la version **0.40.16** : un comportement décrit peut différer.
- La **VRAM est partagée avec le bureau** (438 MiB au repos) : le pic dépend de ce qui tourne à côté.
- En concurrence, les réponses peuvent ne pas être strictement identiques d'une exécution à l'autre (**non-déterminisme possible**), même à température 0.
- Les prompts sont **synthétiques** (texte pseudo-aléatoire plus un repère) : ils représentent mal un vrai agent (outils, historique, réponses structurées). Un bon résultat ici ne garantit pas un gain en situation réelle.
- Le contexte de 4096 tokens est fixé ; les autres tailles ne sont pas explorées, sauf le témoin à 8192.

## Ce qu'on en déduit

Toutes les phases ont été lancées (Ollama 0.40.16, GTX 1070, `qwen3:8b`, `num_ctx` 4096). Le bilan par phase suit ; la décision d'architecture est à la fin.

### Cache de préfixe (phase `comptage`, 1 requête par cas : trop mince pour un débit)

Observé sur Ollama 0.40.16 :
- `prompt_eval_count` ne baisse pas avec le cache (A : 1 018 à froid et à chaud) alors que la durée passe de 1 875 ms à 33 ms ; le journal indique `1 tokens` recalculé. Un compteur API seul ne suffit donc pas pour mesurer le cache.
- B (même début que A sur 80 %) coûte 471 ms contre ≈ 1 858 ms à froid ; le journal donne 203 tokens recalculés.
- Un prompt sans rapport (U) ne chasse pas B du cache : « B de nouveau » est chaud (32 ms), pas froid.
- Débit de préremplissage observé (journal : tokens recalculés ÷ durée) : ≈ 537 tokens/s sur les deux requêtes réellement froides de la 1ʳᵉ exécution (1 007 et 1 000 tokens), ≈ 446 à 463 sur des requêtes partielles de ≈ 200 tokens (2ᵉ exécution). L'écart vient du coût fixe du cache (≈ 30 ms) et de la profondeur du contexte, pas d'une instabilité prouvée. À refaire proprement dans la phase `debit`.
- **Une graine différente ne garantit pas un prompt froid.** La 2ᵉ exécution, relancée avec les mêmes graines, a trouvé ses prompts de calibrage et U déjà en cache (`lcp` = longueur complète dans le journal) : 1 token recalculé, alors que U était « sans rapport ». Les 11 tokens communs à tous les prompts (`lcp = 11` entre prompts sans rapport) n'y sont pour rien. Pour A, le serveur a rechargé le prompt gardé de B + sa réponse (`lcp = 808`) : 210 tokens recalculés, soit « partiel ».

### Obtenir une requête froide

1. **Graines décalées à chaque lancement** (`--decalage`, tiré au hasard et enregistré dans chaque ligne du journal) : aucun prompt n'est identique à celui d'un lancement précédent. C'est nécessaire, pas suffisant.
2. **Contrôle par le journal du serveur** : une requête est « froide » seulement si les tokens recalculés atteignent 95 % des tokens annoncés (« chaud » : ≤ 5 %, sinon « partiel »). Les requêtes qui ne le sont pas sont signalées et exclues du débit ; le débit n'utilise que les requêtes d'au moins 100 tokens recalculés.
3. **Si une garantie plus forte est nécessaire** : décharger le modèle (`keep_alive: 0`, déjà utilisé par la phase `temoin`) puis le recharger vide-t-il le cache de préfixe ? C'est plausible (le cache vit dans le processus du modèle) mais **non vérifié** : à tester une fois, en rejouant A après déchargement et en lisant le journal, sans redémarrer le service. Coût : un rechargement du modèle (≈ 2 s).

**Limite de reproductibilité** : à température 0 et graine fixe, la réponse d'une requête rejouée depuis le cache a divergé de celle à froid (A : 94 contre 58 tokens, divergence au 25ᵉ caractère ; B identique). Hypothèse non vérifiée : écart numérique quand le cache sert tout le prompt. Les réponses ne sont donc pas strictement reproductibles quand le cache intervient.

### Troncature (phase `troncature`, `num_ctx` 4096)

| Prompt annoncé | Repère retrouvé |
|---|---|
| 2 013 tokens | oui |
| 3 508 tokens | oui |
| 4 466 tokens | **non** (réponse inventée) |
| 5 918 tokens | **non** (réponse inventée) |

- Le journal affiche `WARN truncating input prompt limit=2050 prompt=4466 keep=4 new=2050` : Ollama coupe le prompt **avant** la lecture (il garde les 4 premiers tokens et la fin), `prompt_eval_count` vaut alors 2 050. Ce n'est pas le décalage de contexte.
- `truncated = 0` dans le journal à la libération du créneau **ne détecte pas** cette coupure.
- Le seuil se situe entre 3 508 et 4 466 tokens (non mesuré) ; la formule de la limite de 2 050 est inconnue.
- **Conséquence** : le repère de tête reste le contrôle de référence ; côté client, garder une marge nette sous 4 096 tokens et surveiller le `WARN` du journal.

### Témoin à `num_ctx` 8192 (phase `temoin`)

Mémoire libre 7 672 MiB (seuil 7 168). Prompt de 5 936 tokens intact, repère retrouvé, modèle entièrement en VRAM (`size_vram == size`), chargement 2,2 s, rechargement à 4 096 en 2,5 s. Un contexte plus grand règle la troncature mais coûte de la VRAM (voir ci-dessous).

### Débit (phase `debit`, 5 requêtes froides par profil)

| Profil | Préremplissage (tok/s) | CV | Décodage (tok/s) | CV |
|---|---|---|---|---|
| lecture | 484,3 | 0,4 % | 31,0 | 1,0 % |
| rédaction | 541,9 | 1,1 % | 32,1 | 0,4 % |

L'estimation de départ du préremplissage (≈ 250 tok/s) était deux fois trop basse ; celle du décodage (≈ 30) était juste. Conséquence calculée (pas mesurée) : en lecture, le préremplissage (≈ 6,3 s) domine le décodage (≈ 1,5 s) et ne se recouvre pas (il est limité par le calcul) ; le gain maximal de S est ≈ 1,15. En rédaction il est ≈ 1,9. D'où le seuil de 1,05 en lecture, fixé avant la concurrence.

### Concurrence (phase `concurrence`, 5 répétitions, NP=1 puis NP=3)

**NP=1 (témoin de méthode)** : S = 0,99 à 1,00 en lecture, 0,93 à 1,05 en rédaction ; les requêtes font la queue. Le bruit de la rédaction (CV 13,9 % à N=1, S de 0,76 à 1,21 à N=2) vient de la **longueur des réponses** : `eval_count` de 36 à 111 tokens (réponses terminées par `stop`, CV 20 à 25 %), alors que le débit de décodage est stable (CV ≈ 1 %) et que le préremplissage l'est aussi (aucun cache : 516 à 551 tok/s). Le S de chaque répétition est prédit à ±0,03 par les seuls nombres de tokens : les groupes « séquence » et « simultané » ont des prompts distincts, donc des longueurs différentes. La lecture est stable parce que la réponse est plafonnée à 48 tokens et que son préremplissage domine.

**NP=3** (`-c 12288 -np 3` confirmé par le journal) :

| Profil | N | S médian | S min–max | CV T_conc |
|---|---|---|---|---|
| lecture | 2 | 1,10 | 1,00–1,15 | 3,3 % |
| lecture | 3 | 1,11 | 1,10–1,15 | 1,8 % |
| lecture | 4 | 1,10 | 1,09–1,11 | 1,0 % |
| rédaction | 2 | 1,19 | 0,86–1,24 | 15,3 % |
| rédaction | 3 | 1,28 | 1,14–1,46 | 5,9 % |
| rédaction | 4 | 1,31 | 1,27–1,41 | 4,9 % |

- **Verdict de la règle (N=3) : retenu**, 7 critères sur 7. Lecture : S = 1,11 (seuil 1,05). Rédaction : S = 1,28 (seuil 1,25), CV T_conc 5,9 %, S > 1 dans 5 répétitions sur 5.
- Pic de VRAM : 7 022 MiB à N=3 et 7 050 MiB à N=4, contre 5 815 à 5 853 MiB à NP=1 ; seuil 7 373 MiB. Le modèle reste entièrement résident ; cela ne dit rien de l'utilisation du GPU.
- Débit de décodage par requête NP=1 → NP=3 : de -0 % à -11 % (au pire 28,8 contre 31,9 tok/s en rédaction à N=3). Sous concurrence, ce débit par requête n'est pas celui du GPU (entrelacement) et son CV monte à 30-60 % : à ne pas sur-interpréter.

**À nuancer** : la marge en rédaction est mince (1,28 contre 1,25 ; plage 1,14–1,46) ; le gain en lecture est faible (≈ 10 %, plafond ≈ 15 %) ; la marge de VRAM est d'environ 320 MiB ; les profils sont des micro-benchmarks synthétiques, pas de vrais agents. Les seuils du critère 1 ont été fixés par profil **avant** les mesures de concurrence, d'après les débits mesurés.

### Décision

Le parallélisme est **retenu au sens de la règle écrite**, mais comme un gain **modeste** (≈ 10 % en lecture, ≈ 25 à 30 % en rédaction à 3 requêtes). Pour le chapitre : une architecture multi-agents séquentielle reste la base, et le parallélisme est une option à mesurer de bout en bout avec les vrais agents avant de l'adopter. Rien ici ne doit être lu comme une promesse de gain.
