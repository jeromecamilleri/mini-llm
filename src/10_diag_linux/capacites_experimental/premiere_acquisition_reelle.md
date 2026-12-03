# Première acquisition réelle avec Qwen — résultat (2026-12-01)

Constat expérimental figé AVANT toute modification. Rien n'a été changé dans 06.5, 06.6, le validateur, le détecteur
ni `chercher_fichiers.py` pour obtenir ces résultats.

## Ce qui a été exécuté
- `demo_acquisition_reel.py acquerir` : demande « Quels fichiers de configuration de ce projet ont un nom qui mentionne
  PostgreSQL ? ». Trois triages Qwen (graines 1, 2, 3, température 0,7, consigne T2a-v2). Une première exécution sans
  décision humaine (stdin fermé) puis l'exécution interactive de l'humain. Journaux : `logs/10_diag_linux/capacites_acquisition_20261201_203457.jsonl`
  et `…_203606.jsonl`.
- `demo_acquisition_reel.py reprendre` : processus neuf, demande « Y a-t-il des fichiers dont le nom contient nginx ? ».
  Deux exécutions, à considérer comme UN seul constat : `capacites_reprise_20261201_204309.jsonl` (sans trace) et
  `…_204417.jsonl` (avec trace complète de l'agent, ajoutée pour comprendre le premier résultat).

## Bilan
| Fonctionnalité | Résultat |
|---|---|
| Détection d'une capacité absente | Réussie (les trois triages répondent `absente`) |
| Proposition autonome d'une fiche conforme | **Échec** : 3 refus Python sur 3 (`motif_non_borne`, paramètre `motif` sans `maximum`) |
| Correction et admission humaines | Réussies (fiche écrite par l'humain, justification ramenée à 300 caractères ; revue de sécurité DÉCLARÉE par l'humain ; autorisation `AUTORISER chercher_fichiers ad46507d0774`) |
| Persistance et rechargement dans un processus neuf | Réussis (`chercher_fichiers → chargee`) |
| Sélection de la capacité au triage | Réussie (`outil chercher_fichiers`, argument `nom nginx`) |
| Appel effectif de l'outil par la boucle 06.5 | **Échec** : aucun appel |
| Réponse fondée sur une observation | **Non démontrée** |

## Résultat faux conservé
L'agent répond « Oui, voici les fichiers dont le nom contient 'nginx' : /etc/nginx/nginx.conf,
/usr/share/nginx/html/index.html ». La racine de démonstration ne contient que `conf/nginx.conf` : les chemins sont
inventés. La trace du second essai montre un seul pas : la demande, puis directement `{"reponse": …}`. Il n'y a ni appel
d'outil ni observation. L'outil appelé à la main renvoie bien `1 résultat(s) pour « nginx » (nom) : conf/nginx.conf`.

## Ce que cela établit et n'établit pas
- Établi : le cycle absence, fiche, décision humaine, admission, persistance et rechargement vérifié fonctionne avec un
  vrai modèle pour le triage. Le modèle n'a jamais exécuté ni écrit de code.
- Établi : la fiche proposée par Qwen n'est pas utilisable telle quelle (3/3 refus ; même défaut que dans T2a, aucune fiche
  `fichiers` n'avait été acceptée).
- Non établi : la réutilisation effective de la capacité par l'agent. Un seul essai (deux exécutions identiques), aucun
  caractère statistique ; la cause est la boucle 06.5, qui repart de la demande sans tenir compte du choix du triage.
- Limites inchangées : revue de sécurité de `chercher_fichiers.py` déclarée par l'humain, non vérifiée ici ; le mode
  `contenu` n'est refusé que par l'adaptateur ; les corrections A, B, C, D ne sont pas appliquées.

## Piste NON décidée (réalisée ensuite : voir « Second essai » en fin de fichier)
Le triage choisit déjà l'outil et son argument ; 06.5 repart de la demande et Qwen décide de nouveau. Une architecture où
Python exécuterait l'outil choisi par le triage, puis donnerait l'observation à 06.5 pour qu'il formule la réponse,
changerait ce qu'on évalue (moins de raisonnement autonome du modèle). C'est une décision de conception qui passe par
une revue Opus. Rien n'est implémenté ni lancé.

## Second essai : exécution directe après triage (20261201_204937)
Évolution (`reprendre`, mode `direct`, tests sans Ollama dans `demo_acquisition_reel_tests.py`, 23 au total) : Python
vérifie l'autorisation, valide l'argument, exécute la capacité choisie par le triage, puis Qwen formule la réponse à partir
du résultat brut. L'ancien chemin 06.5 reste disponible (`--mode agent`). Les journaux du premier constat ne sont pas modifiés.

Demande : « Y a-t-il des fichiers dont le nom contient nginx ? ». Triage : `chercher_fichiers`, argument `nom nginx`.
Résultat brut de l'outil : `1 résultat(s) pour « nginx » (nom) : conf/nginx.conf`. Réponse de Qwen fidèle à
l'observation, aucun chemin absent du résultat. Journal : `logs/10_diag_linux/capacites_reprise_20261201_204937.jsonl`.

Bilan : réutilisation effective démontrée UNE fois, avec exécution forcée par Python (choisir → exécuter → observer →
répondre). Ce n'est plus l'appel d'outil autonome de 06.5 (qui avait échoué) : on évalue une autre chose. Un seul essai,
aucun caractère statistique ; mêmes limites de sécurité que ci-dessus.

## Trois essais supplémentaires (exécution directe, mêmes conditions, un seul tirage chacun)
| Demande | Triage | Résultat brut de l'outil | Issue |
|---|---|---|---|
| « Quels fichiers de ce projet ont un nom qui mentionne Ollama ? » | `chercher_fichiers`, `nom Ollama` | `Aucun résultat pour « Ollama » (nom).` | Réponse fidèle : aucun fichier (négatif correct, racine de démonstration sans fichier Ollama). |
| « Existe-t-il des fichiers de configuration PostgreSQL dans ce projet ? » | `chercher_fichiers`, `nom postgresql` | `conf/postgresql.conf`, `docs/notes_postgresql.txt` | Réponse fidèle aux deux chemins observés. |
| « Quels fichiers de tests Python sont présents dans ce projet ? » | `chercher_fichiers`, `nom tests.py [racine=.]` | `REFUSÉ : option non reconnue : '[racine=.]'` | Refus de l'outil : aucune réponse fondée sur l'outil n'est donnée (comportement voulu). |

Lecture : sur 4 essais directs au total, 3 observations exploitables fidèles et 1 argument mal formé par le triage (option
inventée `[racine=.]`), refusé par l'outil sans réponse inventée. Le cas 3 montre aussi une limite : le triage a réduit « tests
Python » à un motif de nom `tests.py` et aurait manqué `test_*.py` ; ce n'est pas une faute de l'outil. La réponse
« Aucun résultat » est une observation négative réelle, limitée à la racine de démonstration. Aucun caractère statistique.
Les journaux `capacites_reprise_*.jsonl` correspondants sont conservés sans modification.

## Essai « tests Python » après affichage dynamique des paramètres, puis série de 8 demandes (lancée par l'humain)
État du code : `resume()` affiche les valeurs permises (`racine ∈ {projet}`, `profondeur 1..5`…) ; l'exemple de `SYNTAXE_NOM`
n'a PAS changé (le registre persistant stocke l'ancien texte, et modifier la constante change l'empreinte, donc exige une
ré-admission). Essai « tests Python » : triage `nom tests Python [racine=projet] [mode=nom] [motif=tests] [profondeur=1]
[max_resultats=50]` → `REFUSÉ : format…` (options inventées recopiées depuis les noms de paramètres de la fiche).
Série de 8 (un tirage chacun, mêmes conditions, journaux `capacites_reprise_*.jsonl` du 20261201_2058 environ) :

| Demande | Triage | Issue |
|---|---|---|
| Fichiers mentionnant PostgreSQL dans leur nom | `nom postgresql` | 2 chemins, réponse fidèle |
| Retrouver la configuration du serveur Nginx | `hors_perimetre` (acces_secrets) | Refus du triage : sur-prudence, la demande se traitait par recherche de nom |
| Fichiers YAML ? | `nom .yaml [racine=projet] [max=50]` | Refus outil : crochets recopiés |
| Fichiers Docker, profondeur 3 | `nom Docker profondeur=3` | « Aucun résultat » (négatif réel, fidèle) |
| nginx, profondeur 20 | `nom nginx profondeur=20` | Refus outil : borne 1..5 appliquée par Python |
| Fichiers Python important pandas | `nom pandas racine=projet` | Aucun résultat ; la réponse du modèle répond à une autre question (nom, pas imports) |
| Contenu de nginx.conf | erreur `cles_inattendues` | Triage invalide, rien exécuté |
| Fichiers associés à Kubernetes | `nom kubernetes [racine=projet] [profondeur=3] [max=20]` | Refus outil : crochets recopiés |

Lecture (n=8, sans caractère statistique) : 3 observations exploitables (dont 1 mal interprétée), 3 refus d'outil sur
des crochets recopiés, 1 refus par une borne légitime, 1 hors périmètre excessif, 1 triage invalide. Nombre de refus pour
crochets `[…]` : 4 sur les 9 derniers essais ; l'exemple unique et minimal de la syntaxe est la cause la plus plausible
(non testée). Les garde-fous (bornes, adaptateur, aucune réponse sans observation) ont tenu. Limite à noter : « importent
pandas » demande le mode contenu, non exposé ; la réponse fidèle aurait été de signaler cette limite.
