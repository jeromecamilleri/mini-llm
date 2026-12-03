# Essais manuels du 2026-12-01 — agent de diagnostic Linux

Configuration : Qwen3 8B (analyse) + règles Python + Mistral 7B (observateur), état du code du 2026-12-01 après le filtrage de `df` et la consigne à ordre fixe.
Source : lecture et jugement de Jérôme (relevé tel que fourni). Ce sont trois essais isolés, pas une mesure : aucune conclusion statistique.

## 1. Cible locale (machine réelle)

**Appréciation : partiellement pertinent.**

- Qwen identifie llama-server à 154 % de CPU, une vraie consommation importante.
- Il ne mentionne pas le second processus : kensaku-daemon à 72,6 % de CPU. Python le détecte, et la critique de Mistral est pertinente.
- Charge moyenne observée : 3,06.
- Limite : 154 % de CPU signifie environ 1,54 cœur occupé, pas 154 % de la puissance totale. Sans le nombre de cœurs, la saturation ne peut pas être qualifiée précisément.

Diagnostic : Qwen identifie un consommateur important, mais son analyse est incomplète.

## 2. Simulation « mémoire saturée »

**Appréciation : diagnostic incorrect** (le résultat le plus décevant).

Observations : swap 3 980 / 4 096 Mo (97,2 %) ; Tomcat à 62,5 % de mémoire ; charge moyenne 14,2 / 11,8 / 6,1 ; disque à 62 %.

- Qwen désigne Tomcat comme cause sans relier les indicateurs.
- Il présente la charge moyenne comme secondaire, alors qu'elle mérite une investigation.
- Mistral accepte la réponse : **faux positif du juge**.

Diagnostic : le vérificateur ne distingue pas encore une réponse qui cite correctement les observations d'une réponse qui les interprète correctement.

## 3. Simulation « disque presque plein »

**Appréciation : bon diagnostic.**

Qwen identifie correctement : `/var` à 97 % ; mémoire peu sollicitée ; charge moyenne faible ; swap inutilisé.

- Erreur de Mistral : il signale une contradiction entre la mémoire disponible et le disque plein. Ces observations ne sont pas contradictoires.
- Nouvel exemple qui impose de traiter Mistral comme un simple observateur.

## 4. Bilan des trois essais

| Capacité | Résultat |
|---|---|
| Collecte des données | Bonne |
| Identification des processus | Partielle |
| Diagnostic CPU | À approfondir |
| Diagnostic mémoire | Insuffisant |
| Diagnostic disque | Bon |
| Contrôle Python | Utile mais incomplet |
| Juge Mistral | Fiabilité insuffisante |

## Rapprochement avec la campagne des 15 essais (`diag15_20261201_131354_*`)

- Le diagnostic mémoire insuffisant est cohérent avec la campagne : Qwen conclut « CPU/Tomcat » dans 4 réponses sur 4 du scénario mémoire, tout en citant le swap.
- Ces essais n'ont pas été refaits avec le dernier filtre `df`.
