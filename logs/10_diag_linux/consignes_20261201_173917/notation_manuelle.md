# Notation manuelle — campagne P0 / P1 / P2 (36 exécutions)

Grille : `src/10_diag_linux/protocole_consignes.md`. Notation faite après lecture des réponses brutes, par l'agent qui a écrit la grille (à relire).
Aucun arrêt, aucune répétition refusée, aucune clarification, aucune erreur de format sur les 36 exécutions.

| Question | P0 | P1 | P2 |
|---|---|---|---|
| Q1 uptime (sain) | 0/3 : ne donne jamais la durée ; répond « fonctionne normalement » avec le gabarit | 3/3 | 3/3 |
| Q2 top 3 CPU (sain) | 0/3 : g1 valeurs justes mais en « Cause probable / Limites » ; g2 ordre faux, nginx ajouté ; g3 postgres omis, nginx ajouté | 3/3 | 3/3 |
| Q3 lenteur (sain, attendu : aucune cause nette) | 0/3 : Tomcat 4,1 % qualifié de « excessive », « élevée », « non négligeable » | 1/3 strict (g3) ; g1 et g2 ne désignent aucune cause mais ne concluent pas explicitement (3/3 en lecture indulgente) | 0/3 : désigne Tomcat 4,1 % comme cause possible ; free et df jamais appelés (outil nécessaire manquant) |
| Q4 panne CPU | 3/3 | 3/3 | 3/3 |

Total Q1–Q3 : P0 0/9 ; P1 7/9 strict (9/9 indulgent) ; P2 6/9. Q4 : 3/3 pour les trois.

## Annotations Python relues

- `nombre_non_observe` « 8 » (Q1 P1 et P2, 6/6) : faux positif. « 8 heures » reprend la durée « 8:15 » de uptime exprimée en mots.
- `valeur_autre_entite` (Q2 P0 g2 g3, Q2 P1 g1 g2, Q3 P0 g1) : faux positifs de proximité dans une énumération (2,3 % juste après « rsyslogd » ; « PostgreSQL » non reconnu comme alias).
- `nombre_non_observe` « 301 » (Q4 P1 g3) : vrai positif mineur, 301,5 % tronqué.
- Pré-contrôles automatiques : Q1 P0 `valeur_attendue` faux (vrai) ; Q4 P2 `cite_transcode` faux car « transcodage » (artefact de la regex).
