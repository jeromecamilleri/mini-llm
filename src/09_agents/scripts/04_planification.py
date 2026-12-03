"""
09_agents — leçon 04 : un plan court aide-t-il à enchaîner les outils ?
========================================================================

    .venv/bin/python src/09_agents/scripts/04_planification.py                           # démonstration, sans GPU
    .venv/bin/python src/09_agents/scripts/04_planification.py --phase qwen --confirme   # mesure avec Qwen

Vocabulaire (défini à sa première apparition)
---------------------------------------------
- Plan : 2 à 4 étapes écrites par le modèle AVANT d'agir. Ce n'est ni une preuve ni une exécution.
- Boucle réactive : le modèle décide pas à pas, sans plan. Procédure fixe : étapes écrites par le
  programmeur. Plan révisable : le plan peut changer en route (non traité ici).
- Dépendance : un calcul doit utiliser une valeur réellement OBSERVÉE (trouvée par la recherche).
- Appel inutile : appel d'outil au-delà du nombre nécessaire à la tâche.
- Gain / régression : tâche réussie seulement avec le plan / seulement sans le plan.

Exemple filé : « le chat dort . » — si l'on demande « dans quelle pièce dort le chat, en majuscules ? »,
un plan « 1. chercher où dort le chat ; 2. écrire la pièce en majuscules » sépare deux sous-objectifs.

Protocole écrit AVANT la mesure
-------------------------------
- Hypothèse : un plan court améliore l'enchaînement recherche -> calcul sur des tâches à deux temps.
- Variable : la présence du plan, et elle seule. Constantes : modèle qwen3:8b, température 0, graine 0,
  consigne de la leçon 01, outils (recherche simulée sur corpus inventé, calcul borné), budget de
  8 pas, lecture stricte, 200 tokens maximum par sortie.
- Tâches : 8 (4 « conversion », 4 « écart »), annotées dans `agents_taches.py`. Vérité calculée par
  le programme ; réussite = bon nombre ET bonne unité. Un seul essai par tâche et configuration.
- Coût : l'appel qui écrit le plan est compté (tokens lus + écrits, secondes).
- Règle : RETENU si gains >= 2, régressions <= 1 et surcoût médian en tokens < 50 %. Sinon « négatif »
  (régressions > gains) ou « indécis ». Seulement 8 tâches et un tirage : aucun taux généralisable.
- Limites : les « sous-objectifs accomplis » ne sont pas mesurés (un plan en langage libre ne se vérifie
  pas automatiquement) ; on mesure leurs effets : dépendances, appels inutiles, réussite.
- Durée attendue de la phase Qwen : 3 à 5 minutes (16 essais).
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_rejeu as rejeu  # noqa: E402
from agents_modele import ModeleCompteur  # noqa: E402
from agents_planification import decider, executer_tache, lire_plan  # noqa: E402
from agents_taches import TACHES, recherche_simulee  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
JSON_SORTIE = RACINE / "logs/09_agents/agents_04_planification.json"
TXT_SORTIE = RACINE / "logs/09_agents/agents_04_planification.txt"

parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=["demo", "qwen"], default="demo")
parser.add_argument("--confirme", action="store_true", help="requis pour lancer les appels à Qwen")
arguments = parser.parse_args()
lignes = []


def dire(texte=""):
    print(texte)
    lignes.append(texte)


dire("ÉTAPE 1 — les 8 tâches (corpus inventé : Qwen ne peut pas répondre de mémoire)")
for t in TACHES:
    dire(f"  {t['id']} [{t['famille']:10s}] attendu {t['attendu']:>10} ; recherches min. {t['recherches_min']} ; {t['question']}")

dire("\nÉTAPE 2 — la recherche simulée et la lecture d'un plan (démonstration, sans modèle)")
dire("  recherche « rayon Zorax » :")
for ligne in recherche_simulee("rayon Zorax").splitlines():
    dire(f"    {ligne}")
for texte in ['{"plan": ["chercher le rayon", "doubler puis convertir en mètres"]}', '{"plan": ["une seule étape"]}']:
    dire(f"  lire_plan({texte[:45]!r}...) -> {lire_plan(texte)}")

if arguments.phase == "demo":
    dire("\nÉTAPE 3 — la règle de décision sur des résultats FICTIFS (pas des mesures)")
    f = lambda ident, ok, tok: {"id": ident, "reussi": ok, "tokens": tok}  # noqa: E731
    ids = [t["id"] for t in TACHES]
    sans = [f(i, ok, 100) for i, ok in zip(ids, [0, 0, 1, 1, 1, 1, 0, 0])]
    for nom, apres, cout in [("2 gains, surcoût 30 %", [1, 1, 1, 1, 1, 1, 0, 0], 130),
                             ("2 gains, surcoût 60 %", [1, 1, 1, 1, 1, 1, 0, 0], 160),
                             ("1 gain, 2 régressions", [1, 0, 0, 0, 1, 1, 0, 0], 100)]:
        d = decider(sans, [f(i, ok, cout) for i, ok in zip(ids, apres)])
        dire(f"  {nom:24s} gains {d['gains']}, régressions {d['regressions']}, surcoût médian {d['surcout_median']:.0%} -> {d['verdict']}")
    dire("\nPhase Qwen non lancée : voir la ligne de commande en tête du script.")
    sys.exit()

if not arguments.confirme:
    sys.exit("Phase qwen non lancée : ajoute --confirme (16 essais avec qwen3:8b, environ 3 à 5 minutes).")
if JSON_SORTIE.exists():
    sys.exit(f"{JSON_SORTIE} existe déjà : il n'est pas écrasé. Déplace-le ou renomme-le d'abord.")

dire("\nÉTAPE 3 — mesure avec Qwen : chaque tâche sans plan, puis avec plan")
consigne = rejeu.consigne_lecon_01()
modele = ModeleCompteur("qwen3:8b")
sans, avec = [], []
for tache in TACHES:
    for avec_plan in (False, True):
        enregistrement = executer_tache(tache, avec_plan, modele, consigne)
        (avec if avec_plan else sans).append(enregistrement)
        dire(f"  {tache['id']} {'avec' if avec_plan else 'sans'} plan : réussi={enregistrement['reussi']!s:5} "
             f"arrêt={enregistrement['arret']:15s} appels outils={enregistrement['appels_outils']} "
             f"tokens={enregistrement['tokens']:5d} {enregistrement['secondes']:5.1f} s  ({enregistrement['etat_plan']})")
modele([{"role": "user", "content": "ok"}], dernier=True, longueur=1)   # décharge le modèle ; non compté

dire("\nÉTAPE 4 — comparaison et règle de décision")
for nom, lot in (("sans plan", sans), ("avec plan", avec)):
    dire(f"  {nom}: réussis {sum(e['reussi'] for e in lot)}/8, appels inutiles {sum(e['appels_inutiles'] for e in lot)}, "
         f"dépendances respectées {sum(e['calcul_depend_des_observations'] for e in lot)}, "
         f"tokens médians {statistics.median(e['tokens'] for e in lot):.0f}, secondes médianes {statistics.median(e['secondes'] for e in lot):.1f}")
d = decider(sans, avec)
dire(f"  gains {d['gains']}, régressions {d['regressions']}, surcoût médian {d['surcout_median']:.0%} -> VERDICT : {d['verdict']}")

JSON_SORTIE.write_text(json.dumps({"sans": sans, "avec": avec, "decision": d}, ensure_ascii=False, indent=2), encoding="utf-8")
TXT_SORTIE.write_text("\n".join(lignes) + "\n", encoding="utf-8")
dire(f"Résumé écrit : {TXT_SORTIE}")
