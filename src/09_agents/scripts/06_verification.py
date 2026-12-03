"""
09_agents — leçon 06 : peut-on refuser une réponse incorrecte avant de la présenter ?
======================================================================================

    .venv/bin/python src/09_agents/scripts/06_verification.py                           # 06.1 et 06.2, sans GPU
    .venv/bin/python src/09_agents/scripts/06_verification.py --phase qwen --confirme   # 06.3, avec Qwen
    .venv/bin/python src/09_agents/scripts/06_verification.py --phase qwen --confirme --variante souple   # 06.3b

Vocabulaire (défini à sa première apparition)
---------------------------------------------
- Réponse candidate : la réponse du modèle, avant qu'on la présente comme finale.
- Vérificateur : fonction Python qui applique des règles explicites à la candidate (`agents_verification.py`).
- Rejet : la candidate est refusée ; on ne présente rien. Correction : le modèle reçoit la raison du refus
  et a UNE chance de reformuler, dans le même budget de pas.
- Erreur détectée / manquée : réponse fausse refusée / acceptée. Faux rejet : réponse juste refusée.
- Source présente, valeur cohérente, justification relue : trois niveaux distincts (voir le module).

Exemple filé : « le chat dort . » — si la question demande « combien de minutes dort le chat ? » et que le
modèle répond « 3 heures », la règle d'unité refuse la réponse sans rien savoir du chat.

Les trois parties
-----------------
06.1 Vérification déterministe : des candidats écrits à la main, contrôlés par les règles. Aucun modèle.
06.2 Rejet et correction : la boucle contrôlée refuse la candidate puis, éventuellement, redemande (faux modèle).
06.3 Évaluation : mêmes 8 tâches, avec et sans vérificateur, avec Qwen (phase `qwen`).

Protocole de 06.3, écrit AVANT la mesure
----------------------------------------
- Hypothèse : le vérificateur réduit le nombre de réponses fausses présentées ; la correction en récupère
  une partie sans dégrader les bonnes réponses.
- Variable : le contrôle de la réponse, et lui seul. Constantes : qwen3:8b, température 0, graine 0, consigne
  de la leçon 01, outils (recherche simulée sur corpus inventé, calcul borné), budget de 8 pas, 8 tâches de
  la leçon 04 (A1–A4, B1–B4). Un seul essai par tâche et configuration.
- Configurations : `sans` ; `rejet` (vérificateur appliqué hors ligne au MÊME candidat que `sans`) ;
  `correction` (une chance de corriger). On vérifie que le premier candidat de `correction` est celui de `sans`.
- Mesures : réponses justes / fausses / aucune présentées ; erreurs détectées, manquées ; faux rejets ;
  corrections réussies ; réponses dégradées ; tokens et secondes.
- Règle : `rejet` RETENU si au moins 2 réponses fausses ne sont plus présentées et au plus 1 juste est
  perdue ; `correction` RETENUE si au moins 2 corrections réussies, au plus 1 réponse dégradée et surcoût
  total en tokens inférieur à 50 %. Sinon « négatif » (plus de pertes que de gains) ou « indécis ».
- Limites : 8 tâches, un tirage, corpus inventé, vérificateur qui ne lit pas le sens (une erreur
  cohérente avec des observations hors sujet passe). Aucun taux généralisable.
- Durée attendue : environ 2 minutes (16 essais au plus ; `rejet` ne coûte rien).

Variante `souple` (06.3b) — ajoutée APRÈS avoir vu le résultat de la variante `stricte`
--------------------------------------------------------------------------------------
La mesure stricte a donné un résultat NÉGATIF : la règle `nombre_non_observe` a refusé 6 réponses justes,
car Qwen convertit presque toujours « de tête » au lieu d'appeler `calculer`. La variante souple retire
cette seule règle ; tout le reste est identique (mêmes tâches, mêmes constantes, même règle de décision).
C'est une exploration APRÈS COUP sur les mêmes 8 tâches : elle montre ce que la règle coûtait, elle ne
confirme rien (un réglage choisi sur les tâches qui l'ont motivé est optimiste). Les fichiers de la mesure
stricte ne sont pas modifiés ; la variante écrit `agents_06_verification_souple.*`.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_rejeu as rejeu  # noqa: E402
from agents_boucle_controlee import boucle_controlee  # noqa: E402
from agents_experience_verification import (CAS, OUTILS, TRACES, appliquer_rejet, bilan, decider,  # noqa: E402
                                            executer_tache, etat)
from agents_modele import ModeleCompteur, ModeleScripte  # noqa: E402
from agents_taches import TACHES  # noqa: E402
from agents_verification import creer_verificateur, verifier  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=["demo", "qwen"], default="demo")
parser.add_argument("--variante", choices=["stricte", "souple"], default="stricte")
parser.add_argument("--confirme", action="store_true", help="requis pour lancer les appels à Qwen")
arguments = parser.parse_args()
SUFFIXE = "" if arguments.variante == "stricte" else "_souple"
JSON_SORTIE = RACINE / f"logs/09_agents/agents_06_verification{SUFFIXE}.json"
TXT_SORTIE = RACINE / f"logs/09_agents/agents_06_verification{SUFFIXE}.txt"
STRICT = arguments.variante == "stricte"
lignes = []
T = {t["id"]: t for t in TACHES}


def dire(texte=""):
    print(texte)
    lignes.append(texte)


dire("ÉTAPE 1 — 06.1 : candidats écrits à la main, contrôlés par des règles (aucun modèle, aucun GPU)")
dire(f"  {'cas':44s} {'réponse':30s} {'vraiment juste':14s} verdict")
accord = 0
for nom, identifiant, trace, reponse, attendus in CAS:
    verdict = verifier(T[identifiant]["question"], reponse, TRACES[trace])
    juste = etat(T[identifiant], reponse) == "juste"
    accord += verdict.codes == attendus
    dire(f"  {nom:44s} {reponse.strip()[:28]!r:30s} {str(juste):14s} {'accepté' if verdict.ok else 'REFUSÉ ' + ','.join(verdict.codes)}")
dire(f"  verdicts conformes à ce qui était écrit avant : {accord}/{len(CAS)}")
dire("  À lire : la conversion « de tête » est juste mais refusée (faux rejet) ; la planète erronée est fausse mais")
dire("  acceptée (erreur manquée) : le vérificateur contrôle la cohérence avec les observations, pas le sens.")

dire("\nÉTAPE 2 — 06.2 : rejet puis correction, faux modèle (A1 : « diamètre de Zorax en mètres »)")
chercher = '{"outil": "chercher", "argument": "rayon Zorax"}'
calculer = '{"outil": "calculer", "argument": "2400*2*1000"}'
for titre, sorties, corrections in [
        ("sans correction, unité fausse", [chercher, calculer, '{"reponse": "4 800 000 km"}'], 0),
        ("une correction, réussie", [chercher, calculer, '{"reponse": "4 800 000 km"}', '{"reponse": "4 800 000 m"}'], 1),
        ("une correction, mais même erreur", [chercher, calculer, '{"reponse": "4 800 000 km"}', '{"reponse": "4 800 000 km"}'], 1)]:
    faux = ModeleScripte(sorties)
    reponse, trace, arret = boucle_controlee(T["A1"]["question"], "consigne", OUTILS, faux,
                                             verificateur=creer_verificateur(T["A1"]["question"]), max_corrections=corrections)
    dire(f"  {titre:34s} -> arrêt {arret:8s} réponse {reponse!r:16s} appels modèle {len(faux.vus)}")
    if corrections and len(faux.vus) > 3:
        dire(f"      message envoyé pour corriger : {faux.vus[3][-1]['content']}")

if arguments.phase == "demo":
    dire("\nPhase Qwen (06.3) non lancée : voir la ligne de commande en tête du script.")
    sys.exit()

if not arguments.confirme:
    sys.exit("Phase qwen non lancée : ajoute --confirme (16 essais au plus avec qwen3:8b, environ 2 minutes).")
if JSON_SORTIE.exists():
    sys.exit(f"{JSON_SORTIE} existe déjà : il n'est pas écrasé. Déplace-le ou renomme-le d'abord.")

dire(f"\nÉTAPE 3 — 06.3 (variante {arguments.variante}) : mesure avec Qwen, mêmes 8 tâches ; `sans` puis `correction`, `rejet` hors ligne")
consigne = rejeu.consigne_lecon_01()
modele = ModeleCompteur("qwen3:8b")
sans, rejet, correction = [], [], []
for tache in TACHES:
    s = executer_tache(tache, modele, consigne)
    r = appliquer_rejet(tache, s, STRICT)
    c = executer_tache(tache, modele, consigne, corrections=1, controle_observe=STRICT)
    sans.append(s), rejet.append(r), correction.append(c)
    dire(f"  {tache['id']} sans : {s['etat']:6s} {str(s['reponse'])[:34]!r:38s} | rejet : {r['etat']:6s} {','.join(r['codes']) or '-':26s} "
         f"| correction : {c['etat']:6s} (1er candidat {c['etat_candidat']}, refus {','.join(c['codes_premier_candidat']) or '-'}) "
         f"tokens {s['tokens']}/{c['tokens']}")
modele([{"role": "user", "content": "ok"}], dernier=True, longueur=1)   # décharge le modèle ; non compté

dire("\nÉTAPE 4 — comparaison et règle de décision")
b = bilan(sans, rejet, correction)
d = decider(b)
for nom in ("sans", "rejet", "correction"):
    dire(f"  {nom:10s}: justes {b[nom]['juste']}, fausses {b[nom]['fausse']}, aucune {b[nom]['aucune']}")
dire(f"  vérificateur sur les candidats de `sans` : erreurs détectées {b['erreurs_detectees']}, manquées {b['erreurs_manquees']}, faux rejets {b['faux_rejets']}")
dire(f"  correction : réussies {b['corrections_reussies']}, réponses dégradées {b['reponses_degradees']} ; "
     f"premier candidat identique à `sans` : {b['premier_candidat_identique']}/{len(TACHES)}")
dire(f"  coût : tokens sans {b['tokens']['sans']}, correction {b['tokens']['correction']} (surcoût {d['surcout_tokens']:.0%}) ; "
     f"secondes sans {b['secondes']['sans']}, correction {b['secondes']['correction']}")
dire(f"  VERDICT rejet : {d['rejet']} (fausses évitées {d['fausses_evitees']}, justes perdues {d['justes_perdues']})")
dire(f"  VERDICT correction : {d['correction']}")

JSON_SORTIE.write_text(json.dumps({"sans": sans, "rejet": rejet, "correction": correction, "bilan": b, "decision": d},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
TXT_SORTIE.write_text("\n".join(lignes) + "\n", encoding="utf-8")
dire(f"Résumé écrit : {TXT_SORTIE}")
