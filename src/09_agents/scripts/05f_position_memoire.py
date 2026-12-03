"""
09_agents — leçon 05, expérience 1 : où placer la mémoire structurée ? (protocole écrit AVANT la mesure)
========================================================================================================

    .venv/bin/python src/09_agents/scripts/05f_position_memoire.py                           # répétition à blanc (faux modèles)
    .venv/bin/python src/09_agents/scripts/05f_position_memoire.py --phase qwen --confirme --debug

Contexte. Dans la mesure 05c, M02, M05 et M06 échouent avec la mémoire structurée alors que la preuve est
dans le contexte. La trace montre que le dernier message est une observation de bruit et que Qwen répond
« non mentionné dans cette observation ». Hypothèse testée ici : la POSITION de la mémoire change la prise
en compte.

Variable unique : la position du bloc « Mémoire de la tâche » (le texte est celui de `contexte_structure`).
    A  position actuelle (message utilisateur, après la demande) ;
    B  message système dédié, juste après la consigne ;
    C  à la fin du dernier message utilisateur, après les observations (même suite de rôles que A) ;
    D  comme C, plus « Question : … » rappelée à la toute fin (sépare l'effet de la question de celui de la mémoire).
Le gabarit Ollama de qwen3:8b réunit les messages système dans le bloc système initial (`ollama show qwen3:8b
--template`) : en B, la mémoire se retrouve donc dans ce bloc, juste après la consigne. C'est ce que B teste.
Constantes : scénarios M02, M05, M06 (mêmes observations, mêmes 5 messages de bruit, même question), même
consigne, mêmes outils, qwen3:8b, 200 tokens maximum par sortie, lecture stricte, 4 pas, budget de contexte
= consigne + question + 1200 caractères (B retire 2 caractères ; C en change 0 ; D garde la mémoire de A et dépasse le budget du seul rappel).

Répétitions. (1) 5 répétitions par scénario et par position : 3 x 5 x 4 = 60 essais, température 0,5, graine =
numéro de répétition (1 à 5), identique pour A, B, C, D. (2) Ancrage : 1 essai par scénario et par position à
température 0 et graine 0 (12 essais, répétition 0), pour vérifier que l'échec observé en 05c (température 0)
se reproduit en A ; l'ancrage est rapporté à part et n'entre pas dans la décision.
Ordre fixe : répétition, scénario, position A, B, C, D ; l'ancrage vient après.

Mesures séparées (définies avant la mesure)
-------------------------------------------
- conservée : l'observation-preuve figure dans le bloc mémoire du contexte envoyé (non omise) ;
- présente : le texte de la preuve figure dans les messages envoyés ; elle diverge de « conservée » si la preuve
  n'apparaît que par un autre chemin (ex. dans le bruit) : on rapporte les deux ;
- correcte : mêmes critères `juger` que 05c (non modifiés) ;
- citée : la réponse nomme la preuve (identifiant ou nom de la fiche). Mesure descriptive et fragile : la consigne
  ne demande pas de citer ; elle n'entre pas dans la décision.

Règle de décision (sur « correcte », paires (scénario, répétition) : 15 par variante)
-------------------------------------------------------------------------------------
- « contrôle invalide » si, sur le premier contexte envoyé, A, C et D n'ont pas la même suite de rôles, si B n'a
  pas la même suite plus un message système en 2e place, ou si les lignes de mémoire diffèrent de A ;
- « négatif » si, pour la variante, les régressions (correcte seulement en A) sont significatives (test des signes
  exact unilatéral, p < 0,05 / 3 = 0,0167, Bonferroni sur B, C, D) ET dominent dans au moins 2 scénarios sur 3 ;
- « non discriminant » si A réussit au moins 12 fois sur 15 (rien à gagner) ;
- « retenu » si les gains sont significatifs (même seuil) ET dominent dans au moins 2 scénarios sur 3 ;
  (avec 0 régression : au moins 6 gains ; 1 régression : 9 ; 2 : 11 ; 3 : 13) ;
- sinon « indécis ».
Les 15 paires ne sont pas indépendantes (3 scénarios) et l'appariement par graine n'est pas causal : les
p-valeurs sont indicatives. Trois scénarios : aucune conclusion générale ; un échec de B, C et D n'établit pas que
la position est sans effet sur d'autres modèles ou tailles de contexte.

Limites. En C et D la mémoire est collée à la fin du message d'observation de bruit : un échec de C mélange « mémoire
en fin de prompt » et « mémoire fondue dans une observation ». Le contrôle des rôles porte sur la liste envoyée à
l'API, pas sur le prompt rendu par Ollama (B = mémoire dans le bloc système). La répétition à blanc (faux modèles) ne valide que la plomberie : écriture, contrôles, règle de décision.
Elle ne dit rien de Qwen. Chaque essai Qwen est écrit au fil de l'eau dans `agents_05f_essais_*.jsonl`.
--scenario n'existe qu'en répétition à blanc (aucune mesure Qwen non enregistrée).
Durée attendue de la phase Qwen : 4 à 8 minutes (72 essais, environ 150 appels).
"""

import argparse
import atexit
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_position as pos  # noqa: E402
from agents_modele import ModeleCompteur, ModeleScripte  # noqa: E402
from agents_scenarios_etat import SCENARIOS_M, normaliser  # noqa: E402
from agents_trace_etat import Trace, chemin_libre, rendre_texte  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
TXT_SORTIE = RACINE / "logs/09_agents/agents_05f_position.txt"
JSON_SORTIE = RACINE / "logs/09_agents/agents_05f_position.json"
SCENARIOS = ["M02", "M05", "M06"]
REPETITIONS = [1, 2, 3, 4, 5]
TEMPERATURE = 0.5


class FauxSensible:
    """Répétition à blanc : répond juste si la preuve est dans le contexte, quelle que soit sa position."""

    def __init__(self, scenario):
        self.scenario, self.vus = scenario, []

    def __call__(self, messages, dernier=False):
        self.vus.append(messages)
        texte = normaliser(" ".join(m["content"] for m in messages))
        ok = normaliser(self.scenario["preuve"]) in texte
        return json.dumps({"reponse": self.scenario["reponse_ideale"] if ok else "non mentionné"}, ensure_ascii=False)


class FauxDistrait(FauxSensible):
    """Comme Qwen en 05c : ne lit que le DERNIER message (ou un message système) ; la preuve noyée plus haut est ignorée."""

    def __call__(self, messages, dernier=False):
        self.vus.append(messages)
        visibles = [messages[-1]] + [m for m in messages if m["role"] == "system"][1:]
        ok = normaliser(self.scenario["preuve"]) in normaliser(" ".join(m["content"] for m in visibles))
        return json.dumps({"reponse": self.scenario["reponse_ideale"] if ok else "non mentionné"}, ensure_ascii=False)


def principal(args):
    sortie = []

    def dire(texte=""):
        print(texte)
        sortie.append(texte)

    scenarios = [s for s in SCENARIOS_M if s["id"] in SCENARIOS and (not args.scenario or s["id"] == args.scenario)]
    trace = None
    if args.debug:
        nom = chemin_libre(RACINE / "logs/09_agents", "agents_05f_trace", ".jsonl",
                           f"{time.strftime('%Y%m%d_%H%M%S')}_{args.phase}", aussi=(".txt",))
        trace = Trace(nom)
        lisible = nom.with_suffix(".txt")

        def ecrire():
            if lisible.exists():
                return
            with lisible.open("x", encoding="utf-8") as f:
                f.write(rendre_texte(trace.evenements) + "\n\n")
                for s in scenarios:
                    for r in REPETITIONS:
                        f.write(pos.comparer_positions(trace.evenements, s["id"], r) + "\n\n")
                if trace.incidents:
                    f.write("INCIDENTS DE TRACE :\n" + "\n".join(trace.incidents) + "\n")
            print(f"Trace debug : {nom} et {lisible}")
        atexit.register(ecrire)

    flot = None
    if args.phase == "qwen":
        flot = chemin_libre(RACINE / "logs/09_agents", "agents_05f_essais", ".jsonl", time.strftime("%Y%m%d_%H%M%S"))

    def essai(scenario, position, modele, repetition, ancrage=False):
        try:
            e = pos.lancer_position(scenario, position, modele, repetition, trace=trace)
            e["ancrage"] = ancrage
            if flot is not None:
                with flot.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in e.items() if k != "premier_contexte"}, ensure_ascii=False) + "\n")
            return e
        except BaseException as erreur:
            if trace is not None:
                trace.emettre(f"{scenario['id']}/{position}#{repetition}", "erreur", type=type(erreur).__name__,
                              message=str(erreur), pile=traceback.format_exc())
            raise

    jeux = {}
    if args.phase == "qwen":
        modeles = {r: ModeleCompteur("qwen3:8b", temperature=TEMPERATURE, graine=r) for r in REPETITIONS}
        jeux["qwen"] = lambda s, r: modeles[r]
    else:
        jeux["faux sensible"] = lambda s, r: FauxSensible(s)
        jeux["faux distrait"] = lambda s, r: FauxDistrait(s)

    resultats = {}
    for nom_jeu, fabrique_modele in jeux.items():
        dire(f"ÉTAPE 1 — {nom_jeu} : {len(scenarios)} scénarios x {len(REPETITIONS)} répétitions x 4 positions")
        essais = []
        for r in REPETITIONS:
            for s in scenarios:
                for p in pos.TOUTES:
                    e = essai(s, p, fabrique_modele(s, r), r)
                    essais.append(e)
                    dire(f"  {e['id']} {p} r{r} conservée={e['conservee']!s:5} présente={e['presente']!s:5} correcte={e['correcte']!s:5} "
                         f"citée={e['citee']!s:5} dernier={e['dernier_message_role']} réponse={str(e['reponse'])[:45]!r}")
        if args.phase == "qwen":
            ancre = ModeleCompteur("qwen3:8b", temperature=0, graine=0)
            for s in scenarios:
                for p in pos.TOUTES:
                    e = essai(s, p, ancre, 0, ancrage=True)
                    essais.append(e)
                    dire(f"  ancrage {e['id']} {p} correcte={e['correcte']!s:5} présente={e['presente']!s:5} réponse={str(e['reponse'])[:45]!r}")
        resultats[nom_jeu] = essais
        dire(f"\nÉTAPE 2 — comptages ({nom_jeu})")
        for p in pos.TOUTES:
            sel = [e for e in essais if e["position"] == p and not e["ancrage"]]
            dire(f"  {p} ({pos.POSITIONS[p]}) : conservée {sum(e['conservee'] for e in sel)}/{len(sel)}, présente {sum(e['presente'] for e in sel)}, "
                 f"correcte {sum(e['correcte'] for e in sel)}, citée {sum(e['citee'] for e in sel)}, "
                 f"plus petite marge au budget {min(e['budget_contexte'] - e['taille_max'] for e in sel)} caractères")
        for p in pos.TOUTES if args.phase == "qwen" else ():
            ancre_p = [e for e in essais if e["position"] == p and e["ancrage"]]
            dire(f"  ancrage (température 0) {p} : correcte {sum(e['correcte'] for e in ancre_p)}/{len(ancre_p)}")
        if not args.scenario:
            decision = pos.decider_position(essais)
            dire(f"  décision : {json.dumps(decision, ensure_ascii=False)}")
            resultats[nom_jeu + "_decision"] = decision
        dire(f"\nÉTAPE 3 — contrôles ({nom_jeu})")
        dire(f"  contexte <= budget (A, B, C) : {all(e['taille_max'] <= e['budget_contexte'] for e in essais if e['position'] != 'D')}")
        dire(f"  D <= budget + rappel : {all(e['taille_max'] <= e['budget_contexte'] + len(pos.RAPPEL) + len(next(s for s in scenarios if s['id'] == e['id'])['demande']) for e in essais if e['position'] == 'D')}")
        dire(f"  historiques intacts : {all(e['historique_intact'] for e in essais)}")
        dire(f"  suites de rôles et mémoire conformes : {not pos.controles_position(essais)} {pos.controles_position(essais)[:3]}")
        if args.phase == "qwen":
            tous = [*modeles.values(), ancre]
            dire(f"  coût : {sum(m.appels for m in tous)} appels, {sum(m.tokens_lus for m in tous)} tokens lus, "
                 f"{sum(m.secondes for m in tous):.0f} s")
        dire()
    if not args.scenario:
        if args.phase == "qwen":
            for liste in resultats.values():
                for e in liste if isinstance(liste, list) else []:
                    e.pop("premier_contexte", None)
            JSON_SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
            dire(f"Mesure écrite : {JSON_SORTIE}")
        if args.phase == "qwen" or not TXT_SORTIE.exists():
            TXT_SORTIE.write_text("\n".join(sortie) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["demo", "qwen"], default="demo")
    parser.add_argument("--confirme", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--scenario", choices=SCENARIOS)
    arguments = parser.parse_args()
    if arguments.phase == "qwen":
        if not arguments.confirme:
            sys.exit("Phase qwen : ajoute --confirme (72 essais, GPU).")
        if arguments.scenario:
            sys.exit("--scenario n'existe qu'en répétition à blanc : une mesure Qwen doit être enregistrée en entier.")
        if JSON_SORTIE.exists():
            sys.exit(f"{JSON_SORTIE} existe déjà : on n'écrase pas une mesure.")
    principal(arguments)
