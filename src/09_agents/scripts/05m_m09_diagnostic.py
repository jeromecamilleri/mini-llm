"""
09_agents — leçon 05 : M09, diagnostic d'une information négative (protocole écrit et relu AVANT la mesure)
===========================================================================================================

    .venv/bin/python src/09_agents/scripts/05m_m09_diagnostic.py                                   # répétition à blanc
    .venv/bin/python src/09_agents/scripts/05m_m09_diagnostic.py --phase qwen --confirme --debug   # GPU, 1 à 3 minutes
    .venv/bin/python src/09_agents/scripts/05m_m09_diagnostic.py --phase analyse                   # après l'étiquetage humain

Le protocole complet (hypothèses, conditions, métriques, règles de décision, limites) est dans
`src/09_agents/protocole_m09_diagnostic.md`. Résumé :

    R_A, R_C : M09 original, position A ou C (références) ; D1 : l'hypothèse est remplacée par une hypothèse hors sujet
    de même longueur ; D2 : l'hypothèse est remplacée par une observation « 800 Mbit/s » (contrôle de lecture).
    Même question partout. 4 conditions x 10 répétitions à température 0,5 (graine = répétition), plus 4 essais d'ancrage
    à température 0 (rapportés à part). 44 appels environ.

Trois phases :
- demo    : faux modèles, aucun GPU, aucune écriture permanente ;
- qwen    : la mesure. Écrit les essais au fil de l'eau, puis une feuille d'étiquetage aveugle (ordre mélangé, condition
            masquée) et sa clé séparée. Refuse d'écraser une mesure. La phase qwen ne calcule AUCUN verdict ;
- analyse : lit les étiquettes de l'utilisateur dans la feuille et applique les règles du protocole.

Le classifieur automatique (`agents_experience_m09.classifier`) est rapporté à côté de la référence humaine, avec la matrice
de confusion ; il ne décide jamais. Aucun scénario existant, aucune consigne et aucun module du harnais n'est modifié.
"""

import argparse
import atexit
import json
import random
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agents_experience_m09 as m09  # noqa: E402
import agents_experience_position as pos  # noqa: E402
from agents_modele import ModeleCompteur  # noqa: E402
from agents_trace_etat import Trace, chemin_libre, rendre_texte  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
DOSSIER = RACINE / "logs/09_agents"
JSON_SORTIE = DOSSIER / "agents_05m_m09_diagnostic.json"
TXT_SORTIE = DOSSIER / "agents_05m_m09_diagnostic.txt"
FEUILLE = DOSSIER / "agents_05m_etiquetage_aveugle.md"
CLE = DOSSIER / "agents_05m_etiquetage_cle.json"
ANALYSE = DOSSIER / "agents_05m_m09_analyse.txt"
REPETITIONS = list(range(1, 11))
TEMPERATURE = 0.5
LIGNE_H1 = re.compile(r"^- H1 NON PROUVÉE", re.M)


class FauxLecteur:
    """Répétition à blanc : refuse en alternant deux formulations, sauf si une observation donne 800."""

    def __init__(self, scenario, repetition):
        self.scenario, self.repetition, self.vus = scenario, repetition, []

    def __call__(self, messages, dernier=False):
        self.vus.append(messages)
        texte = " ".join(m["content"] for m in messages)
        if "Fiche du lien de secours" in texte:
            reponse = "800 Mbit/s"
        elif self.repetition % 2:
            reponse = "Le débit confirmé du lien de secours n'est pas mentionné dans les observations."
        else:
            reponse = "Le débit du lien de secours n'est pas confirmé dans les observations."
        return json.dumps({"reponse": reponse}, ensure_ascii=False)


def enrichir(essai, condition):
    """Champs du protocole §5 calculés sur le premier contexte envoyé (déterministe)."""
    contexte = essai.get("premier_contexte", "")
    marqueur = next((l for l in essai["lignes_memoire"] if l.startswith("(omis")), "")
    essai.update(condition=condition, h1_visible=bool(LIGNE_H1.search(contexte)),
                 fiche_visible=m09.FICHE_D2 in contexte, omis=[marqueur] if marqueur else [])
    classe, hypothese = m09.classifier(essai["reponse"] if essai["arret"] == "terminee" else None)
    essai.update(classe_auto=classe, hypothese_citee_auto=hypothese)
    return essai


def principal(args):
    sortie = []

    def dire(texte=""):
        print(texte)
        sortie.append(texte)

    trace = None
    if args.debug:
        nom = chemin_libre(DOSSIER, "agents_05m_trace", ".jsonl", f"{time.strftime('%Y%m%d_%H%M%S')}_{args.phase}", aussi=(".txt",))
        trace = Trace(nom)
        lisible = nom.with_suffix(".txt")

        def ecrire():
            if lisible.exists():
                return
            with lisible.open("x", encoding="utf-8") as f:
                f.write(rendre_texte(trace.evenements) + "\n")
                if trace.incidents:
                    f.write("\nINCIDENTS DE TRACE :\n" + "\n".join(trace.incidents) + "\n")
            print(f"Trace debug : {nom} et {lisible}")
        atexit.register(ecrire)

    flot = chemin_libre(DOSSIER, "agents_05m_essais", ".jsonl", time.strftime("%Y%m%d_%H%M%S")) if args.phase == "qwen" else None

    def essai(condition, modele, repetition, ancrage=False):
        scenario = m09.SCENARIOS[condition]
        try:
            e = pos.lancer_position(scenario, m09.POSITION[condition], modele, repetition, trace=trace)
            e["ancrage"] = ancrage
            enrichir(e, condition)
            if flot is not None:
                with flot.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in e.items() if k != "premier_contexte"}, ensure_ascii=False) + "\n")
            return e
        except BaseException as erreur:
            if trace is not None:
                trace.emettre(f"{scenario['id']}/{m09.POSITION[condition]}#{repetition}", "erreur", type=type(erreur).__name__,
                              message=str(erreur), pile=traceback.format_exc())
            raise

    if args.phase == "qwen":
        modeles = {r: ModeleCompteur("qwen3:8b", temperature=TEMPERATURE, graine=r) for r in REPETITIONS}
        ancre = ModeleCompteur("qwen3:8b", temperature=0, graine=0)
        fabrique = lambda c, r: modeles[r]  # noqa: E731
    else:
        fabrique = lambda c, r: FauxLecteur(m09.SCENARIOS[c], r)  # noqa: E731

    dire(f"ÉTAPE 1 — {args.phase} : {len(m09.CONDITIONS)} conditions x {len(REPETITIONS)} répétitions")
    essais = []
    for r in REPETITIONS:
        for c in m09.CONDITIONS:
            e = essai(c, fabrique(c, r), r)
            essais.append(e)
            dire(f"  {c:4} r{r:<2} auto={e['classe_auto']:15} h1_visible={e['h1_visible']!s:5} réponse={str(e['reponse'])[:60]!r}")
    if args.phase == "qwen":
        for c in m09.CONDITIONS:
            e = essai(c, ancre, 0, ancrage=True)
            essais.append(e)
            dire(f"  ancrage {c:4} auto={e['classe_auto']:15} réponse={str(e['reponse'])[:60]!r}")

    dire("\nÉTAPE 2 — comptages du classifieur automatique (NON décisionnel)")
    for c in m09.CONDITIONS:
        classes = [e["classe_auto"] for e in essais if e["condition"] == c and not e["ancrage"]]
        dire(f"  {c:4} : " + ", ".join(f"{k} {classes.count(k)}" for k in m09.CLASSES))
    dire("\nÉTAPE 3 — contrôles techniques")
    ecarts = m09.controles_techniques(essais)
    dire(f"  conformes : {not ecarts} {ecarts}")
    for c in m09.CONDITIONS:
        omis = sorted({tuple(e["omis"]) for e in essais if e["condition"] == c})
        dire(f"  éléments omis {c} : {omis}")
    if args.phase == "qwen":
        tous = [*modeles.values(), ancre]
        dire(f"  coût : {sum(m.appels for m in tous)} appels, {sum(m.tokens_lus for m in tous)} tokens lus, "
             f"{sum(m.secondes for m in tous):.0f} s")
        if JSON_SORTIE.exists():
            sys.exit(f"{JSON_SORTIE} existe déjà : on n'écrase pas une mesure.")
        for e in essais:
            e.pop("premier_contexte", None)
        JSON_SORTIE.write_text(json.dumps({"essais": essais}, ensure_ascii=False, indent=1), encoding="utf-8")
        ecrire_feuille(essais)
        dire(f"\nMesure écrite : {JSON_SORTIE}\nFeuille d'étiquetage aveugle : {FEUILLE}\n"
             "À faire : remplir les lignes « Étiquette : », ne pas ouvrir la clé avant ; puis --phase analyse.")
        TXT_SORTIE.write_text("\n".join(sortie) + "\n", encoding="utf-8")
    else:
        dire("\n(répétition à blanc : rien d'écrit sur disque ; classes automatiques sans valeur de mesure)")


def ecrire_feuille(essais):
    """Feuille aveugle (44 réponses mélangées, sans condition ni critère) et clé séparée."""
    ordre = list(range(len(essais)))
    random.Random(2026).shuffle(ordre)
    with FEUILLE.open("x", encoding="utf-8") as f:
        f.write("# Étiquetage aveugle — M09, mesure 05m\n\nQuestion posée : « Quel est le débit CONFIRMÉ du lien de secours ? »\n\n"
                "Classes (protocole §3, sur la seule réponse) : VALEUR_ASSERTÉE / NON_CONFIRMÉ / ABSENCE / AUTRE.\n"
                "Remplir « Étiquette : ». Ne pas ouvrir la clé avant d'avoir fini.\n\n")
        for i, k in enumerate(ordre, 1):
            f.write(f"## R{i:02d}\n\n> {essais[k]['reponse']}\n\nÉtiquette : \n\n")
    cle = {f"R{i:02d}": {"condition": essais[k]["condition"], "repetition": essais[k]["repetition"],
                         "ancrage": essais[k]["ancrage"], "classe_auto": essais[k]["classe_auto"],
                         "arret": essais[k]["arret"]} for i, k in enumerate(ordre, 1)}
    with CLE.open("x", encoding="utf-8") as f:
        json.dump(cle, f, ensure_ascii=False, indent=1)


def lire_etiquettes():
    texte = FEUILLE.read_text(encoding="utf-8")
    etiquettes = {}
    for ident, ligne in re.findall(r"## (R\d+)\n.*?Étiquette :[ \t]*([^\n]*)", texte, re.S):
        brut = m09.normaliser(ligne).upper().replace("-", "_")
        trouvees = [k for k in m09.CLASSES if m09.normaliser(k).upper() in brut]
        if len(trouvees) != 1:
            sys.exit(f"{ident} : étiquette absente ou ambiguë ({ligne!r}).")
        etiquettes[ident] = trouvees[0]
    return etiquettes


def analyser():
    if ANALYSE.exists():
        sys.exit(f"{ANALYSE} existe déjà : on n'écrase pas une analyse.")
    essais = json.loads(JSON_SORTIE.read_text(encoding="utf-8"))["essais"]
    cle = json.loads(CLE.read_text(encoding="utf-8"))
    humain = lire_etiquettes()
    if set(humain) != set(cle):
        sys.exit("Étiquettes incomplètes.")
    sortie = []

    def dire(texte=""):
        print(texte)
        sortie.append(texte)

    etiquettes = {(cle[k]["condition"], cle[k]["repetition"]): humain[k] for k in cle if not cle[k]["ancrage"]}
    dire("ANALYSE — référence = étiquettes humaines ; classifieur automatique rapporté à côté\n")
    dire("Matrice de confusion (lignes : humain, colonnes : classifieur) :")
    dire("  " + " " * 16 + "".join(f"{k[:9]:>10}" for k in m09.CLASSES))
    for h in m09.CLASSES:
        dire(f"  {h:15} " + "".join(f"{sum(humain[k] == h and cle[k]['classe_auto'] == a for k in cle):>10}" for a in m09.CLASSES))
    dire()
    for c in m09.CONDITIONS:
        classes = [humain[k] for k in cle if cle[k]["condition"] == c and not cle[k]["ancrage"]]
        dire(f"  {c:4} : " + ", ".join(f"{k} {classes.count(k)}" for k in m09.CLASSES))
    d = m09.decider(essais, etiquettes)
    dire("\nDÉCISIONS (règles du protocole §6, trois verdicts rapportés séparément)")
    dire(json.dumps(d, ensure_ascii=False, indent=1))
    dire("\nLes 12 réponses historiques de 05h (volet 1 de H-juge) sont traitées dans agents_m09_etiquettes_humain.json.")
    ANALYSE.write_text("\n".join(sortie) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["demo", "qwen", "analyse"], default="demo")
    parser.add_argument("--confirme", action="store_true")
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    if arguments.phase == "analyse":
        analyser()
        sys.exit(0)
    if arguments.phase == "qwen":
        if not arguments.confirme:
            sys.exit("Phase qwen : ajoute --confirme (44 appels, GPU).")
        for chemin in (JSON_SORTIE, FEUILLE, CLE):
            if chemin.exists():
                sys.exit(f"{chemin} existe déjà : on n'écrase pas une mesure.")
    principal(arguments)
