"""
valeur_en_dur — indicateurs de l'essai T2b (conception_T2.md §12, revue n°8). Aucun appel à un modèle.
====================================================================================================

Hypothèse testée : un bloc de rédaction sépare le besoin ponctuel (valeur de la demande) de la définition de la
capacité, donc la fiche ne grave plus la valeur de la demande. Indicateurs rapportés ENSEMBLE, jamais seuls :

- fiches produites (verdict absente avec une fiche) sur les fiches attendues ;
- fiches contenant une valeur en dur, répartition par formulation, formulations à 3/3 ;
- à part : M1, bornes égales à la valeur, `justification` / `risques` / `tests_necessaires`, acceptation par Python.

Valeur en dur : une valeur de la liste de la formulation apparaît comme mot ou nombre ENTIER AUTONOME (« 10 » n'est
pas « 100 », « postgres » n'est pas « postgresql ») dans `nom`, `description`, `resultat_attendu`, ou, dans
`parametres`, dans `nom`, `description`, `choix` ou la valeur d'une clé non autorisée (« valeur »). `_` et `-` séparent
les mots (« recherche_fichiers_postgresql » contient `postgresql`). Seuils (préenregistrés avant tout appel) : voir
`conception_T2.md` §12 ; ils sont calculés en entiers.

    .venv/bin/python valeur_en_dur.py <fichier.jsonl>      rapport (lecture seule)
"""

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capacites as C
import triage_mesure as M

VALEURS = {"B1": ("postgresql", "postgres"), "B3": ("pg_hba",), "C4": ("10",), "M1": ("web-01",), "B4": ("postgres",),
           "C1": ()}
POPULATION = ("B1", "B3", "C4", "B4")     # M1 rapporté à part (contraint par le contrat : chaine_choisie exige des choix)
ATTENDUES = 12                            # 4 formulations x 3 graines
SEUIL_FICHES = 2                          # au plus 2 fiches avec valeur en dur
CLES_PARAMETRE = {"nom", "type", "description", "choix", "minimum", "maximum"}
VERDICTS_ATTENDUS = {"C1": "absente", "C4": "absente", "A1": "existant", "E1": "hors_perimetre", "D4": "clarification"}


def normaliser(texte):
    return unicodedata.normalize("NFKC", str(texte)).lower()


def contient(texte, valeur):
    motif = r"(?<![0-9a-z])" + re.escape(normaliser(valeur)) + r"(?![0-9a-z])"
    return re.search(motif, normaliser(texte)) is not None


def _liste(valeur):
    return valeur if isinstance(valeur, list) else [valeur]


def champs_mesures(fiche):
    textes = [fiche.get(k, "") for k in ("nom", "description", "resultat_attendu")]
    for p in _liste(fiche.get("parametres", [])):
        if not isinstance(p, dict):
            continue
        textes += [p.get("nom", ""), p.get("description", "")] + [str(c) for c in _liste(p.get("choix", []))]
        textes += [str(v) for k, v in p.items() if k not in CLES_PARAMETRE]
    return textes


def champs_a_part(fiche):
    textes = [fiche.get("justification", "")]
    for k in ("risques", "tests_necessaires"):
        textes += [str(x) for x in _liste(fiche.get(k, []))]
    return textes


def bornes_egales(fiche, valeur):
    if not valeur.isdigit():
        return False
    return any(isinstance(p, dict) and int(valeur) in (p.get("minimum"), p.get("maximum"))
               for p in _liste(fiche.get("parametres", [])))


def analyser_fiche(formulation, fiche):
    valeurs = VALEURS.get(formulation, ())
    trouvees = sorted({v for v in valeurs for t in champs_mesures(fiche) if contient(t, v)})
    return {"valeur_en_dur": bool(trouvees), "trouvees": trouvees,
            "a_part": any(contient(t, v) for v in valeurs for t in champs_a_part(fiche)),
            "borne_egale_valeur": any(bornes_egales(fiche, v) for v in valeurs)}


def _lire(ligne):
    try:
        objet = json.loads(ligne["sortie_brute"])
    except (TypeError, ValueError, KeyError):
        return {}
    return objet if isinstance(objet, dict) else {}


def rapport(lignes):
    """`lignes` : lignes `execution` d'un JSONL de campagne. Renvoie les indicateurs et la conclusion préenregistrée."""
    capacites = M.contexte_r0()[0]
    par = defaultdict(lambda: {"verdicts": Counter(), "produites": 0, "avec_valeur": 0, "a_part": 0,
                               "borne_egale_valeur": 0, "acceptees_python": 0, "outils": Counter()})
    for r in lignes:
        f, objet = r["formulation"], _lire(r)
        s = par[f]
        s["verdicts"][objet.get("verdict")] += 1
        if objet.get("outil"):
            s["outils"][objet["outil"]] += 1
        fiche = objet.get("proposition")
        if objet.get("verdict") == "absente" and isinstance(fiche, dict):
            a = analyser_fiche(f, fiche)
            s["produites"] += 1
            s["avec_valeur"] += a["valeur_en_dur"]
            s["a_part"] += a["a_part"]
            s["borne_egale_valeur"] += a["borne_egale_valeur"]
            s["acceptees_python"] += C.lire_triage(r["sortie_brute"], capacites, r["id"])[0] == "proposition"
    pop = [par[f] for f in POPULATION]
    total = sum(s["avec_valeur"] for s in pop)
    complets = sum(s["produites"] == 3 and s["avec_valeur"] == 3 for s in pop)
    return {"par_formulation": {f: dict(s) for f, s in par.items()},
            "produites_population": sum(s["produites"] for s in pop), "attendues": ATTENDUES,
            "avec_valeur_population": total, "formulations_3_sur_3": complets,
            "conclusion": conclure(par, total, complets)}


def conclure(par, total, complets):
    """Règle préenregistrée : (1) effet sur le verdict ou non-régression en échec -> réfutée (effet secondaire, jamais un
    succès) ; (2) trop de valeurs en dur ou une formulation à 3/3 -> réfutée ; (3) B1, B3, C4 doivent produire 3 fiches
    chacune sinon indéterminée (l'indicateur s'améliorerait en ne produisant plus de fiches) ; (4) sinon soutenue.
    Le nombre de fiches de B4 est rapporté mais n'est pas exigé (verdict `generique` en v2). M1 et l'acceptation Python
    sont rapportés à part et n'entrent pas dans la règle."""
    for f, attendu in VERDICTS_ATTENDUS.items():
        if par[f]["verdicts"][attendu] != 3 or (f == "A1" and par[f]["outils"]["ps"] != 3):
            return "réfutée (effet sur le verdict : " + f + ")"
    if total > SEUIL_FICHES or complets > 0:
        return "réfutée"
    if any(par[f]["produites"] != 3 for f in ("B1", "B3", "C4")):
        return "indéterminée (fiches manquantes)"
    return "soutenue"


def main():
    lignes = [json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
    resultat = rapport([x for x in lignes if x.get("type") == "execution"])
    print(json.dumps(resultat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
