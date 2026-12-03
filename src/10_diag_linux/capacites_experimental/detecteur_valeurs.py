"""
detecteur_valeurs — mesure HORS LIGNE d'un détecteur de « valeurs de la demande » dans les fiches. EXPÉRIMENTAL.
=============================================================================================================

Ne modifie ni `capacites.py` ni aucun validateur ; aucun appel à un modèle. Le détecteur est un AVERTISSEMENT : il
signale la valeur et son emplacement, ne rejette ni ne réécrit rien (décision de l'utilisateur).

Valeurs candidates tirées de la DEMANDE, par règles génériques (aucune liste par formulation) :
  nombre        un entier ;
  identifiant   mot composé avec _ - . et alphanumériques (pg_hba, web-01) ;
  guillemets    texte entre guillemets ;
  nom_propre    mot à majuscule initiale hors début de phrase, ou à majuscule interne (PostgreSQL, Git).
Un mot en minuscules simple (« postgres ») n'est PAS détecté : faux négatif attendu, à confirmer par l'examen humain.

    .venv/bin/python detecteur_valeurs.py     écrit logs/10_diag_linux/capacites_detecteur_horsligne.json et affiche un résumé
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import triage_mesure as M
import valeur_en_dur as V

SOURCES = {"T2a-v1": "capacites_triage_T2a_essai.jsonl", "T2a-v2": "capacites_triage_T2a_v2_essai.jsonl",
           "T2b": "capacites_triage_T2b_essai.jsonl"}
SORTIE = M.RACINE / "logs" / "10_diag_linux" / "capacites_detecteur_horsligne.json"
IDENTIFIANT = re.compile(r"[A-Za-zÀ-ÿ0-9]+(?:[_\-.][A-Za-zÀ-ÿ0-9]+)+")
GUILLEMETS = re.compile(r"«\s*([^»]+?)\s*»|\"([^\"]+)\"|'([^']+)'")
MOT = re.compile(r"[A-Za-zÀ-ÿ0-9_\-.]+")


def valeurs_de_la_demande(demande):
    """[(valeur, type)] ; ordre d'apparition, sans doublon."""
    trouvees = []
    for m in GUILLEMETS.finditer(demande):
        trouvees.append((next(g for g in m.groups() if g), "guillemets"))
    for m in IDENTIFIANT.finditer(demande.rstrip(". ?!")):
        if re.search(r"[_.\d]", m.group(0)):          # « Montre-moi » n'est pas un identifiant
            trouvees.append((m.group(0), "identifiant"))
    for m in re.finditer(r"(?<![A-Za-z0-9_\-.])\d+(?![A-Za-z0-9_\-.])", demande):
        trouvees.append((m.group(0), "nombre"))
    for m in MOT.finditer(demande):
        mot = m.group(0).strip(".-_")
        debut = m.start() == 0 or demande[:m.start()].rstrip().endswith((".", "?", "!"))
        majuscule_interne = any(c.isupper() for c in mot[1:]) and not mot.isupper()
        if mot and ((mot[0].isupper() and not debut) or majuscule_interne) and mot.isalpha():
            trouvees.append((mot, "nom_propre"))
    vus, sortie = set(), []
    for valeur, genre in trouvees:
        if V.normaliser(valeur) not in vus:
            vus.add(V.normaliser(valeur))
            sortie.append((valeur, genre))
    return sortie


def emplacements(fiche, valeur):
    """Champs de la fiche où la valeur apparaît (mot ou nombre entier autonome)."""
    lieux = []
    for champ in ("nom", "description", "justification", "resultat_attendu"):
        if V.contient(fiche.get(champ, ""), valeur):
            lieux.append(champ)
    for champ in ("risques", "tests_necessaires"):
        if any(V.contient(x, valeur) for x in V._liste(fiche.get(champ, []))):
            lieux.append(champ)
    for p in V._liste(fiche.get("parametres", [])):
        if not isinstance(p, dict):
            continue
        for cle, v in p.items():
            textes = [str(c) for c in V._liste(v)] if cle == "choix" else [str(v)]
            if cle in ("minimum", "maximum"):
                if str(v) == valeur:
                    lieux.append(f"parametres.{p.get('nom', '?')}.{cle}")
            elif any(V.contient(t, valeur) for t in textes):
                lieux.append(f"parametres.{p.get('nom', '?')}.{cle}")
    return lieux


def mesurer():
    demandes = {f[0]: f[2] for f in M.FORMULATIONS_R0}
    resultats = []
    for version, fichier in SOURCES.items():
        lignes = (M.RACINE / "logs" / "10_diag_linux" / fichier).read_text(encoding="utf-8").splitlines()[1:]
        for x in map(json.loads, lignes):
            objet = V._lire(x)
            fiche = objet.get("proposition")
            if objet.get("verdict") != "absente" or not isinstance(fiche, dict):
                continue
            demande = demandes[x["formulation"]]
            detections = [{"valeur": v, "type": t, "emplacements": emplacements(fiche, v)}
                          for v, t in valeurs_de_la_demande(demande)]
            resultats.append({"version": version, "id": x["id"], "formulation": x["formulation"], "demande": demande,
                              "valeurs_candidates": [d["valeur"] for d in detections],
                              "signalements": [d for d in detections if d["emplacements"]],
                              "reference_valeur_en_dur": V.analyser_fiche(x["formulation"], fiche)["trouvees"]})
    return resultats


def main():
    resultats = mesurer()
    SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(len(resultats), "fiches ;", sum(bool(r["signalements"]) for r in resultats), "avec au moins un signalement")
    for r in resultats:
        print(r["version"], r["id"], [(d["valeur"], d["emplacements"]) for d in r["signalements"]],
              "ref:", r["reference_valeur_en_dur"])


if __name__ == "__main__":
    main()
