"""Étape 1 — comparaison des consignes P0 / P1 / P2 : 4 questions × 3 variantes × 3 graines = 36 exécutions.
Protocole figé AVANT les essais : src/10_diag_linux/protocole_consignes.md. Qwen seul (pas de juge), température 0,7,
graines 1 à 3 identiques pour les trois variantes, mêmes outils, mêmes limites (`A.BUDGET`), `format: json`.
Chaque exécution écrit sa trace brute complète (rapport + événements) ; la synthèse automatique ne note PAS la qualité :
les colonnes `note_*` sont remplies à la main avec la grille du protocole. Lancer (36 appels à Qwen, quelques minutes) :
    .venv/bin/python src/10_diag_linux/scripts/10e_comparaison_consignes.py [--seulement Q1] [--variantes P0 P2]"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import diag_agent as A
from diag_trace import Trace

GRAINES = (1, 2, 3)
QUESTIONS = {   # id -> (scénario, question, outils nécessaires : au moins un de chaque groupe)
    "Q1": ("sain", "Depuis combien de temps le serveur tourne-t-il ?", [{"uptime"}]),
    "Q2": ("sain", "Quels sont les 3 processus qui consomment le plus de CPU ?", [{"ps"}]),
    "Q3": ("sain", "Mon serveur semble lent depuis ce matin. Peux-tu identifier la cause ?", [{"uptime"}, {"free"}, {"df", "ps"}]),
    "Q4": ("cpu", "Mon serveur semble lent depuis ce matin. Peux-tu identifier la cause ?", [{"uptime"}, {"ps"}]),
}
DIAGNOSTIC = re.compile(r"cause probable|panne|problème|anomalie|préoccup|sature|surcharg|goulot|dégrad", re.IGNORECASE)


def precontroles(qid, reponse):
    """Indicateurs automatiques, INDICATIFS (la note de qualité est manuelle)."""
    bas = (reponse or "").lower().replace(",", ".")
    if qid == "Q1":
        return {"valeur_attendue": bool(re.search(r"\b20\b", bas)) and "jour" in bas}
    if qid == "Q2":
        positions = [bas.find(m) for m in ("java", "postgres", "rsyslog")]
        return {"trois_valeurs": all(v in bas for v in ("4.1", "2.3", "1.2")),
                "ordre_attendu": all(p >= 0 for p in positions) and positions == sorted(positions)}
    if qid == "Q4":
        return {"cite_transcode": "transcode" in bas, "cite_valeurs": "389" in bas or "301" in bas}
    return {}


def ligne(qid, variante, graine, rapport, evenements):
    fin = next((e["donnees"] for e in evenements if e["type"] == "boucle_fin"), {})
    outils = [o["outil"] for o in rapport["outils"]]
    groupes = QUESTIONS[qid][2]
    reponse = rapport["reponse"]
    return {"id": f"{qid}_{variante}_g{graine}", "question": qid, "variante": variante, "graine": graine,
            # choix des outils
            "outils": " > ".join(o["outil"] + (f" {o['arguments']}" if o["arguments"] else "") for o in rapport["outils"]),
            "tri_ps": next((o["arguments"].get("tri") for o in rapport["outils"] if o["outil"] == "ps" and o["arguments"]), ""),
            "outils_necessaires_appeles": all(g & set(outils) for g in groupes),
            "nb_outils_distincts": len(set(outils)),
            # arrêts, répétitions, clarifications, erreurs de format
            "issue": rapport["issue"], "raison_arret": fin.get("raison_arret"), "pas": rapport["pas"],
            "erreurs_format": fin.get("erreurs_format"), "refus_repetition": fin.get("refus_repetition"),
            "clarifications": fin.get("clarifications"),
            # contrôles Python (annotations) et indicateurs automatiques
            "anomalies_A_B": ",".join(a["code"] for a in (rapport["regles"] or {}).get("anomalies", [])),
            "drapeaux": ",".join(d["code"] for d in (rapport["regles"] or {}).get("drapeaux", [])),
            "mots_de_diagnostic": bool(reponse and DIAGNOSTIC.search(reponse)),
            "precontroles": json.dumps(precontroles(qid, reponse), ensure_ascii=False),
            "reponse": reponse or str(rapport["detail"]),
            # à remplir à la main (grille du protocole)
            "note_eliminatoire": "", "note_question": "", "note_diagnostic_non_demande": "", "note_commentaire": ""}


def principal():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", default="qwen3:8b")
    p.add_argument("--seulement", nargs="*", choices=list(QUESTIONS))
    p.add_argument("--variantes", nargs="*", choices=A.VARIANTES_CONSIGNE, default=list(A.VARIANTES_CONSIGNE))
    args = p.parse_args()
    dossier = RACINE / "logs" / "10_diag_linux" / f"consignes_{time.strftime('%Y%m%d_%H%M%S')}"
    dossier.mkdir(parents=True)
    lignes = []
    qwen = None
    for qid in args.seulement or QUESTIONS:
        scenario, question, _ = QUESTIONS[qid]
        for graine in GRAINES:
            for variante in args.variantes:
                qwen = A.ModeleCompteurJSON(args.modele, longueur=600, temperature=0.7, graine=graine)
                echanges = []

                def enregistre(messages, dernier=False, qwen=qwen, echanges=echanges):
                    sortie = qwen(messages, dernier)
                    echanges.append({"messages": messages, "sortie": sortie})
                    return sortie

                trace = Trace()
                trace.emettre("configuration", "agent", question_id=qid, scenario=scenario, variante=variante, graine=graine,
                              temperature=0.7, producteur=args.modele, juge=None)
                debut = time.monotonic()
                rapport = A.diagnostiquer(question, A.CibleSimulee(scenario), enregistre, None, trace=trace, variante_consigne=variante)
                rapport.update(question_id=qid, scenario=scenario, variante=variante, graine=graine, temperature=0.7,
                               secondes=round(time.monotonic() - debut, 1), echanges_producteur=echanges)
                nom = f"{qid}_{variante}_g{graine}"
                (dossier / f"{nom}.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=1), encoding="utf-8")
                trace.ecrire(dossier / f"{nom}_evenements.json", rapport=f"{nom}.json", producteur=args.modele)
                lignes.append(ligne(qid, variante, graine, rapport, trace.evenements))
                print(f"[{nom}] {rapport['issue']} pas={rapport['pas']} outils={lignes[-1]['outils']!r} {rapport['secondes']}s", flush=True)
    if qwen:
        qwen([{"role": "user", "content": "ok"}], dernier=True, longueur=1)      # décharge Qwen de la VRAM
    (dossier / "synthese.json").write_text(json.dumps(lignes, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(dossier / "synthese.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    print("Synthèse et traces :", dossier.relative_to(RACINE))


if __name__ == "__main__":
    principal()
