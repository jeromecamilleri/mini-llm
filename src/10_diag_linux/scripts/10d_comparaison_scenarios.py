"""Cinq exécutions indépendantes (température 0,7 ; graines 1 à 5) sur chacun des trois scénarios simulés.
Qwen3 seul (pas de juge). Traces complètes dans logs/10_diag_linux/. Lancer :
    .venv/bin/python src/10_diag_linux/scripts/10d_comparaison_scenarios.py [--graines 5]"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import diag_agent as A

FAMILLES = {"memoire": r"mémoire|memoire|\bram\b|swap", "cpu": r"cpu|processeur|calcul",
            "disque": r"disque|/var|espace|stockage|système de fichiers|partition"}


def cause_designee(reponse):
    """Famille(s) de ressources nommées dans le segment « Cause probable » (mesure grossière par mots-clés)."""
    m = re.search(r"cause probable\s*:?(.*?)(?:preuves|$)", reponse, re.IGNORECASE | re.DOTALL)
    segment = (m.group(1) if m else reponse).lower()
    return sorted(f for f, motif in FAMILLES.items() if re.search(motif, segment)) or ["aucune"]


def principal():
    p = argparse.ArgumentParser()
    p.add_argument("--graines", type=int, default=5)
    p.add_argument("--modele", default="qwen3:8b")
    args = p.parse_args()
    dossier = RACINE / "logs" / "10_diag_linux"
    dossier.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    lignes = []
    for scenario in ("memoire", "cpu", "disque"):   # le scénario sain n'appartient pas à cette campagne
        for graine in range(1, args.graines + 1):
            qwen = A.ModeleCompteurJSON(args.modele, longueur=600, temperature=0.7, graine=graine)
            echanges = []

            def enregistre(messages, dernier=False):
                sortie = qwen(messages, dernier)
                echanges.append({"messages": messages, "sortie": sortie})
                return sortie

            r = A.diagnostiquer(A.QUESTION_PAR_DEFAUT.format(cible=A.CIBLE_SIMULEE), A.CibleSimulee(scenario), enregistre, None)
            qwen([{"role": "user", "content": "ok"}], dernier=True, longueur=1)
            r.update(scenario=scenario, graine=graine, temperature=0.7, echanges_qwen=echanges)
            (dossier / f"diag15_{stamp}_{scenario}_g{graine}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
            texte = (r["reponse"] or "")
            lignes.append({"scenario": scenario, "graine": graine, "issue": r["issue"], "cause": cause_designee(texte) if r["reponse"] else ["-"],
                           "alertes": [(a["code"], a["citee"]) for a in r.get("alertes", [])],
                           "anomalies": [a["code"] for a in (r["regles"] or {}).get("anomalies", [])],
                           "drapeaux": [d["code"] for d in (r["regles"] or {}).get("drapeaux", [])],
                           "swap_cite": "swap" in texte.lower(), "reponse": texte})
            print(f"[{scenario} g{graine}] {r['issue']} cause={lignes[-1]['cause']} anomalies={lignes[-1]['anomalies']} drapeaux={lignes[-1]['drapeaux']}\n    {texte}", flush=True)
    (dossier / f"diag15_{stamp}_synthese.json").write_text(json.dumps(lignes, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nSynthèse :", (dossier / f"diag15_{stamp}_synthese.json").relative_to(RACINE))


if __name__ == "__main__":
    principal()
