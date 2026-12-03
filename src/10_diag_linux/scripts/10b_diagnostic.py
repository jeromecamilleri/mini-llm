"""Diagnostic Linux en lecture seule : Qwen3 + outils autorisés + contrôle Python + juge Mistral (observateur).

    .venv/bin/python src/10_diag_linux/scripts/10b_diagnostic.py                    # cible simulée srv-prod-01
    .venv/bin/python src/10_diag_linux/scripts/10b_diagnostic.py --cible locale     # cette machine (lecture seule)

Options : --question, --modele (qwen3:8b), --juge (mistral:7b), --sans-juge, --verbose (déroulement en temps réel
sur stderr). Traces dans logs/10_diag_linux/ : rapport .json/.txt et `_evenements.json` (événements horodatés).
"""

import argparse
import json
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import diag_agent as A
from diag_trace import Trace, afficheur_stderr
from agents_juge import FournisseurOllama


def principal(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cible", choices=["simulee", "locale"], default="simulee")
    p.add_argument("--scenario", choices=list(A.SCENARIOS), default="memoire", help="cible simulée uniquement")
    p.add_argument("--question")
    p.add_argument("--modele", default="qwen3:8b")
    p.add_argument("--juge", default="mistral:7b")
    p.add_argument("--sans-juge", action="store_true")
    p.add_argument("--consigne", choices=A.VARIANTES_CONSIGNE, default="P0",
                   help="P0 = consigne historique ; P1 = sans ordre fixe ni gabarit ; P2 = assistant généraliste")
    p.add_argument("--verbose", action="store_true", help="affiche le déroulement en temps réel (stderr), avec extraits des échanges")
    p.add_argument("--dossier", default=str(RACINE / "logs" / "10_diag_linux"))
    args = p.parse_args(argv)

    cible = A.CibleSimulee(args.scenario) if args.cible == "simulee" else A.CibleLocale()
    question = args.question or A.QUESTION_PAR_DEFAUT.format(cible=cible.nom)
    qwen = A.ModeleCompteurJSON(args.modele, longueur=500)
    juge = None if args.sans_juge else FournisseurOllama(args.juge)
    debut = time.monotonic()
    trace = Trace(sortie=afficheur_stderr if args.verbose else None, detaille=args.verbose)
    trace.emettre("configuration", "agent", cible=args.cible, scenario=args.scenario if args.cible == "simulee" else None,
                  producteur=args.modele, juge=None if args.sans_juge else args.juge, longueur_producteur=500,
                  temperature=0, graine=0, verbose=args.verbose, consigne=args.consigne)
    rapport = A.diagnostiquer(question, cible, qwen, juge, trace=trace, variante_consigne=args.consigne,
                              liberer_qwen=lambda: qwen([{"role": "user", "content": "ok"}], dernier=True, longueur=1))
    rapport["modeles"] = {"producteur": args.modele, "juge": None if args.sans_juge else args.juge}
    rapport["cout_qwen"] = {"appels": qwen.appels, "tokens": qwen.tokens, "secondes": round(qwen.secondes, 1)}
    rapport["secondes_total"] = round(time.monotonic() - debut, 1)
    texte = A.texte_rapport(rapport) + (f"\nProducteur : {args.modele} ; juge : {rapport['modeles']['juge']}\n"
                                        f"Coût du producteur : {qwen.appels} appels, {qwen.tokens} tokens ; total {rapport['secondes_total']} s\n")
    print(texte)
    dossier = Path(args.dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    suffixe = f"_{args.scenario}" if args.cible == "simulee" else ""
    if args.modele != "qwen3:8b":
        suffixe += "_prod-" + args.modele.split(":")[0]
    base = dossier / f"diag_{time.strftime('%Y%m%d_%H%M%S')}_{args.cible}{suffixe}"
    base.with_suffix(".json").write_text(json.dumps(rapport, ensure_ascii=False, indent=1), encoding="utf-8")
    base.with_suffix(".txt").write_text(texte, encoding="utf-8")
    fichier_evenements = base.parent / (base.name + "_evenements.json")
    trace.ecrire(fichier_evenements, rapport=base.with_suffix(".json").name, **rapport["modeles"])
    print("Traces :", base.with_suffix(".json").relative_to(RACINE), ",", ".txt et", fichier_evenements.relative_to(RACINE))
    return rapport


if __name__ == "__main__":
    principal()
