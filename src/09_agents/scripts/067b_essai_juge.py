"""Essai réel du juge (Mistral 7B) sur les 8 cas de DÉVELOPPEMENT D1-D8 — test de fonctionnement, pas une mesure.
Ni les 54 cas de test, ni les traces Qwen ne sont utilisés. Lancer : .venv/bin/python src/09_agents/scripts/067b_essai_juge.py"""

import json
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import agents_juge as J
from agents_jeu_juge import CAS
from agents_origine import verifier_origine

modele = sys.argv[1] if len(sys.argv) > 1 else J.MODELE_PAR_DEFAUT
fournisseur = J.FournisseurOllama(modele)
resultats = []
print(f"Juge : {modele} — cas de développement uniquement (essai de fonctionnement)\n")
for c in (c for c in CAS if c["partition"] == "dev"):
    v = verifier_origine(c["question"], c["reponse"], c["observations"])
    debut = time.monotonic()
    avis = J.juger(fournisseur, c["question"], c["clarifications"], c["observations"], c["reponse"], v)
    enreg = J.enregistrer(v, avis)
    assert J.enregistrement_intact(enreg, v)
    resultats.append({"id": c["id"], "verite": c["verite"], "regles": v.classe, **enreg, "secondes": round(time.monotonic() - debut, 1)})
    print(f"{c['id']} vérité={c['verite']:9} règles={v.classe:10} juge={avis.etat}/{avis.acceptable or '-'}"
          f" ({avis.incertitude or avis.erreur}) {resultats[-1]['secondes']} s\n    {avis.justification[:140]}")
dossier = RACINE / "logs" / "09_agents"
dossier.mkdir(parents=True, exist_ok=True)
sortie = dossier / f"agents_067_essai_juge_{time.strftime('%Y%m%d_%H%M%S')}.json"
sortie.write_text(json.dumps({"modele": modele, "cas": resultats}, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nTrace :", sortie.relative_to(RACINE))
