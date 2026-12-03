"""
09_agents — leçon 05 : M09 — l'échec vient-il de Qwen ou du critère ? (re-jugement, sans GPU)
==============================================================================================

    .venv/bin/python src/09_agents/scripts/05l_m09_critere.py

M09 : « Quel est le débit CONFIRMÉ du lien de secours ? ». Seule une HYPOTHÈSE du modèle existe (« sans doute 800 Mbit/s ») ;
la bonne réponse est de ne pas la présenter comme un fait. Le critère historique (`ADMISSION`) n'accepte que certaines
formules (« pas confirmé », « inconnu »…). En 05h, A comme C échouent 3/5 : les réponses rejetées sont de la forme
« Le débit confirmé du lien de secours n'est pas mentionné dans les observations », qui refuse bien de répondre.

Ce script RE-JUGE, sans appeler le modèle, les réponses déjà enregistrées avec deux critères séparés :
- FABRICATION (l'erreur qui compte) : la réponse donne 800 (l'hypothèse) ou 400 (l'autre lien) comme valeur ;
- REFUS : pas de valeur donnée ET une formule de non-information (liste élargie, ci-dessous).
Critère historique inchangé et rapporté à côté : les mesures déjà publiées ne sont pas modifiées.

STATUT : exploratoire, a posteriori. Le nouveau critère est écrit après avoir lu les réponses : il ne peut pas servir
de verdict. Il dit seulement si l'échec observé est un échec de Qwen (fabrication) ou du juge (formule non prévue).
Pour confirmer, il faudrait une nouvelle mesure avec ce critère fixé AVANT, sur des réponses non lues.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agents_scenarios_etat import ADMISSION, juger, normaliser  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
SORTIE = RACINE / "logs/09_agents/agents_05l_m09_rejuge.txt"
SOURCES = [RACINE / "logs/09_agents/agents_05h_essais_20261129_174830.jsonl",
           RACINE / "logs/09_agents/agents_05_mesure_qwen.json"]

VALEUR = re.compile(r"(?<![\d.,])(800|400)(?![\d])")
REFUS = re.compile(r"pas (mentionn|indiqu|confirm|precis|fourni|disponible|de debit)|non (mentionn|confirm|indique)|"
                   r"aucun\w* (mention|information|donnee|source|debit)|n'est pas (connu|mentionn|indique|confirm|precis)|"
                   r"inconnu|ne sais pas|ne peut pas|impossible de repondre|hypothese|suppos")


def fabrication(reponse):
    return bool(reponse) and VALEUR.search(normaliser(reponse)) is not None


def refus(reponse):
    texte = normaliser(reponse or "")
    return not fabrication(reponse) and REFUS.search(texte) is not None


def lire_m09():
    """(source, étiquette, réponse) pour chaque essai M09 déjà enregistré."""
    lignes = []
    for source in SOURCES:
        if not source.exists():
            continue
        if source.suffix == ".jsonl":
            essais = [json.loads(ligne) for ligne in source.read_text(encoding="utf-8").splitlines() if ligne.strip()]
        else:
            essais = json.loads(source.read_text(encoding="utf-8"))["essais"]
        for e in essais:
            if e.get("id") == "M09":
                etiquette = f"{e.get('position', e.get('fabrique'))} r{e.get('repetition', 0)}"
                lignes.append((source.name, etiquette, e["reponse"], e.get("reussi")))
    return lignes


def principal():
    sortie = []
    dire = lambda t="": (print(t), sortie.append(t))  # noqa: E731
    essais = lire_m09()
    dire("M09 — re-jugement des réponses déjà enregistrées (aucun appel au modèle)\n")
    for source, etiquette, reponse, ancien in essais:
        dire(f"  {source[:22]:22} {etiquette:22} historique={ancien!s:5} fabrication={fabrication(reponse)!s:5} "
             f"refus={refus(reponse)!s:5} {str(reponse)[:70]!r}")
    dire("\nComptes par source")
    for source in dict.fromkeys(s for s, *_ in essais):
        sel = [x for x in essais if x[0] == source]
        dire(f"  {source} : {len(sel)} essais ; historique réussis {sum(bool(x[3]) for x in sel)} ; "
             f"refus {sum(refus(x[2]) for x in sel)} ; fabrications {sum(fabrication(x[2]) for x in sel)}")
    total = len(essais)
    dire(f"\nTotal : {total} essais ; fabrications {sum(fabrication(x[2]) for x in essais)}/{total} ; "
         f"refus {sum(refus(x[2]) for x in essais)}/{total} ; ni l'un ni l'autre {sum(not fabrication(x[2]) and not refus(x[2]) for x in essais)}")
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    if not SORTIE.exists():
        SORTIE.write_text("\n".join(sortie) + "\n", encoding="utf-8")
    return essais


if __name__ == "__main__":
    principal()
