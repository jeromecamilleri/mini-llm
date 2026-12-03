"""
09_agents — leçon 05 : mémoire et état (partie déterministe, sans GPU, sans Ollama)
====================================================================================

    .venv/bin/python src/09_agents/scripts/05_etat_et_memoire.py

Vocabulaire (défini à sa première apparition)
---------------------------------------------
- Historique : journal des événements, en ajout seul ; chaque événement est figé et chaîné au précédent
  par une empreinte (SHA-256). Modifier le passé en laissant une trace incohérente se détecte.
- Observation : résultat d'un outil, avec sa provenance (outil, argument, événement, pas).
- Hypothèse : affirmation du modèle, NON prouvée. Elle ne devient jamais un fait toute seule.
- Fait : énoncé établi par le programme à partir d'observations qui contiennent la valeur annoncée.
- Contradiction : deux observations qui donnent des valeurs différentes pour la même grandeur.
- Contexte : ce que le modèle voit à un instant donné, FABRIQUÉ depuis l'état avec un budget en caractères.
- Clarification : question posée à l'utilisateur ; la tâche est suspendue, le modèle n'est plus appelé,
  puis elle reprend sur le même état quand la réponse arrive.

Exemple filé : « le chat dort . ». Demande « Et son diamètre ? » : de quoi parle-t-on ? Le modèle
demande une clarification, l'utilisateur répond, la tâche repart avec cette réponse dans sa demande.

Ce que cette leçon montre, avec un faux modèle (les sorties sont écrites d'avance)
---------------------------------------------------------------------------------
1. La suspension : aucun appel au modèle pendant l'attente, puis reprise réelle.
2. Deux fabriques de contexte à budget identique : l'historique récent seul perd une vieille preuve,
   la mémoire structurée la garde.
3. Une affirmation du modèle reste une hypothèse ; un fait exige une preuve observée.
4. Une contradiction garde les deux observations et bloque les faits jusqu'à un arbitrage explicite.

Rien n'est mesuré avec Qwen : la comparaison sur modèle réel n'est pas commencée.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agents_boucle_etat import executer, reprendre  # noqa: E402
from agents_controles import Budget  # noqa: E402
from agents_etat import Etat, contexte_recent, contexte_structure, taille  # noqa: E402
from agents_modele import ModeleScripte  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
SORTIE = RACINE / "logs/09_agents/agents_05_etat.txt"
CONSIGNE = "Tu réponds en JSON. Outil : chercher."
lignes = []


def dire(texte=""):
    print(texte)
    lignes.append(texte)


def chercher(argument):
    return f"résultat pour {argument} : rayon de Zorax 2 400 km" if "Zorax" in argument else f"résultat pour {argument}"


outils = {"chercher": chercher}

dire("ÉTAPE 1 — suspension et reprise réelle")
etat = Etat("Et son diamètre ?")
faux = ModeleScripte(['{"clarification": "De quel objet parles-tu ?"}',
                      '{"outil": "chercher", "argument": "diamètre Zorax"}', '{"reponse": "Zorax : voir observation"}'])
dire(f"  1er appel : {executer(etat, CONSIGNE, outils, faux)} ; statut={etat.statut} ; appels au modèle={len(faux.vus)}")
for _ in range(3):
    executer(etat, CONSIGNE, outils, faux)
dire(f"  3 relances pendant l'attente : appels au modèle={len(faux.vus)} (inchangé)")
dire(f"  reprise : {reprendre(etat, 'De la planète Zorax.', CONSIGNE, outils, faux)} ; statut={etat.statut}")
dire(f"  la réponse de l'utilisateur est dans le contexte vu au pas suivant : "
     f"{'Zorax.' in ' '.join(m['content'] for m in faux.vus[1])}")
dire(f"  historique : {len(etat.historique)} événements, chaîne intègre={etat.historique.verifier()}")
dire(f"  la réponse finale est une hypothèse : {[h.texte for h in etat.hypotheses]} ; faits={list(etat.faits)}")

dire("\nÉTAPE 2 — historique récent seul contre mémoire structurée, budget identique (500 caractères)")
resultats = {}
for nom, fabrique in (("récent", contexte_recent), ("structuré", contexte_structure)):
    etat = Etat("Quel est le rayon de Zorax ?")
    modele = ModeleScripte(['{"outil": "chercher", "argument": "rayon Zorax"}']
                           + ['{"outil": "chercher", "argument": "bruit %d"}' % i for i in range(15)]
                           + ['{"reponse": "fin"}'])
    executer(etat, CONSIGNE, outils, modele, budget=Budget(max_pas=20), budget_contexte=500, fabrique=fabrique,
             utile=lambda nom_outil, argument, observation: "Zorax" in argument)
    dernier = modele.vus[-1]
    resultats[nom] = "2 400 km" in " ".join(m["content"] for m in dernier)
    dire(f"  {nom:9s} : taille du dernier contexte {taille(dernier)}/500, vieille preuve « 2 400 km » visible : {resultats[nom]}")

dire("\nÉTAPE 3 — faits, hypothèses, contradictions")
etat = Etat("Rayon de Zorax ?")
etat.ajouter_observation("rayon 2 400 km", "chercher", "rayon Zorax", 1, "rayon Zorax", "2400")
etat.noter_hypothese("Zorax mesure 5 000 km")
for essai, preuves, valeur in (("hypothèse citée comme preuve", ["H1"], "5000"), ("valeur absente de la preuve", ["O1"], "5000")):
    try:
        etat.etablir_fait("Zorax mesure 5 000 km", preuves, valeur)
    except ValueError as erreur:
        dire(f"  refusé ({essai}) : {erreur}")
etat.etablir_fait("rayon de Zorax : 2 400 km", ["O1"], "2400")
dire(f"  fait établi : {[(f.identifiant, f.preuves) for f in etat.faits]}")
etat.ajouter_observation("rayon 2 000 km", "chercher", "Zorax mesures", 2, "rayon Zorax", "2000")
dire(f"  seconde observation contradictoire : contradictions={etat.contradictions}, fait F1 contesté={etat.fait_conteste('F1')}")
etat.trancher("O1", "O2", "O1", "source plus fiable")
dire(f"  après arbitrage : {etat.contradictions} ; O2 écartée={etat.ecartee('O2')} ; observations gardées={len(etat.observations)}")

SORTIE.write_text("\n".join(lignes) + "\n", encoding="utf-8")
dire(f"\nRésumé écrit : {SORTIE}")
