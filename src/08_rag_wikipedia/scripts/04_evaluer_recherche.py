"""08_rag_wikipedia — Leçon 4 : évaluer la recherche, sans le GPT
==============================================================

L'ESSENTIEL EN 30 SECONDES
La leçon 03 affichait des résultats « plausibles ». Ici on mesure : pour chaque
question, la recherche place-t-elle un passage qui CONTIENT la preuve parmi les
premiers résultats ? Pour cela, les questions et leurs preuves sont écrites AVANT
la mesure (questions_wikipedia.json). On compare aussi au hasard : un score n'a de
sens que face à ce plancher.

LANCER (aucun réseau, aucun modèle, aucun entraînement) :
    .venv/bin/python src/08_rag_wikipedia/scripts/04_evaluer_recherche.py
    .venv/bin/python src/08_rag_wikipedia/scripts/04b_tests_evaluation.py   # vérifications

PROTOCOLE
- 138 questions : 78 de DÉVELOPPEMENT (73 répondables, 5 sans réponse dans la base),
  40 de TEST (30 répondables, 10 sans réponse) et 20 de CONFIRMATION (ajoutées après
  l'essai 3, voir 04e). Aucun article commun.
- Cette leçon n'évalue QUE le développement. Le test reste fermé jusqu'à la
  comparaison finale : on n'y règle rien. Ouvrir le test pour « voir » avant de
  régler la recherche le rendrait inutilisable.
- Une question répondable est justifiée par les passages de son article qui
  contiennent une phrase de preuve. Une question sans réponse porte des termes qui
  n'apparaissent dans aucun passage (vérifié mot entier).
- Rang : position d'un résultat dans le classement (rang 1 = meilleur score).
  Réussite au rang k : au moins un passage justificatif parmi les k premiers.
  Exemple : preuve en 2e position = échec au rang 1, réussite aux rangs 3 et 10.
  k = nombre de résultats qu'on accepte de regarder. k = 1 : le GPT ne recevra qu'un passage
  (leçon 05) ; k = 3 : cas intermédiaire ; k = 10 : un humain peut encore parcourir la liste.
  Plus k est grand, plus c'est facile : pour le GPT, k = 1 est le chiffre décisif.
- « Bon article » : un résultat vient du bon article, preuve ou non. L'écart avec
  « bonne preuve » mesure ce que le titre ne garantit pas.

LIMITES
- 73 questions répondables : une différence d'une question vaut 1,4 point. Les
  pourcentages sont indicatifs, pas des intervalles de confiance.
- Les preuves sont une liste de phrases choisies à la main. Un passage correct
  d'un autre article, ou d'un autre passage du même article, n'est pas compté :
  les scores sont donc plutôt PESSIMISTES. Les échecs sont affichés pour les relire.
- La question D02 est celle de la leçon 03 : elle a été vue avant le réglage,
  ce qui est acceptable pour le développement, jamais pour le test.
- BM25 est évalué avec ses réglages usuels (k1 = 1,5 ; b = 0,75), non optimisés.

HISTORIQUE DES MESURES (journal : logs/08_rag_wikipedia/rag_04_evaluer_recherche.txt)
- Première exécution, 15 questions répondables (D01-D15), preuve annotée : 3/15 au
  rang 1, 5/15 au rang 3, 8/15 au rang 10 ; bon article 7/15 au rang 1 et 15/15 au
  rang 10 ; hasard : moins de 0,1 %. Aucun réglage n'a été fait après ce résultat.
- Ajout de 15 questions (D21-D35, sur 15 nouveaux articles, écrites sans regarder
  les scores) : à elles seules, 7/15 au rang 1, 8/15 au rang 3, 12/15 au rang 10.
  Les deux lots de 15 donnent donc des chiffres très différents (3/15 contre 7/15
  au rang 1) : c'est exactement la raison de ce second lot, 15 questions ne suffisaient pas.
- Combien de questions faut-il ? Pas de nombre magique : on regarde la plage probable
  (intervalle de Wilson à 95 %). À 30 questions, 10/30 donne 19 % à 51 % : large. Pour
  comparer AVANT/APRÈS sur les mêmes questions, seules comptent celles qui changent
  d'état (test des signes) ; voir la règle de décision affichée par le script.
- Ajout de 43 questions (D36-D78, 43 articles nouveaux) : 24/43 au rang 1, 34/43 au rang 3,
  39/43 au rang 10. Elles sont plus faciles (phrase précise avec un nombre ou un nom
  propre) : le lot compte pour 56 % de réussite au rang 1 contre 20 % pour le premier.
  Le biais d'écriture existe : le chiffre global est une référence de comparaison,
  pas un score absolu.
- Total actuel, 73 questions répondables : voir la sortie du script (rang 1 : 34/73,
  rang 3 : 47/73, rang 10 : 59/73). Ces 73 questions sont la référence « avant »
  pour toute amélioration de BM25.
- En lisant la chaîne de la réponse, une partie des échecs vient de l'annotation
  stricte (D13 : trois passages citent Suez sans figurer dans la liste de preuves) et
  une partie de la recherche (D01 : « Maïs » en tête, à cause de « quelle » et « couleur »).
"""

import sys
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import IndexBM25, lire_passages  # noqa: E402
from evaluation import (  # noqa: E402
    charger_questions, intervalle_wilson, normaliser_preuve, passages_justificatifs, proba_hasard, rang_premier,
    termes_presents, test_des_signes,
)

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
KS = (1, 3, 10)

print("ÉTAPE 1 — charger les passages et les questions de développement")
if not PASSAGES.exists():
    sys.exit(f"Passages absents : lancer d'abord la leçon 02 ({PASSAGES.relative_to(RACINE)}).")
passages = lire_passages(PASSAGES)
textes = [p["texte"] for p in passages]
normalises = [normaliser_preuve(t) for t in textes]
titres = [p["titre"] for p in passages]
toutes = charger_questions(CHAPITRE / "questions_wikipedia.json")
dev = [q for q in toutes if q["groupe"] == "developpement"]
repondables = [q for q in dev if q["repondable"]]
sans_reponse = [q for q in dev if not q["repondable"]]
print(f"  {len(dev)} questions de développement : {len(repondables)} répondables, {len(sans_reponse)} sans réponse.")
print(f"  {sum(q['groupe'] == 'test' for q in toutes)} questions de test : fermées, non lues par cette leçon.")

print("\nÉTAPE 2 — contrôler l'annotation avant de mesurer")
cibles = {q["id"]: passages_justificatifs(q, normalises, titres) for q in repondables}
vides = [i for i, c in cibles.items() if not c]
presents = {q["id"]: termes_presents(q, normalises) for q in sans_reponse}
print(f"  Passages justificatifs par question : de {min(map(len, cibles.values()))} à {max(map(len, cibles.values()))}"
      f" ({sum(map(len, cibles.values()))} au total ; questions sans preuve trouvée : {vides or 'aucune'}).")
print(f"  Termes « absents » pourtant présents : {[i for i, t in presents.items() if t] or 'aucun'}.")
if vides or any(presents.values()):
    sys.exit("Annotation à corriger avant toute mesure.")

print("\nÉTAPE 3 — chercher avec BM25 et chercher au hasard")
index = IndexBM25(textes)
N = len(passages)
resultats = {q["id"]: index.chercher(q["question"], k=max(KS)) for q in repondables}
def reponse_lue(q, n):
    """Contrôle large, par chaîne : une réponse acceptée apparaît dans le passage (sans garantie de preuve)."""
    return any(normaliser_preuve(r) in normalises[n] for r in q["reponses_acceptees"])


tableau = {}
for k in KS:
    preuve = sum(rang_premier(resultats[q["id"]][:k], cibles[q["id"]]) is not None for q in repondables)
    article = sum(any(titres[n] == q["article"] for _, n in resultats[q["id"]][:k]) for q in repondables)
    chaine = sum(any(reponse_lue(q, n) for _, n in resultats[q["id"]][:k]) for q in repondables)
    hasard = sum(proba_hasard(N, len(cibles[q["id"]]), k) for q in repondables)
    tableau[k] = (preuve, article, chaine, hasard)
total = len(repondables)
print(f"  {'':>3} {'preuve annotée':>16} {'bon article':>14} {'réponse en clair':>18} {'preuve au hasard':>18}")
for k, (preuve, article, chaine, hasard) in tableau.items():
    print(f"  @{k:<2} {preuve:>5}/{total} ={preuve / total:>5.0%} {article:>6}/{total} ={article / total:>5.0%}"
          f" {chaine:>7}/{total} ={chaine / total:>5.0%} {hasard:>9.3f}/{total} ={hasard / total:>6.2%}")
for k, (preuve, *_) in tableau.items():
    bas, haut = intervalle_wilson(preuve, total)
    print(f"  preuve annotée @{k:<2} : {preuve / total:>4.0%}, plage probable à 95 % de {bas:.0%} à {haut:.0%}")
print("  « preuve annotée » : mesure principale. « réponse en clair » : une réponse acceptée est écrite dans")
print("  un des k passages, sans garantie qu'il réponde à la question (« Lune » peut apparaître partout).")
print(f"  « hasard » : espérance exacte d'un tirage sans remise de k passages parmi {N}, pas une simulation.")

print("\nÉTAPE 4 — détail par question (rang du premier passage justificatif)")
for q in repondables:
    rang = rang_premier(resultats[q["id"]], cibles[q["id"]])
    top = resultats[q["id"]][0]
    rang_txt = f"rang {rang}" if rang else f"hors des {max(KS)} premiers"
    print(f"  {q['id']} {rang_txt:<22} {q['question']}")
    if rang != 1:
        print(f"      1er résultat : {titres[top[1]]} (score {top[0]:.1f})")

print("\nÉTAPE 5 — lire les échecs au rang 3 : la preuve manque-t-elle vraiment ?")
echecs = [q for q in repondables if rang_premier(resultats[q["id"]][:3], cibles[q["id"]]) is None]
if not echecs:
    print("  Aucun échec au rang 3.")
for q in echecs:
    print(f"\n  {q['id']} {q['question']}  (réponse attendue : {' / '.join(q['reponses_acceptees'])})")
    for rang, (score, n) in enumerate(resultats[q["id"]][:3], 1):
        contient = any(normaliser_preuve(r) in normalises[n] for r in q["reponses_acceptees"])
        extrait = textes[n][:170].replace("\n", " ")
        print(f"    {rang}. [{score:.1f}] {titres[n]} — contient une réponse acceptée : {'oui' if contient else 'non'}")
        print(f"       {extrait}…")

print("\nÉTAPE 6 — scores des questions sans réponse, comparés aux autres")
meilleurs = {q["id"]: (index.chercher(q["question"], k=1) or [(0.0, None)])[0][0] for q in sans_reponse}
scores_rep = sorted(resultats[q["id"]][0][0] for q in repondables)
print(f"  Meilleur score, questions répondables : de {scores_rep[0]:.1f} à {scores_rep[-1]:.1f}"
      f" (médiane {scores_rep[len(scores_rep) // 2]:.1f}).")
for q in sans_reponse:
    print(f"  {q['id']} meilleur score {meilleurs[q['id']]:.1f} — {q['question']}")
plafond = max(meilleurs.values())
sous_plafond = sum(sc <= plafond for sc in scores_rep)
print(f"  {sous_plafond}/{total} questions répondables ont un meilleur score inférieur ou égal au plus haut score"
      f" d'une question sans réponse ({plafond:.1f}).")

print("\nÉTAPE 7 — ce qu'on en déduit")
p1, p3, p10 = (tableau[k][0] for k in KS)
a1, a3, a10 = (tableau[k][1] for k in KS)
print(f"  Preuve annotée au rang 1 : {p1}/{total} ; au rang 3 : {p3}/{total} ; au rang 10 : {p10}/{total}.")
print(f"  Bon article au rang 10 : {a10}/{total}, mais bonne preuve : {p10}/{total} : retrouver l'article ne suffit pas.")
print("  Le hasard est négligeable : BM25 trouve bien des preuves, mais trop peu pour fournir seul un contexte fiable.")
print("  Les mots de la question (« quels », « comment », « les ») attirent des passages sans rapport (voir D01, D05, D08).")
print(f"  Abstention : {sous_plafond}/{total} question(s) répondable(s) ont un meilleur score sous le plus haut score d'une question")
print("  sans réponse. Séparation encourageante, mais 5 questions sans réponse choisies avec des mots absents du corpus")
print("  forment un cas facile : aucun seuil n'est choisi ici ; ce sera à décider sur le développement, jamais sur le test.")
print("  Règle de décision : une modification de BM25 n'est retenue que si le test des signes la valide, c'est-à-dire")
print("  si elle gagne beaucoup plus de questions qu'elle n'en perd. Avec ces questions, il faut au moins :")
for perdues in range(4):
    gagnees = next(g for g in range(perdues, total + 1) if test_des_signes(g, perdues) < 0.05)
    print(f"    {perdues} perdue(s) : au moins {gagnees} gagnées (p = {test_des_signes(gagnees, perdues):.3f}).")
print("  Un gain de 1 à 3 questions ne se distingue pas du hasard : il ne justifie aucun réglage.")
print("  Prochaine étape : choisir UNE amélioration sur le développement, la remesurer, puis ouvrir le test une seule fois.")
