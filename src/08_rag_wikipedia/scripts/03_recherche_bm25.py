"""08_rag_wikipedia — Leçon 3 : rechercher des passages avec BM25
================================================================

L'ESSENTIEL EN 30 SECONDES
Une question arrive ; il faut retrouver parmi 28 377 passages ceux qui ont le
plus de chances de contenir la réponse. BM25 donne un score à chaque passage
d'après les mots qu'il partage avec la question :
  - un mot RARE (« photosynthèse ») compte plus qu'un mot courant (« les ») ;
  - répéter un mot aide, mais de moins en moins (saturation) ;
  - un passage très long est légèrement pénalisé.
On construit tout à la main : comptage des mots, index inversé, formule.

LANCER (aucun réseau, aucun modèle, aucun entraînement) :
    .venv/bin/python src/08_rag_wikipedia/scripts/03_recherche_bm25.py
    .venv/bin/python src/08_rag_wikipedia/scripts/03_recherche_bm25.py "Ma question ?"

EXEMPLE FIL ROUGE
« le chat dort . » : la question « Où dort le chat ? » partage « dort » et
« chat » avec un passage de l'article Chat. Aucune compréhension : seulement des
mots communs. C'est la force et la limite de BM25.

DÉFINITIONS
- Index inversé : table « mot -> passages qui le contiennent », comme l'index
  à la fin d'un livre. On ne parcourt que les passages utiles à la question.
- IDF (inverse document frequency) : poids d'un mot, grand s'il est rare.
- Normalisation : minuscules et accents retirés, sans racinisation (« chats » et
  « chat » restent deux mots différents).

LIMITES
Un passage utile sans mot commun avec la question est introuvable (« félin »
contre « chat »). Aucun mot vide n'est retiré : l'IDF réduit déjà leur poids.
Les scores ne se comparent PAS d'une question à l'autre. Cette leçon montre des
classements ; elle ne mesure pas leur qualité, ce que fera la leçon 04 avec des
questions annotées. Une liste de résultats plausible n'est pas une évaluation.

OBSERVATION DE LA PREMIÈRE EXÉCUTION (journal : logs/08_rag_wikipedia/rag_03_bm25.txt)
28 377 passages, 65 716 mots distincts, index en environ 2 s, requête en
30 à 65 ms. Sur 4 questions lues à la main :
  - « Où vit le chat domestique ? » : trois passages de l'article Chat, mais ils
    parlent de dénomination et de domestication, pas de l'habitat : mots communs
    n'est pas réponse ;
  - photosynthèse : le passage Photosynthèse n'arrive que 3e, derrière Nébuleuse,
    car « absorbent », « gaz » et « elles » (de « absorbent-elles ») pèsent plus
    que « photosynthèse » ;
  - Soleil : l'article Soleil est 2e, à 0,08 point de Pluton ;
  - sève : « sert » ramène un passage sur le léopard avant l'article Arbre.
Ces constats sont des cas, pas un taux de réussite. Aucun réglage n'a été fait
pour les améliorer : la leçon 04 les mesurera.
"""

import sys
import time
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from bm25 import K1, B, IndexBM25, lire_passages  # noqa: E402

PASSAGES = RACINE / "datasets/wikipedia_fr/pilote_200_v1/preparation_v1/passages.jsonl"
QUESTIONS = [
    "Quel gaz les plantes absorbent-elles pendant la photosynthèse ?",
    "Où vit le chat domestique ?",
    "Quelle est la température à la surface du Soleil ?",
    "À quoi sert la sève des arbres ?",  # question volontairement peu lexicale
]
questions = sys.argv[1:] or QUESTIONS

print("ÉTAPE 1 — charger les passages préparés à la leçon 02")
if not PASSAGES.exists():
    sys.exit(f"Passages absents : lancer d'abord la leçon 02 ({PASSAGES.relative_to(RACINE)}).")
passages = lire_passages(PASSAGES)
print(f"  {len(passages)} passages ; texte seul indexé (titre et section ne le sont pas).")

print("\nÉTAPE 2 — construire l'index inversé (comptage des mots)")
debut = time.perf_counter()
index = IndexBM25([p["texte"] for p in passages])
print(f"  {len(index.postings)} mots distincts ; longueur moyenne {index.moyenne:.1f} mots ;"
      f" index construit en {time.perf_counter() - debut:.1f} s")
print(f"  Réglages : k1 = {K1} (saturation), b = {B} (pénalité de longueur)")
for mot in ["de", "photosynthese", "chlorophylle"]:
    n = len(index.postings.get(mot, ()))
    print(f"  « {mot} » : dans {n} passages, IDF = {index.idf(mot):.2f}")

print("\nÉTAPE 3 — chercher, puis expliquer chaque score")
for question in questions:
    debut = time.perf_counter()
    resultats = index.chercher(question, k=3)
    duree = (time.perf_counter() - debut) * 1000
    print(f"\n  Question : {question}   ({duree:.1f} ms)")
    if not resultats:
        print("    Aucun passage ne partage un mot avec la question.")
    for rang, (score, numero) in enumerate(resultats, 1):
        p = passages[numero]
        extrait = p["texte"][:220].replace("\n", " ")
        print(f"    {rang}. [{score:.2f}] {p['titre']} — {p['section']} ({p['nb_caracteres']} car.)")
        print(f"       {extrait}{'…' if len(p['texte']) > 220 else ''}")
        details = ", ".join(f"{m} {c:.2f}" for m, c in index.expliquer(question, numero))
        print(f"       mots qui expliquent le score : {details}")

print("\nÉTAPE 4 — ce qu'on en déduit")
print("  BM25 retrouve les passages qui partagent des mots RARES avec la question.")
print("  Il ne prouve pas qu'un passage contient la réponse : lire les extraits reste nécessaire.")
print("  Les questions peu lexicales ou paraphrasées sont sa faiblesse connue.")
print("  Leçon 04 : mesurer à quelle fréquence un passage justificatif arrive dans les premiers rangs.")
