"""
08_rag_wikipedia — Leçon 2 : préparer Wikipédia français
======================================================

L'ESSENTIEL EN 30 SECONDES
Avant de rechercher une réponse, il faut des documents lisibles et traçables.
On exporte jusqu'à 200 articles français, puis on les découpe en passages.
Un passage est un morceau de texte accompagné de son titre, de sa section et
de sa provenance : l'information ne doit pas perdre sa source au découpage.

PREMIER EXPORT (réseau explicitement demandé, environ 200 requêtes séquentielles) :
    .venv/bin/python src/08_rag_wikipedia/scripts/02_preparer_wikipedia.py --telecharger
RELECTURE LOCALE (aucune requête réseau) :
    .venv/bin/python src/08_rag_wikipedia/scripts/02_preparer_wikipedia.py

L'API est l'interface de Wikipédia qui répond aux programmes. Son module
TextExtracts fournit un texte déjà rendu : nous n'écrivons pas un analyseur
complet du wikicode et ne téléchargeons pas le dump de toute l'encyclopédie.
Les réponses JSON originales sont conservées dans sources/, puis des fichiers
JSONL (un objet par ligne) décrivent les articles et passages nettoyés.

EXEMPLE FIL ROUGE
« le chat dort . » était notre document écrit à la main. Ici, l'article Chat
est un vrai document externe. Son titre n'est pas sa réponse : les futurs
résultats de recherche devront contenir un passage qui justifie la réponse.

LIMITES
La cible de 600 caractères n'est PAS un budget de tokens BPE. Les phrases
trop longues restent entières et signalées, plutôt que coupées arbitrairement.
Le découpage des phrases est heuristique : abréviations et listes aplaties
peuvent rester imparfaites. Tableaux et mise en page ne sont pas reconstitués.
La révision relevée par l'API est une révision OBSERVÉE : TextExtracts peut
utiliser un cache, on ne certifie pas que son texte correspond exactement à
cette révision. L'archive et son empreinte fixent le texte réellement utilisé.

Aucun modèle chargé, aucun embedding calculé, aucun entraînement. La recherche
BM25 viendra dans la leçon 3. Les sources existantes ne sont jamais écrasées.

OBSERVATION DU PREMIER EXPORT
200 titres demandés : 196 articles retenus et 28 377 passages.
Un titre est absent, trois sont des homonymies ; les exclusions restent visibles.
176 passages dépassent 600 caractères, sans troncature ; 5 doublons internes
aux articles sont retirés. La relecture sans réseau reproduit les mêmes fichiers.
Ces comptages ne constituent pas une évaluation de pertinence.
"""

import argparse
import sys
from pathlib import Path

CHAPITRE = Path(__file__).resolve().parents[1]
RACINE = CHAPITRE.parents[1]
sys.path.insert(0, str(CHAPITRE / "tools"))
from wikipedia import collecter, lire_selection, preparer  # noqa: E402

arguments = argparse.ArgumentParser(description="Préparer le petit export Wikipédia français.")
arguments.add_argument(
    "--telecharger", action="store_true",
    help="Autoriser les requêtes pour les sources absentes ; les sources présentes sont réutilisées.",
)
args = arguments.parse_args()
DOSSIER = RACINE / "datasets/wikipedia_fr/pilote_200_v1"

print("ÉTAPE 1 — sélection fixe, source externe et absence d'entraînement", flush=True)
titres = lire_selection(CHAPITRE / "articles_fr.txt")
print(f"  {len(titres)} titres demandés ; liste pédagogique, non représentative de Wikipédia.")
print(f"  Destination locale : {DOSSIER.relative_to(RACINE)}")
print(f"  Réseau autorisé : {args.telecharger}")

print("\nÉTAPE 2 — conserver les réponses originales de Wikipédia", flush=True)
collecter(titres, DOSSIER, telecharger=args.telecharger)

print("\nÉTAPE 3 — nettoyer, découper et garder la provenance", flush=True)
rapport, manifeste = preparer(titres, DOSSIER)
print(f"  Articles retenus : {rapport['articles_retenus']} / {rapport['titres_demandes']}")
print(f"  Passages : {rapport['passages']}")
print(f"  Phrases dépassant la cible de 600 caractères : {rapport['passages_longs']}")
print(f"  Doublons intra-article retirés : {rapport['doublons_intra_article_retires']}")
for exclusion in rapport["exclusions"]:
    print(f"  Exclu : {exclusion['titre_demande']} — {exclusion['raison']}")

print("\nÉTAPE 4 — un export réutilisable et vérifiable")
print(f"  SHA-256 sélection : {manifeste['selection_sha256']}")
print("  preparation_v1/ : articles.jsonl, passages.jsonl, manifeste.json, rapport.json")
print("  Les empreintes du manifeste identifient toutes les sources utilisées.")
print("  Les liens d'historique et la licence accompagnent chaque passage.")

print("\nÉTAPE 5 — ce qu'on en déduit")
print("  Compter des passages ne prouve ni leur pertinence ni la capacité du GPT à répondre.")
print("  Un contrôle de lecture reste nécessaire ; aucune évaluation RAG n'a encore eu lieu.")
print("  Relancer sans --telecharger reconstruit les mêmes fichiers, sans réseau ni écrasement.")
