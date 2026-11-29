"""
08_rag_wikipedia — Leçon 1 : une question, un document et une réponse
==================================================================

    .venv/bin/python src/08_rag_wikipedia/scripts/01_question_et_document.py

L'ESSENTIEL EN 30 SECONDES
Un GPT prédit la suite du texte qu'on lui donne. Ce texte d'entrée, appelé
« prompt », peut contenir une question ET un document. Le document ajoute une
information au contexte, pas aux poids : aucun entraînement n'a lieu ici.

EXEMPLE ÉCRIT À LA MAIN
« le chat dort . » devient « le chat dort dans la cuisine. »
Question : « Où dort le chat ? »
Réponse attendue par nous : « dans la cuisine. »
La réponse attendue sert à lire le résultat ; elle n'est pas ajoutée comme
corrigé au prompt. L'information « cuisine » est bien présente dans la source :
c'est précisément l'aide que l'on souhaite donner.

On recharge le GPT P4 + théâtre de 06_corpus et son BPE à 4 000 fusions.
Le BPE découpe le texte en tokens (morceaux de texte), puis en identifiants.
Ce modèle sait continuer du texte ; suivre une consigne n'est pas garanti.
On lui demande deux courtes suites, sans document puis avec document.
Les poids et la consigne restent identiques, seul le bloc source change.

LE CONTEXTE EST LIMITÉ
T_max est le nombre maximal de tokens visibles à la fois. Le générateur de
05_inference ne conserve que les T_max derniers tokens : sans précaution, une
source trop longue sortirait de la fenêtre pendant la réponse.
On impose donc : tokens du prompt + budget de réponse <= T_max.
Le script refuse un dépassement ou un token inconnu au lieu de les masquer.

LIMITES
Même taille de vocabulaire ne prouve pas même correspondance token/identifiant.
Les scripts d'entraînement de 06_corpus associent P4 + théâtre à bpe_4000.json,
mais l'ancien checkpoint ne contient pas l'empreinte du tokenizer d'origine.
Les empreintes SHA-256 affichées identifient les fichiers utilisés aujourd'hui,
pas leur association historique avec certitude.

Pas de Wikipédia, de recherche, d'index, d'optimiseur ni de téléchargement ici.
Deux générations sur un exemple ne constituent pas une évaluation du RAG.

OBSERVATION DU 28 NOVEMBRE 2026
Avec les fichiers identifiés dans logs/08_rag_wikipedia/rag_01_question_et_document.txt :
56 tokens sans document, 71 avec ; 24 tokens réservés à la suite, T_max = 256.
Le modèle répète « Je ne sais pas » dans les deux cas. La source tient dans le
contexte, mais cet essai ne montre pas une extraction correcte de « cuisine ».
On ne peut pas en déduire un échec général du RAG ni une cause interne précise :
le prompt, le choix glouton et l'apprentissage antérieur peuvent intervenir.
"""

import hashlib
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
RACINE = SRC.parent
sys.path.insert(0, str(SRC / "04_training" / "tools"))
sys.path.insert(0, str(SRC / "05_inference" / "tools"))
sys.path.insert(0, str(SRC / "06_corpus" / "tools"))
from bpe_rapide import BPE  # noqa: E402
from generation import generer  # noqa: E402
from gpt_torch import GPT  # noqa: E402

CHECKPOINT = RACINE / "models/checkpoints/livres_P4_theatre_meilleur.pt"
TOKENIZER = RACINE / "datasets/tokenized/bpe_4000.json"
N_NOUVEAUX = 24
DOCUMENT = "le chat dort dans la cuisine."
QUESTION = "Où dort le chat ?"
REPONSE_ATTENDUE = "dans la cuisine."
CONSIGNE = (
    "Réponds brièvement à la question. Utilise la source si elle est fournie.\n"
    "Si tu ne sais pas, indique-le.\n"
)


def empreinte(chemin):
    """SHA-256 : signature du contenu d'un fichier, lue par petits blocs."""
    calcul = hashlib.sha256()
    with chemin.open("rb") as fichier:
        for bloc in iter(lambda: fichier.read(1024 * 1024), b""):
            calcul.update(bloc)
    return calcul.hexdigest()


def preparer_entree(bpe, question, document, t_max, budget):
    """Construit le prompt sans corrigé et refuse toute perte silencieuse d'information."""
    if budget <= 0:
        raise ValueError("Le budget de réponse doit être strictement positif.")
    source = f"Source : {document}\n" if document else ""
    prompt = f"{CONSIGNE}{source}Question : {question}\nRéponse :"
    ids = bpe.encoder(prompt)
    if 0 in ids:
        raise ValueError("Le prompt contient un token inconnu (<inc>) : vérifier le BPE.")
    if bpe.decoder(ids) != prompt:
        raise ValueError("Le décodage ne restitue pas le prompt à l'identique.")
    if len(ids) + budget > t_max:
        raise ValueError(
            f"Contexte insuffisant : {len(ids)} tokens d'entrée + {budget} de réponse "
            f"> T_max={t_max}. Aucun texte n'a été tronqué."
        )
    return prompt, ids


# ---------------------------------------------------------------
# ÉTAPE 1 : charger un modèle existant, sans rien apprendre
# ---------------------------------------------------------------
for chemin in (CHECKPOINT, TOKENIZER):
    if not chemin.is_file():
        raise SystemExit(
            f"Fichier local requis absent : {chemin}\n"
            "Rétablir le checkpoint de 06_corpus et son tokenizer associé ; "
            "cette leçon ne lance aucun entraînement pour les recréer."
        )

torch.set_num_threads(2)
bpe = BPE.charger(TOKENIZER)
contenu = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
config = contenu["config"]
if bpe.taille != config["taille_vocab"]:
    raise ValueError(
        f"Vocabulaire incompatible : BPE={bpe.taille}, modèle={config['taille_vocab']}."
    )
modele = GPT(**config)
modele.load_state_dict(contenu["poids"])
modele.eval()
modele.requires_grad_(False)
del contenu

print("ÉTAPE 1 — modèle et tokenizer, sur CPU, sans entraînement")
print(f"  Checkpoint : {CHECKPOINT.relative_to(RACINE)}")
print(f"  SHA-256 : {empreinte(CHECKPOINT)}")
print(f"  Tokenizer : {TOKENIZER.relative_to(RACINE)}")
print(f"  SHA-256 : {empreinte(TOKENIZER)}")
print(f"  PyTorch : {torch.__version__} ; threads CPU : {torch.get_num_threads()}")
print(f"  Configuration : {config}")
print(f"  Paramètres : {modele.nb_parametres():,}")
print("  Dimensions compatibles ; identité historique du BPE non certifiée par le checkpoint.")


# ---------------------------------------------------------------
# ÉTAPE 2 : distinguer source, question et corrigé
# ---------------------------------------------------------------
print("\nÉTAPE 2 — un document écrit à la main, pas un article Wikipédia")
print(f"  Source : {DOCUMENT}")
print(f"  Question : {QUESTION}")
print(f"  Réponse attendue (pour notre lecture seulement) : {REPONSE_ATTENDUE}")
print("  L'information est fournie dans la source ; le corrigé n'est pas ajouté au prompt.")


# ---------------------------------------------------------------
# ÉTAPE 3 : regarder les entrées exactes et réserver la place de la suite
# ---------------------------------------------------------------
entrees = []
for nom, document in (("sans document", None), ("avec document", DOCUMENT)):
    prompt, ids = preparer_entree(bpe, QUESTION, document, modele.T_max, N_NOUVEAUX)
    entrees.append((nom, ids))
    print(f"\nÉTAPE 3 — entrée {nom}")
    print("--- début du prompt ---")
    print(prompt)
    print("--- fin du prompt ---")
    print(f"  Identifiants BPE : {ids}")
    print(f"  Entrée : {len(ids)} tokens ; réponse réservée : {N_NOUVEAUX} tokens")
    print(f"  Total : {len(ids) + N_NOUVEAUX} / {modele.T_max} ; aucun <inc>, aucune troncature.")


# ---------------------------------------------------------------
# ÉTAPE 4 : produire une suite, sans la confondre avec la réponse attendue
# ---------------------------------------------------------------
print("\nÉTAPE 4 — choix du token le plus probable, sans tirage ni filtre")
with torch.inference_mode():
    for nom, ids in entrees:
        sortie = generer(modele, ids, N_NOUVEAUX, generateur=None)
        nouveaux = sortie[len(ids):]
        print(f"\n  {nom} — uniquement les {len(nouveaux)} nouveaux tokens :")
        print(repr(bpe.decoder(nouveaux)))

print("\nÉTAPE 5 — ce qu'il faut regarder")
print("  La suite produite répond-elle à « où » ? Est-elle appuyée par la source ?")
print("  Une suite différente ne prouve pas que le document est utilisé correctement.")
print("  La génération s'arrête au budget fixé, pas nécessairement à la fin d'une phrase.")
print("  Aucun poids modifié, aucun document recherché : ce n'est pas encore un RAG complet.")
