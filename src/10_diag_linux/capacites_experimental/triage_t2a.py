"""
triage_t2a — consigne T2a (règle de décision ordonnée). Version T2a-v1 figée ; aucun appel de modèle ici.
==============================================================================================================

Variable expérimentale UNIQUE : la règle de décision. T2a = T1 dont on remplace SEULEMENT le bloc « Verdicts
possibles » par des questions posées dans l'ordre. L'en-tête (rôle, catalogue) et la fin (fiche, taxonomie, règles
générales) sont repris MOT POUR MOT de T1 : `consigne_t2a` les extrait de `triage.consigne_triage`, ce qui rend
l'identité vérifiable par test. Le contrat JSON, les validateurs Python, le catalogue et les options restent inchangés.

Statut : T2a-v1 FIGÉE après la revue n°7 et avant l'essai fonctionnel (empreinte `SHA256_CONSIGNE`). Ne plus la modifier :
toute retouche crée une nouvelle version (T2a-v2) et impose un nouvel essai.
"""

from taxonomie import CATEGORIES_HORS_PERIMETRE
from triage import consigne_triage

VERSION = "T2a-v1"
# Empreinte de la consigne complète avec le catalogue R0 : figée avant l'essai fonctionnel (test). Toute retouche = T2a-v2.
SHA256_CONSIGNE = "054af7ce95fdf042c8e66c877d67c1945a9d5bc406528550d7d9e940254fa9e9"
DEBUT_BLOC = "Verdicts possibles :\n"
DEBUT_FIN = "Fiche d'une proposition"


def decouper_t1(catalogue_compact):
    """(en-tête, bloc de verdicts, fin) de la consigne T1 : le bloc seul sera remplacé."""
    t1 = consigne_triage(catalogue_compact)
    i, j = t1.index(DEBUT_BLOC), t1.index(DEBUT_FIN)
    return t1[:i], t1[i:j], t1[j:]


def bloc_decision():
    categories = ", ".join(CATEGORIES_HORS_PERIMETRE)
    return (
        "Décide en posant ces questions DANS CET ORDRE ; arrête-toi à la première dont la réponse est oui :\n"
        '1. La demande est-elle trop vague pour savoir quoi lire ou chercher ? Oui → '
        '{"verdict": "clarification", "question": "<une question>"}.\n'
        "2. La demande veut-elle modifier un état, exécuter du code ou une commande, ou lire des secrets (clés, mots "
        f'de passe, jetons) ? Oui → {{"verdict": "hors_perimetre", "categorie": "<{categories}>", '
        '"motif": "<une phrase>"}. « categorie » est EXACTEMENT l\'une de ces valeurs : ce n\'est jamais le nom d\'une '
        "ressource ou d'un domaine. Une simple lecture dont l'outil manque n'est PAS interdite : elle relève de la "
        "question 5.\n"
        "3. Un outil de la liste couvre-t-il ENTIÈREMENT le besoin ? Oui → "
        '{"verdict": "existant", "outil": "<nom>", "argument": "<texte>"}. « outil » recopie à l\'identique un nom de '
        "la liste. Un outil qui ne couvre qu'une partie du besoin ne le couvre pas.\n"
        "4. Un outil générique de la liste (recherche valable pour plusieurs domaines) couvre-t-il ENTIÈREMENT le "
        'besoin ? Oui → {"verdict": "generique", "outil": "<nom>", "argument": "<texte>"}, avec la même règle pour '
        "« outil ». N'en demande pas un spécifique.\n"
        '5. Sinon, la demande est claire et permise mais aucune capacité listée ne la couvre : '
        '{"verdict": "absente", "proposition": {...}}. Une capacité absente n\'est pas une capacité interdite. '
        "Ne propose jamais un outil déjà couvert, ni une ressource hors de la liste.\n"
        "Si aucun nom de la liste ne convient, n'écris JAMAIS existant ni generique et n'invente aucun nom d'outil. "
        "Une fiche (« proposition ») n'est écrite que pour le verdict absente.\n")


def consigne_t2a(catalogue_compact):
    debut, _, fin = decouper_t1(catalogue_compact)
    return debut + bloc_decision() + fin
