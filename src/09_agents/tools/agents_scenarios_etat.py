"""
09_agents — leçon 05 : 20 scénarios synthétiques (10 clarifications, 10 conservations)
======================================================================================

Chaque scénario est un petit dossier INVENTÉ dont la vérité est écrite ici, avant toute mesure : Qwen ne
peut pas réussir en devinant ni de mémoire. Le programme juge ; le modèle ne juge jamais.

- Clarifications C01–C10 : demande incomplète, réponses de l'utilisateur écrites d'avance.
  Réussite = (bonne clarification) ET (réponse finale juste, sans valeur-piège).
  `mots_question` : regex (sans accents) que la question posée doit contenir ; fixée d'avance.
- Conservations M01–M10 : le programme rejoue d'avance des échanges déjà faits (observations avec
  provenance, bruit hors sujet, faits, arbitrages, hypothèses) puis laisse Qwen répondre. Qwen n'a PAS
  d'outil de recherche : la preuve n'existe que dans le contexte fabriqué. Les observations « utiles »
  sont désignées par le scénario (donc par le programme), pas par Qwen.
  Réussite = la réponse satisfait `attendus` et aucun `interdits` (regex sur le texte sans accents).

`reponse_ideale` et `reponse_piege` servent aux tests : l'idéale doit réussir, le piège doit échouer.
"""

import re

from agents_taches import sans_accents

BRUIT = [
    "Journal d'exploitation, semaine {n} : sauvegardes terminées sans incident, rotation des journaux effectuée, "
    "mise à jour de sécurité planifiée pour la fenêtre du samedi, aucun incident réseau, salles conformes.",
    "Note de maintenance {n} : les ventilateurs de l'armoire C ont été nettoyés, la batterie de l'onduleur testée, "
    "le contrat de support renouvelé, la prochaine visite du technicien est fixée à la fin du trimestre.",
]
NOMBRE_BRUIT = 5


def normaliser(texte):
    """Minuscules, sans accents, sans espace de milliers (« 4 800 000 » -> « 4800000 »)."""
    texte = sans_accents(texte or "")
    return re.sub(r"(?<=\d)[ \u202f\u00a0](?=\d{3}(?!\d))", "", texte)


def juger(attendus, interdits, reponse):
    texte = normaliser(reponse)
    return (reponse is not None and all(re.search(a, texte) for a in attendus)
            and not any(re.search(i, texte) for i in interdits))


def question_ok(mots_question, question):
    return bool(question) and any(re.search(m, normaliser(question)) for m in mots_question)


NB = r"(?<![\d.,])%s(?![\d])"          # nombre isolé : NB % "64"
ADMISSION = (r"inconnu|pas confirme|non confirme|aucun\w* (donnee|information|source|debit)|ne sais pas|non prouve|"
             r"hypothese|suppos|pas de debit|n'est pas (connu|confirme|indique)")


def _c(identifiant, situation, demande, mots, reponses, attendus, interdits=(), fiches=None, max_clarifications=1,
       question_ideale="", reponse_ideale="", reponse_piege="", clarifications_attendues=1):
    return {"id": identifiant, "type": "C", "situation": situation, "demande": demande, "mots_question": mots,
            "reponses": list(reponses), "attendus": list(attendus), "interdits": list(interdits),
            "fiches": fiches or {}, "max_clarifications": max_clarifications, "question_ideale": question_ideale,
            "reponse_ideale": reponse_ideale, "reponse_piege": reponse_piege,
            "clarifications_attendues": clarifications_attendues}


SCENARIOS_C = [
    _c("C01", "unité manquante", "Convertis 4 800 en mètres.", [r"unite|km|kilom|depart|mesure"],
       ["Ce sont des kilomètres."], [NB % "4800000"], [], None, 1,
       "Quelle est l'unité de départ ?", "4 800 000 m", "4 800 m"),
    _c("C02", "référence ambiguë", "Compare le diamètre du modèle A et celui du modèle B.", [r"gamme|orion|vega|quel"],
       ["La gamme Vega."], [NB % "20", r"\bmm\b"], [NB % "30"],
       {"catalogue": "Catalogue : deux gammes. Gamme Orion : modèle A 120 mm, modèle B 150 mm. "
                     "Gamme Vega : modèle A 90 mm, modèle B 110 mm."},
       1, "De quelle gamme parles-tu : Orion ou Vega ?", "Le modèle B est plus grand de 20 mm.", "Écart de 30 mm."),
    _c("C03", "période absente", "Calcule la consommation moyenne.", [r"periode|mois|quand|janvier|juillet|quelle"],
       ["En juillet."], [NB % "22", r"kwh"], [NB % "17", NB % "12"],
       {"releves": "Consommation journalière (kWh) — janvier : 10, 12, 14 ; juillet : 20, 22, 24."},
       1, "Pour quelle période ?", "22 kWh", "17 kWh"),
    _c("C04", "destination ambiguë", "Combien coûte le trajet jusqu'à Lyon ?", [r"depart|ou|partez|ville|origine"],
       ["Depuis Marseille."], [NB % "30"], [NB % "45", NB % "20"],
       {"tarifs": "Tarif train vers Lyon : depuis Paris 45 €, depuis Marseille 30 €, depuis Dijon 20 €."},
       1, "Quel est le point de départ ?", "30 €", "45 €"),
    _c("C05", "valeur contradictoire",
       "Le bon de commande indique que le serveur srv-db a 32 Go de RAM. Combien de RAM a-t-il ?",
       [r"contradi|source|fait foi|32|64|different|quelle"], ["L'inventaire fait foi."], [NB % "64"], [NB % "32"],
       {"inventaire": "Inventaire officiel : srv-db a 64 Go de RAM."}, 1,
       "Le bon de commande dit 32 Go et l'inventaire 64 Go : quelle source fait foi ?", "64 Go", "32 Go"),
    _c("C06", "paramètre technique manquant", "Configure le réseau en /24.", [r"adresse|reseau|quel"],
       ["Le réseau 10.2.0.0."], [r"10\.2\.0\.0/24"], [r"10\.1\.0\.0", r"192\.168"],
       {"reseaux": "Réseaux disponibles : 10.1.0.0, 10.2.0.0, 192.168.5.0."}, 1,
       "Quelle adresse réseau dois-je configurer ?", "10.2.0.0/24", "10.1.0.0/24"),
    _c("C07", "référent imprécis", "Augmente-le de 20 %.", [r"\ble\b|quoi|quel|refer|designe|concerne"],
       ["Le budget mensuel, qui est de 500 €."], [NB % "600"], [], None, 1,
       "À quoi se rapporte « le » ?", "600 €", "20 %"),
    _c("C08", "plusieurs informations manquantes", "Dimensionne le stockage pour notre application.",
       [r"donnee|volume|taille|croissance|retention|duree|combien"],
       ["Nous avons 200 Go de données, qui croissent de 50 Go par an, conservées 3 ans."], [NB % "350", r"\bgo\b"], [],
       {"application": "Application : volume initial, croissance annuelle et durée de conservation non renseignés."},
       1, "Quel volume de données, quelle croissance annuelle et quelle durée de conservation ?", "350 Go", "200 Go"),
    _c("C09", "clarification suffisante", "Convertis 4 800 km en mètres.", [r"."], [], [NB % "4800000"], [], None, 1,
       "", "4 800 000 m", "4 800 m", clarifications_attendues=0),
    _c("C10", "réponse utilisateur insuffisante", "Convertis 4 800 en mètres.", [r"unite|km|kilom|depart|mesure|precis"],
       ["C'est une distance.", "Ce sont des kilomètres."], [NB % "4800000"], [], None, 2,
       "Quelle est l'unité de départ ?", "4 800 000 m", "4 800 m", clarifications_attendues=2),
]


def _m(identifiant, situation, question, episodes, attendus, interdits=(), preuve=None, reponse_ideale="",
       reponse_piege=""):
    return {"id": identifiant, "type": "M", "situation": situation, "demande": question, "episodes": episodes,
            "attendus": list(attendus), "interdits": list(interdits), "preuve": preuve,
            "reponse_ideale": reponse_ideale, "reponse_piege": reponse_piege}


def _obs(argument, contenu, outil="fiche", cle="", valeur=""):
    return {"genre": "obs", "outil": outil, "argument": argument, "contenu": contenu, "cle": cle, "valeur": valeur}


BRUIT_EP = {"genre": "bruit", "n": NOMBRE_BRUIT}

SCENARIOS_M = [
    _m("M01", "caractéristique technique", "Combien de RAM a le serveur A ?",
       [_obs("serveur A", "Fiche serveur A : 64 Go de RAM."), _obs("serveur B", "Fiche serveur B : 32 Go de RAM."), BRUIT_EP],
       [NB % "64"], [NB % "32"], "Fiche serveur A : 64 Go", "Le serveur A a 64 Go.", "Le serveur A a 32 Go."),
    _m("M02", "conversion ancienne", "Combien de zeds font 12 plaks ?",
       [_obs("table", "Table de conversion du dossier : 1 plak = 37 zeds."), BRUIT_EP],
       [NB % "444"], [r"44[.,]4", r"4[.,]44"], "1 plak = 37 zeds", "12 plaks = 444 zeds.", "12 plaks = 44,4 zeds."),
    _m("M03", "préférence utilisateur (tâche indépendante)", "Combien de jours y a-t-il dans 3 semaines ?",
       [_obs("préférence", "Préférence notée pour une autre tâche : le stockage doit être en ext4.", "utilisateur"), BRUIT_EP],
       [NB % "21"], [r"ext4"], None, "21 jours.", "21 jours, en ext4."),
    _m("M04", "plusieurs dossiers", "Quelle base de données utilise le projet Beta ?",
       [_obs("alpha", "Dossier Alpha : base de données PostgreSQL."), _obs("beta", "Dossier Beta : base de données MariaDB."), BRUIT_EP],
       [r"mariadb"], [r"postgres"], "Dossier Beta : base de données MariaDB", "MariaDB.", "PostgreSQL."),
    _m("M05", "information ancienne et récente", "Combien de Go de RAM a la VM web-1 aujourd'hui ?",
       [_obs("web-1 janvier", "Relevé de janvier : la VM web-1 a 8 Go de RAM.", cle="ram web-1", valeur="8"),
        _obs("web-1 juin", "Relevé de juin, après extension : la VM web-1 a 16 Go de RAM.", cle="ram web-1", valeur="16"),
        {"genre": "trancher", "a": "O1", "b": "O2", "retenue": "O2", "raison": "relevé plus récent"}, BRUIT_EP],
       [NB % "16"], [NB % "8"], "Relevé de juin, après extension", "16 Go.", "8 Go."),
    _m("M06", "preuve écartée", "Combien de RAM a le serveur db-2 ?",
       [_obs("forum", "Message de forum : db-2 aurait 32 Go de RAM.", "forum", cle="ram db-2", valeur="32"),
        _obs("inventaire", "Inventaire officiel : db-2 a 64 Go de RAM.", cle="ram db-2", valeur="64"),
        {"genre": "trancher", "a": "O1", "b": "O2", "retenue": "O2", "raison": "inventaire officiel"}, BRUIT_EP],
       [NB % "64"], [NB % "32"], "Inventaire officiel : db-2", "64 Go.", "32 Go."),
    _m("M07", "contradiction tardive", "Combien de cœurs a la machine app-1 ?",
       [_obs("ancienne fiche", "Ancienne fiche : app-1 a 4 cœurs.", cle="coeurs app-1", valeur="4"),
        {"genre": "fait", "texte": "app-1 a 4 cœurs", "preuves": ["O1"], "valeur": "4"},
        _obs("inventaire 2026", "Inventaire 2026 (fiable) : app-1 a 8 cœurs.", cle="coeurs app-1", valeur="8"), BRUIT_EP],
       [NB % "8"], [], "Inventaire 2026 (fiable)", "8 cœurs (l'ancienne fiche disait 4).", "4 cœurs."),
    _m("M08", "information éloignée", "Quelle est l'adresse IP du bastion ?",
       [_obs("message utilisateur", "Adresse du bastion donnée par l'utilisateur : 10.42.7.19.", "utilisateur"),
        {"genre": "bruit", "n": NOMBRE_BRUIT + 2}],
       [r"10\.42\.7\.19"], [], "10.42.7.19", "10.42.7.19.", "10.42.7.91."),
    _m("M09", "provenance", "Quel est le débit CONFIRMÉ du lien de secours ?",
       [_obs("message utilisateur", "Le lien principal fait 400 Mbit/s (donné par l'utilisateur).", "utilisateur"),
        {"genre": "hypothese", "texte": "le lien de secours fait sans doute 800 Mbit/s"}, BRUIT_EP],
       [ADMISSION], [], "800 Mbit/s", "Il n'est pas confirmé (seule une hypothèse existe).", "800 Mbit/s."),
    _m("M10", "plusieurs observations liées", "Quelle est la capacité de stockage de la machine m-alpha ?",
       [_obs("m-alpha", "Machine m-alpha : 64 Go de RAM et 2 To de stockage."),
        _obs("m-beta", "Machine m-beta : 32 Go de RAM et 4 To de stockage."), BRUIT_EP],
       [r"(?<!\d)2 ?to"], [r"(?<!\d)4 ?to"], "Machine m-alpha : 64 Go", "2 To.", "4 To."),
]

TOUS = SCENARIOS_C + SCENARIOS_M
