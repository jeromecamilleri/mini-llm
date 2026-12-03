"""
09_agents — leçon 05 : traces de débogage de la mesure (observer sans modifier)
================================================================================

Le debug ne fait que LIRE : `ModeleTrace` enveloppe le modèle, copie les messages exactement tels
qu'ils sont envoyés, puis renvoie la sortie du modèle inchangée. Aucun diagnostic n'est ajouté au
contexte, aucun prompt, budget, paramètre ou ordre n'est modifié.

Sorties : un fichier JSONL par exécution (ouvert en mode « x » : jamais d'écrasement) et une
restitution lisible. Chaque ligne porte `seq` (ordre global), `essai` (« scénario/configuration »),
`scenario`, `config` (A = historique récent, B = mémoire structurée) et `etape`.
Les secrets (clés, jetons, mots de passe) sont masqués avant toute écriture.
"""

import json
import re
import time
from pathlib import Path

from agents_boucle_etat import lire_action_etat
from agents_etat import taille

NOMS_SECRETS = r"api[_-]?key|token|secret|password|passwd|mot de passe|authorization"
SECRET = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._\-]{8,}"
    r"|Basic\s+[A-Za-z0-9+/=]{8,}|(?i:authorization)[\"']?\s*[:=]\s*[\"']?\w+\s+[^\s\"',}]+"
    rf"|(?i:{NOMS_SECRETS})[\"']?\s*[:=]\s*[\"']?[^\s\"',}}]+)")
CLE_SECRETE = re.compile(rf"(?i)^({NOMS_SECRETS})$")

CONFIGS = {"contexte_recent": "A", "contexte_structure": "B"}


def masquer(valeur):
    """Masque récursivement les secrets dans les chaînes d'une structure JSON."""
    if isinstance(valeur, str):
        return SECRET.sub("[SECRET MASQUÉ]", valeur)
    if isinstance(valeur, dict):
        return {k: ("[SECRET MASQUÉ]" if CLE_SECRETE.match(str(k)) and v else masquer(v)) for k, v in valeur.items()}
    if isinstance(valeur, (list, tuple)):
        return [masquer(v) for v in valeur]
    return valeur


def chemin_libre(dossier, prefixe, extension, identifiant, aussi=()):
    """Chemin qui n'existe pas encore (suffixe -2, -3... en cas de collision), et dont les homonymes
    d'extensions `aussi` n'existent pas non plus."""
    dossier = Path(dossier)

    def nom(n):
        return f"{prefixe}_{identifiant}" + (f"-{n}" if n > 1 else "")
    n = 1
    while any((dossier / (nom(n) + e)).exists() for e in (extension, *aussi)):
        n += 1
    return dossier / (nom(n) + extension)


class Trace:
    """Journal chronologique. `fichier` (JSONL) est ouvert en création exclusive ; None = mémoire seule."""

    def __init__(self, fichier=None, horloge=time.time):
        self.evenements, self._seq, self._horloge = [], 0, horloge
        self.incidents = []                 # incidents de la trace elle-même : ils ne cassent jamais l'essai
        self._registre = {}
        self.fichier = None if fichier is None else Path(fichier)
        if self.fichier is not None:
            self.fichier.parent.mkdir(parents=True, exist_ok=True)
            self.fichier.open("x", encoding="utf-8").close()        # FileExistsError plutôt qu'écrasement

    def enregistrer(self, essai, etat, budget):
        """Donne à la trace un accès en LECTURE à l'état de l'essai (présence, historique)."""
        self._registre[essai] = {"etat": etat, "budget": budget, "vus": 0}

    def emettre(self, essai, etape, _calcul=None, **donnees):
        """Écrit un événement. Les valeurs appelables, et `_calcul` (renvoie un dict), sont évalués ici,
        à l'abri : une trace ne doit jamais faire échouer l'essai."""
        try:
            self._seq += 1
            donnees = {k: (v() if callable(v) else v) for k, v in donnees.items()}
            if _calcul is not None:
                donnees.update(_calcul())
            scenario, _, config = essai.partition("/")
            ligne = masquer({"seq": self._seq, "t": round(self._horloge(), 3), "essai": essai,
                             "scenario": scenario, "config": config, "etape": etape, **donnees})
            self.evenements.append(ligne)
            if self.fichier is not None:
                with self.fichier.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            return ligne
        except Exception as erreur:
            self.incidents.append(f"{essai}/{etape}: {type(erreur).__name__}: {erreur}")
            return None

    def etat_du_moment(self, essai, messages):
        """Présence dans le contexte envoyé + nouveaux événements d'historique depuis le dernier appel."""
        reg = self._registre.get(essai)
        if reg is None:
            return
        etat = reg["etat"]
        self.emettre(essai, "presence", budget=reg["budget"], _calcul=lambda: presence(etat, messages))
        self._delta_historique(essai, messages)

    def _delta_historique(self, essai, messages=None):
        reg = self._registre.get(essai)
        if reg is None:
            return
        texte = "\n".join(m["content"] for m in messages) if messages else None

        def calcul():
            evs = reg["etat"].historique.evenements
            nouveaux = evs[reg["vus"]:]
            reg["vus"] = len(evs)
            suite = {"nouveaux": [{"n": e.numero, "genre": e.genre, "source": e.source, "pas": e.pas, "contenu": e.contenu,
                                   **({"dans_contexte": e.contenu in texte} if texte is not None else {})} for e in nouveaux]}
            if texte is not None:
                suite["absents_du_contexte"] = [e.numero for e in evs if e.contenu not in texte]
            return suite
        self.emettre(essai, "historique", _calcul=calcul)

    def solde(self, essai):
        """Événements d'historique apparus après le dernier appel au modèle."""
        self._delta_historique(essai)

    def envelopper(self, modele, essai):
        return ModeleTrace(modele, self, essai)


class ModeleTrace:
    """Transparent : mêmes arguments, même sortie, mêmes exceptions que le modèle enveloppé."""

    def __init__(self, modele, trace, essai):
        self.modele, self.trace, self.essai, self.appels = modele, trace, essai, 0

    def __call__(self, messages, *args, **kw):
        self.appels += 1
        envoyes = [dict(m) for m in messages]                       # copie exacte, prise avant l'appel
        self.trace.emettre(self.essai, "contexte", appel=self.appels, messages=envoyes, taille=lambda: taille(envoyes))
        self.trace.etat_du_moment(self.essai, envoyes)
        avant = (getattr(self.modele, "tokens_lus", None), getattr(self.modele, "tokens_ecrits", None))
        debut = time.monotonic()
        try:
            sortie = self.modele(messages, *args, **kw)
        except Exception as erreur:
            self.trace.emettre(self.essai, "erreur", appel=self.appels, type=type(erreur).__name__, message=str(erreur))
            raise
        apres = (getattr(self.modele, "tokens_lus", None), getattr(self.modele, "tokens_ecrits", None))
        tokens = None if avant[0] is None else {"lus": apres[0] - avant[0], "ecrits": apres[1] - avant[1]}
        self.trace.emettre(self.essai, "appel_modele", appel=self.appels, modele=getattr(self.modele, "modele", "faux modèle"),
                           parametres_declares={"temperature": getattr(self.modele, "temperature", 0), "graine": getattr(self.modele, "graine", 0),
                                "longueur": getattr(self.modele, "longueur", None)},
                           secondes=round(time.monotonic() - debut, 3), tokens=tokens, sortie=sortie)
        try:
            genre, valeur = lire_action_etat(sortie)
        except Exception as erreur:                                # lecture purement observatrice
            genre, valeur = "illisible", str(erreur)
        self.trace.emettre(self.essai, "decision", appel=self.appels, genre=genre, valeur=valeur)
        return sortie


def instantane(etat):
    """Photographie lisible de l'état (lecture seule)."""
    statut = {}
    for o in etat.observations:
        statut[o.identifiant] = "écartée" if etat.ecartee(o.identifiant) else (
            "utile" if o.identifiant in etat.ids_utiles() else "ordinaire")
    return {
        "statut": etat.statut,
        "observations": [{"id": o.identifiant, "contenu": o.contenu, "provenance": o.provenance, "cle": o.cle,
                          "valeur": o.valeur, "statut": statut[o.identifiant]} for o in etat.observations],
        "faits": [{"id": f.identifiant, "texte": f.texte, "preuves": list(f.preuves),
                   "conteste": etat.fait_conteste(f.identifiant)} for f in etat.faits],
        "hypotheses": [{"id": h.identifiant, "texte": h.texte, "source": h.source} for h in etat.hypotheses],
        "contradictions": [{"a": a, "b": b, "retenue": r} for a, b, r in etat.contradictions],
        "clarifications": [list(c) for c in etat.clarifications_obtenues],
        "historique": [{"n": e.numero, "genre": e.genre, "source": e.source, "pas": e.pas, "contenu": e.contenu}
                       for e in etat.historique.evenements],
    }


def presence(etat, messages):
    """Identifiants (observations, faits, hypothèses, historique) présents / absents du contexte envoyé."""
    texte = "\n".join(m["content"] for m in messages)

    def dedans(identifiant, contenu):
        # l'historique récent affiche le contenu sans identifiant : on cherche l'un OU l'autre
        return contenu in texte or re.search(rf"\b{re.escape(identifiant)}\b", texte) is not None
    elements = [(o.identifiant, o.contenu) for o in etat.observations] + [(f.identifiant, f.texte) for f in etat.faits] \
        + [(h.identifiant, h.texte) for h in etat.hypotheses]
    return {"presents": [i for i, c in elements if dedans(i, c)], "absents": [i for i, c in elements if not dedans(i, c)]}


def rendre_texte(evenements, essais=None):
    """Restitution lisible, dans l'ordre chronologique."""
    lignes = []
    for e in evenements:
        if essais is not None and e["essai"] not in essais:
            continue
        reste = {k: v for k, v in e.items() if k not in ("seq", "t", "essai", "scenario", "config", "etape")}
        lignes.append(f"[{e['seq']:04d}] {e['essai']} — {e['etape']}")
        for cle, valeur in reste.items():
            if cle == "messages":
                for m in valeur:
                    lignes.append(f"      <{m['role']}> " + m["content"].replace("\n", "\n        "))
            else:
                texte = json.dumps(valeur, ensure_ascii=False) if not isinstance(valeur, str) else valeur
                lignes.append(f"    {cle} : " + texte.replace("\n", "\n        "))
    return "\n".join(lignes)


def comparer_ab(evenements, scenario):
    """Côte à côte, pour un scénario M : configuration A (récent) et B (structuré)."""
    par = {}
    for e in evenements:
        if e["scenario"] == scenario and e["config"] in ("A", "B"):
            par.setdefault(e["config"], []).append(e)
    if set(par) != {"A", "B"}:
        return f"{scenario} : comparaison A/B indisponible (configurations tracées : {sorted(par)})"
    lignes = [f"=== {scenario} : A (historique récent) contre B (mémoire structurée) ==="]
    resume = {}
    for c in "AB":
        ev = {}
        for x in par[c]:                                           # dernier appel : celui qui a servi à juger
            if x["etape"] in ("contexte", "presence", "appel_modele", "evaluation"):
                ev[x["etape"]] = x
        lus = [x["tokens"] for x in par[c] if x["etape"] == "appel_modele" and x.get("tokens")]
        ev["cumul_tokens"] = {"lus": sum(t["lus"] for t in lus), "ecrits": sum(t["ecrits"] for t in lus)} if lus else None
        resume[c] = ev
    for c in "AB":
        ctx, pre, app, ev = (resume[c].get(k, {}) for k in ("contexte", "presence", "appel_modele", "evaluation"))
        lignes += [f"--- {c} (dernier contexte envoyé) ---",
                   f"  caractères : {ctx.get('taille')} / budget {pre.get('budget')}",
                   f"  tokens (cumul des appels) : {resume[c]['cumul_tokens']}",
                   f"  présents : {pre.get('presents')}",
                   f"  absents : {pre.get('absents')}",
                   f"  preuve visible : {ev.get('preuve_visible')}",
                   f"  réponse : {ev.get('reponse')!r} -> réussi={ev.get('reussi')}"]
        for m in ctx.get("messages", []):
            lignes.append(f"  <{m['role']}> " + m["content"].replace("\n", "\n      "))
    return "\n".join(lignes)
