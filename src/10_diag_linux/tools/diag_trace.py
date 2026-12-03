"""
Observabilité de l'agent de diagnostic : une trace d'événements, sans changer son comportement
==============================================================================================

La trace enveloppe les points d'entrée existants (modèle producteur, fonctions d'outils, fournisseur du juge) et
relit après coup l'historique de la boucle 06.5, sans rien y modifier. Chaque événement a au minimum :

    t (horodatage ISO), depuis_debut_ms, type, acteur, donnees

Acteurs : agent, producteur, juge, boucle, outil:NOM, python. Le nom du modèle est dans `donnees["modele"]`.

Volume : un message déjà transmis au même acteur n'est pas recopié (seulement `repete` = empreinte et longueur) ;
les sorties brutes des outils restent dans le rapport (`journal_outil`).
Confidentialité : `masquer` remplace des motifs ciblés (mots de passe, jetons, clés privées). Ce n'est pas
un masquage exhaustif : les noms de machine et d'utilisateur restent visibles, ils font partie du diagnostic.
"""

import hashlib
import json
import re
import sys
import time
from datetime import datetime

MOTIFS_SENSIBLES = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)", re.DOTALL), "[CLÉ PRIVÉE MASQUÉE]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 [MASQUÉ]"),
    (re.compile(r"(?i)\b(password|passwd|pwd|mot de passe|token|secret|api[_-]?key|apikey)(\s*[=:]\s*)\S+"), r"\1\2[MASQUÉ]"),
    (re.compile(r"\b(?:sk|ghp|gho|ghs|xox[bp])[-_][A-Za-z0-9_-]{12,}"), "[JETON MASQUÉ]"),
]


def masquer(texte):
    texte = str(texte)
    for motif, remplacement in MOTIFS_SENSIBLES:
        texte = motif.sub(remplacement, texte)
    return texte


def _masquer_profond(valeur):
    if isinstance(valeur, str):
        return masquer(valeur)
    if isinstance(valeur, dict):
        return {k: _masquer_profond(v) for k, v in valeur.items()}
    if isinstance(valeur, (list, tuple)):
        return [_masquer_profond(v) for v in valeur]
    return valeur


def _empreinte(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]


def _court(texte, n=160):
    texte = " ".join(str(texte).split())
    return texte if len(texte) <= n else texte[:n] + "…"


class Trace:
    """Liste d'événements. `sortie` : fonction appelée avec une ligne de texte pour l'affichage en temps réel."""

    def __init__(self, sortie=None, detaille=False):
        self.evenements = []
        self.sortie = sortie
        self.detaille = detaille              # affiche aussi un extrait des messages et des sorties brutes
        self._debut = time.monotonic()
        self._vus = {}                        # acteur -> (nombre de messages, empreinte du préfixe)
        self._charges = set()

    def emettre(self, type_, acteur, **donnees):
        evenement = {"t": datetime.now().isoformat(timespec="milliseconds"),
                     "depuis_debut_ms": round((time.monotonic() - self._debut) * 1000),
                     "type": type_, "acteur": acteur, "donnees": _masquer_profond(donnees)}
        self.evenements.append(evenement)
        if self.sortie:
            self.sortie(self._ligne(evenement))
        return evenement

    # ---- affichage -------------------------------------------------------------------------------------
    def _ligne(self, e):
        d = e["donnees"]
        extra = {k: v for k, v in d.items() if k not in ("messages", "sortie_brute", "apercu", "contenu")}
        resume = ", ".join(f"{k}={_court(v, 70)}" for k, v in extra.items())
        ligne = f"[{e['depuis_debut_ms'] / 1000:7.2f}s] {e['acteur']:<18} {e['type']:<18} {resume}"
        if self.detaille:
            for m in d.get("messages", [])[-2:]:
                contenu = m.get("content") or f"(déjà transmis, {m['longueur']} car., empreinte {m['repete']})"
                ligne += f"\n      > {m['role']}: {_court(contenu, 300)}"
            for cle in ("sortie_brute", "apercu", "contenu"):
                if cle in d:
                    ligne += f"\n      < {_court(d[cle], 400)}"
        return ligne

    # ---- enveloppes ------------------------------------------------------------------------------------
    def _messages_nouveaux(self, acteur, messages):
        """Un message déjà transmis au même acteur n'est pas recopié : on garde son empreinte et sa longueur."""
        vus = self._vus.setdefault(acteur, set())
        sortie = []
        for m in messages:
            h = _empreinte(m)
            if h in vus:
                sortie.append({"role": m["role"], "repete": h, "longueur": len(m["content"])})
            else:
                vus.add(h)
                sortie.append({**m, "empreinte": h})
        return sortie

    def _signaler_chargement(self, acteur, modele):
        if acteur not in self._charges:
            self._charges.add(acteur)
            self.emettre("modele_charge", acteur, modele=modele, deduit="premier appel (chargement par Ollama)")

    def modele(self, appelable, acteur="producteur"):
        """Enveloppe le callable du producteur : mêmes arguments, même résultat."""
        nom = getattr(appelable, "modele", "?")

        def appel(messages, *args, **kwargs):
            self._signaler_chargement(acteur, nom)
            nouveaux = self._messages_nouveaux(acteur, messages)
            avant = (getattr(appelable, "tokens_lus", 0), getattr(appelable, "tokens_ecrits", 0))
            debut = time.monotonic()
            self.emettre("appel_modele", acteur, modele=nom, nb_messages=len(messages),
                         messages=nouveaux)
            try:
                sortie = appelable(messages, *args, **kwargs)
            except Exception as erreur:
                self.emettre("erreur_modele", acteur, modele=nom, erreur=repr(erreur))
                raise
            self.emettre("reponse_modele", acteur, modele=nom, duree_ms=round((time.monotonic() - debut) * 1000),
                         tokens_lus=getattr(appelable, "tokens_lus", 0) - avant[0],
                         tokens_ecrits=getattr(appelable, "tokens_ecrits", 0) - avant[1], sortie_brute=sortie)
            return sortie

        return appel

    def outils(self, fonctions, journal):
        """Enveloppe le dictionnaire nom -> fonction ; `journal` est la liste des Resultat du rapport."""
        def envelopper(nom, fonction):
            def appel(argument):
                debut, avant = time.monotonic(), len(journal)
                self.emettre("outil_appele", f"outil:{nom}", argument=argument)
                try:
                    observation = fonction(argument)
                except Exception as erreur:
                    self.emettre("erreur_outil", f"outil:{nom}", erreur=repr(erreur))
                    raise
                nouveaux = journal[avant:]
                self.emettre("outil_resultat", f"outil:{nom}", duree_ms=round((time.monotonic() - debut) * 1000),
                             statut=nouveaux[-1].statut if nouveaux else "refuse_avant_execution",
                             code_retour=nouveaux[-1].code_retour if nouveaux else None,
                             journal_outil=avant if nouveaux else None, longueur_observation=len(observation),
                             apercu=_court(observation, 200))
                return observation
            return appel

        return {nom: envelopper(nom, f) for nom, f in fonctions.items()}

    def fournisseur(self, fournisseur, acteur="juge"):
        return _FournisseurTrace(self, fournisseur, acteur)

    # ---- enregistrement --------------------------------------------------------------------------------
    def ecrire(self, chemin, **entete):
        charge = {"entete": _masquer_profond(entete), "nb_evenements": len(self.evenements), "evenements": self.evenements}
        chemin.write_text(json.dumps(charge, ensure_ascii=False, indent=1), encoding="utf-8")


class _FournisseurTrace:
    """Même interface que `FournisseurOllama` (generer) ; tout autre attribut est relayé."""

    def __init__(self, trace, fournisseur, acteur):
        self._trace, self._fournisseur, self._acteur = trace, fournisseur, acteur

    def __getattr__(self, nom):
        return getattr(self._fournisseur, nom)

    def generer(self, messages):
        t, acteur, nom = self._trace, self._acteur, getattr(self._fournisseur, "modele", "?")
        t._signaler_chargement(acteur, nom)
        nouveaux = t._messages_nouveaux(acteur, messages)
        debut = time.monotonic()
        t.emettre("appel_modele", acteur, modele=nom, nb_messages=len(messages), messages=nouveaux)
        try:
            sortie = self._fournisseur.generer(messages)
        except Exception as erreur:
            t.emettre("erreur_modele", acteur, modele=nom, erreur=repr(erreur))
            raise
        t.emettre("reponse_modele", acteur, modele=nom, duree_ms=round((time.monotonic() - debut) * 1000), sortie_brute=sortie)
        if getattr(self._fournisseur, "liberer", False):
            t.emettre("modele_decharge", acteur, modele=nom, deduit="keep_alive=0 demandé au fournisseur")
        return sortie


def afficheur_stderr(ligne):
    print(ligne, file=sys.stderr, flush=True)
