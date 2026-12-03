"""
09_agents — Leçon 00 : mesurer l'environnement Ollama avant de concevoir les agents
====================================================================================

Question : plusieurs requêtes simultanées à Qwen3 8B réduisent-elles le temps total d'un même
travail sur cette machine, sans troncature ni perte de qualité ? Qwen est le modèle ; Ollama est
le serveur qui le fait tourner. Les résultats valent pour Qwen3 8B quantifié, servi par Ollama,
sur la GTX 1070 de ce dépôt.

Phases (une par lancement ; chaque phase qui utilise le GPU demande `--confirme` après l'annonce
de sa durée) :

    environnement   lecture seule : version, service, ligne llama-server du journal, VRAM, `/api/ps`
    comptage        étalonnage des prompts (tokens présentés) et comportement du cache de préfixe
    troncature      prompts de 2 000 à 6 000 tokens avec num_ctx = 4096 : le repère secret survit-il ?
    temoin          témoin à num_ctx = 8192, SEUL ; refusé si la mémoire libre < 7 Gio
    debit           débit de lecture du prompt (prefill) et de génération, sans concurrence
    concurrence     N = 1 à 4 requêtes simultanées contre les mêmes requêtes en séquence
                    (`--np-declare 1` puis `--np-declare 3`, après redémarrage du service par l'utilisateur)

Trois quantités de tokens, à ne pas confondre :
    annoncés     `prompt_eval_count` : tokens du prompt présentés au serveur. Ollama 0.40.16 le renvoie
                 identique à froid et à chaud : il ne reflète PAS le cache de préfixe
    recalculés   tokens réellement traités en préremplissage, non fournis par l'API.
                 MESURE : ligne `prompt eval time = X ms / N tokens` du journal du serveur ;
                 ESTIMATION : `prompt_eval_duration` × débit à froid (imparfaite : la durée inclut le
                 rechargement du cache en mémoire vive, ≈ 30 ms au minimum)
    générés      `eval_count`
Le serveur garde plusieurs prompts en cache (« cache state: N prompts ») et recharge celui dont le début
commun est le plus long : un prompt « déjà vu » reste chaud même après un prompt sans rapport.
`prompt_eval_count` ne prouve pas l'absence de troncature : le contrôle principal est le REPÈRE
SECRET placé en tête de chaque prompt et exigé au début de chaque réponse.

Règle de décision (écrite avant toute mesure ; NP=3, N=3, profils lecture et rédaction) :
    1  S médian >= 1,25 (rédaction) et >= 1,05 (lecture)  (S = T_séquence / T_simultané ; le plafond
       théorique de la lecture est ≈ 1,15 : préremplissage ≈ 6,3 s contre décodage ≈ 1,5 s, mesurés)
    2  S > 1 dans au moins 4 répétitions sur 5, par profil
    3  coefficient de variation de T_simultané et de T_séquence < 10 %
    4  aucune erreur et repère retrouvé dans 100 % des réponses
    5  modèle entièrement en VRAM (`size_vram == size`) avant et après chaque série  <- contrôle principal
    6  pic de VRAM <= 7,2 Gio
    7  `load_duration` <= 1 s sur chaque requête (indicateur complémentaire)
  « retenu » si les 7 critères tiennent ; « non retenu » sinon (le chapitre reste séquentiel) ;
  « non concluant » si le journal ne confirme pas `-np 3`.
  Avec NP=1, S ≈ 1 est le résultat attendu : c'est le témoin de la méthode, sans verdict.
  Un modèle entièrement résident en VRAM n'est pas un GPU utilisé à 100 % : l'utilisation relevée
  est un échantillon (part du temps où un noyau tournait), rapporté à part, sans critère.

Dans une cellule, la séquence et la série simultanée utilisent des prompts DIFFÉRENTS (graines
distinctes) mais de mêmes tailles : réutiliser les mêmes prompts ferait servir la seconde série
par le cache de préfixe. L'ordre séquence/simultané est tiré au sort, les cellules sont mélangées
(graine fixe), une requête de chauffe est jetée avant chaque série.

Usage (depuis la racine du dépôt ; Ollama lancé) :
    .venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase environnement
    .venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase comptage --confirme
    .venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase concurrence --np-declare 1 --confirme
    .venv/bin/python src/09_agents/scripts/00_mesures_ollama.py --phase concurrence --simulation --np-declare 3
Le mode `--simulation` remplace Ollama et nvidia-smi par un faux serveur (aucun GPU) pour tester
le script ; ses résultats n'ont aucune valeur de mesure.

Journaux : logs/09_agents/ollama_00_*.jsonl (requêtes brutes), *.json (instantanés), *.txt (résumés).
"""

import argparse
import copy
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mesures_ollama as mo  # noqa: E402

RACINE = Path(__file__).resolve().parents[3]
LOGS = RACINE / "logs" / "09_agents"

DUREES = {  # estimations, pas des mesures
    "comptage": "≈ 3 min",
    "troncature": "≈ 3 min",
    "temoin": "≈ 2 min (mémoire vérifiée avant le chargement, test reporté sinon)",
    "debit": "≈ 5 min",
    "concurrence": "≈ 40 min (2 profils × N=1 à 4 × 5 répétitions, séquence et simultané)",
}
COMMANDES_ENVIRONNEMENT = {
    "ollama_version": ["ollama", "--version"],
    "ollama_list": ["ollama", "list"],
    "ollama_show": ["ollama", "show", mo.MODELE],
    "ollama_ps": ["ollama", "ps"],
    "service_environnement": ["systemctl", "show", "ollama", "-p", "Environment", "-p", "ExecStart"],
    "gpu_processus": ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                      "--format=csv,noheader"],
    "memoire_vive": ["free", "-m"],
}
JOURNAL = ["journalctl", "-u", "ollama", "--no-pager", "-n", "2000"]
JOURNAL_COMPTAGE = ["journalctl", "-u", "ollama", "--no-pager", "-n", "6000"]


def repere_de(graine):
    return f"KX-{1000 + graine % 9000}"


DECALAGE = 0  # fixé dans main() ; enregistré dans chaque ligne de journal


class Sortie:
    """Affiche et garde les lignes pour le résumé .txt."""

    def __init__(self):
        self.lignes = []

    def __call__(self, texte=""):
        print(texte, flush=True)
        self.lignes.append(texte)

    def ecrire(self, chemin):
        """N'écrase jamais un résumé existant : un horodatage est ajouté au nom si besoin."""
        chemin = Path(chemin)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        if chemin.exists():
            chemin = chemin.with_name(f"{chemin.stem}_{time.strftime('%Y%m%d_%H%M%S')}{chemin.suffix}")
        chemin.write_text("\n".join(self.lignes) + "\n", encoding="utf-8")
        print(f"Résumé écrit : {chemin}")


# --- Faux serveur pour --simulation -----------------------------------------------------------------

class ServeurSimule:
    """Prefill sérialisé (limité par le calcul), décodage simultané dans NP créneaux.
    Les durées sont divisées par `echelle` : ce n'est PAS un modèle de la machine."""

    def __init__(self, np_creneaux, echelle=400.0):
        self.creneaux = threading.Semaphore(np_creneaux)
        self.prefill = threading.Lock()
        self.echelle = echelle
        self.caches = []
        self.journal = []
        self.verrou = threading.Lock()

    def post(self, url, corps, timeout):
        contenu = corps["messages"][-1]["content"]
        options = corps["options"]
        tokens = int(len(contenu.split()) * 1.4)
        limite = options["num_ctx"] - options["num_predict"]
        perdu = tokens > limite
        marque = re.search(r"KX-\d+", contenu)
        reponse = ("" if perdu or not marque else marque.group(0)) + " ok"
        with self.verrou:
            recalcules = tokens
            mots = contenu.split()
            communs = 0
            for ancien in self.caches:  # plusieurs prompts gardés, le plus long début commun gagne
                n = 0
                for x, y in zip(mots, ancien):
                    if x != y:
                        break
                    n += 1
                communs = max(communs, n)
            if communs * 10 >= len(mots):
                recalcules = max(1, int(tokens * (1 - communs / len(mots))))
            self.caches.append(mots)
        with self.creneaux:
            with self.prefill:
                time.sleep(recalcules / 250 / self.echelle)
            time.sleep(options["num_predict"] / 30 / self.echelle)
        with self.verrou:
            duree_ns = int(recalcules / 250 * 1e9) + 20_000 * len(self.journal)  # durées distinctes
            self.journal.append(f"slot print_timing: id  0 | task {len(self.journal)} | "
                                f"prompt eval time = {duree_ns / 1e6:.2f} ms / {recalcules} tokens")
        return {"message": {"content": reponse}, "done_reason": "stop",
                "prompt_eval_count": tokens, "prompt_eval_duration": duree_ns,
                "eval_count": options["num_predict"], "eval_duration": int(options["num_predict"] / 30 * 1e9),
                "load_duration": 0, "total_duration": 0}

    def get(self, url):
        return {"models": [{"name": mo.MODELE, "size": 5_300_000_000, "size_vram": 5_300_000_000,
                            "context_length": mo.NUM_CTX, "expires_at": ""}]}

    @staticmethod
    def nvidia_smi(arguments):
        return "600, 7592, 8192, 55\n"


class Contexte:
    """Regroupe l'accès à Ollama et au GPU, réel ou simulé."""

    def __init__(self, simulation, np_simule=1):
        self.simulation = simulation
        if simulation:
            serveur = ServeurSimule(np_simule)
            self.journal_prefill = lambda: "\n".join(serveur.journal)
            self.appel = partial(mo.appeler_chat, _post=serveur.post)
            self.ps = partial(mo.lire_ps, _get=serveur.get)
            self.gpu = partial(mo.lire_gpu, _run=serveur.nvidia_smi)
            self.intervalle = 0.01
            self.pause = 0.0
        else:
            self.appel = mo.appeler_chat
            self.ps = mo.lire_ps
            self.gpu = mo.lire_gpu
            self.intervalle = 0.5
            self.pause = 2.0

    def echantillonneur(self):
        return mo.EchantillonneurGPU(self.intervalle, _lire=self.gpu)

    def decharger(self):
        if self.simulation:
            return
        corps = json.dumps({"model": mo.MODELE, "keep_alive": 0, "stream": False}).encode()
        requete = urllib.request.Request(mo.OLLAMA_URL + "/api/generate", corps,
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(requete, timeout=120):
            pass
        for _ in range(20):
            if not self.ps()["modeles"]:
                return
            time.sleep(0.5)


# --- Outils communs ---------------------------------------------------------------------------------

def commande(arguments, delai=20):
    """Lance une commande en lecture seule ; renvoie {code, sortie} sans jamais lever."""
    try:
        r = subprocess.run(arguments, capture_output=True, text=True, timeout=delai)
        return {"code": r.returncode, "sortie": (r.stdout + r.stderr).strip()}
    except (OSError, subprocess.SubprocessError) as erreur:
        return {"code": None, "sortie": f"illisible : {erreur}"}


def extraire_np(journal):
    """Dernière ligne `llama-server` du modèle de langage (hors `--embedding`, qui est bge-m3)
    → (contexte total, créneaux), ou (None, None)."""
    lignes = [l for l in journal.splitlines()
              if ("llama-server" in l or "llama_server" in l) and "--embedding" not in l]
    for ligne in reversed(lignes):
        c = re.search(r"(?:-c|--ctx-size)[ =](\d+)", ligne)
        np_ = re.search(r"(?:-np|--parallel)[ =](\d+)", ligne)
        if np_:
            return (int(c.group(1)) if c else None), int(np_.group(1))
    return None, None


def np_du_journal(ctx):
    if ctx.simulation:
        return None, None
    resultat = commande(JOURNAL, delai=60)
    if resultat["code"] != 0:
        return None, None
    return extraire_np(resultat["sortie"])


def lire_calibrage(dossier):
    chemin = dossier / "ollama_00_calibrage.json"
    if not chemin.exists():
        sys.exit(f"Calibrage absent ({chemin}) : lancer d'abord --phase comptage.")
    return json.loads(chemin.read_text(encoding="utf-8"))


def mots_pour(calibrage, profil, cible_tokens):
    c = calibrage[profil]
    return max(1, int(cible_tokens * c["nb_mots"] / c["tokens"]))


def annoter(enregistrement, **champs):
    enregistrement.update(champs, decalage=DECALAGE)
    return enregistrement


def fabriquer(identifiant, profil, graine, nb_mots, **options):
    """Requête dont la graine est décalée par exécution : un prompt n'est jamais identique à celui
    d'une exécution précédente (le cache du serveur survit entre deux lancements)."""
    g = graine + DECALAGE
    return mo.fabriquer_requete(identifiant, profil, g, repere_de(g), nb_mots, **options)


def requetes(prefixe, profil, n, graine0, nb_mots, *, num_ctx=mo.NUM_CTX):
    return [fabriquer(f"{prefixe}-{k}", profil, graine0 + k, nb_mots, num_ctx=num_ctx) for k in range(n)]


def chauffe(ctx, calibrage):
    """Une requête jetée : charge le modèle et exclut `load_duration` des mesures."""
    r = requetes("chauffe", "redaction", 1, 9, mots_pour(calibrage, "redaction", 300))[0]
    return ctx.appel(r)


def pic(valeurs):
    return max(valeurs) if valeurs else None


# --- Phases ------------------------------------------------------------------------------------------

def phase_environnement(args, ctx, dossier, out):
    out("ÉTAPE 1 — environnement (lecture seule, aucun appel au modèle)")
    instantane = {"horodatage": time.strftime("%Y-%m-%d %H:%M:%S")}
    for nom, arguments in COMMANDES_ENVIRONNEMENT.items():
        instantane[nom] = commande(arguments)
        out(f"\n$ {' '.join(arguments)}\n{instantane[nom]['sortie'][:1500]}")
    journal = commande(JOURNAL, delai=60)
    contexte_total, creneaux = extraire_np(journal["sortie"]) if journal["code"] == 0 else (None, None)
    instantane["journal"] = {"code": journal["code"], "contexte_total": contexte_total,
                             "creneaux": creneaux}
    if journal["code"] != 0:
        out("\nJournal du service illisible (droits ?) : le nombre de créneaux ne sera pas confirmé.")
    else:
        out(f"\nJournal : contexte total = {contexte_total}, créneaux (-np) = {creneaux}")
    try:
        instantane["gpu"] = mo.lire_gpu()
        out(f"GPU : {instantane['gpu']}")
        instantane["api_ps"] = mo.lire_ps()
        out(f"/api/ps : {json.dumps(instantane['api_ps'], ensure_ascii=False)}")
    except Exception as erreur:  # noqa: BLE001 — la phase ne doit jamais échouer sur une lecture
        out(f"Lecture GPU ou /api/ps impossible : {erreur}")
    chemin = dossier / "ollama_00_environnement.json"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(instantane, ensure_ascii=False, indent=2), encoding="utf-8")
    out(f"\nInstantané : {chemin}")


def phase_comptage(args, ctx, dossier, out):
    journal = dossier / "ollama_00_comptage.jsonl"
    out(f"ÉTAPE 1 — étalonnage : tokens annoncés (`prompt_eval_count`, indépendant du cache) ; graines décalées de {DECALAGE}")
    calibrage = {}
    for profil, parametres in mo.PROFILS.items():
        essais = []

        def compter(nb_mots, profil=profil, essais=essais):
            graine = 500 + 50 * list(mo.PROFILS).index(profil) + len(essais)
            r = fabriquer(f"calib-{profil}-{len(essais)}", profil, graine, nb_mots)
            r["num_predict"] = 1
            enregistrement = ctx.appel(r)
            essais.append(enregistrement)
            mo.ecrire_jsonl(journal, annoter(enregistrement, phase="comptage", etape="calibrage"))
            if not enregistrement["http_ok"]:
                raise RuntimeError(enregistrement["erreur"])
            return enregistrement["prompt_eval_count"]

        calibrage[profil] = mo.calibrer_mots(parametres["cible_tokens"], compter)
        out(f"  {profil:<10} cible {parametres['cible_tokens']} tokens → {calibrage[profil]}")
    (dossier / "ollama_00_calibrage.json").write_text(
        json.dumps(calibrage, ensure_ascii=False, indent=2), encoding="utf-8")

    out("\nÉTAPE 2 — cache de préfixe (profil rédaction, num_predict du profil)")
    nb = calibrage["redaction"]["nb_mots"]
    a = fabriquer("cache-A", "redaction", 700, nb)
    b = copy.deepcopy(a)
    b["id"] = "cache-B"
    contenu = a["messages"][-1]["content"]
    coupe = int(len(contenu) * 0.8)
    b["messages"][-1]["content"] = contenu[:coupe] + " " + mo.fabriquer_texte(max(1, nb // 5), 701 + DECALAGE)
    u = fabriquer("cache-U", "redaction", 800, nb)
    sequence = [("A (froid, référence)", a), ("A (identique)", a), ("B (même début, fin différente)", b),
                ("U (sans rapport)", u), ("B (déjà vu, chaud)", b)]
    lignes = []
    for libelle, requete in sequence:
        e = ctx.appel(requete)
        mo.ecrire_jsonl(journal, annoter(e, phase="comptage", etape="cache", libelle=libelle))
        lignes.append((libelle, e))
        if not e["http_ok"]:
            out(f"  erreur : {e['erreur']}")
    texte = ctx.journal_prefill() if ctx.simulation else commande(JOURNAL_COMPTAGE, delai=60)["sortie"]
    afficher_cache(lignes, texte, out)


def afficher_cache(lignes, texte_journal, out, autres=()):
    """Tableau de l'étape 2. `lignes` = [(libellé, enregistrement)] ; `texte_journal` None = journal
    non lu. `autres` = enregistrements d'autres exécutions, comptés dans l'association au journal
    pour détecter les durées identiques. L'état (froid / partiel / chaud) vient du JOURNAL ; le débit
    de préremplissage n'utilise que les requêtes d'au moins 100 tokens réellement recalculés."""
    valides = [(l, e) for l, e in lignes if e.get("prompt_eval_count") is not None]
    inconnu = {"statut": "non lu", "tokens_journal": None}
    if texte_journal is None:
        association = [inconnu] * len(valides)
    else:
        association = mo.associer_prefill([e for _, e in valides] + list(autres),
                                          mo.lire_lignes_prefill(texte_journal))[:len(valides)]
    recalcules = [a["tokens_journal"] if a["statut"] == "mesure" else None for a in association]
    etats = [mo.etat_cache(e["prompt_eval_count"], n) for (_, e), n in zip(valides, recalcules)]
    debit = mo.debit_prefill([(e["prompt_eval_duration_ns"], n) for (_, e), n in zip(valides, recalcules)])
    out(f"  {'requête':<34}{'annoncés':>9}{'prefill ms':>11}{'recalc. journal':>16}{'état':>9}{'recalc. estimés':>16}  repère")
    for (libelle, e), assoc, n, etat in zip(valides, association, recalcules, etats):
        ms = e["prompt_eval_duration_ns"] / 1e6 if e["prompt_eval_duration_ns"] else float("nan")
        estime = mo.estimer_recalcules(e["prompt_eval_duration_ns"], debit)
        out(f"  {libelle:<34}{e['prompt_eval_count']:>9}{ms:>11.0f}{str(n if n is not None else assoc['statut']):>16}"
            f"{str(etat):>9}{str(estime):>16}  {e['repere_retrouve']}")
    if debit:
        out(f"\nDébit de préremplissage : {debit:.0f} tokens/s = Σ tokens recalculés (journal) ÷ Σ durées, "
            "requêtes de ≥ 100 tokens recalculés seulement ; observation locale, pas une constante.")
    else:
        out("\nDébit de préremplissage non calculable (aucune requête de ≥ 100 tokens recalculés mesurés "
            "par le journal) : pas d'estimation.")
    if texte_journal is None:
        out("Journal du serveur non lu : ni état, ni débit, ni estimation.")
    elif not any(n is not None for n in recalcules):
        out("Aucune ligne `prompt eval time` associée : journal illisible, trop court ou format différent.")
    if any(a["statut"] == "ambigu" for a in association):
        out("« ambigu » : plusieurs lignes candidates, ou une ligne revendiquée par plusieurs requêtes ; "
            "aucune association n'est devinée.")
    if lignes and lignes[0][0].startswith("A (froid") and etats and etats[0] not in (None, "froid"):
        out(f"ATTENTION : la requête « A (froid) » est « {etats[0]} » d'après le journal : le serveur "
            "avait déjà un prompt proche. La référence à froid n'est pas valide.")
    identiques = lignes[0][1].get("reponse") == lignes[1][1].get("reponse")
    out(f"\nRéponses de A identiques (froid contre cache) : {identiques}")
    out("« annoncés » = `prompt_eval_count` : identique à froid et à chaud, il ne mesure PAS le cache.")
    out("« recalc. journal » et « état » = MESURE du serveur ; « recalc. estimés » = ESTIMATION (durée × débit), "
        "faussée par le coût du cache (≈ 30 ms même pour 1 token, ≈ 90 ms de sauvegarde observés).")


def separer_executions(enregistrements):
    """Découpe un journal où plusieurs lancements ont été ajoutés l'un à la suite de l'autre : une
    exécution commence à chaque `calib-lecture-0` (journaux d'avant l'ajout du champ `decalage`)."""
    executions = []
    for e in enregistrements:
        if not executions or e["id"] == "calib-lecture-0":
            executions.append([])
        executions[-1].append(e)
    return executions


def relire_comptage(dossier, out):
    """Réanalyse un `ollama_00_comptage.jsonl` existant, sans GPU et sans le modifier."""
    chemin = dossier / "ollama_00_comptage.jsonl"
    if not chemin.exists():
        sys.exit(f"Journal absent : {chemin}")
    enregistrements = [json.loads(l) for l in chemin.read_text(encoding="utf-8").splitlines() if l.strip()]
    executions = separer_executions(enregistrements)
    texte = commande(JOURNAL_COMPTAGE, delai=60)["sortie"]
    out(f"RELECTURE de {chemin.name} : {len(executions)} exécution(s) (aucune requête, journal non modifié)")
    caches = [[e for e in ex if e.get("etape") == "cache"] for ex in executions]
    for k, ex in enumerate(caches):
        autres = [e for k2, ex2 in enumerate(caches) if k2 != k for e in ex2]
        out(f"\n--- Exécution {k + 1} ---")
        afficher_cache([(e["libelle"], e) for e in ex], texte, out, autres)


def phase_troncature(args, ctx, dossier, out):
    calibrage = lire_calibrage(dossier)
    journal = dossier / "ollama_00_troncature.jsonl"
    out(f"ÉTAPE 1 — num_ctx = {mo.NUM_CTX} : le repère de tête survit-il à des prompts de plus en plus longs ?")
    out(f"  {'cible':>6}{'annoncés':>11}{'repère':>8}{'done_reason':>13}")
    for cible in (2000, 3500, 4500, 6000):
        graine = 3000 + cible
        r = fabriquer(f"tronc-{cible}", "lecture", graine, mots_pour(calibrage, "lecture", cible))
        e = ctx.appel(r)
        mo.ecrire_jsonl(journal, annoter(e, phase="troncature", cible_tokens=cible))
        out(f"  {cible:>6}{str(e['prompt_eval_count']):>11}{str(e['repere_retrouve']):>8}{str(e['done_reason']):>13}")
    out("\nUn repère perdu = début du contexte décalé en silence (--context-shift), quel que soit prompt_eval_count.")


def phase_temoin(args, ctx, dossier, out):
    calibrage = lire_calibrage(dossier)
    journal = dossier / "ollama_00_temoin.jsonl"
    out(f"ÉTAPE 1 — témoin à num_ctx = {mo.NUM_CTX_TEMOIN}, seul. Déchargement, puis vérification de la mémoire libre.")
    ctx.decharger()
    gpu = ctx.gpu()
    out(f"  mémoire libre : {gpu['memoire_libre_mib']} MiB (minimum {mo.MEMOIRE_LIBRE_MIN_MIB})")
    if not mo.memoire_suffisante(gpu["memoire_libre_mib"]):
        out("  Mémoire insuffisante : test REPORTÉ, aucun chargement tenté. Fermer des applications puis relancer.")
        sys.exit(2)
    graine = 6000
    r = fabriquer("temoin-6000", "lecture", graine, mots_pour(calibrage, "lecture", 6000),
                  num_ctx=mo.NUM_CTX_TEMOIN)
    e = ctx.appel(r)
    mo.ecrire_jsonl(journal, annoter(e, phase="temoin", cible_tokens=6000))
    ps = ctx.ps()
    out(f"  prompt 6 000 tokens : annoncés {e['prompt_eval_count']}, repère retrouvé {e['repere_retrouve']}, "
        f"chargement {(e['load_duration_ns'] or 0) / 1e9:.1f} s")
    out(f"  /api/ps : {json.dumps(ps, ensure_ascii=False)}")
    ctx.decharger()
    t0 = time.perf_counter()
    retour = fabriquer("rechargement", "redaction", 1, 50)
    retour["num_predict"] = 1
    e2 = ctx.appel(retour)
    mo.ecrire_jsonl(journal, annoter(e2, phase="temoin", etape="rechargement_4096"))
    out(f"  rechargement à num_ctx = {mo.NUM_CTX} (mesuré à part) : {time.perf_counter() - t0:.1f} s")


def phase_debit(args, ctx, dossier, out):
    calibrage = lire_calibrage(dossier)
    journal = dossier / "ollama_00_debit.jsonl"
    chauffe(ctx, calibrage)
    out(f"ÉTAPE 1 — {args.repetitions} requêtes isolées par profil, prompts distincts (à froid)")
    out(f"  {'profil':<10}{'prefill tok/s':>15}{'(CV)':>8}{'décodage tok/s':>17}{'(CV)':>8}")
    for profil, parametres in mo.PROFILS.items():
        prefill, decodage = [], []
        for i in range(args.repetitions):
            graine = 4000 + 100 * list(mo.PROFILS).index(profil) + i
            r = fabriquer(f"debit-{profil}-{i}", profil, graine,
                          mots_pour(calibrage, profil, parametres["cible_tokens"]))
            e = ctx.appel(r)
            mo.ecrire_jsonl(journal, annoter(e, phase="debit", repetition=i))
            d = mo.debits(e)
            if d["prefill_tok_s"] and d["decodage_tok_s"]:
                prefill.append(d["prefill_tok_s"])
                decodage.append(d["decodage_tok_s"])
        if prefill:
            out(f"  {profil:<10}{mo.mediane(prefill):>15.1f}{mo.coefficient_variation(prefill):>8.1%}"
                f"{mo.mediane(decodage):>17.1f}{mo.coefficient_variation(decodage):>8.1%}")
    out("\nMesures observées (médianes) ; les estimations de la conception (≈ 250 et ≈ 30 tok/s) sont à comparer.")


def relire_np1(dossier):
    """Statistiques de génération de la série NP=1 déjà écrite, par (profil, N). Lecture seule."""
    chemin = dossier / "ollama_00_concurrence_np1.jsonl"
    if not chemin.exists():
        return {}
    lignes = [json.loads(l) for l in chemin.read_text(encoding="utf-8").splitlines() if l.strip()]
    lignes = [e for e in lignes if e.get("phase") == "concurrence" and e.get("np_declare") == 1]
    return {(p, n): mo.resume_generation([e for e in lignes if e["profil"] == p and e["n"] == n])
            for p in mo.PROFILS for n in mo.CONCURRENCES
            if any(e["profil"] == p and e["n"] == n for e in lignes)}


def phase_concurrence(args, ctx, dossier, out):
    if args.np_declare is None:
        sys.exit("--np-declare 1 ou 3 est obligatoire pour cette phase.")
    calibrage = lire_calibrage(dossier)
    contexte_total, np_journal = np_du_journal(ctx)
    out(f"Journal : contexte total = {contexte_total}, créneaux = {np_journal}")
    if np_journal is not None and np_journal != args.np_declare:
        sys.exit(f"Incohérence : --np-declare {args.np_declare} mais le journal indique -np {np_journal}. Aucune mesure lancée.")
    np_confirme = (np_journal == args.np_declare) or (ctx.simulation and args.np_declare is not None)
    if not np_confirme:
        out("Journal illisible : les mesures seront faites, mais le verdict sera « non concluant ».")
    etiquette = f"np{args.np_declare}"
    journal = dossier / f"ollama_00_concurrence_{etiquette}.jsonl"
    cellules_journal = dossier / f"ollama_00_concurrence_{etiquette}_cellules.jsonl"
    gpu = ctx.gpu()
    out(f"Mémoire GPU avant : {gpu}")
    chauffe(ctx, calibrage)

    cellules = [(p, n, r) for p in mo.PROFILS for n in mo.CONCURRENCES for r in range(1, args.repetitions + 1)]
    rng = random.Random(mo.GRAINE)
    rng.shuffle(cellules)
    resultats = []
    for i, (profil, n, rep) in enumerate(cellules):
        nb_mots = mots_pour(calibrage, profil, mo.PROFILS[profil]["cible_tokens"])
        base = 10_000 + 100 * i
        r_conc = requetes(f"c{i}-conc", profil, n, base, nb_mots)
        r_seq = requetes(f"c{i}-seq", profil, n, base + 50, nb_mots)
        ordre = rng.choice(["seq_puis_conc", "conc_puis_seq"]) if n > 1 else "conc"
        ps_avant = ctx.ps()
        echantillonneur = ctx.echantillonneur()
        echantillonneur.start()
        t_seq = t_conc = None
        enregistrements = []
        etapes = ["seq", "conc"] if ordre == "seq_puis_conc" else ["conc", "seq"]
        for etape in etapes:
            if etape == "seq" and n > 1:
                t_seq, recs = mo.lancer_sequentiel(r_seq, ctx.appel)
            elif etape == "conc":
                t_conc, recs = mo.lancer_concurrent(r_conc, ctx.appel)
            else:
                continue
            for e in recs:
                annoter(e, phase="concurrence", np_declare=args.np_declare, n=n, repetition=rep, mode=etape)
                mo.ecrire_jsonl(journal, e)
            enregistrements += recs
        echantillons = echantillonneur.stop()
        ps_apres = ctx.ps()
        cellule = {"profil": profil, "n": n, "repetition": rep, "ordre": ordre, "t_seq": t_seq, "t_conc": t_conc,
                   "ps_avant": ps_avant, "ps_apres": ps_apres, "pic_vram_mib": echantillonneur.pic_vram_mib,
                   "pic_utilisation_pct": echantillonneur.pic_utilisation_pct, "echantillons": len(echantillons)}
        mo.ecrire_jsonl(cellules_journal, cellule)
        resultats.append({**cellule, "enregistrements": enregistrements})
        out(f"  [{i + 1}/{len(cellules)}] {profil} N={n} rép {rep} : "
            f"T_conc {t_conc:.1f} s" + (f", T_seq {t_seq:.1f} s" if t_seq else ""))
        time.sleep(ctx.pause)

    out(f"\nÉTAPE 2 — résumé (NP={args.np_declare}, {args.repetitions} répétitions)")
    out(f"  {'profil':<10}{'N':>2}{'S médian':>10}{'S min–max':>13}{'CV Tconc':>10}{'CV Tseq':>9}"
        f"{'tok/s agrégé':>14}{'pic VRAM':>10}{'GPU max':>9}")
    for profil in mo.PROFILS:
        for n in mo.CONCURRENCES:
            lot = [c for c in resultats if c["profil"] == profil and c["n"] == n]
            tc = [c["t_conc"] for c in lot]
            if n == 1:
                s_txt, smm, cv_seq = "—", "—", "—"
            else:
                s = [mo.acceleration(c["t_seq"], c["t_conc"]) for c in lot]
                s_txt, smm = f"{mo.mediane(s):.2f}", f"{min(s):.2f}–{max(s):.2f}"
                cv_seq = f"{mo.coefficient_variation([c['t_seq'] for c in lot]):.1%}"
            generes = [sum(e["eval_count"] or 0 for e in c["enregistrements"] if e["mode"] == "conc") / c["t_conc"]
                       for c in lot]
            vram = pic([c["pic_vram_mib"] for c in lot if c["pic_vram_mib"] is not None])
            util = pic([c["pic_utilisation_pct"] for c in lot if c["pic_utilisation_pct"] is not None])
            out(f"  {profil:<10}{n:>2}{s_txt:>10}{smm:>13}{mo.coefficient_variation(tc):>10.1%}{cv_seq:>9}"
                f"{mo.mediane(generes):>14.1f}{str(vram):>10}{str(util):>9}")
    out("\nÉTAPE 2 bis — longueur des réponses et débit de génération (présentés à part ; le temps total reste"
        " l'indicateur principal). Prompts et réponses naturels, non contraints.")
    out(f"  {'profil':<10}{'N':>2}{'eval_count méd.':>17}{'CV longueur':>13}{'décodage tok/s méd.':>21}{'CV débit':>10}")
    anciens = relire_np1(dossier) if args.np_declare == 3 else {}
    comparaison = []
    for profil in mo.PROFILS:
        for n in mo.CONCURRENCES:
            enr = [e for c in resultats if c["profil"] == profil and c["n"] == n for e in c["enregistrements"]]
            g = mo.resume_generation(enr)
            if not g["nb"]:
                continue
            out(f"  {profil:<10}{n:>2}{g['eval_count_median']:>17.0f}{g['cv_eval_count']:>13.1%}"
                f"{g['decodage_tok_s_median']:>21.1f}{g['cv_decodage']:>10.1%}")
            if (profil, n) in anciens:
                comparaison.append((profil, n, anciens[(profil, n)], g))
    if args.np_declare == 3:
        if comparaison:
            out("  Débit de génération par requête, NP=1 → NP=3 (journal NP=1 relu, non modifié) :")
            for profil, n, a, g in comparaison:
                out(f"    {profil:<10} N={n} : {a['decodage_tok_s_median']:.1f} → {g['decodage_tok_s_median']:.1f} tok/s"
                    f" ({g['decodage_tok_s_median'] / a['decodage_tok_s_median'] - 1:+.0%}) ; longueur méd."
                    f" {a['eval_count_median']:.0f} → {g['eval_count_median']:.0f} tokens")
        else:
            out("  Journal NP=1 introuvable : comparaison NP=1 → NP=3 impossible.")
    out("  Un débit par requête mesuré sous concurrence n'est pas le débit du GPU (entrelacement) ;"
        " la longueur varie avec le prompt, pas avec le parallélisme.")

    out("\nSéquence et simultané : mêmes tailles, prompts distincts. « GPU max » = pic d'utilisation relevé"
        " (un échantillon, pas une preuve de saturation).")

    if args.np_declare == 3:
        series = {p: [{k: c[k] for k in ("t_seq", "t_conc", "enregistrements", "ps_avant", "ps_apres", "pic_vram_mib")}
                      for c in sorted((c for c in resultats if c["profil"] == p and c["n"] == 3),
                                      key=lambda c: c["repetition"])] for p in mo.PROFILS}
        decision = mo.evaluer_decision(series, np_confirme=np_confirme)
        out("\nÉTAPE 3 — règle de décision (NP=3, N=3)")
        for p in mo.PROFILS:
            d = decision["details"][p]
            out(f"  {p:<10} S médian {d['S_median']:.2f} (seuil {mo.SEUILS['s_median_min'][p]:.2f}), "
                f"S > 1 dans {sum(1 for x in d['S'] if x > 1)}/{len(d['S'])} répétitions, "
                f"CV T_conc {d['cv_t_conc']:.1%}, CV T_seq {d['cv_t_seq']:.1%}")
        for numero, ok in sorted(decision["criteres"].items()):
            out(f"  critère {numero} : {'OK' if ok else 'ÉCHEC'}")
        out(f"  VERDICT : {decision['verdict']}")
        (dossier / "ollama_00_decision.json").write_text(
            json.dumps(decision, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    else:
        out("\nNP=1 : S ≈ 1 attendu (les requêtes font la queue) ; sert de témoin de la méthode, sans verdict.")


PHASES = {"environnement": phase_environnement, "comptage": phase_comptage, "troncature": phase_troncature,
          "temoin": phase_temoin, "debit": phase_debit, "concurrence": phase_concurrence}


def main():
    parseur = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parseur.add_argument("--phase", required=True, choices=PHASES)
    parseur.add_argument("--np-declare", type=int, choices=(1, 3))
    parseur.add_argument("--repetitions", type=int, default=mo.REPETITIONS)
    parseur.add_argument("--confirme", action="store_true", help="accepte la durée annoncée (phases GPU)")
    parseur.add_argument("--simulation", action="store_true", help="faux serveur, aucun GPU, sans valeur de mesure")
    parseur.add_argument("--relecture", action="store_true",
                         help="comptage seul : réanalyse le .jsonl existant sans GPU (écrit *_relecture.txt)")
    parseur.add_argument("--decalage", type=int,
                         help="décalage des graines (défaut : tiré au hasard, affiché et enregistré)")
    parseur.add_argument("--sortie", type=Path, help="dossier des journaux")
    args = parseur.parse_args()

    if args.simulation:
        dossier = args.sortie or Path(tempfile.mkdtemp(prefix="ollama_00_simulation_"))
    else:
        dossier = args.sortie or LOGS
    dossier.mkdir(parents=True, exist_ok=True)
    out = Sortie()

    if args.relecture:
        if args.phase != "comptage" or args.simulation:
            sys.exit("--relecture concerne la phase comptage seule, hors simulation.")
        relire_comptage(dossier, out)
        out.ecrire(dossier / "ollama_00_comptage_relecture.txt")
        return
    if args.phase != "environnement" and not args.simulation and not args.confirme:
        print(f"Phase « {args.phase} » : utilise le GPU. Durée estimée : {DUREES[args.phase]}.")
        print("Relancer avec --confirme pour l'exécuter.")
        sys.exit(1)
    if args.simulation:
        out(f"SIMULATION (aucune valeur de mesure). Journaux : {dossier}")
    if args.phase == "environnement" and args.simulation:
        sys.exit("La phase environnement lit la vraie machine : pas de simulation.")

    global DECALAGE
    DECALAGE = args.decalage if args.decalage is not None else (
        1_000 if args.simulation else random.SystemRandom().randrange(10_000, 10_000_000))
    out(f"Décalage des graines : {DECALAGE} (aucun prompt identique à ceux d'un lancement précédent)")
    ctx = Contexte(args.simulation, np_simule=args.np_declare or 1)
    if args.simulation and args.phase != "comptage" and not (dossier / "ollama_00_calibrage.json").exists():
        PHASES["comptage"](args, ctx, dossier, Sortie())
    PHASES[args.phase](args, ctx, dossier, out)
    suffixe = f"_np{args.np_declare}" if args.np_declare else ""
    out.ecrire(dossier / f"ollama_00_{args.phase}{suffixe}.txt")


if __name__ == "__main__":
    main()
