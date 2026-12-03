"""
09_agents — Leçon 00 : mesurer l'environnement Ollama avant de concevoir les agents
====================================================================================

SQUELETTE DU CONTRAT : les signatures et les clés ci-dessous sont figées. Le corps de chaque
fonction est écrit par l'agent A ; les tests (00b) et le script (00) s'appuient sur ce contrat.

Question de la leçon : plusieurs requêtes simultanées à Qwen3 8B réduisent-elles le temps total
d'un même travail sur cette machine, sans troncature ni perte de qualité ?

Vocabulaire
    prompt              texte envoyé au modèle ; il est « lu » (prefill) avant toute génération
    créneau (slot)      une des conversations que le serveur traite à la fois (OLLAMA_NUM_PARALLEL)
    num_ctx             nombre de tokens que le modèle peut garder en mémoire pour un créneau
    cache de préfixe    le serveur réutilise le début d'un prompt déjà calculé : il ne le recalcule pas
    annoncés            `prompt_eval_count` : tokens du prompt présentés au serveur. Ollama 0.40.16
                        le renvoie IDENTIQUE à froid et à chaud : il ne dit rien du cache
    recalculés          tokens réellement traités en préremplissage. Non fournis par l'API :
                        MESURE = ligne `prompt eval time = X ms / N tokens` du journal du serveur ;
                        ESTIMATION = `prompt_eval_duration` × débit de préremplissage
    générés             `eval_count`
    cache multi-prompts le serveur garde plusieurs prompts en mémoire vive et recharge celui dont le
                        début commun est le plus long : un prompt « déjà vu » reste chaud même si
                        un prompt sans rapport est passé entre-temps
    S                   accélération = T_seq / T_conc pour le même travail (N requêtes)

Les durées Ollama sont en nanosecondes (suffixe `_ns`) ; les durées mesurées par ce module en secondes
(suffixe `_s`). Aucune dépendance hors bibliothèque standard.

Règles figées avant la mesure (validées) : voir `SEUILS` et `evaluer_decision`.
"""

import json
import random
import re
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OLLAMA_URL = "http://localhost:11434"
MODELE = "qwen3:8b"
NUM_CTX = 4096
NUM_CTX_TEMOIN = 8192
GRAINE = 0
REPETITIONS = 5
CONCURRENCES = (1, 2, 3, 4)
MEMOIRE_LIBRE_MIN_MIB = 7168  # 7 Gio : seuil avant le témoin à num_ctx=8192

# Deux micro-benchmarks de charge (pas des mesures d'agent).
PROFILS = {
    "lecture": {"cible_tokens": 3000, "num_predict": 48},
    "redaction": {"cible_tokens": 1000, "num_predict": 150},
}

# Règle de décision pour retenir le parallélisme (NP=3, N=3), écrite avant toute mesure.
SEUILS = {
    "s_median_min": {"redaction": 1.25, "lecture": 1.05},  # critère 1, seuil propre à chaque profil
    "repetitions_s_sup_1_min": 4,   # critère 2 : au moins 4 répétitions sur 5 avec S > 1
    "cv_max": 0.10,                 # critère 3 : coefficient de variation de T_conc et de T_seq
    "pic_vram_max_mib": 7373,       # critère 6 : 7,2 Gio = 7,2 × 1024 arrondi
    "load_duration_max_s": 1.0,     # critère 7 : indicateur complémentaire de rechargement
}


VOCABULAIRE = tuple("""
    maison jardin rivière montagne forêt village chemin pierre nuage soleil lune étoile vent
    pluie neige orage mer plage vague île port bateau voile pêcheur poisson oiseau chat chien
    cheval vache mouton chèvre renard loup ours lapin souris abeille fourmi papillon arbre
    feuille branche racine fleur herbe champ prairie colline vallée source lac étang pont tour
    château église marché boutique rue place fontaine fenêtre porte escalier couloir cuisine
    salon chambre grenier cave table chaise lit armoire miroir lampe bougie livre cahier crayon
    plume lettre histoire conte chanson musique danse tambour flûte violon cloche horloge montre
    clé serrure coffre panier sac chapeau manteau gant botte robe chemise ruban fil aiguille
    tissu laine soie cuir bois fer cuivre argent or verre papier encre couleur rouge bleu vert
    jaune blanc noir gris rose violet orange doux dur chaud froid sec humide grand petit long
    court large étroit haut bas lent rapide lourd léger clair sombre calme joyeux triste fier
    timide sage curieux fatigué content ancien nouveau jeune vieux vide plein ouvert fermé matin
    midi soir nuit jour semaine mois année saison printemps été automne hiver heure minute
    instant enfant mère père frère sœur voisin ami cousin grand-mère maître élève docteur
    boulanger forgeron tisserand meunier berger marin voyageur marchand soldat roi reine prince
    princesse fée géant nain chevalier sorcière trésor secret mystère voyage aventure rêve
    souvenir pensée idée question réponse travail repos repas pain fromage beurre lait miel
    fruit pomme poire cerise raisin citron noix blé farine soupe gâteau tarte confiture sucre
    sel poivre vin eau thé café marcher courir sauter dormir manger boire chanter parler écouter
    regarder chercher trouver perdre garder donner prendre porter ouvrir fermer construire
    réparer peindre écrire lire compter apprendre oublier rire pleurer attendre partir revenir
    monter descendre traverser suivre cacher montrer raconter imaginer espérer penser souvent
    parfois toujours jamais déjà bientôt ensuite pourtant pendant devant derrière dessous au-
    dessus loin près ici là partout lentement doucement soudain enfin ensemble seul chaque
    quelque plusieurs aucun certain même autre tout rien beaucoup peu assez trop très plus moins
""".split())


# --- Requêtes -------------------------------------------------------------------------------------
#
# Une REQUÊTE est un dict :
#   {"id": str, "profil": str, "graine": int, "repere": str, "num_predict": int, "num_ctx": int,
#    "messages": [{"role": "user", "content": str}]}
#
# Un ENREGISTREMENT (résultat d'`appeler_chat`) est un dict avec ces clés, toujours présentes :
#   id, profil, graine, repere, num_ctx, num_predict,
#   debut_s, fin_s, duree_mur_s,                       (perf_counter ; relatifs au processus)
#   http_ok (bool), erreur (str | None), reponse (str), repere_retrouve (bool),
#   done_reason, prompt_eval_count, prompt_eval_duration_ns, eval_count, eval_duration_ns,
#   load_duration_ns, total_duration_ns                (None si absents ou en cas d'erreur)
# L'appelant ajoute ensuite les champs d'expérience : phase, np_declare, n, repetition, thread.


def fabriquer_texte(nb_mots, graine):
    """Texte français pseudo-aléatoire de `nb_mots` mots, déterministe pour une graine donnée.
    Deux graines différentes donnent des textes qui diffèrent dès le premier mot (cache de préfixe)."""
    rng = random.Random(graine)
    n = len(VOCABULAIRE)
    if nb_mots <= 0:
        return ""
    mots = [VOCABULAIRE[graine % n]]
    mots += [VOCABULAIRE[rng.randrange(n)] for _ in range(nb_mots - 1)]
    return " ".join(mots)


def fabriquer_requete(identifiant, profil, graine, repere, nb_mots, *, num_ctx=NUM_CTX):
    """Requête complète : le repère secret en tête (« Le code secret est <repere>. »), puis
    `fabriquer_texte(nb_mots, graine)`, puis la consigne qui demande de commencer la réponse par
    le code secret. `num_predict` vient de PROFILS[profil]."""
    texte = fabriquer_texte(nb_mots, graine)
    contenu = (f"Le code secret est {repere}. {texte}\n\n"
               "Consigne : commence ta réponse par le code secret, puis résume le texte en une phrase.")
    return {"id": identifiant, "profil": profil, "graine": graine, "repere": repere,
            "num_predict": PROFILS[profil]["num_predict"], "num_ctx": num_ctx,
            "messages": [{"role": "user", "content": contenu}]}


def calibrer_mots(cible_tokens, compter, *, tolerance=0.03, essais_max=4):
    """Cherche le nombre de mots dont le prompt vaut `cible_tokens` tokens (± tolérance).
    `compter(nb_mots) -> int` renvoie les tokens présentés mesurés à froid. Renvoie
    `{"nb_mots": int, "tokens": int, "essais": int, "dans_la_tolerance": bool}`."""
    mots = max(1, round(cible_tokens / 1.6))
    tokens = 0
    essais = 0
    dans = False
    while essais < essais_max:
        tokens = compter(mots)
        essais += 1
        if abs(tokens - cible_tokens) <= tolerance * cible_tokens:
            dans = True
            break
        suivant = mots * 2 if tokens <= 0 else max(1, round(mots * cible_tokens / tokens))
        if essais == essais_max or suivant == mots:
            break
        mots = suivant
    return {"nb_mots": mots, "tokens": tokens, "essais": essais, "dans_la_tolerance": dans}


def repere_retrouve(reponse, repere):
    """Vrai si le repère apparaît dans la réponse (insensible à la casse et aux espaces autour)."""
    return str(repere).strip().lower() in str(reponse).lower()


def _post_http(url, corps, timeout):
    req = urllib.request.Request(url, data=json.dumps(corps).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _get_http(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def _run_systeme(arguments):
    return subprocess.run(arguments, capture_output=True, text=True, check=True, timeout=10).stdout


# --- Appel instrumenté ------------------------------------------------------------------------------

def appeler_chat(requete, *, modele=MODELE, url=OLLAMA_URL, timeout=600, keep_alive="10m",
                 _post=None):
    """POST /api/chat (stream=False, think=False, temperature 0, graine de la requête,
    options.num_ctx et options.num_predict de la requête). Ne lève jamais : toute exception ou
    code HTTP d'erreur devient `http_ok=False` et `erreur=<texte>`. Renvoie un ENREGISTREMENT.
    `_post(url_complete, corps_dict, timeout) -> dict` remplace l'accès réseau (tests)."""
    if _post is None:
        _post = _post_http
    corps = {"model": modele, "stream": False, "think": False, "messages": requete["messages"],
             "keep_alive": keep_alive,
             "options": {"temperature": 0, "seed": requete["graine"],
                         "num_predict": requete["num_predict"], "num_ctx": requete["num_ctx"]}}
    champs = ("done_reason", "prompt_eval_count", "prompt_eval_duration", "eval_count",
              "eval_duration", "load_duration", "total_duration")
    debut = time.perf_counter()
    http_ok, erreur, reponse, brut = True, None, "", {}
    try:
        donnees = _post(url + "/api/chat", corps, timeout)
        if not isinstance(donnees, dict):
            raise ValueError("réponse JSON inattendue")
        if donnees.get("error"):
            raise RuntimeError(str(donnees["error"]))
        contenu = (donnees.get("message") or {}).get("content", "")
        reponse = contenu if isinstance(contenu, str) else str(contenu)
        brut = {c: donnees.get(c) for c in champs}
    except BaseException as e:  # noqa: BLE001 : ne jamais lever
        http_ok, erreur, reponse, brut = False, f"{type(e).__name__}: {e}", "", {}
    fin = time.perf_counter()
    return {"id": requete["id"], "profil": requete["profil"], "graine": requete["graine"],
            "repere": requete["repere"], "num_ctx": requete["num_ctx"],
            "num_predict": requete["num_predict"],
            "debut_s": debut, "fin_s": fin, "duree_mur_s": fin - debut,
            "http_ok": http_ok, "erreur": erreur, "reponse": reponse,
            "repere_retrouve": http_ok and repere_retrouve(reponse, requete["repere"]),
            "done_reason": brut.get("done_reason"),
            "prompt_eval_count": brut.get("prompt_eval_count"),
            "prompt_eval_duration_ns": brut.get("prompt_eval_duration"),
            "eval_count": brut.get("eval_count"),
            "eval_duration_ns": brut.get("eval_duration"),
            "load_duration_ns": brut.get("load_duration"),
            "total_duration_ns": brut.get("total_duration")}


# --- Lecture de l'état (lecture seule) ----------------------------------------------------------------

def lire_ps(url=OLLAMA_URL, *, _get=None):
    """GET /api/ps. Renvoie `{"modeles": [{"name", "size", "size_vram", "residence_complete"
    (size_vram == size), "context_length" (ou None), "expires_at"}]}`.
    `_get(url_complete) -> dict` remplace l'accès réseau (tests)."""
    if _get is None:
        _get = _get_http
    donnees = _get(url + "/api/ps")
    modeles = []
    for m in (donnees or {}).get("models") or []:
        size, vram = m.get("size"), m.get("size_vram")
        modeles.append({"name": m.get("name"), "size": size, "size_vram": vram,
                        "residence_complete": size is not None and vram == size,
                        "context_length": m.get("context_length"),
                        "expires_at": m.get("expires_at")})
    return {"modeles": modeles}


def lire_gpu(*, _run=None):
    """`nvidia-smi --query-gpu=memory.used,memory.free,memory.total,utilization.gpu
    --format=csv,noheader,nounits`. Renvoie `{"memoire_utilisee_mib", "memoire_libre_mib",
    "memoire_totale_mib", "utilisation_pct"}` (entiers). `_run(liste_arguments) -> str` remplace
    l'appel système (tests)."""
    if _run is None:
        _run = _run_systeme
    sortie = _run(["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu",
                   "--format=csv,noheader,nounits"])
    ligne = sortie.strip().splitlines()[0]
    u, l, t, pct = (int(float(x.strip())) for x in ligne.split(","))
    return {"memoire_utilisee_mib": u, "memoire_libre_mib": l, "memoire_totale_mib": t,
            "utilisation_pct": pct}


def memoire_suffisante(memoire_libre_mib, minimum_mib=MEMOIRE_LIBRE_MIN_MIB):
    """Vrai si la mémoire libre atteint le minimum. Sinon le test est reporté, jamais forcé."""
    return memoire_libre_mib >= minimum_mib


class EchantillonneurGPU:
    """Lit `lire_gpu` toutes les `intervalle_s` secondes dans un thread, entre `start()` et `stop()`.

    `stop()` renvoie la liste des échantillons `{"t_s": float, **lire_gpu()}`.
    `pic_vram_mib` (propriété) : maximum de `memoire_utilisee_mib` ; None s'il n'y a pas d'échantillon.
    `pic_utilisation_pct` : maximum de `utilisation_pct`. Ce n'est PAS une preuve de saturation :
    c'est la part du temps où un noyau GPU tournait au moment de l'échantillon.
    `_lire` remplace `lire_gpu` (tests)."""

    def __init__(self, intervalle_s=0.5, *, _lire=None):
        self._intervalle = intervalle_s
        self._lire = _lire if _lire is not None else lire_gpu
        self._echantillons = []
        self._arret = threading.Event()
        self._thread = None
        self._t0 = 0.0

    def start(self):
        self._echantillons = []
        self._arret.clear()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._boucle, daemon=True)
        self._thread.start()

    def _boucle(self):
        while True:
            try:
                mesure = self._lire()
                self._echantillons.append({"t_s": time.perf_counter() - self._t0, **mesure})
            except Exception:  # noqa: BLE001 : un échantillon manqué n'arrête pas la mesure
                pass
            if self._arret.wait(self._intervalle):
                break

    def stop(self):
        if self._thread is not None:
            self._arret.set()
            self._thread.join()
            self._thread = None
        return list(self._echantillons)

    @property
    def pic_vram_mib(self):
        valeurs = [e["memoire_utilisee_mib"] for e in self._echantillons]
        return max(valeurs) if valeurs else None

    @property
    def pic_utilisation_pct(self):
        valeurs = [e["utilisation_pct"] for e in self._echantillons]
        return max(valeurs) if valeurs else None


# --- Exécution de séries ------------------------------------------------------------------------------

def lancer_sequentiel(requetes, appel):
    """Envoie les requêtes l'une après l'autre. `appel(requete) -> enregistrement`.
    Renvoie `(duree_s, enregistrements)` ; `duree_s` est le temps mural du lot (perf_counter)."""
    debut = time.perf_counter()
    enregistrements = [appel(r) for r in requetes]
    return time.perf_counter() - debut, enregistrements


def lancer_concurrent(requetes, appel):
    """Envoie toutes les requêtes en même temps (un thread chacune, ThreadPoolExecutor).
    Renvoie `(duree_s, enregistrements)` dans l'ordre des requêtes ; ajoute `thread` (0..N-1)
    à chaque enregistrement."""
    requetes = list(requetes)

    def tache(i):
        rec = appel(requetes[i])
        rec["thread"] = i
        return rec

    debut = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, len(requetes))) as pool:
        enregistrements = list(pool.map(tache, range(len(requetes))))
    return time.perf_counter() - debut, enregistrements


# --- Statistiques et décision -------------------------------------------------------------------------

def mediane(valeurs):
    v = sorted(valeurs)
    if not v:
        raise ValueError("mediane d'une liste vide")
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def coefficient_variation(valeurs):
    """Écart-type d'échantillon (n-1) divisé par la moyenne. 0.0 si moins de 2 valeurs.
    ValueError si la moyenne est nulle."""
    v = list(valeurs)
    if len(v) < 2:
        return 0.0
    moy = sum(v) / len(v)
    if moy == 0:
        raise ValueError("moyenne nulle")
    var = sum((x - moy) ** 2 for x in v) / (len(v) - 1)
    return var ** 0.5 / moy


def acceleration(t_seq, t_conc):
    """S = t_seq / t_conc. ValueError si t_conc <= 0."""
    if t_conc <= 0:
        raise ValueError("t_conc doit être > 0")
    return t_seq / t_conc


def debits(enregistrement):
    """`{"prefill_tok_s", "decodage_tok_s"}` : prompt_eval_count / prompt_eval_duration_ns × 1e9,
    et eval_count / eval_duration_ns × 1e9. None si le champ manque ou si la durée est nulle.
    Un prompt servi par le cache donne un prefill peu fiable : l'appelant le sait."""
    def taux(n, d):
        if n is None or not d:
            return None
        return n / d * 1e9

    return {"prefill_tok_s": taux(enregistrement.get("prompt_eval_count"),
                                  enregistrement.get("prompt_eval_duration_ns")),
            "decodage_tok_s": taux(enregistrement.get("eval_count"),
                                   enregistrement.get("eval_duration_ns"))}


def resume_generation(enregistrements):
    """Longueur des réponses et débit de génération, à présenter à part du temps total.
    `{"nb", "eval_count_median", "cv_eval_count", "decodage_tok_s_median", "cv_decodage"}`.
    Le débit est eval_count / eval_duration_ns × 1e9 par requête ; les requêtes sans ces champs
    sont ignorées. None pour les statistiques si aucune requête n'est exploitable.
    Sous concurrence, eval_duration d'une requête peut inclure l'entrelacement avec les autres :
    le débit par requête n'est alors pas le débit du GPU."""
    ok = [e for e in enregistrements if e.get("eval_count") and e.get("eval_duration_ns")]
    if not ok:
        return {"nb": 0, "eval_count_median": None, "cv_eval_count": None,
                "decodage_tok_s_median": None, "cv_decodage": None}
    longueurs = [e["eval_count"] for e in ok]
    debits_ = [debits(e)["decodage_tok_s"] for e in ok]
    return {"nb": len(ok), "eval_count_median": mediane(longueurs),
            "cv_eval_count": coefficient_variation(longueurs),
            "decodage_tok_s_median": mediane(debits_), "cv_decodage": coefficient_variation(debits_)}


RE_PREFILL = re.compile(
    r"task\s+(\d+)\s*\|\s*prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
TOLERANCE_MS = 0.006  # le journal arrondit à 0,01 ms


def lire_lignes_prefill(texte_journal):
    """Lignes `prompt eval time = X ms / N tokens` du journal du serveur
    → [{"tache", "duree_ms", "tokens"}]. Format interne d'Ollama 0.40.16 : MESURE du serveur,
    mais fragile (un autre format donne simplement une liste vide)."""
    vues, lignes = set(), []
    for t, ms, n in RE_PREFILL.findall(texte_journal or ""):
        cle = (int(t), float(ms))
        if cle not in vues:
            vues.add(cle)
            lignes.append({"tache": int(t), "duree_ms": float(ms), "tokens": int(n)})
    return lignes


def associer_prefill(enregistrements, lignes_prefill, tolerance_ms=TOLERANCE_MS):
    """Associe chaque requête à la ligne du journal dont la durée égale son `prompt_eval_duration`
    (arrondie à 0,01 ms). Une liste parallèle de {"statut", "tokens_journal", "tache"} :
    `mesure` (une seule ligne, utilisée par une seule requête), `absent`, ou `ambigu`
    (plusieurs lignes candidates, ou une même ligne revendiquée par plusieurs requêtes) :
    aucune correspondance n'est devinée."""
    candidates = []
    for e in enregistrements:
        d = e.get("prompt_eval_duration_ns")
        candidates.append([] if not d else
                          [l for l in lignes_prefill if abs(l["duree_ms"] - d / 1e6) <= tolerance_ms])
    revendications = {}
    for liste in candidates:
        for l in liste:
            revendications[l["tache"]] = revendications.get(l["tache"], 0) + 1
    resultat = []
    for liste in candidates:
        if not liste:
            resultat.append({"statut": "absent", "tokens_journal": None, "tache": None})
        elif len(liste) > 1 or revendications[liste[0]["tache"]] > 1:
            resultat.append({"statut": "ambigu", "tokens_journal": None, "tache": None})
        else:
            resultat.append({"statut": "mesure", "tokens_journal": liste[0]["tokens"],
                             "tache": liste[0]["tache"]})
    return resultat


SEUIL_FROID = 0.95      # recalculés / annoncés : au-dessus, requête « froide »
SEUIL_CHAUD = 0.05      # en dessous, requête « chaude » (presque tout vient du cache)
MIN_TOKENS_DEBIT = 100  # sous ce nombre de tokens recalculés, le coût fixe du cache domine la durée


def etat_cache(annonces, tokens_journal):
    """« froid » (≥ 95 % des tokens annoncés recalculés), « chaud » (≤ 5 %) ou « partiel », d'après
    le JOURNAL du serveur ; None si l'une des deux valeurs manque. Le début commun à tous les prompts
    (≈ 11 tokens, soit ≈ 1 %) ne rend pas une requête partielle."""
    if not annonces or tokens_journal is None:
        return None
    part = tokens_journal / annonces
    return "froid" if part >= SEUIL_FROID else "chaud" if part <= SEUIL_CHAUD else "partiel"


def debit_prefill(paires, min_tokens=MIN_TOKENS_DEBIT):
    """Débit de préremplissage (tokens/s) = Σ tokens recalculés ÷ Σ durées, sur les requêtes dont le
    nombre de tokens RECALCULÉS (journal, pas `prompt_eval_count`) atteint `min_tokens`.
    `paires` = [(prompt_eval_duration_ns, tokens_recalcules_journal)]. Les requêtes chaudes
    (1 token en ≈ 33 ms) sont écartées : leur durée est du coût de cache, pas du calcul.
    None si aucune requête n'est exploitable."""
    retenues = [(d, n) for d, n in paires if d and n is not None and n >= min_tokens]
    if not retenues:
        return None
    return sum(n for _, n in retenues) / (sum(d for d, _ in retenues) / 1e9)


def estimer_recalcules(prompt_eval_duration_ns, debit_tok_s):
    """ESTIMATION des tokens recalculés = durée de préremplissage × débit de préremplissage (au
    moins 1). Imparfaite : la durée inclut le coût du cache en mémoire vive (≈ 30 ms au minimum,
    ≈ 90 ms de sauvegarde observés) et le débit baisse un peu quand le contexte s'allonge."""
    if not prompt_eval_duration_ns or not debit_tok_s:
        return None
    return max(1, round(prompt_eval_duration_ns / 1e9 * debit_tok_s))


def evaluer_decision(series, *, np_confirme):
    """Applique les 7 critères aux séries NP=3, N=3.

    `series` : `{profil: [repetition, ...]}` pour les deux profils, avec
    `repetition = {"t_seq": float, "t_conc": float, "enregistrements": [...],
                   "ps_avant": dict, "ps_apres": dict, "pic_vram_mib": int}`
    (`enregistrements` : ceux de la série concurrente ET de la série séquentielle).

    Critères (clés entières 1 à 7 de `criteres`, valeurs booléennes) :
      1 S médian >= SEUILS["s_median_min"][profil] pour chaque profil (rédaction 1,25 ; lecture 1,05 :
        avec ≈ 6,3 s de préremplissage et ≈ 1,5 s de décodage, le gain de la lecture est plafonné
        à ≈ 1,15 même si le décodage se recouvrait parfaitement)
      2 S > 1 dans au moins SEUILS["repetitions_s_sup_1_min"] répétitions, pour chaque profil
      3 coefficient de variation de t_conc et de t_seq < SEUILS["cv_max"], pour chaque profil
      4 aucune erreur (http_ok) et repere_retrouve vrai dans 100 % des enregistrements
      5 residence_complete vrai dans ps_avant et ps_apres de chaque répétition
      6 pic_vram_mib <= SEUILS["pic_vram_max_mib"] pour chaque répétition
      7 load_duration_ns <= SEUILS["load_duration_max_s"] × 1e9 pour chaque enregistrement
        (indicateur complémentaire ; le contrôle principal de résidence est le critère 5)

    Renvoie `{"criteres": {1: bool, ...}, "details": {...}, "verdict": str}` avec le verdict :
      "non concluant" si `np_confirme` est faux (le journal ne confirme pas -np 3) ;
      "retenu" si les 7 critères sont vrais ; sinon "non retenu"."""
    profils = tuple(PROFILS)
    presents = all(series.get(p) for p in profils)
    details = {}
    c = {i: False for i in range(1, 8)}
    if presents:
        c1 = c2 = c3 = c5 = c6 = True
        tous = []
        for p in profils:
            reps = series[p]
            s = [acceleration(r["t_seq"], r["t_conc"]) for r in reps]
            t_conc = [r["t_conc"] for r in reps]
            t_seq = [r["t_seq"] for r in reps]
            cv_conc, cv_seq = coefficient_variation(t_conc), coefficient_variation(t_seq)
            details[p] = {"S": s, "S_median": mediane(s), "cv_t_conc": cv_conc,
                          "cv_t_seq": cv_seq}
            c1 &= details[p]["S_median"] >= SEUILS["s_median_min"][p]
            c2 &= sum(1 for x in s if x > 1) >= SEUILS["repetitions_s_sup_1_min"]
            c3 &= cv_conc < SEUILS["cv_max"] and cv_seq < SEUILS["cv_max"]
            for r in reps:
                tous.extend(r["enregistrements"])
                for ps in (r["ps_avant"], r["ps_apres"]):
                    modeles = ps.get("modeles") or []
                    c5 &= bool(modeles) and all(m.get("residence_complete") for m in modeles)
                c6 &= r["pic_vram_mib"] <= SEUILS["pic_vram_max_mib"]
        limite = SEUILS["load_duration_max_s"] * 1e9
        c[1], c[2], c[3], c[5], c[6] = c1, c2, c3, c5, c6
        c[4] = bool(tous) and all(e["http_ok"] and e["repere_retrouve"] for e in tous)
        c[7] = all((e.get("load_duration_ns") or 0) <= limite for e in tous)
    details["profils_presents"] = presents
    if not np_confirme:
        verdict = "non concluant"
    elif all(c.values()):
        verdict = "retenu"
    else:
        verdict = "non retenu"
    return {"criteres": c, "details": details, "verdict": verdict}


# --- Journal ------------------------------------------------------------------------------------------

def ecrire_jsonl(chemin, enregistrement):
    """Ajoute une ligne JSON (ensure_ascii=False) ; crée les dossiers parents si besoin."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "a", encoding="utf-8") as f:
        f.write(json.dumps(enregistrement, ensure_ascii=False) + "\n")
