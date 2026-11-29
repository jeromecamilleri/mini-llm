"""08_rag_wikipedia : export ciblé et passages traçables, sans moteur de recherche.

TextExtracts fournit du texte déjà rendu par Wikipédia, pas le wikicode brut.
Le nettoyage local est volontairement conservateur ; les sources sont immuables.
"""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://fr.wikipedia.org/w/api.php"
AGENT = "mini-llm-pedagogique/0.1 (https://github.com/jeromecamilleri/mini-llm)"
SECTIONS_EXCLUES = {
    "notes", "références", "notes et références", "bibliographie", "voir aussi",
    "annexes", "liens externes", "articles connexes", "sources",
}


def sha256(contenu):
    return hashlib.sha256(contenu).hexdigest()


def json_octets(objet):
    return (json.dumps(objet, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def ecrire_immuable(chemin, contenu):
    """Accepte une répétition identique, jamais le remplacement d'un export existant."""
    if chemin.exists():
        if chemin.read_bytes() != contenu:
            raise ValueError(f"Fichier existant différent, non écrasé : {chemin}")
        return
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("xb") as fichier:
        fichier.write(contenu)


def lire_selection(chemin):
    titres = [
        ligne.strip() for ligne in chemin.read_text(encoding="utf-8").splitlines()
        if ligne.strip() and not ligne.lstrip().startswith("#")
    ]
    if not titres or len(titres) > 200 or len(titres) != len(set(titres)):
        raise ValueError("La sélection doit contenir de 1 à 200 titres distincts.")
    return titres


def requete(parametres):
    """Une requête à la fois ; délais, identification et reprises réseau bornées."""
    url = API + "?" + urlencode({
        "format": "json", "formatversion": 2, "maxlag": 5, **parametres,
    })
    for tentative in range(3):
        time.sleep(1 if tentative == 0 else 5 * tentative)
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=40) as reponse:
                donnees = json.load(reponse)
        except HTTPError as erreur:
            if erreur.code not in (429, 500, 502, 503, 504) or tentative == 2:
                raise
            attente = erreur.headers.get("Retry-After")
            if attente:
                # Un délai non numérique n'est pas ignoré : on laisse reprendre plus tard.
                if not attente.isdigit() or int(attente) > 120:
                    raise
                time.sleep(int(attente))
            continue
        except (URLError, TimeoutError):
            if tentative == 2:
                raise
            continue
        if "error" in donnees:
            if donnees["error"].get("code") in ("maxlag", "ratelimited") and tentative < 2:
                continue
            raise RuntimeError(f"Erreur Wikipédia : {donnees['error']}")
        if donnees.get("warnings") or "continue" in donnees:
            raise RuntimeError(f"Réponse API incomplète ou avec avertissement : {donnees}")
        return {
            "url_requete": url,
            "date_collecte_utc": datetime.now(timezone.utc).isoformat(),
            "reponse": donnees,
        }
    raise RuntimeError("La requête Wikipédia n'a pas abouti.")


def collecter(titres, dossier, telecharger=False):
    """Archive les réponses JSON ; une reprise utilise les réponses déjà présentes."""
    selection = json_octets({"titres": titres, "api": API, "format_export": 1})
    if not telecharger and not (dossier / "selection.json").is_file():
        raise FileNotFoundError("Export absent : lancer la leçon avec --telecharger.")
    ecrire_immuable(dossier / "selection.json", selection)
    licence = dossier / "sources" / "licence.json"
    if not licence.exists():
        if not telecharger:
            raise FileNotFoundError(f"Source absente : {licence}")
        ecrire_immuable(licence, json_octets(requete({
            "action": "query", "meta": "siteinfo", "siprop": "rightsinfo",
        })))
    for numero, titre in enumerate(titres, 1):
        chemin = dossier / "sources" / f"{numero:04d}.json"
        if chemin.exists():
            archive = json.loads(chemin.read_text(encoding="utf-8"))
            if archive["titre_demande"] != titre:
                raise ValueError(f"Titre différent dans l'archive : {chemin}")
            continue
        if not telecharger:
            raise FileNotFoundError(f"Export incomplet : {chemin} ; reprendre avec --telecharger.")
        archive = requete({
            "action": "query", "titles": titre, "redirects": 1,
            "prop": "extracts|info|pageprops|revisions", "inprop": "url",
            "ppprop": "disambiguation", "rvprop": "ids|timestamp",
            "explaintext": 1, "exsectionformat": "wiki", "exlimit": 1,
        })
        archive["titre_demande"] = titre
        ecrire_immuable(chemin, json_octets(archive))
        print(f"  Export {numero}/{len(titres)} : {titre}", flush=True)


def decouper_texte(texte, max_caracteres=600):
    """Paragraphes puis phrases ; une phrase trop longue reste entière et signalée."""
    if max_caracteres <= 0:
        raise ValueError("La taille cible doit être positive.")
    sections = []
    niveau_exclu = None
    for ligne in texte.splitlines():
        ligne = ligne.strip()
        entete = re.fullmatch(r"(={2,6})\s*(.*?)\s*\1", ligne)
        if entete:
            niveau, titre = len(entete[1]), entete[2]
            if niveau_exclu is not None and niveau > niveau_exclu:
                continue
            niveau_exclu = None
            sections = [(n, t) for n, t in sections if n < niveau]
            sections.append((niveau, titre))
            if titre.casefold() in SECTIONS_EXCLUES:
                niveau_exclu = niveau
            continue
        if niveau_exclu is not None or not ligne:
            continue
        if ligne.startswith(("*", "#", ";", ":", "•", "- ", "{|")):
            continue
        if re.search(r"\{\{|\}\}|\\(?:displaystyle|begin|frac)|</?\w+[^>]*>", ligne):
            continue
        ligne = re.sub(r"\[\s*\d+\s*\]", "", ligne)
        ligne = " ".join(ligne.split())
        if len(ligne) < 40:
            continue
        section = " / ".join(t for _, t in sections) or "Introduction"
        phrases = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ«0-9])", ligne)
        passage = ""
        for phrase in phrases:
            if passage and len(passage) + 1 + len(phrase) > max_caracteres:
                yield section, passage
                passage = ""
            passage = f"{passage} {phrase}".strip()
        if passage:
            yield section, passage


def preparer(titres, dossier, max_caracteres=600):
    """Prépare des articles et passages JSONL à partir des seules archives locales."""
    droits = json.loads((dossier / "sources/licence.json").read_text(encoding="utf-8"))
    licence = droits["reponse"]["query"]["rightsinfo"]
    if not licence.get("url") or not licence.get("text"):
        raise ValueError("Informations de licence absentes de l'export.")
    articles, passages, exclusions, sources = [], [], [], []
    pages_vues = set()
    doublons_passages = 0
    for numero, titre in enumerate(titres, 1):
        chemin = dossier / "sources" / f"{numero:04d}.json"
        brut = chemin.read_bytes()
        archive = json.loads(brut)
        if archive["titre_demande"] != titre:
            raise ValueError(f"Archive incohérente pour {titre}")
        source_sha = sha256(brut)
        sources.append({"fichier": f"sources/{numero:04d}.json", "sha256": source_sha})
        pages = archive["reponse"].get("query", {}).get("pages", [])
        if len(pages) != 1:
            raise ValueError(f"Une page était attendue pour {titre}, reçu : {len(pages)}")
        page = pages[0]
        raison = None
        if "missing" in page or "invalid" in page:
            raison = "page absente ou titre invalide"
        elif page.get("ns") != 0:
            raison = "hors espace des articles"
        elif "disambiguation" in page.get("pageprops", {}):
            raison = "homonymie"
        elif page["pageid"] in pages_vues:
            raison = "redirection vers un article déjà retenu"
        elif not page.get("extract", "").strip():
            raison = "texte absent"
        if raison:
            exclusions.append({"titre_demande": titre, "raison": raison})
            continue
        revision = page["revisions"][0]
        identite = {
            "page_id": page["pageid"], "titre": page["title"], "titre_demande": titre,
            "url": page["fullurl"],
            "url_historique": page["fullurl"] + "?action=history",
            "revision_observee": revision["revid"],
            "date_revision_observee": revision["timestamp"],
            "date_collecte_utc": archive["date_collecte_utc"],
            "licence": licence,
            "source": f"sources/{numero:04d}.json", "source_sha256": source_sha,
        }
        vus = set()
        nouveaux = []
        for section, texte in decouper_texte(page["extract"], max_caracteres):
            if texte in vus:
                doublons_passages += 1
                continue
            vus.add(texte)
            signature = sha256(f"{revision['revid']}\0{section}\0{texte}".encode("utf-8"))[:20]
            nouveaux.append({
                **identite, "id": f"frwiki-{page['pageid']}-{signature}",
                "section": section, "texte": texte,
                "nb_caracteres": len(texte), "depasse_cible": len(texte) > max_caracteres,
            })
        if not nouveaux:
            exclusions.append({"titre_demande": titre, "raison": "aucun passage retenu"})
            continue
        pages_vues.add(page["pageid"])
        articles.append({**identite, "nb_passages": len(nouveaux)})
        passages.extend(nouveaux)
    manifeste = {
        "preparation": 1, "max_caracteres": max_caracteres,
        "selection_sha256": sha256((dossier / "selection.json").read_bytes()),
        "licence_sha256": sha256((dossier / "sources/licence.json").read_bytes()),
        "sources": sources,
    }
    rapport = {
        "titres_demandes": len(titres), "articles_retenus": len(articles),
        "passages": len(passages), "passages_longs": sum(p["depasse_cible"] for p in passages),
        "doublons_intra_article_retires": doublons_passages, "exclusions": exclusions,
    }
    if not passages:
        raise ValueError("Aucun passage préparé : inspecter les sources avant de poursuivre.")
    # Tout comparer avant d'écrire évite de mélanger deux configurations de préparation.
    sorties = {
        "articles.jsonl": articles, "passages.jsonl": passages,
        "manifeste.json": manifeste, "rapport.json": rapport,
    }
    contenus = {}
    for nom, objet in sorties.items():
        if nom.endswith(".jsonl"):
            contenu = "".join(json.dumps(ligne, ensure_ascii=False, sort_keys=True) + "\n" for ligne in objet).encode("utf-8")
        else:
            contenu = json_octets(objet)
        chemin = dossier / "preparation_v1" / nom
        if chemin.exists() and chemin.read_bytes() != contenu:
            raise ValueError(f"Préparation différente, non écrasée : {chemin}")
        contenus[chemin] = contenu
    for chemin, contenu in contenus.items():
        ecrire_immuable(chemin, contenu)
    return rapport, manifeste
