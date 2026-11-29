"""Vérifications de la leçon 02, sur des textes inventés, sans réseau ni corpus externe.

    .venv/bin/python src/08_rag_wikipedia/scripts/02b_tests_preparation.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from wikipedia import collecter, decouper_texte, ecrire_immuable, json_octets, preparer  # noqa: E402

PHRASE = "Le chat dort dans la cuisine pendant que le chien reste dans le jardin."


def archive(titre, page_id=10, **champs):
    return {
        "titre_demande": titre,
        "date_collecte_utc": "2026-11-28T00:00:00+00:00",
        "reponse": {"query": {"pages": [{
            "pageid": page_id, "ns": 0, "title": "Chat",
            "fullurl": "https://fr.wikipedia.org/wiki/Chat",
            "revisions": [{"revid": 123, "timestamp": "2026-11-27T00:00:00Z"}],
            "extract": PHRASE, **champs,
        }]}},
    }


def sources(dossier, archives):
    titres = [a["titre_demande"] for a in archives]
    ecrire_immuable(dossier / "selection.json", json_octets({
        "titres": titres, "api": "https://fr.wikipedia.org/w/api.php", "format_export": 1,
    }))
    ecrire_immuable(dossier / "sources/licence.json", json_octets({
        "reponse": {"query": {"rightsinfo": {"text": "Licence de test", "url": "https://example.org/licence"}}},
    }))
    for numero, objet in enumerate(archives, 1):
        ecrire_immuable(dossier / "sources" / f"{numero:04d}.json", json_octets(objet))
    return titres


class PreparationWikipedia(unittest.TestCase):
    def test_sections_et_annexes(self):
        texte = (
            f"{PHRASE}\n== Habitat ==\n{PHRASE}\n"
            f"== Notes et références ==\n{PHRASE}\n=== Détails ===\n{PHRASE}\n"
            f"== Alimentation ==\n{PHRASE}"
        )
        resultat = list(decouper_texte(texte))
        self.assertEqual([s for s, _ in resultat], ["Introduction", "Habitat", "Alimentation"])

    def test_phrases_longues_non_tronquees(self):
        longue = "Une phrase " + "très longue " * 30 + "se termine ici."
        texte = f"{PHRASE} {longue}"
        resultat = list(decouper_texte(texte, max_caracteres=100))
        self.assertEqual([t for _, t in resultat], [PHRASE, longue])
        self.assertGreater(len(resultat[1][1]), 100)

    def test_fragments_non_textuels_exclus(self):
        texte = f"* {PHRASE}\n{{{{modèle}}}} {PHRASE}\n{PHRASE}[12]"
        self.assertEqual(list(decouper_texte(texte)), [("Introduction", PHRASE)])

    def test_provenance_reprise_et_dedoublonnage(self):
        with tempfile.TemporaryDirectory() as temporaire:
            dossier = Path(temporaire)
            titres = sources(dossier, [
                archive("Chat", extract=f"{PHRASE}\n{PHRASE}"),
                archive("Chat domestique"),
                archive("Homonymie", page_id=20, pageprops={"disambiguation": ""}),
                archive("Absent", page_id=-1, missing=True),
            ])
            with patch("wikipedia.requete", side_effect=RuntimeError("Réseau interdit")):
                collecter(titres, dossier)
                rapport, manifeste = preparer(titres, dossier)
                avant = {p.name: p.read_bytes() for p in (dossier / "preparation_v1").iterdir()}
                rapport2, manifeste2 = preparer(titres, dossier)
            self.assertEqual(rapport["articles_retenus"], 1)
            self.assertEqual(rapport["passages"], 1)
            self.assertEqual(rapport["doublons_intra_article_retires"], 1)
            self.assertEqual(len(rapport["exclusions"]), 3)
            self.assertEqual((rapport, manifeste), (rapport2, manifeste2))
            self.assertEqual(avant, {p.name: p.read_bytes() for p in (dossier / "preparation_v1").iterdir()})
            passage = json.loads(avant["passages.jsonl"])
            self.assertEqual(passage["texte"], PHRASE)
            self.assertEqual(passage["revision_observee"], 123)
            self.assertEqual(passage["licence"]["text"], "Licence de test")
            self.assertEqual(passage["source_sha256"], manifeste["sources"][0]["sha256"])
            self.assertEqual(passage["url_historique"], "https://fr.wikipedia.org/wiki/Chat?action=history")
            with self.assertRaisesRegex(ValueError, "non écrasée"):
                preparer(titres, dossier, max_caracteres=10)
            self.assertEqual(avant, {p.name: p.read_bytes() for p in (dossier / "preparation_v1").iterdir()})

    def test_sources_jamais_ecrasees(self):
        with tempfile.TemporaryDirectory() as temporaire:
            chemin = Path(temporaire) / "source.json"
            ecrire_immuable(chemin, b"original")
            ecrire_immuable(chemin, b"original")
            with self.assertRaisesRegex(ValueError, "non écrasé"):
                ecrire_immuable(chemin, b"modification")
            self.assertEqual(chemin.read_bytes(), b"original")

    def test_export_absent_ne_declenche_pas_de_reseau(self):
        with tempfile.TemporaryDirectory() as temporaire:
            with patch("wikipedia.requete", side_effect=RuntimeError("Réseau interdit")):
                with self.assertRaisesRegex(FileNotFoundError, "--telecharger"):
                    collecter(["Chat"], Path(temporaire))


if __name__ == "__main__":
    unittest.main()
