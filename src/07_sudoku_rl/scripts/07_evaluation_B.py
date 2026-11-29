"""
ÉVALUATION B (sans oracle) : les agents actuels jouent seuls les 512 grilles de test
=====================================================================================

    .venv/bin/python src/07_sudoku_rl/scripts/07_evaluation_B.py hasard hasard_facto mrv \\
        sudoku_reference_g0 sudoku_reference_g1 sudoku_reference_g2 sudoku_reference_g3 \\
        | tee logs/07_sudoku_rl/sudoku_reference_B_sortie.txt

Spécification : src/07_sudoku_rl/specifications/environnement_B.md.
Dans B, tout coup légal est inscrit dans la grille, une contradiction termine la partie en échec,
aucun retour arrière. Les agents ne reçoivent que la grille et le masque légal.

Mêmes 512 grilles que pour A (logs/07_sudoku_rl/sudoku_test_ids.csv), mêmes checkpoints (10 canaux ; un
checkpoint qui voit les refus est refusé). Les réseaux sont joués de deux façons, rapportées
séparément : « tirage » (4 tirages d'échantillonnage) et « argmax » (déterministe, 1 passage).
Les agents sans apprentissage n'ont que le tirage.

La solution n'est lue qu'APRÈS la partie, par bilan_evaluateur : succès, contradiction et limite n'en
dépendent pas ; cases correctes, première erreur et latence supposent une solution UNIQUE (colonne
solution_unique du CSV, vérifiée ici par un compteur de solutions).

Les résultats de A et de B ne sont jamais agrégés : fichiers séparés (logs/07_sudoku_rl/sudoku_reference_B_*).
"""
import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RACINE / "src" / "07_sudoku_rl" / "tools"))

import env_sans_oracle as B
import protocole as P
from reseau import charger_modele
from sudoku_utils import _copier_etat, _init_candidats, _placer

p = argparse.ArgumentParser()
p.add_argument("agents", nargs="+", help="hasard, hasard_facto, mrv, ou nom d'un checkpoint (sans .pt)")
p.add_argument("--tirages", type=int, default=4)
p.add_argument("--n-coups-max", type=int, default=81)
p.add_argument("--appareil", default="cpu")
p.add_argument("--csv", default=str(RACINE / "logs" / "07_sudoku_rl" / "sudoku_reference_B_par_grille.csv"))
args = p.parse_args()


def sha(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()[:16]


def git(*a):
    return subprocess.run(["git", *a], cwd=RACINE, capture_output=True, text=True).stdout.strip()


def nb_solutions(puzzle, plafond=2):
    """Nombre de solutions du puzzle, plafonné (recherche MRV de sudoku_utils). 1 = solution unique."""
    sys.setrecursionlimit(10000)
    g = np.array(puzzle, dtype=np.int8)
    cands = _init_candidats(g)
    if cands is None:
        return 0

    def compte(grille, c, reste):
        meilleur, n_min = None, 10
        for r in range(9):
            for k in range(9):
                s = c[r][k]
                if s is not None and len(s) < n_min:
                    n_min, meilleur = len(s), (r, k)
        if meilleur is None:
            return 1
        total = 0
        for d in list(c[meilleur[0]][meilleur[1]]):
            g2, c2 = _copier_etat(grille, c)
            if _placer(g2, c2, meilleur[0], meilleur[1], d):
                total += compte(g2, c2, reste - total)
                if total >= reste:
                    break
        return total

    return compte(g, cands, plafond)


puz, sol, diff = P.charger_test()
ids = P.ids_test()
unique = np.array([nb_solutions(g) == 1 for g in puz])
print("CONFIGURATION")
print(f"  commit {git('rev-parse', '--short', 'HEAD')} | fichiers modifiés non commités : {len(git('status', '--porcelain').splitlines())}")
print(f"  appareil {args.appareil} | n_coups_max {args.n_coups_max} | {args.tirages} tirages | torch {torch.__version__}")
for nom, chemin in (("dataset complet", P.DATASET), ("mini-pool", P.MINI), ("ids de test", P.IDS_TEST)):
    print(f"  sha256 {nom:16s}: {sha(chemin)}")
print(f"  jeu de test : {len(puz)} grilles, {int(unique.sum())} à solution unique")

POLITIQUES = {"hasard": P.politique_hasard, "hasard_facto": P.politique_hasard_factorise, "mrv": P.politique_mrv}
CLES = ("succes", "contradiction", "limite", "actions", "cases_correctes", "cases_fausses",
        "part_travail", "premiere_erreur", "latence")


def politique_reseau_B(modele, glouton):
    """Réseau masqué par les règles seules ; l'environnement B n'expose que la grille (10 canaux)."""
    def politique(env, gen):
        logits, _ = modele(env.etats(), env.masques())
        if glouton:
            return logits.argmax(dim=1)
        return torch.multinomial(F.softmax(logits, dim=1), 1, generator=gen).squeeze(1)
    return politique


@torch.no_grad()
def jouer_B(politique, graine):
    env = B.SudokuEnvSansOracle(puz, n_coups_max=args.n_coups_max, appareil=args.appareil)
    gen = torch.Generator(device=args.appareil).manual_seed(graine)
    while not bool(env.termine.all()):
        env.step(politique(env, gen))
    assert not bool((env.raison == B.EN_COURS).any())
    return B.bilan_evaluateur(env, sol)


# (nom affiché, famille d'agent, mode) → liste de bilans (un par tirage)
resultats = {}
for agent in args.agents:
    if agent in POLITIQUES:
        resultats[(agent, "ref", "tirage")] = [jouer_B(POLITIQUES[agent], g) for g in range(args.tirages)]
        continue
    chemin = RACINE / "models" / "checkpoints" / f"{agent}.pt"
    print(f"  sha256 checkpoint {agent}: {sha(chemin)}")
    modele = charger_modele(chemin, args.appareil).eval()
    if modele.voit_refus:
        sys.exit(f"{agent} voit les refus (19 canaux) : exclu du protocole (pas de mémoire des refus)")
    resultats[(agent, "reseau", "tirage")] = [jouer_B(politique_reseau_B(modele, False), g) for g in range(args.tirages)]
    resultats[(agent, "reseau", "argmax")] = [jouer_B(politique_reseau_B(modele, True), 0)]

with open(args.csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["agent", "mode", "tirage", "id_grille", "difficulte", "solution_unique", *CLES])
    for (agent, _, mode), tirages in resultats.items():
        for t, r in enumerate(tirages):
            for i in range(len(ids)):
                w.writerow([agent, mode, t, ids[i], diff[i], int(unique[i])] + [f"{float(r[c][i]):.4g}" for c in CLES])
print(f"\nrésultats par grille : {args.csv}")

diff = np.array(diff)


def moy(tirages, cle, masque=None):
    """Moyenne sur les tirages et les grilles (nan ignorés pour première erreur et latence)."""
    v = np.stack([t[cle].astype(float) for t in tirages])
    v = v[:, masque] if masque is not None else v
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def tab(titre, cle_masque=None):
    print("\n" + "=" * 100 + f"\n{titre}\n" + "=" * 100)
    print(f"  {'agent':22s} {'mode':7s} {'niveau':11s} {'succès':>8s} {'contrad.':>9s} {'limite':>7s} {'actions':>8s} "
          f"{'correctes':>10s} {'fausses':>8s} {'travail':>8s} {'1re err.':>9s} {'latence':>8s}")
    for (agent, _, mode), tirages in resultats.items():
        for niveau, masque in (("tous", None), *((n, diff == n) for n in P.NIVEAUX)):
            if cle_masque is not None and masque is None:
                masque = cle_masque
            v = [moy(tirages, c, masque) for c in CLES]
            nom = agent if niveau == "tous" else ""
            md = mode if niveau == "tous" else ""
            print(f"  {nom:22s} {md:7s} {niveau:11s} {v[0]:8.1%} {v[1]:9.1%} {v[2]:7.1%} {v[3]:8.1f} {v[4]:10.1f} {v[5]:8.1f} "
                  f"{v[6]:8.1%} {v[7]:9.1f} {v[8]:8.1f}")


tab("B. RÉSULTATS (tirage : moyenne de " + f"{args.tirages} tirages ; argmax : 1 passage ; solution unique pour toutes les grilles : {bool(unique.all())})")
if not unique.all():
    print("  ATTENTION : des grilles ont plusieurs solutions : cases correctes, 1re erreur et latence y sont indicatives.")

reseaux = sorted({a for (a, fam, _) in resultats if fam == "reseau"})
if len(reseaux) > 1:
    print("\n" + "=" * 100 + f"\nENTRE ENTRAÎNEMENTS ({len(reseaux)} checkpoints) : moyenne ± écart-type (n-1), toutes difficultés\n" + "=" * 100)
    for mode in ("tirage", "argmax"):
        print(f"  mode {mode}")
        for nom, cle in (("succès", "succes"), ("contradiction", "contradiction"), ("limite", "limite"), ("actions", "actions"),
                         ("cases correctes", "cases_correctes"), ("cases fausses", "cases_fausses"),
                         ("part du travail", "part_travail"), ("première erreur", "premiere_erreur"), ("latence", "latence")):
            v = np.array([moy(resultats[(a, "reseau", mode)], cle) for a in reseaux])
            pct = cle in ("succes", "contradiction", "limite", "part_travail")
            fmt = "{:.1%} ± {:.1%}" if pct else "{:.1f} ± {:.1f}"
            print(f"    {nom:16s}: " + fmt.format(v.mean(), v.std(ddof=1)) + "   (" + ", ".join(f"{x:.1%}" if pct else f"{x:.1f}" for x in v) + ")")
print("\nLecture : un succès exige zéro erreur (une erreur finit en contradiction, jamais en grille complète fausse).")
print("Les nombres de A (coups faux, répétitions) n'existent pas dans B : ne pas les comparer.")
