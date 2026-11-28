"""
TESTS DE L'ENVIRONNEMENT B (sans oracle)
=========================================

    .venv/bin/python src/07_sudoku_rl/scripts/07b_tests_env_sans_oracle.py

Vérifie `tools/env_sans_oracle.py` contre la spécification
src/07_sudoku_rl/specifications/environnement_B.md (§9 : 16 tests, plus la monotonie et
le bilan évaluateur). Aucun entraînement, aucun réseau : calcul CPU de quelques dizaines de secondes.
Chaque test s'arrête sur un `assert` en cas d'écart (contrairement aux leçons, qui affichent).

Les grilles viennent du jeu de test indépendant (512) et du mini-pool (1 000). Le solveur de
sudoku_utils ne sert qu'à fabriquer UN cas d'essai du bilan : il n'entre pas dans l'environnement.
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RACINE / "src" / "07_sudoku_rl" / "tools"))

import env_sans_oracle as B
import protocole as P
from env_lots import SudokuEnvLots
from evaluation import masque_actions
from reseau import masques_actions
from sudoku_utils import resoudre

T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long)
puz, sol, _ = P.charger_test()
mini = P._lire(P.MINI)
puz_m, sol_m = P._grilles(mini, "puzzle"), P._grilles(mini, "solution")
print(f"données : {len(puz)} grilles de test, {len(puz_m)} du mini-pool")


def action(ligne, col, chiffre):
    return ligne * 81 + col * 9 + chiffre - 1


def bon_coup(solution, ligne, col):
    return action(ligne, col, int(solution[ligne, col]))


def un_puzzle_a_trous(solution, cases):
    """Solution complète dont on vide les cases données : puzzle valide (P0) à quelques cases vides."""
    g = np.array(solution).copy()
    for l, c in cases:
        g[l, c] = 0
    return g


def jouer(env, politique, gen):
    while not bool(env.termine.all()):
        env.step(politique(env, gen))


def p_hasard(env, gen):
    return P._tirer(env.masques().float(), gen)


def p_mrv(env, gen):
    m = env.masques().reshape(env.B, 81, 9)
    n = m.sum(2).float()
    sc = torch.where(n > 0, n + 0.5 * torch.rand(n.shape, generator=gen), torch.full_like(n, 1e9))
    c = sc.argmin(1)
    return c * 9 + P._tirer(m[env._idx, c].float(), gen)


# Puzzle fait main : la ligne 0 attend {1, 2} dans (0,0) et (0,1), mais la colonne 1 contient déjà un 2
# (en (5,1)) : (0,1) n'a que le chiffre 1. Jouer 1 en (0,0) vide donc (0,1) de tout chiffre légal.
FAIT_MAIN = np.zeros((9, 9), dtype=np.int64)
FAIT_MAIN[0, 2:] = [3, 4, 5, 6, 7, 8, 9]
FAIT_MAIN[5, 1] = 2
A_0_0_UN = action(0, 0, 1)

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTEST 16 (P0) : le constructeur rejette les puzzles invalides\n" + "=" * 64)
doublon = np.zeros((1, 9, 9), dtype=np.int64); doublon[0, 0, :2] = 1
mauvaise_forme = np.zeros((1, 8, 9), dtype=np.int64)
hors_plage = np.zeros((1, 9, 9), dtype=np.int64); hors_plage[0, 0, 0] = 10
sans_chiffre = np.zeros((1, 9, 9), dtype=np.int64)
sans_chiffre[0, 0, 1:5] = [1, 2, 3, 4]; sans_chiffre[0, 1:5, 0] = [5, 6, 7, 8]; sans_chiffre[0, 1, 1] = 9
for nom, g in (("doublon dans une ligne", doublon), ("forme 8 × 9", mauvaise_forme), ("valeur 10", hors_plage),
               ("case vide sans chiffre légal", sans_chiffre)):
    try:
        B.SudokuEnvSansOracle(g)
        raise AssertionError(f"« {nom} » aurait dû être rejeté")
    except ValueError as e:
        print(f"  rejeté : {nom:30s} → {str(e)[:60]}")
B.SudokuEnvSansOracle(puz); B.SudokuEnvSansOracle(puz_m)
print(f"  acceptées : les {len(puz) + len(puz_m)} grilles du test et du mini-pool")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTESTS 1 et 2 : une action légale est inscrite, fausse ou correcte\n" + "=" * 64)
S = sol[0]
env = B.SudokuEnvSansOracle(puz[:1])
m = env.masques()[0]
juste = torch.zeros(729, dtype=torch.bool)
for l, c in zip(*np.nonzero(puz[0] == 0)):
    juste[bon_coup(S, l, c)] = True
fausse = (m & ~juste).nonzero()[0, 0]
env.step(fausse[None])
l, c = int(fausse) // 81, (int(fausse) // 9) % 9
assert env.grille[0, l, c] == int(fausse) % 9 + 1 and int(env.grille[0, l, c]) != S[l, c], "le coup faux doit être inscrit"
print(f"  test 1 : coup légal faux inscrit en ({l},{c}) : chiffre {int(env.grille[0, l, c])}, solution {S[l, c]}")
env = B.SudokuEnvSansOracle(puz[:1])
l, c = np.argwhere(puz[0] == 0)[0]
env.step(torch.tensor([bon_coup(S, l, c)]))
assert env.grille[0, l, c] == S[l, c] and env.n_coups[0] == 1
print(f"  test 2 : coup correct inscrit en ({l},{c})")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTEST 3 : une action illégale lève une erreur et ne modifie rien\n" + "=" * 64)
env = B.SudokuEnvSansOracle(puz[:1])
avant = env.grille.clone(); n_avant = env.n_coups.clone()
case_donnee = np.argwhere(puz[0] != 0)[0]
doublon_ligne = [(a, b) for a in range(9) for b in range(9) if puz[0, a, b] == 0 and not env.masques()[0, a * 81 + b * 9:a * 81 + b * 9 + 9].all()][0]
l2, c2 = doublon_ligne
chiffre_interdit = int((~env.masques()[0, l2 * 81 + c2 * 9:l2 * 81 + c2 * 9 + 9]).nonzero()[0, 0]) + 1
for nom, a in (("case déjà remplie", action(case_donnee[0], case_donnee[1], 1)),
               ("chiffre déjà dans la ligne, la colonne ou le bloc", action(l2, c2, chiffre_interdit)), ("hors plage (729)", 729)):
    try:
        env.step(torch.tensor([a]))
        raise AssertionError(f"{nom} aurait dû lever une erreur")
    except ValueError:
        assert torch.equal(env.grille, avant) and torch.equal(env.n_coups, n_avant)
        print(f"  erreur levée, état intact : {nom}")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTESTS 4 et 5 : contradiction\n" + "=" * 64)
env = B.SudokuEnvSansOracle(FAIT_MAIN[None])
_, fin = env.step(torch.tensor([A_0_0_UN]))
assert bool(fin[0]) and int(env.raison[0]) == B.CONTRADICTION and env.n_vides[0] > 0
print(f"  test 4 : 1 en (0,0) vide (0,1) de tout chiffre légal → raison = {B.RAISONS[int(env.raison[0])]}, "
      f"{int(env.n_vides[0])} cases encore vides")
env2 = B.SudokuEnvSansOracle(FAIT_MAIN[None])
env2.step(torch.tensor([action(0, 0, 2)]))
assert not bool(env2.termine[0]), "jouer 2 en (0,0) ne crée aucune contradiction"
print("  test 4 (contrôle) : 2 en (0,0) ne crée pas de contradiction, la partie continue")
G = np.array(sol[1]).copy(); d_etoile, v = G[0, 0], G[0, 1]
G[0, 0], G[0, 1] = 0, d_etoile
gt = T(G[None])
assert not bool(B._legaux(*B._presence(gt), gt).reshape(1, 729).any())
assert bool(B.contradiction_locale(gt)[0])
print("  test 5 : grille avec une case vide, aucune action légale (masque entièrement faux) → contradiction détectée")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTESTS 6 et 7 : grille complète\n" + "=" * 64)
S2 = sol[2]
un_trou = un_puzzle_a_trous(S2, [(4, 4)])
env = B.SudokuEnvSansOracle(un_trou[None])
env.step(torch.tensor([bon_coup(S2, 4, 4)]))
assert int(env.raison[0]) == B.SUCCES
print(f"  test 6 : dernière case remplie → raison = {B.RAISONS[int(env.raison[0])]} (l'environnement n'a jamais reçu la solution)")
complete_fausse = T(S2[None]).clone(); complete_fausse[0, 0, 0], complete_fausse[0, 0, 1] = complete_fausse[0, 0, 1], complete_fausse[0, 0, 0]
assert not bool(B.grille_solution_valide(complete_fausse, T(S2[None]))[0]), "deux cases échangées : invalide"
doublon_complet = T(S2[None]).clone(); doublon_complet[0, 0, 0] = doublon_complet[0, 0, 1]
assert not bool(B.grille_solution_valide(doublon_complet, T(S2[None]))[0])
autre_depart = T(S2[None]).clone(); autre_depart[0, 8, 8] = 0
assert bool(B.grille_solution_valide(T(S2[None]), autre_depart)[0]) and not bool(B.grille_solution_valide(T(S2[None]), T(sol[3][None]))[0])
print("  test 7 : grille complète invalide, ou qui change une case donnée → rejetée ; solution valide → acceptée")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTESTS 8, 9, 10 : limite de coups et priorités\n" + "=" * 64)
cases3 = [(0, 0), (4, 4), (8, 8)]
trois = un_puzzle_a_trous(S2, cases3)
env = B.SudokuEnvSansOracle(trois[None], n_coups_max=2)
for l, c in cases3[:2]:
    env.step(torch.tensor([bon_coup(S2, l, c)]))
assert int(env.raison[0]) == B.LIMITE and int(env.n_vides[0]) == 1
print(f"  test 8 : n_coups_max = 2 pour 3 cases vides → raison = {B.RAISONS[int(env.raison[0])]}")
env = B.SudokuEnvSansOracle(trois[None], n_coups_max=3)
for l, c in cases3:
    env.step(torch.tensor([bon_coup(S2, l, c)]))
assert int(env.raison[0]) == B.SUCCES and int(env.n_coups[0]) == 3
print("  test 9 : le dernier coup remplit la grille au moment de la limite → raison = succes (pas limite)")
env = B.SudokuEnvSansOracle(FAIT_MAIN[None], n_coups_max=1)
env.step(torch.tensor([A_0_0_UN]))
assert int(env.raison[0]) == B.CONTRADICTION
print("  test 10 : l'action qui atteint la limite crée une contradiction → raison = contradiction (pas limite)")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTEST 11 : une partie terminée est gelée\n" + "=" * 64)
env = B.SudokuEnvSansOracle(np.stack([FAIT_MAIN, puz[0]]))
vides1 = [tuple(v) for v in np.argwhere(puz[0] == 0)]
coup1 = lambda k: bon_coup(sol[0], *vides1[k])      # coups corrects pour la partie 1 : elle ne finit pas
env.step(torch.tensor([A_0_0_UN, coup1(0)]))
fige = env.grille[0].clone(); n0 = int(env.n_coups[0])
assert int(env.raison[0]) == B.CONTRADICTION
env.step(torch.tensor([5, coup1(1)]))
env.step(torch.tensor([729 * 2, coup1(2)]))
assert torch.equal(env.grille[0], fige) and int(env.n_coups[0]) == n0 and int(env.raison[0]) == B.CONTRADICTION
assert int(env.n_coups[1]) == 3, "l'autre partie continue normalement"
print("  partie 0 terminée : actions suivantes (même hors plage) ignorées, grille, compteur et raison inchangés ;"
      " partie 1 continue")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTEST 12 : masques identiques à A + propriété de monotonie\n" + "=" * 64)
env = B.SudokuEnvSansOracle(puz[:64]); gen = torch.Generator().manual_seed(0)
n_etats = 0
for _ in range(45):
    if bool(env.termine.all()):
        break
    avant = env.masques()
    env.step(p_hasard(env, gen))
    m_b = env.masques()
    assert torch.equal(m_b, masques_actions(env.grille)), "masque de B ≠ masques_actions (A, leçon 4)"
    for i in range(6):
        assert np.array_equal(m_b[i].numpy(), masque_actions(env.grille[i].numpy())), "masque de B ≠ evaluation.masque_actions (A, leçon 3)"
    assert not bool((m_b & ~avant).any()), "monotonie : un chiffre légal ne peut pas réapparaître"
    n_etats += 1
print(f"  {n_etats} états intermédiaires de 64 parties : masques de B = masques de A (deux implémentations), "
      "et jamais de chiffre légal qui réapparaît")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTEST 13 : B se construit sans solution et n'en garde aucune\n" + "=" * 64)
assert "solution" not in " ".join(inspect.signature(B.SudokuEnvSansOracle.__init__).parameters)
env = B.SudokuEnvSansOracle(puz[:2])
assert not any("sol" in k.lower() for k in vars(env)), vars(env).keys()
sortie_step = env.step(torch.tensor([int(env.masques()[i].nonzero()[0, 0]) for i in range(2)]))
assert len(sortie_step) == 2 and sortie_step[0].shape == (2, 9, 9) and sortie_step[1].dtype == torch.bool
assert env.etats().shape == (2, 10, 9, 9)
print(f"  constructeur sans paramètre « solution » ; attributs : {', '.join(vars(env))} ; "
      "step retourne (grilles, terminé) ; observation = 10 canaux")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTEST 14 : parties complètes sur les 512 + 1 000 grilles, propriétés 3 et 4\n" + "=" * 64)
for nom_jeu, pz, sl in (("test", puz, sol), ("mini-pool", puz_m, sol_m)):
    for nom_p, pol in (("hasard", p_hasard), ("MRV qui devine", p_mrv)):
        env = B.SudokuEnvSansOracle(pz); gen = torch.Generator().manual_seed(1); jouer(env, pol, gen)
        r = env.raison
        assert bool((r != 0).all()) and not bool((r == B.LIMITE).any()), "chaque partie finit, jamais par la limite"
        assert bool(((env.n_vides == 0) == (r == B.SUCCES)).all()), "complet ⇔ succès (propriété 3)"
        gagnees = (r == B.SUCCES).nonzero().flatten()
        assert bool((env.grille[gagnees] == T(sl)[gagnees]).all()), "un succès égale la solution stockée"
        assert bool((env.n_coups <= (env.depart == 0).sum(dim=(1, 2))).all()), "au plus autant d'actions que de cases vides (propriété 4)"
        print(f"  {nom_jeu:9s} {nom_p:15s}: succès {len(gagnees):4d}/{len(pz)} | contradictions {int((r == B.CONTRADICTION).sum()):4d} | limite 0")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nTEST 15 : sur des coups tous corrects, A et B donnent les mêmes grilles et masques\n" + "=" * 64)
n = 64
a_env, b_env = SudokuEnvLots(puz[:n], sol[:n]), B.SudokuEnvSansOracle(puz[:n])
rng = np.random.default_rng(0)
plan = []
for i in range(n):
    vides = np.argwhere(puz[i] == 0); rng.shuffle(vides)
    plan.append([bon_coup(sol[i], l, c) for l, c in vides])
for t in range(max(len(p) for p in plan)):
    acts = torch.tensor([p[t] if t < len(p) else 0 for p in plan])
    ga, _, _, _ = a_env.step(acts); gb, _ = b_env.step(acts)
    assert torch.equal(ga, gb), f"grilles différentes au coup {t}"
    assert torch.equal(a_env.masques(), b_env.masques()), f"masques différents au coup {t}"
assert bool(a_env.termine.all()) and bool((b_env.raison == B.SUCCES).all())
print(f"  {n} parties à coups tous corrects : grilles et masques identiques à chaque coup ; toutes gagnées dans A et dans B")

# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64 + "\nBILAN ÉVALUATEUR : première erreur et latence (cas d'essai fait main)\n" + "=" * 64)
solution_fait_main = resoudre(FAIT_MAIN.astype(np.int8)).astype(np.int64)
assert solution_fait_main[0, 0] == 2 and solution_fait_main[0, 1] == 1
env = B.SudokuEnvSansOracle(FAIT_MAIN[None])
env.step(torch.tensor([A_0_0_UN]))
b = B.bilan_evaluateur(env, solution_fait_main[None])
assert bool(b["contradiction"][0]) and not bool(b["succes"][0])
assert b["cases_fausses"][0] == 1 and b["cases_correctes"][0] == 0 and b["premiere_erreur"][0] == 1 and b["latence"][0] == 0
env = B.SudokuEnvSansOracle(FAIT_MAIN[None])
env.step(torch.tensor([action(0, 0, 2)])); env.step(torch.tensor([action(0, 1, 1)]))
b = B.bilan_evaluateur(env, solution_fait_main[None])
assert b["cases_correctes"][0] == 2 and b["cases_fausses"][0] == 0 and np.isnan(b["premiere_erreur"][0])
print("  1 en (0,0) (faux) : 1 case fausse, première erreur = rang 1, latence 0, contradiction")
print("  2 en (0,0) puis 1 en (0,1) (corrects) : 2 cases correctes, aucune erreur (nan)")

print("\n✓ Environnement B : 16 tests de la spécification, monotonie et bilan évaluateur validés.")
