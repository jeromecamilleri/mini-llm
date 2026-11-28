"""
TESTS DE LA VARIANTE D : plate avec correction −log k_c (au départ, sans apprentissage)
========================================================================================

    .venv/bin/python src/07_sudoku_rl/scripts/06g_tests_variante_D.py

Spécification : src/07_sudoku_rl/specifications/variante_D.md. Vérifie, avant tout entraînement, que
la correction se comporte comme annoncé :

    politique plate   : p(case c) = k_c / somme des k, puis p(chiffre | c) = 1 / k_c
    variante D        : p(case c) = 1 / (nombre de cases jouables), puis p(chiffre | c) = 1 / k_c

où k_c = nombre de chiffres légaux de la case c (masque : règles seules, jamais la solution).
La solution ne sert ici qu'à CALCULER la probabilité d'un premier coup correct (mesure, pas cible).
Aucun entraînement, calcul CPU court. Chaque test s'arrête sur un `assert`.
"""
import sys
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RACINE / "src" / "07_sudoku_rl" / "tools"))

import protocole as P
from reseau import ReseauSudoku, charger_modele, encoder_etats, masques_actions

torch.set_num_threads(4)
puz, sol, diff = P.charger_test()
g = torch.as_tensor(puz)
masque = masques_actions(g)                       # (512, 729)
k = masque.reshape(-1, 81, 9).sum(2).float()      # (512, 81) chiffres légaux par case
jouables = (k > 0).float()
x = encoder_etats(g)

torch.manual_seed(0)
plat, D = ReseauSudoku(), ReseauSudoku(correction_k=True)
D.load_state_dict({**plat.state_dict(), "correction_k": torch.tensor(True)})   # mêmes poids, seule la variante change


def probas(modele):
    with torch.no_grad():
        logits, _ = modele(x, masque)
    return torch.softmax(logits, dim=1)


p_plat, p_D = probas(plat), probas(D)

print("=" * 64 + "\nTEST 1 : aucun paramètre ajouté, la variante est un tampon\n" + "=" * 64)
assert plat.nb_parametres() == D.nb_parametres() == 301898
assert "correction_k" in D.state_dict() and not any(n == "correction_k" for n, _ in D.named_parameters())
print(f"  {D.nb_parametres()} paramètres dans les deux variantes ; correction_k = tampon sauvegardé")

print("\n" + "=" * 64 + "\nTEST 2 : politique plate au départ (k_c / Σk, puis 1/k_c)\n" + "=" * 64)
pc = p_plat.reshape(-1, 81, 9).sum(2)
assert torch.allclose(pc, k / k.sum(1, keepdim=True), atol=1e-6)
pd = p_plat.reshape(-1, 81, 9) / pc.clamp(min=1e-12)[..., None]
attendu = masque.reshape(-1, 81, 9).float() / k.clamp(min=1)[..., None]
assert torch.allclose(pd[jouables.bool()], attendu[jouables.bool()], atol=1e-6)
print("  512 grilles : p(case) = k_c / Σk et p(chiffre | case) = 1 / k_c")

print("\n" + "=" * 64 + "\nTEST 3 : variante D au départ (case uniforme, puis 1/k_c)\n" + "=" * 64)
pc = p_D.reshape(-1, 81, 9).sum(2)
assert torch.allclose(pc, jouables / jouables.sum(1, keepdim=True), atol=1e-6)
pd = p_D.reshape(-1, 81, 9) / pc.clamp(min=1e-12)[..., None]
assert torch.allclose(pd[jouables.bool()], attendu[jouables.bool()], atol=1e-6)
print("  512 grilles : p(case) = 1 / (cases jouables) et p(chiffre | case) = 1 / k_c")

print("\n" + "=" * 64 + "\nTEST 4 : actions interdites à probabilité 0, somme = 1, aucun NaN\n" + "=" * 64)
for nom, pr in (("plate", p_plat), ("D", p_D)):
    assert float(pr[~masque].max()) == 0.0 and torch.allclose(pr.sum(1), torch.ones(len(pr)), atol=1e-5) and not bool(torch.isnan(pr).any())
print("  plate et D : probabilité nulle hors masque, somme 1, pas de NaN")
vide = torch.zeros(1, 729, dtype=torch.bool)       # grille terminée ou sans action : le masque est entièrement faux
with torch.no_grad():
    l, _ = D(x[:1], vide)
assert bool(torch.isfinite(l).all())
print("  masque entièrement faux (partie terminée) : scores finis (pas de division par zéro)")

print("\n" + "=" * 64 + "\nTEST 5 : probabilité d'un premier coup correct (mesure sur la solution stockée)\n" + "=" * 64)
juste = torch.zeros(512, 729, dtype=torch.bool)
for i in range(512):
    for l, c in zip(*np.nonzero(puz[i] == 0)):
        juste[i, l * 81 + c * 9 + int(sol[i][l, c]) - 1] = True
ok_plat, ok_D = float((p_plat * juste).sum(1).mean()), float((p_D * juste).sum(1).mean())
assert abs(ok_plat - 0.2925) < 5e-4 and abs(ok_D - 0.3321) < 5e-4
print(f"  plate {ok_plat:.4f} | D {ok_D:.4f} (valeurs de la contre-expertise : 0,2925 et 0,3321)")

print("\n" + "=" * 64 + "\nTEST 6 : la correction ne bloque pas le gradient\n" + "=" * 64)
D.zero_grad()
logits, _ = D(x[:4], masque[:4])
(-torch.log_softmax(logits, 1)[masque[:4]].sum()).backward()
assert D.tete_politique.weight.grad is not None and float(D.tete_politique.weight.grad.abs().sum()) > 0
print("  gradient non nul sur la tête de politique")

print("\n" + "=" * 64 + "\nTEST 7 : sauvegarde et rechargement conservent la variante ; anciens checkpoints = plate\n" + "=" * 64)
tmp = Path("/tmp/variante_D_test.pt")
torch.save(D.state_dict(), tmp)
assert bool(charger_modele(tmp).correction_k)
torch.save(plat.state_dict(), tmp)
assert not bool(charger_modele(tmp).correction_k)
ancien = {n: v for n, v in plat.state_dict().items() if n != "correction_k"}     # checkpoint d'avant la variante
torch.save(ancien, tmp)
assert not bool(charger_modele(tmp).correction_k)
tmp.unlink()
for k_ in range(4):
    ck = RACINE / "models" / "checkpoints" / f"sudoku_reference_g{k_}.pt"
    if ck.exists():
        assert not bool(charger_modele(ck).correction_k)
print("  D → D ; plate → plate ; checkpoint ancien (sans tampon) → plate ; checkpoints de référence → plate")

print("\n" + "=" * 64 + "\nTEST 8 : le réseau D non entraîné joue comme le « hasard factorisé » (parties complètes, avec oracle)\n" + "=" * 64)
res = {}
for nom, pol in (("D non entraîné", P.politique_reseau(D.eval())), ("hasard factorisé", P.politique_hasard_factorise),
                 ("plate non entraînée", P.politique_reseau(plat.eval()))):
    r = [P.resumer(P.jouer_protocole(pol, puz, sol, 150, "cpu", s), diff)["tous"] for s in range(4)]
    res[nom] = float(np.mean([x["coups"] for x in r]))
    print(f"  {nom:20s}: {res[nom]:6.2f} coups")
assert abs(res["D non entraîné"] - res["hasard factorisé"]) < 1.0, "D au départ doit jouer comme le hasard factorisé"
assert res["plate non entraînée"] - res["D non entraîné"] > 5, "le biais initial doit être visible (≈ 8,6 coups)"
print("  écart plate − D ≈ " + f"{res['plate non entraînée'] - res['D non entraîné']:.1f} coups : le biais initial isolé")

print("\n✓ Variante D : 8 tests validés.")
