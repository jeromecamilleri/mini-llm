"""Environnement B (sans oracle) — env_sans_oracle.py

Spécification : src/07_sudoku_rl/specifications/environnement_B.md (règles P0, R1 à R6).
Guide de décision : src/07_sudoku_rl/regles_et_decisions.md (évaluation B).

B mesure l'AUTONOMIE : l'agent joue sans que personne lui dise si un chiffre légal est le bon.

    P0  la grille initiale doit être valide, sinon le constructeur la rejette (ValueError) ;
    R1  une action localement légale est TOUJOURS inscrite dans la grille ; une action illégale
        est une erreur d'interface (ValueError), pas un coup ;
    R2  après chaque inscription, une case vide sans aucun chiffre légal termine la partie en échec
        (contradiction) ; les chiffres ne sont jamais retirés, donc elle est irrécupérable ;
    R3  une grille complète est un succès si et seulement si c'est une solution valide du Sudoku
        initial (cases données intactes, chaque ligne, colonne et bloc = 1 à 9) ; ce test n'utilise
        PAS la solution stockée ;
    R4  aucun retour arrière, aucune correction automatique, aucune propagation ;
    R5  une limite de coups (81 par défaut) évite les parties sans fin ; elle ne devrait jamais
        être atteinte ;
    R6  l'oracle (la solution) n'intervient jamais pendant la partie : l'environnement se construit
        avec le seul puzzle. Il sert seulement, après la partie, à bilan_evaluateur.

Priorité des fins de partie : succès, puis contradiction, puis limite.

Ce module ne dépend pas de env_lots.py (l'environnement A) : mêmes règles, code séparé ;
les tests (scripts/07b_tests_env_sans_oracle.py) vérifient que les deux donnent les mêmes masques.
"""
import numpy as np
import torch
import torch.nn.functional as F

EN_COURS, SUCCES, CONTRADICTION, LIMITE = 0, 1, 2, 3
RAISONS = ("en_cours", "succes", "contradiction", "limite")


def _presence(grille: torch.Tensor):
    """Grilles (B, 9, 9) → (ligne_a, col_a, bloc_a), chacun (B, 9, 9) bool : le chiffre d+1 est déjà
    dans la ligne l, la colonne c, le bloc b (b = 3 × (l // 3) + c // 3)."""
    B = grille.shape[0]
    present = F.one_hot(grille, 10)[..., 1:].bool()                  # (B, ligne, col, chiffre)
    return (present.any(dim=2), present.any(dim=1),
            present.reshape(B, 3, 3, 3, 3, 9).any(dim=(2, 4)).reshape(B, 9, 9))


def _legaux(ligne_a, col_a, bloc_a, grille):
    """Chiffres légaux de chaque case : (B, 9, 9, 9) bool, indexé [grille, ligne, colonne, chiffre − 1]."""
    B = grille.shape[0]
    bloc = bloc_a.reshape(B, 3, 3, 9).repeat_interleave(3, 1).repeat_interleave(3, 2)
    interdit = ligne_a[:, :, None, :] | col_a[:, None, :, :] | bloc
    return ~interdit & (grille == 0)[..., None]


def contradiction_locale(grille: torch.Tensor) -> torch.Tensor:
    """(B,) bool : existe-t-il une case vide qui n'a aucun chiffre légal ? (critère R2, règles seules)"""
    k = _legaux(*_presence(grille), grille).sum(dim=-1)
    return ((grille == 0) & (k == 0)).any(dim=(1, 2))


def grille_solution_valide(grille: torch.Tensor, depart: torch.Tensor) -> torch.Tensor:
    """(B,) bool : critère de succès R3. Grille complète, chaque ligne, colonne et bloc contient 1 à 9
    exactement une fois, et les cases données au départ sont inchangées. N'utilise pas de solution."""
    B = grille.shape[0]
    present = F.one_hot(grille, 10)[..., 1:]                         # (B, ligne, col, chiffre)
    lignes = (present.sum(dim=2) == 1).all(dim=(1, 2))
    colonnes = (present.sum(dim=1) == 1).all(dim=(1, 2))
    blocs = (present.reshape(B, 3, 3, 3, 3, 9).sum(dim=(2, 4)) == 1).all(dim=(1, 2, 3))
    complete = (grille != 0).all(dim=(1, 2))
    compatible = ((depart == 0) | (grille == depart)).all(dim=(1, 2))
    return complete & lignes & colonnes & blocs & compatible


def verifier_puzzle(puzzles) -> torch.Tensor:
    """Précondition P0. Retourne les puzzles (B, 9, 9) en entiers, ou lève ValueError si l'un est invalide :
    forme ≠ (B, 9, 9), valeurs hors de 0 à 9, doublon parmi les chiffres donnés, ou case vide sans chiffre légal."""
    g = torch.as_tensor(np.asarray(puzzles))
    if g.ndim != 3 or tuple(g.shape[1:]) != (9, 9) or g.shape[0] == 0:
        raise ValueError(f"P0 : forme attendue (B, 9, 9), reçue {tuple(g.shape)}")
    if g.dtype.is_floating_point or g.dtype == torch.bool:
        raise ValueError("P0 : les cases doivent être des entiers de 0 à 9")
    g = g.long()
    if bool(((g < 0) | (g > 9)).any()):
        raise ValueError("P0 : valeurs hors de 0 à 9")
    B = g.shape[0]
    present = F.one_hot(g, 10)[..., 1:]
    doublon = ((present.sum(dim=2) > 1).any(dim=(1, 2)) | (present.sum(dim=1) > 1).any(dim=(1, 2))
               | (present.reshape(B, 3, 3, 3, 3, 9).sum(dim=(2, 4)) > 1).any(dim=(1, 2, 3)))
    if bool(doublon.any()):
        raise ValueError(f"P0 : doublon parmi les chiffres donnés (grilles {doublon.nonzero().flatten().tolist()[:5]})")
    sans_chiffre = contradiction_locale(g)
    if bool(sans_chiffre.any()):
        raise ValueError(f"P0 : case vide sans chiffre légal (grilles {sans_chiffre.nonzero().flatten().tolist()[:5]})")
    return g


class SudokuEnvSansOracle:
    """B parties en parallèle (CPU ou GPU). Construit avec les SEULS puzzles : aucune solution."""

    def __init__(self, puzzles, n_coups_max: int = 81, appareil="cpu"):
        if n_coups_max < 1:
            raise ValueError("n_coups_max doit valoir au moins 1")
        self.depart = verifier_puzzle(puzzles).to(appareil)
        self.n_coups_max = n_coups_max
        self.appareil = appareil
        self.B = self.depart.shape[0]
        self._idx = torch.arange(self.B, device=appareil)
        self.reset()

    def reset(self) -> torch.Tensor:
        """Remet toutes les parties au puzzle de départ. Retourne les grilles (B, 9, 9)."""
        self.grille = self.depart.clone()
        self.ligne_a, self.col_a, self.bloc_a = _presence(self.grille)
        self.n_coups = torch.zeros(self.B, dtype=torch.long, device=self.appareil)
        self.n_vides = (self.grille == 0).sum(dim=(1, 2))
        self.raison = torch.zeros(self.B, dtype=torch.long, device=self.appareil)
        # Journal des actions jouées : réservé à bilan_evaluateur, jamais fourni à l'agent.
        self.historique = torch.full((self.B, self.n_coups_max), -1, dtype=torch.long, device=self.appareil)
        return self.grille.clone()

    @property
    def termine(self) -> torch.Tensor:
        return self.raison != EN_COURS

    def masques(self) -> torch.Tensor:
        """Actions localement légales (B, 729) : case vide et chiffre absent de la ligne, colonne, bloc."""
        return _legaux(self.ligne_a, self.col_a, self.bloc_a, self.grille).reshape(self.B, 729)

    def etats(self) -> torch.Tensor:
        """Observation de l'agent : one-hot (B, 10, 9, 9) float32, comme dans A. Rien d'autre."""
        return F.one_hot(self.grille, 10).permute(0, 3, 1, 2).float()

    def step(self, actions: torch.Tensor):
        """actions (B,) entiers 0–728. Retourne (grilles (B, 9, 9), terminé (B,)).

        Les parties terminées sont gelées : leur action est ignorée (même hors masque). Une action
        illégale dans une partie en cours lève ValueError AVANT toute modification."""
        a = torch.as_tensor(actions, device=self.appareil).long()
        actif = ~self.termine
        hors = actif & ((a < 0) | (a > 728))
        a = a.clamp(0, 728)
        illegal = hors | (actif & ~self.masques()[self._idx, a])
        if bool(illegal.any()):
            raise ValueError(f"action illégale pour la(les) partie(s) {illegal.nonzero().flatten().tolist()[:5]}")
        l, c, d = a // 81, (a // 9) % 9, a % 9
        b = 3 * (l // 3) + c // 3
        o = actif.nonzero(as_tuple=True)[0]
        self.grille[o, l[o], c[o]] = d[o] + 1                        # R1 : toujours inscrite
        self.ligne_a[o, l[o], d[o]] = True
        self.col_a[o, c[o], d[o]] = True
        self.bloc_a[o, b[o], d[o]] = True
        self.historique[o, self.n_coups[o]] = a[o]
        self.n_coups[o] += 1
        self.n_vides[o] -= 1
        complet = actif & (self.n_vides == 0)
        succes = complet & grille_solution_valide(self.grille, self.depart)         # R3
        contradiction = actif & ~succes & (contradiction_locale(self.grille) | complet)  # R2 (+ complet invalide)
        limite = actif & ~succes & ~contradiction & (self.n_coups >= self.n_coups_max)  # R5
        self.raison = torch.where(succes, SUCCES, torch.where(contradiction, CONTRADICTION,
                                  torch.where(limite, LIMITE, self.raison)))
        return self.grille.clone(), self.termine.clone()


def bilan_evaluateur(env: SudokuEnvSansOracle, solutions) -> dict:
    """Bilan APRÈS la partie, pour l'évaluateur seul (jamais fourni à l'agent). Dictionnaire de tableaux (B,).

    succes, contradiction, limite : issus de la raison de fin (indépendants de la solution).
    Les mesures suivantes comparent chaque chiffre à la solution stockée : elles supposent une solution
    UNIQUE (sinon un autre chiffre pourrait être correct) et ne sont alors qu'indicatives :
    cases_correctes, cases_fausses, part_travail (correctes / vides au départ), premiere_erreur (rang
    à partir de 1 de la première action fausse, nan si aucune), latence (actions entre la première
    erreur et la fin, nan s'il n'y a pas d'erreur)."""
    sol = torch.as_tensor(np.asarray(solutions), device=env.appareil).long().reshape(env.B, 81)
    h = env.historique
    jouee = h >= 0
    cases = (h // 9).clamp(min=0)
    chiffres = h % 9 + 1
    correcte = jouee & (sol.gather(1, cases) == chiffres)
    fausse = jouee & ~correcte
    a_erreur = fausse.any(dim=1)
    premiere = torch.where(a_erreur, fausse.float().argmax(dim=1).float() + 1, torch.full((env.B,), float("nan"), device=env.appareil))
    vides = (env.depart == 0).sum(dim=(1, 2)).float()
    sortie = {"succes": env.raison == SUCCES, "contradiction": env.raison == CONTRADICTION,
              "limite": env.raison == LIMITE, "actions": env.n_coups.float(),
              "cases_correctes": correcte.sum(dim=1).float(), "cases_fausses": fausse.sum(dim=1).float(),
              "part_travail": correcte.sum(dim=1).float() / vides,
              "premiere_erreur": premiere, "latence": env.n_coups.float() - premiere}
    return {k: v.cpu().numpy() for k, v in sortie.items()}
