"""Génération d'un scénario de parking : N conducteurs, M places (M < N)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Scenario:
    N: int               # nombre de conducteurs
    M: int               # nombre de places
    alpha: float         # poids de la distance de marche
    v: np.ndarray        # v[i]   : valeur du stationnement pour le conducteur i
    d: np.ndarray        # d[i,s] : distance de marche conducteur i -> place s

    @property
    def gain(self) -> np.ndarray:
        """Utilité avant paiement : v_i - alpha * d_is (matrice N x M)."""
        return self.v[:, None] - self.alpha * self.d


def make_scenario(N=20, M=8, alpha=0.5, seed=None) -> Scenario:
    assert M < N, "Le sujet impose M < N"
    rng = np.random.default_rng(seed)
    v = rng.uniform(5, 20, N)
    d = rng.uniform(0, 10, (N, M))
    return Scenario(N, M, alpha, v, d)
