"""Scénario 4 : optimum centralisé (algorithme hongrois) + prix VCG (2e prix)."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from scenario import make_scenario
from metrics import utilities, total_utility, revenue, jain_index


def optimal_assignment(sc, mask=None):
    """Meilleure attribution possible. `mask` permet d'exclure des conducteurs."""
    if mask is None:
        mask = np.ones(sc.N, bool)
    idx = np.where(mask)[0]
    rows, cols = linear_sum_assignment(sc.gain[idx], maximize=True)
    assign = -np.ones(sc.N, dtype=int)
    assign[idx[rows]] = cols
    return assign, float(sc.gain[idx[rows], cols].sum())


def vcg_prices(sc, assign, welfare):
    """Prix VCG : chaque gagnant paie ce que sa présence fait perdre aux autres."""
    prices = np.zeros(sc.N)
    for i, s in enumerate(assign):
        if s < 0:
            continue
        mask = np.ones(sc.N, bool)
        mask[i] = False
        _, w_without_i = optimal_assignment(sc, mask)
        others_with_i = welfare - sc.gain[i, s]
        prices[i] = w_without_i - others_with_i
    return prices


if __name__ == "__main__":
    sc = make_scenario(N=20, M=8, alpha=0.5, seed=42)
    assign, W = optimal_assignment(sc)
    prices = vcg_prices(sc, assign, W)
    u = utilities(sc, assign, prices)

    print(f"Bien-être optimal : {W:.2f}")
    print(f"Revenus de la ville (VCG) : {revenue(prices):.2f}")
    print(f"Indice de Jain : {jain_index(u):.3f}\n")
    for i, s in enumerate(assign):
        if s >= 0:
            print(f"Conducteur {i:2d} -> place {s}  "
                  f"valeur {sc.v[i]:5.2f}  prix {prices[i]:5.2f}  utilité {u[i]:5.2f}")
