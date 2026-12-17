"""Scénario 4 : optimum centralisé (algorithme hongrois) + prix VCG (2e prix).

Version sans scipy : l'algorithme hongrois est écrit en Python pur
(utile quand Windows bloque les DLL de scipy).
"""
import numpy as np

from scenario import make_scenario
from metrics import utilities, jain_index, revenue


def hungarian_min(cost):
    """Algorithme hongrois (minimisation). cost : matrice n x m avec n <= m.
    Retourne, pour chaque ligne, la colonne choisie."""
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    assert n <= m
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_to_col = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col


def optimal_assignment(sc, mask=None):
    """Meilleure attribution possible. `mask` permet d'exclure des conducteurs."""
    if mask is None:
        mask = np.ones(sc.N, bool)
    idx = np.where(mask)[0]
    g = sc.gain[idx]                       # k conducteurs x M places
    assign = -np.ones(sc.N, dtype=int)
    if len(idx) >= sc.M:                   # plus de conducteurs que de places
        spot_to_driver = hungarian_min(-g.T)
        for s, k in enumerate(spot_to_driver):
            assign[idx[k]] = s
    else:                                  # plus de places que de conducteurs
        driver_to_spot = hungarian_min(-g)
        for k, s in enumerate(driver_to_spot):
            assign[idx[k]] = s
    total = float(sum(sc.gain[i, s] for i, s in enumerate(assign) if s >= 0))
    return assign, total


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
