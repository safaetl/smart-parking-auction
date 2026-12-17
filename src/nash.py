"""Scénario 2 : équilibre de Nash (meilleure réponse itérée) et prix de l'anarchie.

Jeu : chaque conducteur choisit UNE place à viser (ou aucune). S'ils sont n à
viser la même place, chacun l'obtient avec probabilité 1/n. Gain espéré de i
s'il vise s alors que n_s autres la visent :   (g_is - tariff) / (1 + n_s).
C'est un jeu de congestion (cf. Monderer & Shapley, 1996) : la dynamique de
meilleure réponse s'arrête en général sur un équilibre de Nash en stratégies
pures. On le vérifie expérimentalement (indicateur `converged`).
"""
import numpy as np

from scenario import make_scenario
from selfish import selfish_choice, expected_outcome
from centralized import optimal_assignment
from metrics import jain_index, price_of_anarchy


def best_response(sc, choice, i, tariff):
    """Meilleure place pour i, sachant les choix des autres. Retourne (place, gain espéré)."""
    others = choice.copy()
    others[i] = -1
    n_other = np.bincount(others[others >= 0], minlength=sc.M)
    payoff = (sc.gain[i] - tariff) / (1.0 + n_other)
    s = int(np.argmax(payoff))
    if payoff[s] <= 0:
        return -1, 0.0
    return s, float(payoff[s])


def current_payoff(sc, choice, i, tariff):
    s = choice[i]
    if s < 0:
        return 0.0
    n_other = int((choice == s).sum()) - 1
    return (sc.gain[i, s] - tariff) / (1.0 + n_other)


def nash_equilibrium(sc, tariff=0.0, rng=None, max_rounds=1000):
    """Meilleure réponse itérée, en partant du profil égoïste.
    Retourne (choix, nb de tours, convergé ?)."""
    rng = rng or np.random.default_rng()
    choice = selfish_choice(sc, tariff)
    for rnd in range(1, max_rounds + 1):
        changed = False
        for i in rng.permutation(sc.N):
            s, p = best_response(sc, choice, i, tariff)
            if p > current_payoff(sc, choice, i, tariff) + 1e-12:   # amélioration stricte
                choice[i] = s
                changed = True
        if not changed:
            return choice, rnd, True
    return choice, max_rounds, False


def compare(N, M, alpha=0.5, tariff=2.0, runs=100):
    """Moyenne sur `runs` scénarios : égoïste, Nash, optimum."""
    out = {k: [] for k in ("w_selfish", "w_nash", "w_opt", "j_selfish", "j_nash", "rounds", "ok")}
    for seed in range(runs):
        sc = make_scenario(N, M, alpha, seed)
        rng = np.random.default_rng(seed)
        _, w_opt = optimal_assignment(sc)
        c_self = selfish_choice(sc, tariff)
        w_s, _, u_s = expected_outcome(sc, c_self, tariff)
        c_nash, rounds, ok = nash_equilibrium(sc, tariff, rng)
        w_n, _, u_n = expected_outcome(sc, c_nash, tariff)
        out["w_selfish"].append(w_s); out["w_nash"].append(w_n); out["w_opt"].append(w_opt)
        out["j_selfish"].append(jain_index(u_s)); out["j_nash"].append(jain_index(u_n))
        out["rounds"].append(rounds); out["ok"].append(ok)
    return {k: float(np.mean(v)) for k, v in out.items()}


if __name__ == "__main__":
    r = compare(N=20, M=8)
    print("=== N=20, M=8, tarif=2, moyenne sur 100 scénarios ===")
    print(f"{'Scénario':22s} {'bien-être':>10s} {'% optimum':>10s} {'Jain':>7s}")
    print(f"{'1. Égoïstes':22s} {r['w_selfish']:10.2f} {100*r['w_selfish']/r['w_opt']:9.1f}% {r['j_selfish']:7.3f}")
    print(f"{'2. Nash':22s} {r['w_nash']:10.2f} {100*r['w_nash']/r['w_opt']:9.1f}% {r['j_nash']:7.3f}")
    print(f"{'4. Optimum centralisé':22s} {r['w_opt']:10.2f} {100.0:9.1f}%")
    print(f"\nPrix de l'anarchie (optimum / Nash) : {price_of_anarchy(r['w_opt'], r['w_nash']):.3f}")
    print(f"Tours de meilleure réponse : {r['rounds']:.1f} en moyenne ; "
          f"convergence dans {100*r['ok']:.0f} % des cas")

    print("\n=== Prix de l'anarchie selon le nombre de conducteurs (M=8) ===")
    print(f"{'N':>4s} {'PoA':>7s} {'tours':>7s}")
    for N in (10, 12, 16, 20, 30, 50, 80):
        r = compare(N, 8, runs=50)
        print(f"{N:4d} {price_of_anarchy(r['w_opt'], r['w_nash']):7.3f} {r['rounds']:7.1f}")
