"""Expériences : compare les 4 scénarios et produit tableaux, CSV et figures.

Lancer :  python experiments.py
Sorties dans le dossier  results/  (à la racine du projet).
"""
import csv
from pathlib import Path

import numpy as np

from scenario import make_scenario
from centralized import optimal_assignment, vcg_prices
from selfish import selfish_choice, expected_outcome
from nash import nash_equilibrium, compare
from bertsekas import bertsekas, evaluate_state
from auctions import first_price, second_price, truthful_bids, deviation_utility
from metrics import utilities, jain_index, revenue, price_of_anarchy

N, M, ALPHA, TARIFF, EPS, RUNS = 20, 8, 0.5, 2.0, 0.05, 100
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

NAMES = ["1. Selfish", "2. Nash", "3. Consensus (Bertsekas)", "4. Centralized optimum"]


def run_four_scenarios():
    rows = {n: [] for n in NAMES}          # (welfare, revenue, jain, rounds)
    for seed in range(RUNS):
        sc = make_scenario(N, M, ALPHA, seed)
        rng = np.random.default_rng(seed)
        # 4. optimum + prix VCG
        a, w_opt = optimal_assignment(sc)
        p = vcg_prices(sc, a, w_opt)
        rows[NAMES[3]].append((w_opt, revenue(p), jain_index(utilities(sc, a, p)), 0))
        # 1. égoïstes
        w, r, u = expected_outcome(sc, selfish_choice(sc, TARIFF), TARIFF)
        rows[NAMES[0]].append((w, r, jain_index(u), 0))
        # 2. Nash
        c, rounds, _ = nash_equilibrium(sc, TARIFF, rng)
        w, r, u = expected_outcome(sc, c, TARIFF)
        rows[NAMES[1]].append((w, r, jain_index(u), rounds))
        # 3. consensus
        st, rounds = bertsekas(sc, EPS)
        w, r, j = evaluate_state(sc, st)
        rows[NAMES[2]].append((w, r, j, rounds))
    return {k: np.array(v) for k, v in rows.items()}


def print_and_save_table(res):
    w_opt = res[NAMES[3]][:, 0].mean()
    print(f"=== 4 scénarios, N={N}, M={M}, {RUNS} runs (moyenne ± écart-type) ===")
    print(f"{'Scénario':26s} {'Welfare':>15s} {'% opt.':>7s} {'Revenue':>14s} {'Jain':>12s} {'Rounds':>7s}")
    with open(OUT / "table_scenarios.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scenario", "welfare_mean", "welfare_std", "pct_optimum",
                     "revenue_mean", "revenue_std", "jain_mean", "jain_std", "rounds_mean"])
        for n in NAMES:
            a = res[n]
            m, s = a.mean(0), a.std(0)
            print(f"{n:26s} {m[0]:7.2f}±{s[0]:5.2f} {100*m[0]/w_opt:6.1f}% "
                  f"{m[1]:7.2f}±{s[1]:5.2f} {m[2]:6.3f}±{s[2]:.3f} {m[3]:7.1f}")
            wr.writerow([n, m[0], s[0], 100 * m[0] / w_opt, m[1], s[1], m[2], s[2], m[3]])
    poa = price_of_anarchy(w_opt, res[NAMES[1]][:, 0].mean())
    print(f"\nPrice of anarchy (optimum / Nash) = {poa:.3f}")
    print("Note : revenus = tarif fixe (1, 2), prix d'équilibre (3), prix VCG (4).")


def sweep():
    """PoA et tours de convergence selon N."""
    Ns = [10, 12, 16, 20, 30, 50, 80]
    poa, rounds_nash, rounds_cons = [], [], []
    for n in Ns:
        r = compare(n, M, ALPHA, TARIFF, runs=50)
        poa.append(price_of_anarchy(r["w_opt"], r["w_nash"]))
        rounds_nash.append(r["rounds"])
        rr = []
        for seed in range(30):
            sc = make_scenario(n, M, ALPHA, seed)
            rr.append(bertsekas(sc, EPS)[1])
        rounds_cons.append(np.mean(rr))
    with open(OUT / "table_sweep_N.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["N", "PoA", "nash_rounds", "consensus_rounds"])
        wr.writerows(zip(Ns, poa, rounds_nash, rounds_cons))
    print("\n=== Selon N (M=8) ===")
    print(f"{'N':>4s} {'PoA':>7s} {'Nash rounds':>12s} {'Consensus rounds':>17s}")
    for row in zip(Ns, poa, rounds_nash, rounds_cons):
        print(f"{row[0]:4d} {row[1]:7.3f} {row[2]:12.1f} {row[3]:17.1f}")
    return Ns, poa, rounds_cons


def truthfulness_curves():
    """Utilité d'un conducteur gagnant selon le facteur appliqué à ses offres."""
    sc = make_scenario(N, M, ALPHA, 42)
    i = int(np.where(second_price(truthful_bids(sc))[0] >= 0)[0][0])
    factors = np.linspace(0.3, 1.5, 61)
    u2 = [deviation_utility(sc, i, f, second_price) for f in factors]
    u1 = [deviation_utility(sc, i, f, first_price) for f in factors]
    return factors, np.array(u1), np.array(u2)


def make_figures(res, Ns, poa, rounds_cons):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                      # matplotlib absent ou bloqué
        print(f"\n[!] matplotlib indisponible ({type(e).__name__}) : figures ignorées. "
              f"Les CSV sont dans {OUT}.")
        return
    plt.rcParams.update({"font.size": 9, "figure.figsize": (3.4, 2.5)})   # largeur 1 colonne IEEE

    # Fig 1 : bien-être par scénario
    w_opt = res[NAMES[3]][:, 0].mean()
    labels = ["Selfish", "Nash", "Consensus", "Optimum"]
    vals = [100 * res[n][:, 0].mean() / w_opt for n in NAMES]
    plt.figure()
    plt.bar(labels, vals, color=["#c44", "#e90", "#38a", "#383"])
    plt.ylabel("Welfare (% of optimum)")
    plt.ylim(0, 110)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUT / "fig1_welfare.pdf"); plt.savefig(OUT / "fig1_welfare.png", dpi=200); plt.close()

    # Fig 2 : prix de l'anarchie selon N
    plt.figure()
    plt.plot(Ns, poa, "o-")
    plt.axhline(1, color="gray", ls="--", lw=0.8)
    plt.xlabel("Number of drivers N (M = 8 spots)")
    plt.ylabel("Price of anarchy")
    plt.tight_layout()
    plt.savefig(OUT / "fig2_poa.pdf"); plt.savefig(OUT / "fig2_poa.png", dpi=200); plt.close()

    # Fig 3 : tours de convergence du consensus
    plt.figure()
    plt.plot(Ns, rounds_cons, "s-", color="#38a")
    plt.xlabel("Number of drivers N (M = 8 spots)")
    plt.ylabel("Rounds to converge")
    plt.tight_layout()
    plt.savefig(OUT / "fig3_rounds.pdf"); plt.savefig(OUT / "fig3_rounds.png", dpi=200); plt.close()

    # Fig 4 : sincérité 1er / 2e prix
    f, u1, u2 = truthfulness_curves()
    plt.figure()
    plt.plot(f, u2, label="Second price")
    plt.plot(f, u1, "--", label="First price")
    plt.axvline(1, color="gray", ls=":", lw=0.8)
    plt.xlabel("Bid factor (1 = truthful)")
    plt.ylabel("Driver utility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig4_truthfulness.pdf"); plt.savefig(OUT / "fig4_truthfulness.png", dpi=200); plt.close()
    print(f"\nFigures enregistrées dans {OUT}")


if __name__ == "__main__":
    res = run_four_scenarios()
    print_and_save_table(res)
    Ns, poa, rounds_cons = sweep()
    make_figures(res, Ns, poa, rounds_cons)
