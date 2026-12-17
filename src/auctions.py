"""Enchères au 1er prix et au 2e prix (VCG) pour l'attribution des places.

Un conducteur i soumet une offre b[i, s] pour chaque place s.
  - 2e prix (VCG) : attribution qui maximise la somme des offres ;
                    chaque gagnant paie le tort qu'il cause aux autres.
  - 1er prix      : même attribution, mais chaque gagnant paie SON offre.
Offre sincère : b[i, s] = v_i - alpha * d_is  (= sc.gain).
"""
import numpy as np

from scenario import make_scenario
from centralized import hungarian_min
from metrics import utilities, total_utility, revenue, jain_index


# ---------- briques de base ----------
def allocate(B, mask=None):
    """Attribution qui maximise la somme des offres B (matrice N x M)."""
    N, M = B.shape
    if mask is None:
        mask = np.ones(N, bool)
    idx = np.where(mask)[0]
    g = B[idx]
    assign = -np.ones(N, dtype=int)
    if len(idx) >= M:
        for s, k in enumerate(hungarian_min(-g.T)):
            assign[idx[k]] = s
    else:
        for k, s in enumerate(hungarian_min(-g)):
            assign[idx[k]] = s
    total = float(sum(B[i, s] for i, s in enumerate(assign) if s >= 0))
    return assign, total


def second_price(B):
    """Enchère VCG sur les offres B. Retourne (assign, prices)."""
    assign, W = allocate(B)
    prices = np.zeros(B.shape[0])
    for i, s in enumerate(assign):
        if s < 0:
            continue
        mask = np.ones(B.shape[0], bool)
        mask[i] = False
        _, w_without_i = allocate(B, mask)
        prices[i] = w_without_i - (W - B[i, s])
    return assign, prices


def first_price(B):
    """Enchère au 1er prix : le gagnant paie son offre."""
    assign, _ = allocate(B)
    prices = np.zeros(B.shape[0])
    for i, s in enumerate(assign):
        if s >= 0:
            prices[i] = B[i, s]
    return assign, prices


# ---------- comportement des conducteurs ----------
def truthful_bids(sc):
    return sc.gain.copy()


def shaded_bids(sc, low=0.6, high=0.95, rng=None):
    """Offres 'baissées' pour le 1er prix : b = k_i * valeur, k_i dans [low, high].
    Chaque conducteur a son propre coefficient (modèle simplifié ; le vrai
    comportement stratégique sera étudié avec l'équilibre de Nash)."""
    rng = rng or np.random.default_rng()
    k = rng.uniform(low, high, sc.N)
    return sc.gain * k[:, None]


# ---------- évaluation d'un résultat ----------
def evaluate(sc, assign, prices):
    """Métriques à partir des VRAIES valeurs des conducteurs."""
    u = utilities(sc, assign, prices)
    return {
        "welfare": total_utility(sc, assign),
        "revenue": revenue(prices),
        "jain": jain_index(u),
        "served": int((assign >= 0).sum()),
    }


# ---------- test de sincérité ----------
def deviation_utility(sc, i, factor, mechanism):
    """Utilité réelle du conducteur i s'il multiplie ses offres par `factor`,
    alors que tous les autres restent sincères."""
    B = truthful_bids(sc)
    B[i] *= factor
    assign, prices = mechanism(B)
    return utilities(sc, assign, prices)[i]


def truthfulness_check(sc, mechanism, factors):
    """Pour chaque conducteur : le meilleur facteur est-il 1 (dire la vérité) ?
    Retourne le nombre de conducteurs qui gagneraient à mentir."""
    liars = 0
    for i in range(sc.N):
        honest = deviation_utility(sc, i, 1.0, mechanism)
        best = max(deviation_utility(sc, i, f, mechanism) for f in factors)
        if best > honest + 1e-9:
            liars += 1
    return liars


if __name__ == "__main__":
    # --- 1) un exemple détaillé ---
    sc = make_scenario(N=20, M=8, alpha=0.5, seed=42)
    rng = np.random.default_rng(1)
    opt, _ = allocate(truthful_bids(sc))
    w_opt = total_utility(sc, opt)

    a2, p2 = second_price(truthful_bids(sc))
    a1, p1 = first_price(shaded_bids(sc, rng=rng))
    print("=== Un scénario (N=20, M=8) ===")
    print(f"Optimum du bien-être : {w_opt:.2f}")
    for nom, (a, p) in {"2e prix (sincère)": (a2, p2), "1er prix (offres baissées)": (a1, p1)}.items():
        e = evaluate(sc, a, p)
        print(f"{nom:28s} bien-être {e['welfare']:7.2f}  revenus {e['revenue']:7.2f}  Jain {e['jain']:.3f}")

    # --- 2) moyenne sur 100 scénarios ---
    res = {"2e prix": [], "1er prix": []}
    for seed in range(100):
        sc = make_scenario(20, 8, 0.5, seed)
        r = np.random.default_rng(seed)
        w_opt = total_utility(sc, allocate(truthful_bids(sc))[0])
        for nom, (a, p) in {"2e prix": second_price(truthful_bids(sc)),
                            "1er prix": first_price(shaded_bids(sc, rng=r))}.items():
            e = evaluate(sc, a, p)
            res[nom].append((e["welfare"] / w_opt, e["revenue"], e["jain"]))
    print("\n=== Moyenne sur 100 scénarios ===")
    print(f"{'':10s} {'efficacité':>11s} {'revenus':>9s} {'Jain':>7s}")
    for nom, v in res.items():
        m = np.mean(v, axis=0)
        print(f"{nom:10s} {m[0]*100:10.1f}% {m[1]:9.2f} {m[2]:7.3f}")

    # --- 3) sincérité ---
    factors = np.linspace(0.3, 1.5, 25)
    sc = make_scenario(20, 8, 0.5, 42)
    print("\n=== Sincérité : conducteurs (sur 20) qui gagnent à mentir ===")
    print("2e prix :", truthfulness_check(sc, second_price, factors))
    print("1er prix:", truthfulness_check(sc, first_price, factors))
