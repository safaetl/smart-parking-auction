"""Scénario 3 : enchère distribuée de Bertsekas (algorithme "auction").

Principe (un TOUR = une étape de l'enchère) :
  1. Chaque conducteur sans place regarde les prix actuels des places et vise la
     place qui lui donne le plus grand gain net  (v_i - alpha*d_is - prix_s).
  2. Il propose un prix un peu plus élevé : il monte le prix de (meilleur gain
     net - deuxième meilleur gain net + eps).  Si même la meilleure place a un
     gain net <= 0, il abandonne.
  3. Chaque place (SpotAgent) garde l'offre la plus haute, met son prix à jour
     et chasse l'ancien occupant, qui devra enchérir de nouveau.
  On répète jusqu'à ce que plus personne n'ait d'offre à faire.

Il n'y a pas de commissaire-priseur central : chaque conducteur ne connaît que
SA valeur et les PRIX publiés par les places (ce qui passera par MQTT).
Le résultat est à moins de M*eps de l'optimum.
"""
import numpy as np

from scenario import make_scenario
from centralized import optimal_assignment
from metrics import utilities, total_utility, revenue, jain_index


class AuctionState:
    """État de l'enchère : prix des places, occupant de chaque place, etc."""
    def __init__(self, sc):
        self.prices = np.zeros(sc.M)
        self.owner = -np.ones(sc.M, dtype=int)      # owner[s] = conducteur ou -1
        self.active = np.ones(sc.N, dtype=bool)     # connecté ?
        self.out = np.zeros(sc.N, dtype=bool)       # a abandonné ?

    def assign(self, N):
        a = -np.ones(N, dtype=int)
        for s, i in enumerate(self.owner):
            if i >= 0:
                a[i] = s
        return a


def run_auction(sc, st, eps=0.05, max_rounds=100000):
    """Fait tourner l'enchère jusqu'à stabilité. Retourne le nombre de tours."""
    g = sc.gain
    rounds = 0
    while rounds < max_rounds:
        has_spot = np.zeros(sc.N, dtype=bool)
        has_spot[st.owner[st.owner >= 0]] = True
        bidders = np.where(st.active & ~has_spot & ~st.out)[0]
        if len(bidders) == 0:
            break
        best_bid = {}                                # place -> (prix proposé, conducteur)
        for i in bidders:
            net = g[i] - st.prices                   # gain net de i pour chaque place
            order = np.argsort(-net)
            j = order[0]
            if net[j] <= 0:                          # rien ne vaut le prix : il abandonne
                st.out[i] = True
                continue
            second = max(net[order[1]], 0.0) if sc.M > 1 else 0.0
            bid = st.prices[j] + (net[j] - second) + eps
            if j not in best_bid or bid > best_bid[j][0]:
                best_bid[j] = (bid, i)
        if not best_bid:
            continue
        rounds += 1
        for j, (bid, i) in best_bid.items():         # chaque place retient la meilleure offre
            st.prices[j] = bid
            st.owner[j] = i
    return rounds


def bertsekas(sc, eps=0.05):
    st = AuctionState(sc)
    rounds = run_auction(sc, st, eps)
    return st, rounds


def evaluate_state(sc, st):
    assign = st.assign(sc.N)
    prices = np.zeros(sc.N)
    for i, s in enumerate(assign):
        if s >= 0:
            prices[i] = st.prices[s]
    u = utilities(sc, assign, prices)
    return total_utility(sc, assign), revenue(prices), jain_index(u)


# ---------- panne : un gagnant se déconnecte ----------
def disconnect_winner(sc, st, eps=0.05, strategy="warm", rng=None):
    """Un conducteur qui a gagné une place se déconnecte. Deux façons de repartir :
       'warm' : la place libérée repasse à prix 0 et les conducteurs sans place
                reviennent enchérir ; les autres prix sont conservés ;
       'cold' : tout est remis à zéro et l'enchère recommence.
    Retourne (tours supplémentaires, bien-être obtenu, bien-être optimal sans ce conducteur)."""
    rng = rng or np.random.default_rng()
    winners = st.owner[st.owner >= 0]
    w = int(rng.choice(winners))
    s = int(np.where(st.owner == w)[0][0])
    st.active[w] = False
    st.owner[s] = -1
    st.out[:] = False                                # les conducteurs sans place reviennent
    if strategy == "warm":
        st.prices[s] = 0.0
    else:
        st.prices[:] = 0.0
        st.owner[:] = -1
    extra = run_auction(sc, st, eps)
    mask = np.ones(sc.N, bool)
    mask[w] = False
    _, w_opt = optimal_assignment(sc, mask)
    w_new = total_utility(sc, st.assign(sc.N))
    return extra, w_new, w_opt


if __name__ == "__main__":
    eps = 0.05
    # --- 1) un scénario, comparé à l'optimum ---
    sc = make_scenario(20, 8, 0.5, seed=42)
    st, rounds = bertsekas(sc, eps)
    w, rev, j = evaluate_state(sc, st)
    _, w_opt = optimal_assignment(sc)
    print(f"=== Un scénario (N=20, M=8, eps={eps}) ===")
    print(f"Tours jusqu'à convergence : {rounds}")
    print(f"Bien-être consensus : {w:.2f}   optimum : {w_opt:.2f}   (écart {w_opt - w:.3f}, borne M*eps = {sc.M*eps:.2f})")
    print(f"Revenus : {rev:.2f}   Jain : {j:.3f}")

    # --- 2) moyenne sur 100 scénarios ---
    res = []
    for seed in range(100):
        sc = make_scenario(20, 8, 0.5, seed)
        st, rounds = bertsekas(sc, eps)
        w, rev, j = evaluate_state(sc, st)
        _, w_opt = optimal_assignment(sc)
        res.append((w / w_opt, rev, j, rounds))
    m = np.mean(res, axis=0)
    print("\n=== Moyenne sur 100 scénarios (N=20, M=8) ===")
    print(f"Efficacité : {100*m[0]:.2f} % de l'optimum | revenus {m[1]:.2f} | Jain {m[2]:.3f} | tours {m[3]:.1f}")

    # --- 3) tours selon N ---
    print("\n=== Tours de convergence selon N (M=8) ===")
    print(f"{'N':>4s} {'tours':>8s} {'efficacité':>11s}")
    for N in (10, 20, 30, 50, 80, 120):
        r = []
        for seed in range(30):
            sc = make_scenario(N, 8, 0.5, seed)
            st, rounds = bertsekas(sc, eps)
            w, _, _ = evaluate_state(sc, st)
            r.append((rounds, w / optimal_assignment(sc)[1]))
        mm = np.mean(r, axis=0)
        print(f"{N:4d} {mm[0]:8.1f} {100*mm[1]:10.2f}%")

    # --- 4) un gagnant se déconnecte ---
    print("\n=== Un gagnant se déconnecte (N=20, M=8, 100 scénarios) ===")
    print(f"{'reprise':8s} {'tours en plus':>14s} {'efficacité après panne':>24s}")
    for strat in ("warm", "cold"):
        r = []
        for seed in range(100):
            sc = make_scenario(20, 8, 0.5, seed)
            st, _ = bertsekas(sc, eps)
            extra, w_new, w_opt = disconnect_winner(sc, st, eps, strat, np.random.default_rng(seed))
            r.append((extra, w_new / w_opt))
        mm = np.mean(r, axis=0)
        print(f"{strat:8s} {mm[0]:14.1f} {100*mm[1]:23.2f}%")
