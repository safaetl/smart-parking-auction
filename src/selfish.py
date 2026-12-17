"""Scénario 1 : agents égoïstes sans coordination.

Chaque conducteur vise la place qui lui donne la plus grande utilité
(v_i - alpha*d_is), sans tenir compte des autres. Si plusieurs conducteurs
visent la même place, un seul l'obtient (tirage au hasard). Les perdants
repartent sans place. Un tarif fixe `tariff` est payé par le gagnant.

Pour éviter le bruit du hasard, on calcule les résultats en ESPÉRANCE :
si n conducteurs visent la place s, chacun l'obtient avec probabilité 1/n.
"""
import numpy as np


def selfish_choice(sc, tariff=0.0):
    """Chaque conducteur vise sa meilleure place (ou aucune si elle ne vaut pas le tarif)."""
    choice = np.argmax(sc.gain, axis=1)
    best = sc.gain[np.arange(sc.N), choice]
    choice[best - tariff <= 0] = -1
    return choice


def expected_outcome(sc, choice, tariff=0.0):
    """Résultats en espérance pour un profil de choix (choice[i] = place visée ou -1).

    Retourne : bien-être espéré, revenus espérés, utilités espérées (tableau N).
    """
    n = np.bincount(choice[choice >= 0], minlength=sc.M)   # nb de candidats par place
    welfare = 0.0
    exp_u = np.zeros(sc.N)
    for i, s in enumerate(choice):
        if s >= 0:
            p_win = 1.0 / n[s]
            welfare += p_win * sc.gain[i, s]
            exp_u[i] = p_win * (sc.gain[i, s] - tariff)
    revenue = tariff * float((n > 0).sum())   # une place occupée = un tarif payé
    return welfare, revenue, exp_u
