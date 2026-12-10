"""Métriques du projet.

Une attribution est un tableau `assign` de taille N :
assign[i] = numéro de la place obtenue par le conducteur i, ou -1 s'il n'a rien.
`prices[i]` = prix payé par le conducteur i (0 s'il n'a rien).
"""
import numpy as np


def utilities(sc, assign, prices):
    """U_i = v_i - p_i - alpha * d_is pour les servis, 0 pour les autres."""
    u = np.zeros(sc.N)
    for i, s in enumerate(assign):
        if s >= 0:
            u[i] = sc.v[i] - prices[i] - sc.alpha * sc.d[i, s]
    return u


def total_utility(sc, assign):
    """Bien-être social : somme des (v_i - alpha*d_is). Les prix sont un simple
    transfert vers la ville, ils s'annulent dans le bien-être total."""
    return float(sum(sc.gain[i, s] for i, s in enumerate(assign) if s >= 0))


def welfare_v(sc, assign):
    """Définition du sujet : somme des v_i des véhicules servis."""
    return float(sum(sc.v[i] for i, s in enumerate(assign) if s >= 0))


def revenue(prices):
    return float(np.sum(prices))


def jain_index(x):
    """Indice de Jain : (somme x)^2 / (N * somme x^2), entre 1/N et 1."""
    x = np.asarray(x, dtype=float)
    if np.sum(x ** 2) == 0:
        return 1.0
    return float(np.sum(x) ** 2 / (len(x) * np.sum(x ** 2)))


def price_of_anarchy(optimal_total, nash_total):
    """PoA = optimum social / résultat à l'équilibre de Nash (>= 1)."""
    return optimal_total / nash_total
