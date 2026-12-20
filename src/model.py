"""Closed-form model of two readers whose misses are correlated.

A "reader" is a radiologist or an AI system. For each cancer, a reader either
catches it or misses it. m_H and m_A are the two readers' miss rates; rho is the
phi coefficient (Pearson correlation of the 0/1 miss indicators) among cancers.

    P(both miss) = m_H * m_A + rho * s,   s = sqrt(m_H(1-m_H) m_A(1-m_A))
    Gain (either-flags rule) = m_H (1 - m_A) - rho * s
"""
import numpy as np


def sd(p):
    """Standard deviation of a Bernoulli(p) variable."""
    return np.sqrt(p * (1 - p))


def both_miss(m_h, m_a, rho):
    return m_h * m_a + rho * sd(m_h) * sd(m_a)


def rho_from_margins(m_h, m_a, p11):
    """phi coefficient of misses from the two miss rates and the both-miss rate."""
    return (p11 - m_h * m_a) / (sd(m_h) * sd(m_a))


def rho_max(m_h, m_a):
    """Largest phi the margins allow (Frechet bound)."""
    lo, hi = sorted([m_h, m_a])
    return np.sqrt(lo * (1 - hi) / (hi * (1 - lo)))


def gain_either(rho, m_h, m_a):
    """Sensitivity gain over reader H alone when a flag by either reader triggers recall."""
    return m_h * (1 - m_a) - rho * sd(m_h) * sd(m_a)


def sens_arbiter(rho, s_c, m_h, m_a):
    """Pair sensitivity when disagreements go to an arbiter who recalls a share s_c of them."""
    q = both_miss(m_h, m_a, rho)
    return (1 - m_h - m_a + q) + s_c * (m_h + m_a - 2 * q)


def cells_from_margins(m_h, m_a, p11):
    """2x2 cell probabilities in the order
    [both catch, H catches / A misses, H misses / A catches, both miss]."""
    return np.array([1 - m_h - m_a + p11, m_a - p11, m_h - p11, p11])


def phi_from_cells(t):
    """phi of misses from counts or probabilities in the order used by cells_from_margins."""
    a, b, c, d = [float(x) for x in t]
    den = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    return (a * d - b * c) / den if den > 0 else np.nan


def break_even_ai_accuracy(unaided, acc_ai_right, acc_ai_wrong):
    """AI accuracy a at which assisted accuracy a*right + (1-a)*wrong equals unaided accuracy."""
    return (unaided - acc_ai_wrong) / (acc_ai_right - acc_ai_wrong)
