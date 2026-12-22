"""Rebuild radiologist-vs-AI miss correlations from published totals, pool them,
and compute the headline numbers on the poster.

Usage:
    python src/published_reconstruction.py            # prints a summary, writes results/published_results.json

Inputs are published summary numbers only (typed below, with sources), so no data download is needed.
Needs: numpy, scipy.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm, t as tdist

sys.path.insert(0, os.path.dirname(__file__))
from model import (break_even_ai_accuracy, cells_from_margins, gain_either, phi_from_cells,  # noqa: E402
                   rho_from_margins, sens_arbiter)

B = 20000
rng = np.random.default_rng(20261216)

# ---------------------------------------------------------------- published inputs
# Salim et al., JAMA Oncol 2020;6:1581 (739 cancers). Radiologist 1, AI-1, either flags.
SALIM = dict(n=739, sens_r=0.774, sens_a=0.819, sens_either=0.886)
SALIM_TWO_RADIOLOGISTS = dict(sens_r1=0.774, sens_r2=0.801, sens_either=0.866)
# Kwon et al., Breast Cancer Res 2024;26:68 (143 cancers): counts in cell order
# [both catch, radiologist only, AI only, both miss].
KWON_COUNTS = np.array([79, 21, 17, 26])
# Kuhl et al., Eur Radiol 2024;34:3935 (2,033 cancers): radiologist 1,291 detected, AI 1,273,
# disagreement on 23% (rounded) of cancers.
KUHL = dict(n=2033, det_r=1291, det_a=1273, disagree=0.23)
# Lehman et al., Radiology 2017;283:49: 5.1 detected + 0.8 missed cancers per 1,000 screens.
PREVALENCE = (5.1 + 0.8) / 1000
# Dratsch et al., Radiology 2023;307:e222176: very experienced readers' accuracy
# with a correct vs an incorrect AI suggestion.
DRATSCH_VERY = dict(right=0.823, wrong=0.455)


def boot_phi(cells_p, n, b=B):
    draws = rng.multinomial(n, cells_p, size=b)
    return np.array([phi_from_cells(x) for x in draws])


def kuhl_cells(disagree):
    n = KUHL["n"]
    disc = disagree * n
    r_only = (disc + (KUHL["det_r"] - KUHL["det_a"])) / 2
    a_only = disc - r_only
    both = KUHL["det_r"] - r_only
    neither = n - both - r_only - a_only
    return np.array([both, r_only, a_only, neither])


def tetrachoric(cells_p):
    a, b, c, d = cells_p
    n = a + b + c + d
    m_h, m_a, p11 = (c + d) / n, (b + d) / n, d / n
    z1, z2 = norm.ppf(m_h), norm.ppf(m_a)
    f = lambda r: multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([z1, z2]) - p11
    return brentq(f, -0.99, 0.999)


def pool(y, se, method="DL", hk=False):
    """Random-effects pooling. method: 'DL' (DerSimonian-Laird) or 'REML'. hk: Hartung-Knapp interval."""
    y, v = np.asarray(y), np.asarray(se) ** 2
    w = 1 / v
    mu_fe = np.sum(w * y) / w.sum()
    q = np.sum(w * (y - mu_fe) ** 2)
    k = len(y)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    if method == "REML":
        for _ in range(200):
            ws = 1 / (v + tau2)
            mu = np.sum(ws * y) / ws.sum()
            new = max(0.0, np.sum(ws ** 2 * ((y - mu) ** 2 - v)) / np.sum(ws ** 2) + 1 / ws.sum())
            if abs(new - tau2) < 1e-12:
                break
            tau2 = new
    ws = 1 / (v + tau2)
    mu = np.sum(ws * y) / ws.sum()
    if hk:
        se_mu = np.sqrt(np.sum(ws * (y - mu) ** 2) / ((k - 1) * ws.sum()))
        crit = tdist.ppf(0.975, k - 1)
    else:
        se_mu = np.sqrt(1 / ws.sum())
        crit = norm.ppf(0.975)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return dict(rho=mu, lo=mu - crit * se_mu, hi=mu + crit * se_mu, tau2=tau2, Q=q, I2=i2)


def main():
    out = {}
    # ---- per-study tables
    m_h, m_a = 1 - SALIM["sens_r"], 1 - SALIM["sens_a"]
    p11 = 1 - SALIM["sens_either"]
    salim_p = cells_from_margins(m_h, m_a, p11)
    kwon_p = KWON_COUNTS / KWON_COUNTS.sum()
    kuhl_c = kuhl_cells(KUHL["disagree"])
    kuhl_p = kuhl_c / kuhl_c.sum()
    studies = []
    for name, p, n in [("Salim 2020, Sweden", salim_p, SALIM["n"]),
                       ("Kwon 2024, Korea", kwon_p, int(KWON_COUNTS.sum())),
                       ("Kuhl 2024, Denmark", kuhl_p, KUHL["n"])]:
        bs = boot_phi(p, n)
        se = np.nanstd(bs)
        if name.startswith("Kuhl"):
            lo_r, hi_r = phi_from_cells(kuhl_cells(0.225)), phi_from_cells(kuhl_cells(0.235))
            se = np.sqrt(se ** 2 + ((hi_r - lo_r) / np.sqrt(12)) ** 2)  # add rounding of 23%
        bt = []
        for x in rng.multinomial(n, p, size=2000):
            try:
                bt.append(tetrachoric(x / n))
            except ValueError:
                pass
        studies.append(dict(name=name, n=n, cells=p.round(4).tolist(),
                            sens_radiologist=round(1 - p[2] - p[3], 3), sens_ai=round(1 - p[1] - p[3], 3),
                            phi=phi_from_cells(p), phi_ci=np.nanpercentile(bs, [2.5, 97.5]).tolist(), phi_se=se,
                            tetrachoric=tetrachoric(p), tet_se=float(np.std(bt))))
    out["studies"] = studies
    out["kuhl_rounding_range"] = [phi_from_cells(kuhl_cells(d)) for d in (0.225, 0.235)]

    # ---- pooling
    y = [s["phi"] for s in studies]
    se = [s["phi_se"] for s in studies]
    yt = [s["tetrachoric"] for s in studies]
    set_ = [s["tet_se"] for s in studies]
    out["pooled"] = {f"phi {m}{' + HK' if hk else ''}": pool(y, se, m, hk) for m in ("DL", "REML") for hk in (False, True)}
    out["pooled"].update({f"tetrachoric {m}{' + HK' if hk else ''}": pool(yt, set_, m, hk)
                          for m in ("DL", "REML") for hk in (False, True)})

    # ---- two radiologists (Salim)
    r1, r2 = 1 - SALIM_TWO_RADIOLOGISTS["sens_r1"], 1 - SALIM_TWO_RADIOLOGISTS["sens_r2"]
    q = 1 - SALIM_TWO_RADIOLOGISTS["sens_either"]
    rr_p = cells_from_margins(r1, r2, q)
    bs = boot_phi(rr_p, SALIM["n"])
    out["two_radiologists"] = dict(phi=rho_from_margins(r1, r2, q), ci=np.nanpercentile(bs, [2.5, 97.5]).tolist(),
                                   tetrachoric=tetrachoric(rr_p))
    g2_ind, g2_obs = gain_either(0, r1, r2), gain_either(rho_from_margins(r1, r2, q), r1, r2)
    out["two_radiologists"].update(gain_independent=g2_ind, gain_observed=g2_obs, share_of_gain_lost=1 - g2_obs / g2_ind)

    # ---- headline numbers (Salim)
    rho = rho_from_margins(m_h, m_a, p11)
    g_ind, g_obs = gain_either(0, m_h, m_a), gain_either(rho, m_h, m_a)
    out["salim"] = dict(rho=rho, both_miss_observed=p11, both_miss_independent=m_h * m_a,
                        sens_if_independent=1 - m_h * m_a, gain_independent=g_ind, gain_observed=g_obs,
                        share_of_gain_lost=1 - g_obs / g_ind,
                        extra_per_1000_independent=1000 * PREVALENCE * g_ind,
                        extra_per_1000_observed=1000 * PREVALENCE * g_obs,
                        arbiter95_gain_independent=sens_arbiter(0, 0.95, m_h, m_a) - SALIM["sens_r"],
                        arbiter95_gain_observed=sens_arbiter(rho, 0.95, m_h, m_a) - SALIM["sens_r"])
    out["break_even_very_experienced_80pct"] = break_even_ai_accuracy(0.80, DRATSCH_VERY["right"], DRATSCH_VERY["wrong"])

    # ---- Code check: simulate two correlated "suspicion scores" case by case, threshold them, and
    # compare the simulated gain with the formula. The scores never use the phi formula. The formula is
    # an algebraic identity, so this tests the code; it is not evidence about real readers.
    mc = []
    n_sim = 2_000_000
    for r_lat in (0.0, 0.3, 0.7, 0.9):
        z_h = rng.standard_normal(n_sim)
        z_a = r_lat * z_h + np.sqrt(1 - r_lat ** 2) * rng.standard_normal(n_sim)
        miss_h, miss_a = z_h < norm.ppf(m_h), z_a < norm.ppf(m_a)
        q_th = multivariate_normal([0, 0], [[1, r_lat], [r_lat, 1]]).cdf([norm.ppf(m_h), norm.ppf(m_a)])
        phi_th = rho_from_margins(m_h, m_a, q_th)
        mc.append(dict(latent_r=r_lat, phi=phi_th, simulated_gain=float((miss_h & ~miss_a).mean()),
                       formula_gain=gain_either(phi_th, m_h, m_a)))
    out["monte_carlo"] = mc

    os.makedirs("results", exist_ok=True)
    with open("results/published_results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    print("Per-study miss correlation (phi):")
    for s in studies:
        print(f"  {s['name']:20s} n={s['n']:5d}  phi={s['phi']:.3f}  95% CI {s['phi_ci'][0]:.2f}-{s['phi_ci'][1]:.2f}"
              f"  tetrachoric={s['tetrachoric']:.2f}")
    print("Pooled:")
    for k, v in out["pooled"].items():
        print(f"  {k:24s} {v['rho']:.3f}  ({v['lo']:.3f}-{v['hi']:.3f})  I2={v['I2']:.0%}")
    t = out["two_radiologists"]
    print(f"Two radiologists (Salim): phi={t['phi']:.3f} ({t['ci'][0]:.2f}-{t['ci'][1]:.2f}), tetrachoric={t['tetrachoric']:.2f}")
    print(f"  second radiologist: gain {t['gain_independent']*100:.1f} vs {t['gain_observed']*100:.1f} points; "
          f"{t['share_of_gain_lost']:.0%} of predicted gain lost")
    s = out["salim"]
    print(f"Salim: independence predicts {s['sens_if_independent']:.1%}; gain {s['gain_independent']*100:.1f} vs "
          f"{s['gain_observed']*100:.1f} points; {s['share_of_gain_lost']:.0%} of predicted gain lost")
    print(f"Per 1,000 US screens: {s['extra_per_1000_independent']:.2f} vs {s['extra_per_1000_observed']:.2f}")
    print(f"95% arbiter gain: {s['arbiter95_gain_independent']*100:.1f} vs {s['arbiter95_gain_observed']*100:.1f} points")
    print(f"Break-even AI accuracy (very experienced reader, 80% alone): {out['break_even_very_experienced_80pct']:.4f}")
    for m in mc:
        print(f"Code check, latent r={m['latent_r']:.1f} (phi={m['phi']:.2f}): simulated gain {m['simulated_gain']:.4f}, formula {m['formula_gain']:.4f}")


if __name__ == "__main__":
    main()
