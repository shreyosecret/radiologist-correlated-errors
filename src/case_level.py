"""Reproduce the case-level miss-correlation results on the poster
"When Two Readers Fail Together" (Figure 5, Real-Data Check).

Usage:
    python src/case_level.py data/CSAW-CC_breast_cancer_screening_data.csv data/praim.csv

Data (download yourself):
  CSAW-CC: https://doi.org/10.5878/45vm-t798  (open CSV, CC BY 4.0)
  PRAIM:   https://doi.org/10.5061/dryad.zs7h44jgn  (Dryad, free login)

Needs: numpy, pandas, scipy.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq

SEED = 1
B = 2000
SALIM_INTERVAL_SHARE = 121 / 739  # interval cancers in Salim et al. 2020


def phi(t):
    """phi of misses from cells [both detect, A detect/B miss, A miss/B detect, both miss]."""
    a, b, c, d = [float(x) for x in t]
    den = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    return (a * d - b * c) / den if den > 0 else np.nan


def tetrachoric(t):
    a, b, c, d = t
    n = sum(t)
    z1, z2 = norm.ppf((c + d) / n), norm.ppf((b + d) / n)
    f = lambda r: multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([z1, z2]) - d / n
    return brentq(f, -0.99, 0.999)


def cells(miss_a, miss_b):
    miss_a, miss_b = np.asarray(miss_a, bool), np.asarray(miss_b, bool)
    return [int((~miss_a & ~miss_b).sum()), int((~miss_a & miss_b).sum()),
            int((miss_a & ~miss_b).sum()), int((miss_a & miss_b).sum())]


def multinomial_ci(t, rng):
    t = np.asarray(t)
    n = t.sum()
    draws = [phi(rng.multinomial(n, t / n)) for _ in range(B)]
    return np.nanpercentile(draws, [2.5, 97.5])


# ---------------- CSAW-CC: two radiologists ----------------
def csaw(path, rng):
    df = pd.read_csv(path)
    ex = (df.groupby(["anon_patientid", "exam_year"])
            .agg(x_case=("x_case", "first"), x_age=("x_age", "first"), timing=("rad_timing", "first"),
                 r1=("rad_r1", "first"), r2=("rad_r2", "first"), dens=("libra_percentdensity", "mean"))
            .reset_index())
    eligible = ex[(ex.x_case == 1) & ex.timing.isin([1, 2])]
    no_read = eligible[eligible.r1.isna() | eligible.r2.isna()]
    can = eligible.dropna(subset=["r1", "r2"])
    can = can.sort_values(["anon_patientid", "timing"]).groupby("anon_patientid").head(1)
    med = can.dens.median()

    def weighted(d, share=SALIM_INTERVAL_SHARE):
        # Re-mix screen-detected and interval cancers at a chosen interval share.
        # CAUTION: almost all joint misses are interval cancers, so this share largely
        # determines phi (see the share curve below). Always report phi_raw beside it.
        ps = np.array(cells(d[d.timing == 1].r1 == 0, d[d.timing == 1].r2 == 0), float)
        pi = np.array(cells(d[d.timing == 2].r1 == 0, d[d.timing == 2].r2 == 0), float)
        return (1 - share) * ps / ps.sum() + share * pi / pi.sum()

    def boot(d):
        out = []
        for _ in range(B):
            bs = d.iloc[rng.integers(0, len(d), len(d))]
            if (bs.timing == 2).sum() and (bs.timing == 1).sum():
                out.append(phi(weighted(bs)))
        return np.nanpercentile(out, [2.5, 97.5])

    rng_raw = np.random.default_rng(SEED + 1)
    rows = []
    for name, d in [("All", can), ("Dense (above median)", can[can.dens > med]), ("Non-dense", can[can.dens <= med])]:
        raw = cells(d.r1 == 0, d.r2 == 0)
        lo, hi = boot(d)
        rlo, rhi = multinomial_ci(raw, rng_raw)
        rows.append(dict(dataset="CSAW-CC", group=name, n=len(d), interval_share=round((d.timing == 2).mean(), 3),
                         both_miss_raw=round(raw[3] / sum(raw), 3), phi_raw=round(phi(raw), 3),
                         phi_raw_low=round(rlo, 3), phi_raw_high=round(rhi, 3),
                         both_miss_matched=round(weighted(d)[3], 3),
                         phi_matched=round(phi(weighted(d)), 3), ci_low=round(lo, 3), ci_high=round(hi, 3)))
    rows.append(dict(dataset="CSAW-CC sample", eligible_cancer_exams=len(eligible),
                     missing_a_read_screen_detected=int((no_read.timing == 1).sum()),
                     missing_a_read_interval=int((no_read.timing == 2).sum()), analysed=len(can),
                     interval_share_all_eligible=round((eligible.timing == 2).mean(), 3)))
    rows.append(dict(dataset="CSAW-CC share curve",
                     phi_by_interval_share={f"{s:.3f}": round(phi(weighted(can, s)), 3)
                                            for s in (0.05, 0.10, SALIM_INTERVAL_SHARE, 0.25, (eligible.timing == 2).mean(),
                                                      (can.timing == 2).mean())}))
    return rows


# ---------------- PRAIM: first radiologist vs AI ----------------
def praim(path, rng):
    pr = pd.read_csv(path)
    c = pr[pr.cancer_detected]
    rows = []
    for arm, label in [(False, "Control arm (AI not shown)"), (True, "AI arm")]:
        d = c[c.used_ai_viewer == arm]
        t = cells(d.first_read == "normal", d.ai_prediction == "normal")  # AI 'normal' tag = AI miss
        lo, hi = multinomial_ci(t, rng)
        rows.append(dict(dataset="PRAIM", group=label, n=sum(t), cells=t, phi=round(phi(t), 3),
                         ci_low=round(lo, 3), ci_high=round(hi, 3), tetrachoric=round(tetrachoric(t), 3)))
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    rng = np.random.default_rng(SEED)
    rows = csaw(sys.argv[1], rng) + praim(sys.argv[2], rng)
    for r in rows:
        print(r)
    import json, os
    os.makedirs("results", exist_ok=True)
    with open("results/case_level_results.json", "w") as f:
        json.dump(rows, f, indent=2, default=float)
