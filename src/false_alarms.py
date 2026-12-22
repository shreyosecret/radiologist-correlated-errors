"""False-alarm overlap (PRAIM and Stockholm) and AI rescue of missed cancers by age and density.

Usage:
    python src/false_alarms.py data/praim.csv

Inputs
  PRAIM (Germany), doi:10.5061/dryad.zs7h44jgn: exams with no cancer found, AI result not shown.
  Salim et al. 2023 (Stockholm), doi:10.1259/bjr.20230210: single- and double-reading error
  totals from Tables 2 and 3, typed in below.

"Overlap" is the latent (tetrachoric) correlation, which adjusts for how often each reader flags.
These analyses are exploratory: they were chosen after the data had been seen.
Takes about three minutes. Needs numpy, pandas, scipy and matplotlib.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta, fisher_exact, norm

SEED, B = 1221, 1000
READERS = ["R1", "R2", "AI"]
_X, _W = np.polynomial.legendre.leggauss(40)

# Salim 2023. Healthy exams were upsampled 14x (8,029 women -> 112,406); intervals use 8,029.
N_HEALTHY_WEIGHTED, N_HEALTHY, N_CANCER = 113_120 - 714, 8029, 714
FP = {"R1": 3402, "R2": 2800, "AI": 3836}
FP_EITHER = {("R1", "R2"): 4382, ("R1", "AI"): 6790, ("R2", "AI"): 6202}
FN = {"R1": 163, "R2": 131, "AI": 125}
FN_BOTH = {("R1", "R2"): 98, ("R1", "AI"): 83, ("R2", "AI"): 75}
# cancers missed by radiologist 1, and by radiologist 1 together with each partner
GROUPS = {"under 55": dict(R1=88, R2=63, AI=56), "55 and over": dict(R1=75, R2=35, AI=27),
          "dense": dict(R1=104, R2=69, AI=59), "non-dense": dict(R1=59, R2=29, AI=24)}


def both_flag(p, q, r):
    """P(both flag) for bivariate normal scores with correlation r (Drezner's integral)."""
    h, k, a = norm.isf(p), norm.isf(q), np.arcsin(r)
    t = a / 2 * (_X + 1)
    return p * q + a / 2 * np.sum(_W * np.exp(-(h * h + k * k - 2 * h * k * np.sin(t)) / (2 * np.cos(t) ** 2))) / (2 * np.pi)


def tetrachoric(n11, n10, n01, n00):
    n = n11 + n10 + n01 + n00
    p, q, lo, hi = (n11 + n10) / n, (n11 + n01) / n, -0.99, 0.999
    for _ in range(45):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if both_flag(p, q, mid) < n11 / n else (lo, mid)
    return (lo + hi) / 2


def pair_table(v, x, y):
    """2x2 table for readers x, y from the 8 counts indexed by 4*R1 + 2*R2 + AI."""
    c = np.asarray(v, float).reshape(2, 2, 2)
    c = c.sum(axis=({0, 1, 2} - {READERS.index(x), READERS.index(y)}).pop())
    return c[1, 1], c[1, 0], c[0, 1], c[0, 0]


def overlaps(v):
    rr = tetrachoric(*pair_table(v, "R1", "R2"))
    ra = (tetrachoric(*pair_table(v, "R1", "AI")) + tetrachoric(*pair_table(v, "R2", "AI"))) / 2
    return np.array([rr, ra, ra - rr])


def praim(d, ai, rng):
    code = d.R1 * 4 + d.R2 * 2 + d[ai]
    m = pd.crosstab(d.reader_set, code).reindex(columns=range(8), fill_value=0).to_numpy(float)
    est = overlaps(m.sum(0))
    bs = np.array([overlaps(m[rng.integers(0, len(m), len(m))].sum(0)) for _ in range(B)])  # resample reader pairs
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    keys = ("two_radiologists", "radiologist_ai", "difference")
    return dict(n=int(m.sum()), reader_pairs=len(m), **{k: [est[i], lo[i], hi[i]] for i, k in enumerate(keys)})


def rebuilt(x, y, errors, both, total, n_eff, rng):
    c = np.array([both, errors[x] - both, errors[y] - both, total - errors[x] - errors[y] + both], float)
    bs = [tetrachoric(*(z + 1e-9)) for z in rng.multinomial(n_eff, c / total, B)]
    return [tetrachoric(*c), *np.percentile(bs, [2.5, 97.5])]


def exact_ci(k, n):
    return [beta.ppf(0.025, k, n - k + 1), beta.ppf(0.975, k + 1, n - k)]


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grey, red = "#5f6368", "#CC0033"
    os.makedirs("figures", exist_ok=True)
    s, g, t = out["stockholm"], out["germany"], out["germany_stricter_ai"]
    rows = [("Misses, Stockholm", s["misses R1-R2"], s["misses R1-AI"]),
            ("False alarms, Stockholm", s["false alarms R1-R2"], s["false alarms R1-AI"]),
            ("False alarms, Germany", g["two_radiologists"], g["radiologist_ai"]),
            ("Germany, stricter AI", t["two_radiologists"], t["radiologist_ai"])]
    rescue = [(k, [v["second_radiologist"][0], *v["second_radiologist"][3:]], [v["ai"][0], *v["ai"][3:]])
              for k, v in out["rescue"]["groups"].items()]
    for data, name, label, partner in [
            (rows, "fig_false_alarm_overlap.png", "Overlap of errors (latent correlation, 95% CI)", ("Two radiologists", "Radiologist + AI")),
            (rescue, "fig_ai_rescue_by_group.png", "Share of radiologist 1's missed cancers caught (95% CI)", ("Second radiologist", "AI"))]:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for i, (_, a, b) in enumerate(data):
            for (v, lo, hi), col, mk, dy, lab in ((a, grey, "s", 0.14, partner[0]), (b, red, "o", -0.14, partner[1])):
                ax.hlines(-i + dy, lo, hi, color=col, lw=2.5)
                ax.plot(v, -i + dy, mk, color=col, ms=8, ls="none", label=lab if i == 0 else None)
        ax.set_yticks([-i for i in range(len(data))])
        ax.set_yticklabels([r[0] for r in data])
        ax.set_xlim(0, 1)
        ax.set_xlabel(label)
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig("figures/" + name, dpi=200)
        plt.close(fig)


def main(path):
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(path, low_memory=False)
    d["R1"] = (d.first_read == "suspicious").astype(int)
    d["R2"] = (d.second_read == "suspicious").astype(int)
    d["AI"] = (d.ai_prediction == "not-normal").astype(int)      # loose, high-sensitivity model
    d["AI_strict"] = d.safety_net_triggered.astype(int)          # separate high-specificity model
    ai_use = d.groupby("reader_set").used_ai_viewer.mean()
    c = d[~d.cancer_detected & ~d.used_ai_viewer]
    out = dict(germany=praim(c, "AI", rng), germany_stricter_ai=praim(c, "AI_strict", rng))
    for col, vals in [("breast_density", ["dense", "non-dense"]), ("age_at_screening", ["50-54", "55-59", "60-64", "65-69"]),
                      ("screening_round", ["first", "follow-up"])]:
        for v in vals:
            out[f"germany {col}={v}"] = praim(c[c[col] == v], "AI", rng)

    def point(x):
        return overlaps(np.bincount(x.R1 * 4 + x.R2 * 2 + x.AI, minlength=8))[:2].tolist()
    out["germany_pairs_rarely_using_ai_viewer"] = point(c[c.reader_set.map(ai_use) <= 0.02])
    out["germany_by_screening_unit"] = {u: point(x) for u, x in c.groupby("screening_unit") if len(x) > 5000}

    out["stockholm"] = {}
    for (x, y), either in FP_EITHER.items():
        out["stockholm"][f"false alarms {x}-{y}"] = rebuilt(x, y, FP, FP[x] + FP[y] - either, N_HEALTHY_WEIGHTED, N_HEALTHY, rng)
    for (x, y), both in FN_BOTH.items():
        out["stockholm"][f"misses {x}-{y}"] = rebuilt(x, y, FN, both, N_CANCER, N_CANCER, rng)
    out["stockholm_either_flags_false_alarm_share"] = {f"{x}+{y}": e / 113_120 for (x, y), e in FP_EITHER.items()}

    groups, tests = {}, {}
    for g, t in GROUPS.items():
        groups[g] = {lab: [(t["R1"] - t[p]) / t["R1"], t["R1"] - t[p], t["R1"], *exact_ci(t["R1"] - t[p], t["R1"])]
                     for lab, p in (("second_radiologist", "R2"), ("ai", "AI"))}
    for a, b in (("under 55", "55 and over"), ("dense", "non-dense")):
        for lab in ("second_radiologist", "ai"):
            (_, ka, na, *_), (_, kb, nb, *_) = groups[a][lab], groups[b][lab]
            tests[f"{lab}: {a} vs {b}"] = fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]
    out["rescue"] = dict(groups=groups, fisher_p=tests)

    os.makedirs("results", exist_ok=True)
    with open("results/false_alarm_results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    figures(out)
    print(json.dumps(out, indent=1, default=lambda v: round(float(v), 3)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
