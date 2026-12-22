"""Draw the poster's five figures from the results files.

Usage (after running the two analysis scripts):
    python src/figures.py          # writes figures/fig1..fig5 as PNG

Figure 5 needs results/case_level_results.json (from src/case_level.py); it is skipped if that file is missing.
Needs: numpy, matplotlib.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from model import break_even_ai_accuracy, gain_either, sens_arbiter  # noqa: E402

RED, BLACK, GREY, LIGHT = "#CC0033", "#1a1a1a", "#5f6368", "#9aa0a6"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("figures", exist_ok=True)
R = json.load(open("results/published_results.json"))
S = R["salim"]
m_h, m_a = 1 - 0.774, 1 - 0.819  # Salim 2020 radiologist and AI-1 miss rates
pooled = R["pooled"]["phi DL"]

# Figure 1: gain vs rho
fig, ax = plt.subplots(figsize=(6, 4.2))
r = np.linspace(0, 0.85, 300)
ax.axvspan(pooled["lo"], pooled["hi"], color=RED, alpha=0.12, lw=0, label="Pooled ρ 95% CI")
ax.plot(r, 100 * gain_either(r, m_h, m_a), color=RED, lw=2.5, label="Either reader flags")
for s_c, col, ls in ((0.95, BLACK, "-"), (0.8, GREY, "--"), (0.6, LIGHT, ":")):
    ax.plot(r, 100 * (sens_arbiter(r, s_c, m_h, m_a) - 0.774), color=col, ls=ls, lw=2, label=f"Arbiter recalls {int(s_c*100)}%")
ax.set_xlabel("Correlation of misses, ρ"); ax.set_ylabel("Sensitivity gain over radiologist (points)")
ax.set_ylim(0, 22); ax.legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig("figures/fig1_gain_vs_rho.png", dpi=200); plt.close(fig)

# Figure 2: sensitivities
fig, ax = plt.subplots(figsize=(6, 3.4))
labs = ["Radiologist alone", "AI alone", "Either flags: observed", "Either flags: if independent"]
vals = [0.774, 0.819, 0.886, S["sens_if_independent"]]
y = np.arange(4)[::-1]
for yi, v, c, mk, fill in zip(y, vals, [GREY, GREY, RED, BLACK], ["o", "s", "o", "D"], (1, 1, 1, 0)):
    ax.hlines(yi, 0.70, v, color="#d0d0d0", lw=2)
    ax.plot(v, yi, mk, color=c, ms=11, mfc=c if fill else "white", mew=2)
    ax.text(v + 0.008, yi, f"{100*v:.1f}%", va="center")
ax.set_yticks(y); ax.set_yticklabels(labs); ax.set_xlim(0.70, 1.03)
ax.set_xlabel("Sensitivity (Salim 2020, 739 cancers)")
fig.tight_layout(); fig.savefig("figures/fig2_sensitivity.png", dpi=200); plt.close(fig)

# Figure 3: forest plot
rows = [("Two radiologists (Salim)", R["two_radiologists"]["phi"], *R["two_radiologists"]["ci"], "ref")]
rows += [(s["name"], s["phi"], *s["phi_ci"], "study") for s in R["studies"]]
rows += [("Pooled (DerSimonian–Laird)", pooled["rho"], pooled["lo"], pooled["hi"], "pool")]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
yb = np.array([5.2, 3.6, 2.6, 1.6, 0.3])
for yi, (lab, v, lo, hi, kind) in zip(yb, rows):
    if kind == "pool":
        ax.fill([lo, v, hi, v], [yi, yi + 0.3, yi, yi - 0.3], color=RED)
    else:
        col = GREY if kind == "ref" else RED
        ax.hlines(yi, lo, hi, color=col, lw=3)
        ax.plot(v, yi, "D" if kind == "ref" else "s", color=col, ms=9, mfc="white" if kind == "ref" else col, mew=2)
    ax.text(0.75, yi, f"{v:.2f} [{lo:.2f}, {hi:.2f}]", va="center")
ax.axvline(0, color=GREY, lw=1)
ax.set_yticks(yb); ax.set_yticklabels([x[0] for x in rows]); ax.set_xlim(-0.05, 1.4); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
ax.set_xlabel("Correlation of misses, ρ (95% CI); 0 = independent")
fig.tight_layout(); fig.savefig("figures/fig3_forest.png", dpi=200); plt.close(fig)

# Figure 4: automation bias break-even
DR = {"Novice": (0.797, 0.198), "Moderate": (0.813, 0.248), "Very experienced": (0.823, 0.455)}
fig, ax = plt.subplots(figsize=(5.5, 4.2))
u = np.linspace(0.45, 0.95, 300)
for (k, (right, wrong)), col, ls in zip(DR.items(), [LIGHT, GREY, RED], [":", "--", "-"]):
    req = break_even_ai_accuracy(u, right, wrong)
    m = (req <= 1) & (req >= 0.5)
    ax.plot(u[m], req[m], color=col, ls=ls, lw=2.5, label=k)
a = break_even_ai_accuracy(0.80, *DR["Very experienced"])
ax.plot([0.80], [a], "o", ms=10, color=RED, mec=BLACK)
ax.annotate(f"{100*a:.1f}%", (0.80, a), xytext=(0.58, 0.92), color=RED, fontweight="bold", arrowprops=dict(arrowstyle="-", color=RED))
ax.axhline(1.0, color=GREY, lw=1)
ax.set_xlabel("Reader accuracy alone"); ax.set_ylabel("AI accuracy needed for assistance to help")
ax.set_ylim(0.48, 1.05); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("figures/fig4_automation_bias.png", dpi=200); plt.close(fig)

# Figure 5: case-level check
if os.path.exists("results/case_level_results.json"):
    C = json.load(open("results/case_level_results.json"))
    al = [r for r in C if r["dataset"] == "CSAW-CC" and r["group"] == "All"][0]
    pr = [r for r in C if r["dataset"] == "PRAIM" and r["group"].startswith("Control")][0]
    t = R["two_radiologists"]
    rows = [("Salim, rebuilt (16% interval)", t["phi"], *t["ci"], "rebuilt", GREY),
            ("CSAW-CC, as recorded (36%)", al["phi_raw"], al["phi_raw_low"], al["phi_raw_high"], "real", GREY),
            ("CSAW-CC, reweighted to 16%", al["phi_matched"], al["ci_low"], al["ci_high"], "rebuilt", GREY)]
    rows += [("Pooled, rebuilt", pooled["rho"], pooled["lo"], pooled["hi"], "rebuilt", RED),
             ("PRAIM case reads*", pr["phi"], pr["ci_low"], pr["ci_high"], "trunc", RED)]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    yb = np.array([7.2, 6.1, 5.0, 2.3, 1.3])
    for yi, (lab, v, lo, hi, kind, col) in zip(yb, rows):
        ax.hlines(yi, lo, hi, color=col, lw=3)
        ax.plot(v, yi, "D" if kind == "rebuilt" else ("o" if kind == "trunc" else "s"), color=col, ms=9,
                mfc="white" if kind in ("rebuilt", "trunc") else col, mew=2)
        ax.text(0.88, yi, f"{v:.2f} [{lo:.2f}, {hi:.2f}]", va="center")
    ax.text(0.03, 8.2, "Two radiologists", color=GREY, fontweight="bold")
    ax.text(0.03, 3.1, "Radiologist vs AI", color=RED, fontweight="bold")
    ax.axvline(0, color=GREY, lw=1); ax.axhline(3.7, color="#d0d0d0", lw=1)
    ax.set_yticks(yb); ax.set_yticklabels([x[0] for x in rows]); ax.set_xlim(-0.05, 1.35); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_ylim(0.6, 8.7)
    ax.set_xlabel("Correlation of misses, ρ (95% CI)\n*PRAIM: screen-detected cancers only (selection bias)")
    fig.tight_layout(); fig.savefig("figures/fig5_case_level.png", dpi=200); plt.close(fig)
else:
    print("results/case_level_results.json not found: skipped Figure 5 (run src/case_level.py first)")
print("figures written to figures/")
