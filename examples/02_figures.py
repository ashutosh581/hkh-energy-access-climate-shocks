"""Figures from the PUBLISHED estimates and summary tables (not from synthetic data).

    python examples/02_figures.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ROSE, INK, GRID, MUTED = "#1F6AA5", "#C0435E", "#1C2A35", "#E6EDF2", "#4B5B67"
plt.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C6D5E0", "axes.grid": True, "grid.color": GRID, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.labelcolor": INK, "figure.dpi": 150})

# Model 5 (preferred): Tier 5 vs Tier 1 difference implied by the point estimates
b1, b3 = 0.083, -0.00097
csi = np.linspace(0, 50, 101)
gap = (np.exp(4 * (b1 + b3 * csi)) - 1) * 100
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(csi, gap, color=BLUE, lw=2.2)
ax.axvspan(47, 50, color=ROSE, alpha=0.12, lw=0)
ax.text(47.4, gap.max() * 0.92, "95% CI\nincludes 0\n(CSI ≥ 47)", color=ROSE, fontsize=8.5, va="top")
for x, lab in [(30.6, "24%\nat mean CSI"), (40, "19.5%\nat CSI 40")]:
    yv = (np.exp(4 * (b1 + b3 * x)) - 1) * 100
    ax.plot(x, yv, "o", color=BLUE, ms=6)
    ax.annotate(lab, (x, yv), textcoords="offset points", xytext=(6, -30), ha="left", fontsize=9, color=INK)
ax.set(xlabel="Climate Shock Index (0-100)", ylabel="% higher food consumption value",
       title="Top vs bottom energy tier, within districts (Model 5)", xlim=(0, 50), ylim=(0, None))
fig.tight_layout()
fig.savefig(OUT / "tier_gap_vs_shocks.png")

# Basin profiles (Table 3): energy tier and shock exposure as two panels
rows = [r for r in csv.DictReader(open(ROOT / "data" / "table3_basin_summary.csv")) if r["basin"] != "Pooled"]
names = [f"{r['basin']}\n({r['country']})" for r in rows]
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
yy = np.arange(len(rows))
a.barh(yy, [float(r["eti_mean"]) for r in rows], color=BLUE, height=0.55)
a.set(title="Mean Energy Tier Index (tiers 1-5)", yticks=yy, yticklabels=names)
b.barh(yy, [float(r["csi_mean"]) for r in rows], color=ROSE, height=0.55)
b.set(title="Mean Climate Shock Index (0-100)")
for ax_, key, fmt in [(a, "eti_mean", "{:.2f}"), (b, "csi_mean", "{:.1f}")]:
    for i, r in enumerate(rows):
        ax_.text(float(r[key]), i, " " + fmt.format(float(r[key])), va="center", fontsize=9, color=INK)
    ax_.grid(axis="y", visible=False)
a.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT / "basin_profiles.png")
print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))
