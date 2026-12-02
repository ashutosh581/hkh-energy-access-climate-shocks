"""Run the paper's Models 3 and 5 on SYNTHETIC households.

    python examples/01_run_synthetic.py            # quick: 5 partitions
    python examples/01_run_synthetic.py --full     # paper settings: 100 partitions, B = 999 (slow)

The data are fake (see hkh_dml/synthetic.py) with the paper's Model 5
coefficients planted, so the output shows whether the estimator recovers
them. A single synthetic draw differs from the planted values by sampling
noise of one or two standard errors.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hkh_dml import fit_plr  # noqa: E402
from hkh_dml.synthetic import CONTROLS, make_households  # noqa: E402

full = "--full" in sys.argv
parts, reps = (100, 999) if full else (5, 499)
df = make_households()
y, g = df["log_food"].values, df["district"].values
treat = {"ETI": df["eti"].values, "CSI": df["csi"].values, "ETIxCSI": (df["eti"] * df["csi"]).values}

print("SYNTHETIC DATA - not the ICIMOD survey\n")
print("Model 3: DML interaction, 13 controls, no fixed effects")
m3 = fit_plr(y, treat, df[CONTROLS].values, g, fixed_effects=False, n_partitions=parts, bootstrap_reps=reps)
print(m3.summary(), "\n")

print("Model 5 (preferred): DML interaction, district fixed effects, 10 controls")
ctrl = [c for c in CONTROLS if not c.startswith("country_")]
m5 = fit_plr(y, treat, df[ctrl].values, g, fixed_effects=True, n_partitions=parts, bootstrap_reps=reps)
print(m5.summary())
b = m5.estimates
print(f"\nplanted : ETI {df.attrs['planted']['beta1']:+.5f}  CSI {df.attrs['planted']['beta2']:+.5f}  ETIxCSI {df.attrs['planted']['beta3']:+.5f}")
print(f"ETI effect per tier at CSI = 30.6: {b['ETI'].coef + b['ETIxCSI'].coef * 30.6:+.4f} log points")
