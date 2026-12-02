"""What makes the flagged windows different?  Run after Autoencoder.py:
    python Kerby/explore_flagged.py
Prints feature comparisons (flagged vs typical) and saves flagged_share_map.png.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 130)
HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / "autoencoder_scores.csv")
s["abs_lat_acc"] = s["lat_acc"].abs()
s["abs_yaw_rate"] = s["yaw_rate"].abs()
s["gap_to_next"] = pd.to_numeric(s.get("gap_to_next"), errors="coerce")

feats = [c for c in ["speed", "lat_acc", "abs_lat_acc", "yaw_rate", "abs_yaw_rate", "throttle",
                     "brake", "gap_to_next", "tire_age", "step_len", "dt"] if c in s.columns]

print("=== Median feature values: flagged vs typical (center row of window) ===")
cmp = pd.DataFrame({
    "typical": s.loc[~s["ae_anomaly"], feats].median(),
    "flagged": s.loc[s["ae_anomaly"], feats].median(),
})
cmp["flagged/typical"] = (cmp["flagged"] / cmp["typical"]).round(2)
print(cmp.round(3), "\n")

print("=== Spearman correlation of score with each feature ===")
print(s[["ae_score"] + feats].corr(method="spearman")["ae_score"].drop("ae_score").round(2), "\n")

# where in the corner are windows flagged?
nb = 25
xs = np.linspace(s["X"].min(), s["X"].max(), nb + 1)
ys = np.linspace(s["Y"].min(), s["Y"].max(), nb + 1)
tot, _, _ = np.histogram2d(s["X"], s["Y"], bins=[xs, ys])
flg, _, _ = np.histogram2d(s.loc[s["ae_anomaly"], "X"], s.loc[s["ae_anomaly"], "Y"], bins=[xs, ys])
share = np.where(tot >= 30, flg / np.maximum(tot, 1), np.nan)   # ignore sparse cells
fig, ax = plt.subplots(figsize=(6.5, 6))
im = ax.imshow(share.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], aspect="equal", cmap="magma")
plt.colorbar(im, label="share of windows flagged (cells with >=30 windows)")
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_title("Where in the corner are windows flagged?")
fig.savefig(HERE / "flagged_share_map.png", dpi=150, bbox_inches="tight")
print("Highest flagged-share cells (X, Y center, share, n):")
idx = np.dstack(np.unravel_index(np.argsort(-np.nan_to_num(share, nan=-1).ravel())[:5], share.shape))[0]
for i, j in idx:
    print(f"  X~{(xs[i]+xs[i+1])/2:7.0f}  Y~{(ys[j]+ys[j+1])/2:7.0f}  share={share[i,j]:.2f}  n={int(tot[i,j])}")