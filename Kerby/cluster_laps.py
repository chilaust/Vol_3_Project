# Run after scores_df exists (paste into a notebook cell, or: %run -i cluster_laps.py)
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

scores_df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "scores_anomalies" / "scores.csv")

XY = ["z_X", "z_Y"]
grid = np.linspace(0, 1, 50)   # common positions through the corner

# rows where speed and rpm read 0 mid-track are sensor dropouts
laps = [g.sort_values("step_in_corner") for _, g in scores_df[scores_df["speed"] > 0].groupby(["driver", "lap_number"])]

# reference line: a lap with a typical number of samples
typical = np.median([len(g) for g in laps])
ref = min(laps, key=lambda g: abs(len(g) - typical))[XY].to_numpy()
d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))]
fine = np.linspace(0, d[-1], 2000)
line = np.c_[np.interp(fine, d, ref[:, 0]), np.interp(fine, d, ref[:, 1])]

rows, traces, skipped = [], [], 0
for g in laps:
    pts = g[XY].to_numpy()
    s = np.array([np.argmin(((line - p) ** 2).sum(axis=1)) for p in pts]) / 1999
    s = np.maximum.accumulate(s)
    if len(g) < 5 or s[0] > 0.15 or s[-1] < 0.85:   # partial lap
        skipped += 1
        continue
    tr = {c: np.interp(grid, s, g[c]) for c in ["speed", "throttle", "brake"]}
    braking = grid[tr["brake"] > 0.5 * max(scores_df["brake"].max(), 1e-9)]
    slowest = np.argmin(tr["speed"])
    on_gas = grid[slowest:][tr["throttle"][slowest:] > 50]
    rows.append({
        "driver": g["driver"].iloc[0], "lap_number": g["lap_number"].iloc[0],
        "entry_speed": tr["speed"][0], "min_speed": tr["speed"].min(),
        "exit_speed": tr["speed"][-1], "mean_throttle": tr["throttle"].mean(),
        "brake_onset": braking[0] if len(braking) else 1.0,
        "throttle_pickup": on_gas[0] if len(on_gas) else 1.0,
        # not used for clustering, only to compare with the detector
        "mean_log_nis": g["log1p_nis"].mean(),
    })
    traces.append(tr)

lap_df = pd.DataFrame(rows)
features = ["entry_speed", "min_speed", "exit_speed", "mean_throttle", "brake_onset", "throttle_pickup"]
X = StandardScaler().fit_transform(lap_df[features])

scores = {k: silhouette_score(X, AgglomerativeClustering(k).fit_predict(X)) for k in range(2, 7)}
best_k = max(scores, key=scores.get)
lap_df["cluster"] = AgglomerativeClustering(best_k).fit_predict(X)

print(f"Clustered {len(lap_df)} laps, skipped {skipped} partial laps")
print("Silhouette by k:", {k: round(v, 2) for k, v in scores.items()})
print(lap_df["cluster"].value_counts().sort_index())
print(lap_df.groupby("cluster")[features + ["mean_log_nis"]].mean().T.round(2))

# share of points per lap that the Kalman filter flagged
rate = (scores_df.assign(anomaly=scores_df["nis"] > 7.81)
        .groupby(["driver", "lap_number"])["anomaly"].mean().rename("anomaly_rate"))
lap_df = lap_df.join(rate, on=["driver", "lap_number"])
print(lap_df.groupby("cluster")["anomaly_rate"].mean().round(3))
lap_df.to_csv(Path(__file__).resolve().parent / "lap_clusters.csv", index=False)

fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
for ax, c in zip(axes, ["speed", "throttle", "brake"]):
    for k in range(best_k):
        ax.plot(grid, np.mean([t[c] for t, l in zip(traces, lap_df["cluster"]) if l == k], axis=0), label=f"cluster {k}")
    ax.set_ylabel(c)
axes[0].legend()
axes[-1].set_xlabel("position through corner (0 = entry, 1 = exit)")
plt.tight_layout()
plt.show()