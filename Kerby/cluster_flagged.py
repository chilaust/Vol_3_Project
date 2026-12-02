"""Cluster the autoencoder-flagged windows.   Run after Autoencoder.py:
    python Kerby/cluster_flagged.py
Outputs: cluster_profiles.csv, clustered_windows.csv, cluster_map.png, cluster_bic.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import threadpoolctl

threadpoolctl.threadpool_info = lambda: []

class _NoLimits:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def unregister(self): pass

threadpoolctl.threadpool_limits = _NoLimits

pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 30)
HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / "autoencoder_scores.csv")
flag = s[s["ae_anomaly"]].copy()

# Features used for clustering: behavior, NOT position or context (we explain clusters with those afterwards)
FEATS = ["win_speed_mean", "win_speed_drop", "win_abs_lat_acc", "win_yaw_std",
         "win_throttle_mean", "win_brake_frac"]
FEATS = [f for f in FEATS if f in flag.columns and flag[f].notna().mean() > 0.9 and flag[f].std() > 0]
flag = flag.dropna(subset=FEATS).copy()
print(f"Clustering {len(flag):,} flagged windows on: {FEATS}\n")

X = StandardScaler().fit_transform(flag[FEATS])

# ---- choose k: BIC (GMM) and silhouette (k-means) ----
ks = list(range(2, 9))
bic = [GaussianMixture(k, n_init=5, random_state=0).fit(X).bic(X) for k in ks]
sil = [silhouette_score(X, KMeans(k, n_init=10, random_state=0).fit_predict(X)) for k in ks]
k_best = ks[int(np.argmin(bic))]
print("k:           " + "  ".join(f"{k:6d}" for k in ks))
print("GMM BIC:     " + "  ".join(f"{b:6.0f}" for b in bic))
print("KMeans sil.: " + "  ".join(f"{v:6.2f}" for v in sil))
print(f"\nUsing GMM with k={k_best} (lowest BIC). Change K below to override.\n")
K = k_best

gmm = GaussianMixture(K, n_init=10, random_state=0).fit(X)
flag["cluster"] = gmm.predict(X)
flag["cluster_conf"] = gmm.predict_proba(X).max(axis=1)

# ---- stability: do other seeds / other algorithms find the same groups? ----
labs = [GaussianMixture(K, n_init=3, random_state=r).fit_predict(X) for r in (1, 2, 3)]
km = KMeans(K, n_init=10, random_state=0).fit_predict(X)
print("Stability (adjusted Rand index, 1 = identical):")
print(f"  GMM vs GMM (other seeds): {np.mean([adjusted_rand_score(flag['cluster'], l) for l in labs]):.2f}")
print(f"  GMM vs KMeans:            {adjusted_rand_score(flag['cluster'], km):.2f}\n")

# ---- cluster profiles: behavior features + context + location ----
flag["gap_to_next"] = pd.to_numeric(flag["gap_to_next"], errors="coerce")
context = [c for c in ["throttle", "brake", "gap_to_next", "tire_age", "lap_number", "X", "Y", "ae_score"] if c in flag.columns]
prof = flag.groupby("cluster")[FEATS + context].median()
prof.insert(0, "n", flag.groupby("cluster").size())
prof["share_of_flagged"] = (prof["n"] / len(flag)).round(2)
prof["mean_confidence"] = flag.groupby("cluster")["cluster_conf"].mean().round(2)
print("=== Cluster profiles (medians) ===")
print(prof.round(2).T, "\n")
prof.round(3).to_csv(HERE / "cluster_profiles.csv")

# ---- is each cluster a driver / lap artifact? ----
print("=== Share of each cluster coming from its largest single driver and largest single lap ===")
for c, g in flag.groupby("cluster"):
    print(f"  cluster {c}: top driver {g['driver_number'].value_counts(normalize=True).iloc[0]:.0%}, "
          f"top lap {g['lap_number'].value_counts(normalize=True).iloc[0]:.0%}")

# ---- geometry vs behavior: flagged vs unflagged in the SAME location cells ----
nb = 25
xs = np.linspace(s["X"].min(), s["X"].max(), nb + 1)
ys = np.linspace(s["Y"].min(), s["Y"].max(), nb + 1)
s2 = s.copy()
s2["cell"] = (np.digitize(s2["X"], xs) * 1000 + np.digitize(s2["Y"], ys))
rows = []
for cell, g in s2.groupby("cell"):
    f, u = g[g["ae_anomaly"]], g[~g["ae_anomaly"]]
    if len(f) >= 3 and len(u) >= 30:
        rows.append({"n_flagged": len(f), **{c: f[c].median() - u[c].median()
                     for c in ["throttle", "speed", "lat_acc", "yaw_rate"] if c in g.columns}})
if rows:
    d = pd.DataFrame(rows)
    w = d["n_flagged"]
    print("\n=== Flagged minus unflagged, compared inside the same location cells (weighted median diff) ===")
    for c in d.columns[1:]:
        print(f"  {c:9s}: {np.average(d[c].dropna(), weights=w[d[c].notna()]):+.2f}")
    print("  (if throttle is still clearly lower for flagged windows, it's behavior, not just where on the corner)")

# ---- save + plots ----
flag.to_csv(HERE / "clustered_windows.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(s["X"], s["Y"], s=1, c="lightgray")
for c, g in flag.groupby("cluster"):
    ax.scatter(g["X"], g["Y"], s=6, label=f"cluster {c} (n={len(g)})")
ax.legend(markerscale=3); ax.set_aspect("equal")
ax.set_title("Flagged windows by cluster"); ax.set_xlabel("X"); ax.set_ylabel("Y")
fig.savefig(HERE / "cluster_map.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, bic, "o-"); ax.set_xlabel("k"); ax.set_ylabel("GMM BIC (lower = better)")
fig.savefig(HERE / "cluster_bic.png", dpi=150, bbox_inches="tight")
print("\nSaved cluster_profiles.csv, clustered_windows.csv, cluster_map.png, cluster_bic.png")