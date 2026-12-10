from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "scores_anomalies" / "scores.csv")
df = df[df["speed"] > 0].copy()          # drop sensor dropouts
df["anomaly"] = df["nis"] > 7.81         # same threshold as the Kalman filter code
cols = ["speed", "throttle", "brake", "z_X", "z_Y"]

# histograms, normal vs anomaly 
fig, axes = plt.subplots(1, len(cols), figsize=(18, 3.5))
for ax, c in zip(axes, cols):
    ax.hist([df.loc[~df["anomaly"], c], df.loc[df["anomaly"], c]], bins=20,
            density=True, label=["normal", "anomaly"])
    ax.set_title(c)
axes[0].legend()
plt.tight_layout()

# correlation
print("Correlation\n", df[cols].corr().round(2))

# leave one attribute out 
def anomaly_by_cluster(use, k=4):
    X = StandardScaler().fit_transform(df[use])
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    return df["anomaly"].groupby(labels).agg(["size", "mean"]).round(3)

print("\nOverall anomaly rate:", round(df["anomaly"].mean(), 3))
print("All attributes\n", anomaly_by_cluster(cols))
for c in cols:
    print("\nWithout", c, "\n", anomaly_by_cluster([x for x in cols if x != c]))

# elbow plot
X = StandardScaler().fit_transform(df[cols])
ks = range(2, 11)
inertia = [KMeans(k, n_init=10, random_state=0).fit(X).inertia_ for k in ks]
plt.figure()
plt.plot(ks, inertia, "o-")
plt.xlabel("k")
plt.ylabel("inertia")
plt.title("Elbow plot")

# final clusters
k = 4   # change this to the bend in your elbow plot
df["cluster"] = KMeans(k, n_init=10, random_state=0).fit_predict(X)
print("\nCluster averages (anomaly = fraction flagged)")
print(df.groupby("cluster")[cols + ["anomaly"]].mean().round(2))
print(df["cluster"].value_counts().sort_index())

plt.figure()
plt.scatter(df["z_X"], df["z_Y"], c=df["cluster"], s=2, cmap="tab10", vmin=0, vmax=9)
for i, g in df.groupby("cluster"):
    plt.scatter([], [], color=plt.cm.tab10(i), label=f"cluster {i}")
plt.legend()
plt.axis("equal")
plt.title("Clusters on the track")
plt.show()