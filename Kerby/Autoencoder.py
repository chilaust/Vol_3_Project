"""Autoencoder anomaly detection for the Turn 7 corner (scikit-learn version, no PyTorch needed).

Install requirements if missing:
    python3 -m pip install numpy pandas scikit-learn matplotlib

Run from anywhere; the script searches parent folders for data/cleaned.csv.
Outputs (saved next to this script): autoencoder_scores.csv, autoencoder_corner_map.png,
autoencoder_score_hist.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to files; change to "TkAgg"/remove if you want pop-up windows
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# ----------------------------- settings you can change -----------------------------
# Corner box. The proposal's red box tops out near Y ~ 11,700; the notebook used 13,000
# (which probably includes part of the straight). Plot and adjust as needed.
X_MIN, X_MAX = -1000, 1000
Y_MIN, Y_MAX = 6000, 11700

W = 8                    # window length (consecutive samples)
MAX_GAP = 1.0            # seconds; windows are never built across a gap bigger than this
FLAG_PERCENT = 95        # windows above this score percentile are flagged as anomalies
HIDDEN = (16, 4, 16)     # autoencoder shape; the 4 is the bottleneck
SEED = 0

# Data-quality filters (these remove glitches that produced scores up to ~300)
MIN_DT, MAX_DT = 0.08, 0.6   # seconds between samples; tiny dt blows up yaw_rate
MIN_STEP = 10                # min distance between samples (position units); ~1 m if 1/10 m
EXCLUDE_LAPS = [1]           # standing start / tight pack; add safety-car laps if you find them
DROP_PIT = True              # drop rows with in_pit_flag == 1
MAX_LAT_ACC = 60             # m/s^2; F1 peaks ~5-6 g, so larger values are noise
MAX_YAW_RATE = 2             # rad/s
TRIM_Z = 6                   # drop training windows with any feature beyond this many std devs
# -----------------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent


def find_data_file(filename, subfolder="data"):
    for folder in [Path.cwd().resolve(), HERE, *HERE.parents]:
        candidate = folder / subfolder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {subfolder}/{filename}")


# ---------------------------------- load + features ----------------------------------
df = pd.read_csv(find_data_file("cleaned.csv"), parse_dates=["date"])
df["t"] = (df["date"] - df["date"].min()).dt.total_seconds()
df = df.sort_values(["driver_number", "lap_number", "t"]).reset_index(drop=True)

g = df.groupby(["driver_number", "lap_number"], sort=False)
dx = g["X"].diff()
dy = g["Y"].diff()
dt = g["t"].diff()
dt = dt.where(dt > 0)                                    # drop zero / negative steps
df["step_len"] = np.hypot(dx, dy)

heading = np.arctan2(dy, dx)
dheading = heading.groupby([df["driver_number"], df["lap_number"]]).diff()
dheading = np.angle(np.exp(1j * dheading))               # wrap to [-pi, pi]
df["dt"] = dt
df["yaw_rate"] = dheading / dt                           # rad/s (unsigned for now)
df["pos_speed"] = np.hypot(dx, dy) / dt / 10 * 3.6       # km/h IF units are 1/10 m (check!)
df["lat_acc"] = (df["speed"] / 3.6) * df["yaw_rate"]     # rough, m/s^2

# Keep only the corner (after features are computed on the full laps)
corner = df[df["X"].between(X_MIN, X_MAX) & df["Y"].between(Y_MIN, Y_MAX)].copy()
corner = corner.dropna(subset=["yaw_rate", "speed", "lat_acc", "dt"])
n0 = len(corner)
corner = corner[corner["dt"].between(MIN_DT, MAX_DT) & (corner["step_len"] >= MIN_STEP)]
corner = corner[~corner["lap_number"].isin(EXCLUDE_LAPS)]
if DROP_PIT and "in_pit_flag" in corner.columns:
    corner = corner[corner["in_pit_flag"].fillna(0) == 0]
corner["bad"] = (corner["lat_acc"].abs() > MAX_LAT_ACC) | (corner["yaw_rate"].abs() > MAX_YAW_RATE)
print(f"Corner rows: {n0:,} -> {len(corner):,} after quality filters; "
      f"{int(corner['bad'].sum()):,} rows physically implausible (windows containing them are skipped)")

# Make the turn direction positive so passes are comparable
turn_sign = np.sign(corner["yaw_rate"].median()) or 1.0
corner["yaw_rate"] *= turn_sign
corner["lat_acc"] *= turn_sign

# ----------------------------------- build windows -----------------------------------
STEP_COLS = ["yaw_rate", "speed", "lat_acc"]
corner = corner.sort_values(["driver_number", "lap_number", "t"])
rows, drivers, laps, centers, summ = [], [], [], [], []

for (drv, lap), grp in corner.groupby(["driver_number", "lap_number"]):
    grp = grp.reset_index()                      # keeps original index in column "index"
    # split into continuous segments (no big time gaps)
    seg_id = (grp["t"].diff() > MAX_GAP).cumsum()
    for _, seg in grp.groupby(seg_id):
        if len(seg) < W:
            continue
        a = seg[STEP_COLS].to_numpy()
        bad = seg["bad"].to_numpy()
        spd = seg["speed"].to_numpy(dtype=float)
        thr = seg["throttle"].to_numpy(dtype=float) if "throttle" in seg else np.full(len(seg), np.nan)
        brk = seg["brake"].to_numpy(dtype=float) if "brake" in seg else np.full(len(seg), np.nan)
        xy = seg[["X", "Y"]].to_numpy()
        for i in range(len(seg) - W + 1):
            if bad[i:i + W].any():
                continue
            rel = (xy[i:i + W] - xy[i]) / 10.0   # position relative to window start (meters if 1/10 m)
            rows.append(np.concatenate([a[i:i + W].ravel(), rel.ravel()]))
            drivers.append(drv)
            laps.append(lap)
            centers.append(seg["index"].iloc[i + W // 2])
            sl = slice(i, i + W)
            summ.append((spd[sl].mean(), spd[i] - spd[i + W - 1], np.abs(a[sl, 2]).mean(),
                         a[sl, 0].std(), np.nanmean(thr[sl]) if not np.isnan(thr[sl]).all() else np.nan,
                         (np.nan_to_num(brk[sl]) > 0).mean()))

Xw = np.asarray(rows)
drivers = np.asarray(drivers)
laps = np.asarray(laps)
centers = np.asarray(centers)
summ = np.asarray(summ)
print(f"Windows: {len(Xw):,}  (window = {W} samples, {Xw.shape[1]} features)")
if len(Xw) < 100:
    raise SystemExit("Too few windows. Check the corner box and units.")

# ---------------------------- train / validation by driver ---------------------------
rng = np.random.default_rng(SEED)
all_drivers = np.unique(drivers)
val_drivers = rng.choice(all_drivers, size=max(1, len(all_drivers) // 5), replace=False)
is_val = np.isin(drivers, val_drivers)

# Fit the scaler, drop extreme training windows, then refit so outliers don't distort scaling
scaler = StandardScaler().fit(Xw[~is_val])
Z0 = scaler.transform(Xw)
keep_train = (~is_val) & (np.abs(Z0).max(axis=1) < TRIM_Z)
print(f"Training windows kept: {keep_train.sum():,} of {(~is_val).sum():,} "
      f"(dropped {(~is_val).sum() - keep_train.sum():,} extreme)")
scaler = StandardScaler().fit(Xw[keep_train])
Z = scaler.transform(Xw)

ae = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", solver="adam",
                  max_iter=500, early_stopping=True, validation_fraction=0.1,
                  n_iter_no_change=15, random_state=SEED)
ae.fit(Z[keep_train], Z[keep_train])                   # input = target -> autoencoder

recon = ae.predict(Z)
score = ((recon - Z) ** 2).mean(axis=1)          # reconstruction error per window

print(f"Median score  train drivers: {np.median(score[~is_val]):.4f}   "
      f"held-out drivers {list(val_drivers)}: {np.median(score[is_val]):.4f}")
print(f"Score percentiles (50/90/99/max): {np.percentile(score,[50,90,99]).round(3)} {score.max():.2f}")

# ------------------------------------ flag + save ------------------------------------
thresh = np.percentile(score, FLAG_PERCENT)
out = pd.DataFrame({
    "row_index": centers,
    "driver_number": drivers,
    "lap_number": laps,
    "ae_score": score,
    "ae_anomaly": score > thresh,
    "held_out_driver": is_val,
    "max_abs_z": np.abs(Z).max(axis=1),
    # window-level summaries (used for clustering)
    "win_speed_mean": summ[:, 0],
    "win_speed_drop": summ[:, 1],      # speed at window start minus end (positive = slowing)
    "win_abs_lat_acc": summ[:, 2],
    "win_yaw_std": summ[:, 3],         # how much yaw rate varies inside the window
    "win_throttle_mean": summ[:, 4],
    "win_brake_frac": summ[:, 5],
})
# attach the center row's info (position, speed, etc.) for clustering later
info_cols = ["X", "Y", "dt", "step_len", "speed", "throttle", "brake", "yaw_rate", "lat_acc",
             "gap_to_next", "tire_age", "compound"]
info_cols = [c for c in info_cols if c in corner.columns]
out = out.merge(corner[info_cols].reset_index(), left_on="row_index", right_on="index", how="left")
out = out.drop(columns="index")
out.to_csv(HERE / "autoencoder_scores.csv", index=False)
print(f"Flagged {out['ae_anomaly'].sum():,} of {len(out):,} windows (>{FLAG_PERCENT}th percentile)")

# -------------------------------------- plots ----------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(out["X"], out["Y"], c=out["ae_score"], s=4, cmap="viridis",
                vmax=np.percentile(score, 99))
flag = out[out["ae_anomaly"]]
ax.scatter(flag["X"], flag["Y"], s=6, facecolors="none", edgecolors="red", linewidths=0.4)
plt.colorbar(sc, label="reconstruction error")
ax.set_title("Autoencoder anomaly score through the corner (red = flagged)")
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_aspect("equal")
fig.savefig(HERE / "autoencoder_corner_map.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(score, bins=80)
ax.axvline(thresh, color="red", linestyle="--", label=f"{FLAG_PERCENT}th percentile")
ax.set_yscale("log"); ax.set_xlabel("reconstruction error"); ax.legend()
fig.savefig(HERE / "autoencoder_score_hist.png", dpi=150, bbox_inches="tight")
print("Saved autoencoder_scores.csv and two PNGs next to this script.")