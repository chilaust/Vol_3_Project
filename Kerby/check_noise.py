"""Is the autoencoder flagging physically impossible (noisy) windows?
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / "autoencoder_scores.csv")

# F1 cars peak around 5-6 g lateral (~50-60 m/s^2) and turn well under ~2 rad/s at these speeds
s["implausible"] = (s["lat_acc"].abs() > 60) | (s["yaw_rate"].abs() > 2)
print(f"Share of windows (center row) with implausible lat_acc/yaw_rate: {s['implausible'].mean():.1%}")
print(f"Share of FLAGGED windows that are implausible:                {s.loc[s['ae_anomaly'], 'implausible'].mean():.1%}")
print(f"Share of UNFLAGGED windows that are implausible:              {s.loc[~s['ae_anomaly'], 'implausible'].mean():.1%}\n")

print("Median score, plausible vs implausible:")
print(s.groupby("implausible")["ae_score"].median().round(3), "\n")

# implied speed from positions (assumes positions in 1/10 m) vs reported speed
s["pos_speed_kmh"] = s["step_len"] / s["dt"] / 10 * 3.6
s["speed_ratio"] = s["pos_speed_kmh"] / s["speed"]
print("Position-implied speed / reported speed (1.0 = consistent):")
print(s["speed_ratio"].describe(percentiles=[.05, .25, .5, .75, .95]).round(2), "\n")

cols = ["ae_score", "step_len", "dt", "speed", "speed_ratio"]
print("Spearman correlation with score:")
print(s[cols].corr(method="spearman")["ae_score"].drop("ae_score").round(2))