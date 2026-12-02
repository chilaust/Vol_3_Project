"""Where do the autoencoder's high scores come from?  (robust version: medians, not means)
Run AFTER Autoencoder.py:   python Kerby/diagnostics.py
"""
from pathlib import Path
import pandas as pd

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / "autoencoder_scores.csv")
overall = s["ae_score"].median()
print(f"{len(s):,} windows, {int(s['ae_anomaly'].sum()):,} flagged, overall median score {overall:.3f}\n")

def summarize(by, **kw):
    g = s.groupby(by, observed=True, **kw)
    return pd.DataFrame({
        "median": g["ae_score"].median(),
        "p90": g["ae_score"].quantile(0.9),
        "flagged_share": g["ae_anomaly"].mean(),
        "n": g.size(),
    }).round(3)

print("=== 20 highest-scoring windows (check dt / step_len for glitches) ===")
cols = [c for c in ["driver_number", "lap_number", "ae_score", "max_abs_z", "dt", "step_len",
                    "speed", "yaw_rate", "lat_acc", "X", "Y"] if c in s.columns]
print(s.nlargest(20, "ae_score")[cols].round(3), "\n")

print("=== By driver (sorted by median) ===")
print(summarize("driver_number").sort_values("median"), "\n")

print("=== 10 laps with the highest flagged share ===")
print(summarize("lap_number").sort_values("flagged_share", ascending=False).head(10), "\n")

lap_med = s.groupby(["lap_number", "driver_number"])["ae_score"].median().reset_index()
lap_med["high"] = lap_med["ae_score"] > 3 * overall
ev = lap_med.groupby("lap_number")["high"].mean().sort_values(ascending=False).head(8)
print("=== Laps where many drivers are unusually high (>3x overall median): possible race-wide event ===")
print(ev.round(2).to_string(), "\n")

if "compound" in s.columns:
    print("=== By compound (coded values) ===")
    print(summarize("compound"), "\n")
if "tire_age" in s.columns:
    s["tire_age_bin"] = pd.cut(s["tire_age"], bins=[-1, 5, 10, 20, 30, 100])
    print("=== By tire age ===")
    print(summarize("tire_age_bin"), "\n")
if "gap_to_next" in s.columns:
    gap = pd.to_numeric(s["gap_to_next"], errors="coerce")
    s["gap_bin"] = pd.cut(gap, bins=[0, 1, 2, 5, 1000], labels=["<1s", "1-2s", "2-5s", ">5s"])
    print("=== By gap to car ahead ===")
    print(summarize("gap_bin"), "\n")

print("=== Held-out vs training drivers ===")
print(summarize("held_out_driver"))