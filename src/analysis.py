"""Analyse London Fire Brigade first-engine attendance times and train a response-time model.

Outputs: charts/*.png, data/processed/*.csv, data/processed/key_findings.json
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
RED = "#c0392b"

df = pd.read_csv(PROC / "incidents_clean.csv.gz", parse_dates=["DateOfCall"])
att = df.dropna(subset=["FirstPumpMins"]).copy()
findings = {
    "period": f"{df.DateOfCall.min().date()} to {df.DateOfCall.max().date()}",
    "incidents": int(len(df)),
    "incidents_with_attendance_time": int(len(att)),
    "mean_first_pump_mins": round(att.FirstPumpMins.mean(), 2),
    "median_first_pump_mins": round(att.FirstPumpMins.median(), 2),
    "pct_first_pump_within_6": round((att.FirstPumpMins <= 6).mean() * 100, 1),
    "pct_first_pump_within_10": round((att.FirstPumpMins <= 10).mean() * 100, 1),
    "mean_second_pump_mins": round(df.SecondPumpMins.mean(), 2),
}

# 1. Distribution of first-engine attendance times
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(att.FirstPumpMins, bins=np.arange(0, 20.5, 0.5), color="#7f8c8d")
ax.axvline(6, color=RED, ls="--", label="6 minutes")
ax.axvline(att.FirstPumpMins.mean(), color="black", label=f"Mean {att.FirstPumpMins.mean():.2f} min")
ax.set(title="How long the first fire engine takes to arrive (London, 2024 to Sep 2026)",
       xlabel="Minutes from mobilisation to arrival", ylabel="Incidents")
ax.legend(); fig.tight_layout(); fig.savefig(CHARTS / "01_attendance_distribution.png"); plt.close(fig)

# 2. Borough league table
bor = (att.groupby("Borough").FirstPumpMins
       .agg(mean_mins="mean", incidents="count", pct_within_6=lambda s: (s <= 6).mean() * 100)
       .round(2).sort_values("mean_mins"))
bor.to_csv(PROC / "borough_attendance.csv")
fig, ax = plt.subplots(figsize=(8, 9))
colors = [RED if m > 6 else "#2c3e50" for m in bor.mean_mins]
ax.barh(bor.index, bor.mean_mins, color=colors)
ax.axvline(6, color=RED, ls="--", lw=1)
ax.set(title="Average first-engine attendance by borough\n(red = average above 6 minutes)", xlabel="Minutes")
fig.tight_layout(); fig.savefig(CHARTS / "02_borough_attendance.png"); plt.close(fig)
findings["fastest_borough"] = {"name": bor.index[0], "mean_mins": float(bor.mean_mins.iloc[0]), "pct_within_6": float(bor.pct_within_6.iloc[0])}
findings["slowest_borough"] = {"name": bor.index[-1], "mean_mins": float(bor.mean_mins.iloc[-1]), "pct_within_6": float(bor.pct_within_6.iloc[-1])}
findings["boroughs_average_over_6"] = list(bor.index[bor.mean_mins > 6])

# 3. Hour of day
hr = att.groupby("HourOfCall").FirstPumpMins.agg(["mean", "count"])
hr.to_csv(PROC / "hourly_attendance.csv")
fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.bar(hr.index, hr["count"], color="#bdc3c7", label="Incidents")
ax1.set(xlabel="Hour of 999 call", ylabel="Incidents")
ax2 = ax1.twinx(); ax2.plot(hr.index, hr["mean"], color=RED, marker="o", label="Mean attendance")
ax2.set_ylabel("Mean first-engine minutes")
ax1.set_title("Attendance is slowest in the afternoon, when London's roads are busiest")
fig.tight_layout(); fig.savefig(CHARTS / "03_hour_of_day.png"); plt.close(fig)
findings["slowest_hour"] = {"hour": int(hr["mean"].idxmax()), "mean_mins": round(float(hr["mean"].max()), 2)}
findings["fastest_hour"] = {"hour": int(hr["mean"].idxmin()), "mean_mins": round(float(hr["mean"].min()), 2)}

# 4. Own station vs neighbouring station
own = att.groupby("FromOwnGround").FirstPumpMins.agg(["mean", "count"])
findings["own_ground_mean_mins"] = round(float(own.loc[True, "mean"]), 2)
findings["other_ground_mean_mins"] = round(float(own.loc[False, "mean"]), 2)
findings["pct_first_pump_from_other_station"] = round(float(own.loc[False, "count"] / own["count"].sum() * 100), 1)
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(["Local station", "Neighbouring station"], own.loc[[True, False], "mean"], color=["#2c3e50", RED])
ax.axhline(6, color=RED, ls="--", lw=1)
ax.set(title="First engine came from the incident's own station vs a neighbour", ylabel="Mean minutes")
fig.tight_layout(); fig.savefig(CHARTS / "04_own_vs_neighbour_station.png"); plt.close(fig)

# 5. What the brigade is called to, and false-alarm cost
grp = df.groupby("StopCodeDescription").agg(incidents=("IncidentNumber", "count"), notional_cost=("NotionalCost", "sum")).sort_values("incidents", ascending=False)
grp.to_csv(PROC / "incident_types.csv")
top = grp.head(6)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(top.index[::-1], top.incidents[::-1], color=["#2c3e50" if "alarm" not in i.lower() and i != "AFA" else RED for i in top.index[::-1]])
ax.set(title="What London Fire Brigade is called to (red = false alarms)", xlabel="Incidents, Jan 2024 to Sep 2026")
fig.tight_layout(); fig.savefig(CHARTS / "05_incident_types.png"); plt.close(fig)
fa = df[df.IncidentGroup == "False Alarm"]
findings["pct_false_alarm"] = round(len(fa) / len(df) * 100, 1)
findings["pct_afa"] = round((df.StopCodeDescription == "AFA").mean() * 100, 1)
findings["false_alarm_notional_cost_m"] = round(fa.NotionalCost.sum() / 1e6, 1)
findings["fire_pct"] = round((df.IncidentGroup == "Fire").mean() * 100, 1)

# 6. Monthly trend
mon = att.groupby("Month").agg(mean_mins=("FirstPumpMins", "mean"), incidents=("IncidentNumber", "count"))
mon.to_csv(PROC / "monthly_attendance.csv")
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(mon.index, mon.mean_mins, color="#2c3e50", marker=".")
ax.set(title="Monthly mean first-engine attendance", ylabel="Minutes")
ax.set_xticks(mon.index[::3]); ax.tick_params(axis="x", rotation=45)
fig.tight_layout(); fig.savefig(CHARTS / "06_monthly_trend.png"); plt.close(fig)
busiest = mon.incidents.idxmax()
findings["busiest_month"] = {"month": busiest, "incidents": int(mon.incidents.max()), "mean_mins": round(float(mon.loc[busiest, "mean_mins"]), 2)}
findings["monthly_corr_volume_vs_time"] = round(float(mon.incidents.corr(mon.mean_mins)), 2)

# 7. Model: predict first-engine attendance time from what is known at the 999 call
feats_cat = ["Borough", "IncidentStationGround", "IncidentGroup", "PropertyCategory", "Weekday"]
feats_num = ["HourOfCall", "Easting_rounded", "Northing_rounded", "MonthNum"]
att["MonthNum"] = att.DateOfCall.dt.month
X = att[feats_cat + feats_num].copy()
for c in feats_cat:
    X[c] = X[c].astype("category")
y = att.FirstPumpMins
train = att.DateOfCall < "2026-01-01"
test = ~train
model = HistGradientBoostingRegressor(categorical_features="from_dtype", max_iter=400, learning_rate=0.08,
                                      loss="absolute_error", random_state=42)
model.fit(X[train], y[train])
pred = model.predict(X[test])
base_overall = np.full(test.sum(), y[train].median())
station_med = att[train].groupby("IncidentStationGround").FirstPumpMins.median()
base_station = att.loc[test, "IncidentStationGround"].map(station_med).fillna(y[train].median())
mae_model = mean_absolute_error(y[test], pred)
mae_overall = mean_absolute_error(y[test], base_overall)
mae_station = mean_absolute_error(y[test], base_station)
findings["model"] = {
    "train": "Jan 2024 to Dec 2025", "test": "Jan to Sep 2026",
    "n_train": int(train.sum()), "n_test": int(test.sum()),
    "mae_london_median_baseline_mins": round(mae_overall, 3),
    "mae_station_median_baseline_mins": round(mae_station, 3),
    "mae_gradient_boosting_mins": round(mae_model, 3),
    "improvement_vs_station_baseline_pct": round((1 - mae_model / mae_station) * 100, 1),
}
sample = np.random.RandomState(0).choice(np.where(test)[0], 20000, replace=False)
pi = permutation_importance(model, X.iloc[sample], y.iloc[sample], n_repeats=5, random_state=0,
                            scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
imp.to_csv(PROC / "feature_importance.csv", header=["mae_increase_mins"])
findings["model"]["top_features"] = list(imp.index[::-1][:3])
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(imp.index, imp.values * 60, color="#2c3e50")
ax.set(title="What drives the model's predictions\n(permutation importance on 2026 test data)",
       xlabel="Increase in error when the feature is shuffled (seconds)")
fig.tight_layout(); fig.savefig(CHARTS / "07_feature_importance.png"); plt.close(fig)
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(["London median", "Station median", "Gradient boosting"], [mae_overall, mae_station, mae_model],
       color=["#bdc3c7", "#7f8c8d", RED])
ax.set(title="Model error on unseen 2026 incidents (lower is better)", ylabel="Mean absolute error (minutes)")
fig.tight_layout(); fig.savefig(CHARTS / "08_model_vs_baselines.png"); plt.close(fig)

(PROC / "key_findings.json").write_text(json.dumps(findings, indent=2))
print(json.dumps(findings, indent=2))
