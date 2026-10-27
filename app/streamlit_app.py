"""Streamlit dashboard: London Fire Brigade response times (run the pipeline first)."""
from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
st.set_page_config(page_title="London fire response times", layout="wide")
f = json.loads((PROC / "key_findings.json").read_text())
bor = pd.read_csv(PROC / "borough_attendance.csv")
hr = pd.read_csv(PROC / "hourly_attendance.csv")
mon = pd.read_csv(PROC / "monthly_attendance.csv")
types = pd.read_csv(PROC / "incident_types.csv")

st.title("How fast does the first fire engine arrive in London?")
st.caption(f"London Fire Brigade incident records, {f['period']} · Open Government Licence v2 · via London Datastore")
c = st.columns(4)
c[0].metric("Incidents", f"{f['incidents']:,}")
c[1].metric("Mean first-engine time", f"{f['mean_first_pump_mins']} min")
c[2].metric("Arrived within 6 min", f"{f['pct_first_pump_within_6']}%")
c[3].metric("Share that were false alarms", f"{f['pct_false_alarm']}%")

st.subheader("Borough comparison")
metric = st.radio("Show", ["mean_mins", "pct_within_6"], horizontal=True,
                  format_func=lambda m: "Average minutes" if m == "mean_mins" else "% within 6 minutes")
st.plotly_chart(px.bar(bor.sort_values(metric), x=metric, y="Borough", orientation="h", height=800,
                       hover_data=["incidents"]), width="stretch")
pick = st.selectbox("Look up a borough", bor.Borough.sort_values())
row = bor[bor.Borough == pick].iloc[0]
st.write(f"**{pick}**: average {row.mean_mins:.2f} minutes, {row.pct_within_6:.1f}% within 6 minutes, "
         f"{int(row.incidents):,} incidents with a recorded time.")

l, r = st.columns(2)
l.subheader("By hour of the 999 call")
l.plotly_chart(px.line(hr, x="HourOfCall", y="mean", markers=True, labels={"mean": "Mean minutes"}), width="stretch")
r.subheader("Monthly trend")
r.plotly_chart(px.line(mon, x="Month", y="mean_mins", markers=True, labels={"mean_mins": "Mean minutes"}), width="stretch")

st.subheader("What the brigade is called to")
st.dataframe(types.head(10), width="stretch")

st.subheader("Response-time model")
m = f["model"]
st.write(f"A gradient-boosted model trained on {m['train']} and tested on {m['test']} has a mean absolute error of "
         f"**{m['mae_gradient_boosting_mins']} minutes**, against {m['mae_station_median_baseline_mins']} for a simple "
         f"'median time for that station area' baseline ({m['improvement_vs_station_baseline_pct']}% better).")
