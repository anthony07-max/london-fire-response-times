# How fast does the first fire engine arrive in London?

An end-to-end analysis of **385,142 London Fire Brigade (LFB) incidents** from January 2024 to September 2026: how long the first fire engine takes to arrive, where and when London is slower, how much of the brigade's work is false alarms, and a machine-learning model that predicts attendance time from what is known when a 999 call comes in.

Everything here is reproducible from public data: one script downloads it, one cleans it, one produces every number and chart below, and a Streamlit dashboard lets you explore the results.

![Borough attendance](charts/02_borough_attendance.png)

## Key findings

1. **Two thirds of incidents got a fire engine within 6 minutes.** Across 365,063 incidents with a recorded time, the first engine arrived in **5.49 minutes on average** (median 5.17). **66.6%** were reached within 6 minutes and **95.8%** within 10 minutes. The second engine averaged 6.87 minutes.
2. **Outer London waits longer.** Kensington and Chelsea had the fastest average (**4.64 minutes**, 81.5% within 6 minutes); Hillingdon the slowest (**6.47 minutes**, only 46.7% within 6). Six boroughs averaged over 6 minutes: Hillingdon, Havering, Bromley, Enfield, Redbridge and Richmond upon Thames, all on the edge of the city where station areas are larger.
3. **When the local station can't go, it costs about two minutes.** In **28.7%** of incidents the first engine came from a neighbouring station rather than the one covering that area. Those incidents averaged **6.95 minutes**, against **4.90** when the local engine went.
4. **Busy months are slow months.** The month-by-month correlation between incident volume and mean attendance time is **0.85**. The busiest month, July 2026 (13,786 attended incidents), averaged 5.92 minutes. By hour of day, 3pm calls were slowest (5.78 minutes) and 10pm calls fastest (5.09).
5. **Nearly half of all call-outs were false alarms.** **45.6%** of incidents were false alarms, and automatic fire alarms (AFAs) alone were **35.2%** of everything LFB attended. Only 13.8% were fires. The dataset's notional cost of attending false alarms over the period is **£83.8m**.
6. **A model beats the simple rule of thumb by 13.6%.** Trained on 2024 to 2025 and tested on unseen 2026 incidents, a gradient-boosted model predicts first-engine time with a mean absolute error of **1.45 minutes**, against 1.68 for "use the median for that station area" and 1.74 for "use the London median". The most useful inputs were the station area and the precise location of the incident.

| Chart | What it shows |
|---|---|
| ![](charts/01_attendance_distribution.png) | Distribution of first-engine attendance times |
| ![](charts/03_hour_of_day.png) | Incidents and attendance time by hour |
| ![](charts/04_own_vs_neighbour_station.png) | Local vs neighbouring station |
| ![](charts/05_incident_types.png) | Incident types, false alarms in red |
| ![](charts/06_monthly_trend.png) | Monthly mean attendance |
| ![](charts/08_model_vs_baselines.png) | Model error against baselines |
| ![](charts/07_feature_importance.png) | Permutation feature importance |

## Data

- **LFB Incident Records**, London Fire Brigade via the [London Datastore](https://data.london.gov.uk/dataset/london-fire-brigade-incident-records-em8xy), file "LFB Incident data from 2024 onwards" plus its metadata sheet. Published under the [Open Government Licence v2](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/) and updated monthly.
- One row per incident, with the time of the 999 call, incident and property type, borough, ward, station area, rounded location, and the attendance time (in seconds) of the first and second engines.
- Raw data is not committed; `src/download.py` fetches it.

## Method

1. **Clean** (`src/clean.py`): keep the useful columns, convert attendance seconds to minutes, add month and weekday, flag whether the first engine came from the incident's own station area, and tidy borough names.
2. **Analyse** (`src/analysis.py`): summary statistics, borough league table, hour-of-day and monthly patterns, own vs neighbouring station, and incident mix with notional cost.
3. **Model**: a `HistGradientBoostingRegressor` (absolute-error loss) using borough, station area, incident group, property category, weekday, hour, month and rounded easting/northing. It uses a **time-based split** (train Jan 2024 to Dec 2025, test Jan to Sep 2026) so it is judged on the future, not on shuffled rows, and is compared with two honest baselines. Permutation importance on the test set shows which inputs matter.

## Limitations

- Attendance time runs from when the engine is mobilised to when it arrives, so it does not include 999 call handling time.
- The published data caps times at 20 minutes and 5.2% of incidents have no first-engine time.
- Location is rounded (and redacted for homes), so the model can't know exact travel distance or traffic.
- "Notional cost" is LFB's standard charge per pump hour, not the true cost of each call-out.
- Correlation is not causation: busy months may be slow because of traffic, weather or engines already being out, and this data can't separate those.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_pipeline.sh                 # download, clean, analyse (about 2 minutes)
streamlit run app/streamlit_app.py
```

## Project structure

```
src/download.py        fetch raw data from the London Datastore
src/clean.py           tidy the incident file
src/analysis.py        findings, charts and the response-time model
app/streamlit_app.py   interactive dashboard
charts/                generated charts
data/processed/        small aggregate outputs and key_findings.json
```

## Author

Anthony Adusei-Poku · [GitHub @anthony07-max](https://github.com/anthony07-max)
