"""Clean the LFB incident file into a tidy, analysis-ready table."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "lfb_incidents_2024_onwards.xlsx"
OUT = ROOT / "data" / "processed" / "incidents_clean.csv.gz"

KEEP = [
    "IncidentNumber", "DateOfCall", "HourOfCall", "IncidentGroup", "StopCodeDescription",
    "SpecialServiceType", "PropertyCategory", "ProperCase", "IncGeo_WardName",
    "IncidentStationGround", "Easting_rounded", "Northing_rounded",
    "FirstPumpArriving_AttendanceTime", "FirstPumpArriving_DeployedFromStation",
    "SecondPumpArriving_AttendanceTime", "NumPumpsAttending", "PumpMinutesRounded",
    "Notional Cost (£)", "NumCalls",
]


def main() -> None:
    print("Reading Excel (takes about a minute) ...")
    df = pd.read_excel(RAW, engine="openpyxl", usecols=KEEP)
    df = df.rename(columns={
        "ProperCase": "Borough", "IncGeo_WardName": "Ward", "Notional Cost (£)": "NotionalCost",
        "FirstPumpArriving_AttendanceTime": "FirstPumpSecs",
        "SecondPumpArriving_AttendanceTime": "SecondPumpSecs",
        "FirstPumpArriving_DeployedFromStation": "FirstPumpStation",
    })
    df["DateOfCall"] = pd.to_datetime(df["DateOfCall"])
    df["Month"] = df["DateOfCall"].dt.to_period("M").astype(str)
    df["Weekday"] = df["DateOfCall"].dt.day_name()
    df["FirstPumpMins"] = df["FirstPumpSecs"] / 60
    df["SecondPumpMins"] = df["SecondPumpSecs"] / 60
    # Attended from outside its own station ground (a neighbouring station got there first)
    df["FromOwnGround"] = df["FirstPumpStation"] == df["IncidentStationGround"]
    df["Borough"] = df["Borough"].str.strip().str.title()
    n0 = len(df)
    df = df.drop_duplicates("IncidentNumber")
    print(f"Rows: {n0:,} -> {len(df):,} after de-duplication")
    print(f"Date range: {df.DateOfCall.min().date()} to {df.DateOfCall.max().date()}")
    print(f"Missing first-pump time: {df.FirstPumpSecs.isna().mean():.1%}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, compression="gzip")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
