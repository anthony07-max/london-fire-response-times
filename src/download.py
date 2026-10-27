"""Download London Fire Brigade incident records (2024 onwards) from the London Datastore.

Source: https://data.london.gov.uk/dataset/london-fire-brigade-incident-records-em8xy
Licence: Open Government Licence v2.0
"""
from pathlib import Path
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = {
    "lfb_incidents_2024_onwards.xlsx": "https://data.london.gov.uk/download/em8xy/58m/LFB%20Incident%20data%20from%202024%20onwards.xlsx",
    "metadata.xlsx": "https://data.london.gov.uk/download/em8xy/cb9d6550-e502-40a9-a5e4-1f055f31316f/Metadata.xlsx",
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        out = RAW / name
        print(f"Downloading {name} ...")
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(out, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"  saved {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
