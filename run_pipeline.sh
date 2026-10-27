#!/usr/bin/env bash
set -euo pipefail
python src/download.py
python src/clean.py
python src/analysis.py
echo "Done. Launch the dashboard with: streamlit run app/streamlit_app.py"
