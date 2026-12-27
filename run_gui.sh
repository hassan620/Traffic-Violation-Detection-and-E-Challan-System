#!/usr/bin/env bash
# Start the wrong-lane detection GUI (Linux):   bash run_gui.sh   then open http://localhost:8501
cd "$(dirname "$0")" || exit 1
eval "$(conda shell.bash hook)"
conda activate Lane_voilation || { echo "conda env Lane_voilation not found - see README.md"; exit 1; }
echo "Open http://localhost:8501 in your browser  (Ctrl+C here to stop)"
exec python -m streamlit run lane_gui.py
