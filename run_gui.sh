#!/usr/bin/env bash
# Start the Traffic Violation Detection and E-Challan System GUI on Ubuntu / Linux:   bash run_gui.sh   then open http://localhost:8501
# Uses the conda environment "Lane_voilation", else the .venv folder (both made by setup_env.sh).
cd "$(dirname "$0")" || exit 1
CONDA=$(command -v conda)
for d in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda /opt/miniconda3 /opt/anaconda3; do
  [ -z "$CONDA" ] && [ -x "$d/bin/conda" ] && CONDA="$d/bin/conda"
done
if [ -n "$CONDA" ] && eval "$("$CONDA" shell.bash hook)" && conda activate Lane_voilation 2>/dev/null; then :
elif [ -f .venv/bin/activate ]; then . .venv/bin/activate
else echo "The Python environment was not found. Run this once first:  bash setup_env.sh"; exit 1; fi
echo "Open http://localhost:8501 in your browser  (Ctrl+C here to stop)"
exec python -m streamlit run lane_gui.py
