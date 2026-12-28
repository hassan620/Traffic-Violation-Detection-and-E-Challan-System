#!/usr/bin/env bash
# One-time setup on Ubuntu / Linux:   bash setup_env.sh        (the Windows version is setup_env.bat)
# Uses Miniconda / Anaconda when it is installed (environment "Lane_voilation"), else a plain Python environment (.venv).
cd "$(dirname "$0")" || exit 1
fail() { echo; echo "Setup failed: $1"; exit 1; }
CONDA=$(command -v conda)
for d in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda /opt/miniconda3 /opt/anaconda3; do
  [ -z "$CONDA" ] && [ -x "$d/bin/conda" ] && CONDA="$d/bin/conda"
done
if [ -n "$CONDA" ]; then
  if "$CONDA" env list | grep -q "^Lane_voilation "; then
    echo "Updating the existing conda environment Lane_voilation ..."
    "$CONDA" env update -n Lane_voilation -f environment.yml || fail "see the messages above."
  else
    echo "Creating the conda environment Lane_voilation - this downloads about 3 GB, please wait ..."
    "$CONDA" env create -f environment.yml || fail "see the messages above."
  fi
  eval "$("$CONDA" shell.bash hook)"
  conda activate Lane_voilation || fail "the environment Lane_voilation could not be activated."
else
  echo "Miniconda / Anaconda was not found: using a plain Python environment in the .venv folder."
  command -v python3 >/dev/null || fail "Python is missing. Run:  sudo apt install python3 python3-venv"
  python3 -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' || fail "Python 3.11 - 3.13 is needed (found $(python3 -V 2>&1)). Install Miniconda (https://www.anaconda.com/download/success) and run this file again."
  [ -x .venv/bin/python ] || python3 -m venv .venv || fail "could not make .venv. Run:  sudo apt install python3-venv"
  . .venv/bin/activate
  python -m pip install --upgrade pip
  echo "Installing PyTorch with CUDA 12.8 (about 3 GB, also works without an NVIDIA GPU), please wait ..."
  python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 || fail "PyTorch could not be installed."
  python -m pip install -r requirements.txt || fail "the packages could not be installed."
fi
echo "Installing the number-plate reader ..."
python -m pip install --no-deps -r requirements-plates.txt || fail "the number-plate reader could not be installed."
python tests/test_pipeline.py || fail "the self-test found a problem (see above)."
python scripts/00_check_setup.py
echo; echo "Setup finished. Start the GUI with:  bash run_gui.sh"
