"""Entry point for Streamlit Community Cloud: runs the project's GUI (lane_gui.py) from the repository root.

Locally you can test the online version with:   streamlit run web/streamlit_app.py
The online version uses web/requirements.txt (light, no PyTorch) and models/best.onnx.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["WLD_PUBLIC"] = "1"  # anyone can open the online version: demo database, no real SMS (see wld/sms.py)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "lane_gui.py"), run_name="__main__")
