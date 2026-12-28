#!/usr/bin/env python3
"""Step 0 - check the installation and print training settings for THIS machine.

    python scripts/00_check_setup.py
"""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wld import hardware  # noqa: E402

REQUIRED = ["numpy", "cv2", "torch", "ultralytics", "yaml", "pandas", "tqdm", "matplotlib", "PIL"]
OPTIONAL = {"streamlit": "the GUI (lane_gui.py)", "streamlit_image_coordinates": "lane marking in the GUI",
            "imageio_ffmpeg": "playing result videos in the GUI", "lap": "vehicle tracking",
            "onnxruntime": "number-plate reading", "fast_plate_ocr": "number-plate reading (plate OCR)",
            "open_image_models": "number-plate reading (plate detector)",
            "pygame": "alarm sound",
            "gdown": "Google Drive downloads"}


def version(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "ok")
    except Exception:
        return None


def main():
    ok = True
    print("== Python packages ==")
    for mod in REQUIRED:
        v = version(mod)
        ok &= v is not None
        print(f"  {'OK ' if v else 'MISSING'}  {mod:12s} {v or ''}")
    for mod, why in OPTIONAL.items():
        v = version(mod)
        print(f"  {'OK ' if v else 'optional'}  {mod:12s} {v or '- needed for ' + why}")
    from wld.engine import ffmpeg_exe  # PATH or the imageio-ffmpeg copy

    ff = ffmpeg_exe()
    print(f"  {'OK ' if ff else 'optional'}  ffmpeg       "
          f"{ff if ff else '- needed only to play result videos in the GUI (pip install imageio-ffmpeg)'}")

    print("\n== Hardware and recommended training settings ==")
    info = hardware.detect()
    print(hardware.describe(info, hardware.recommend(info)))

    print("\n== Project folders ==")
    for d in ["data/raw", "data/interim", "data/dataset", "models", "configs", "outputs"]:
        p = ROOT / d
        p.mkdir(parents=True, exist_ok=True)
        print(f"  {d:14s} {'(empty)' if not any(p.iterdir()) else 'has files'}")

    if not ok:
        print("\nSome required packages are missing: pip install -r requirements.txt")
        sys.exit(1)
    print("\nSetup OK.")


if __name__ == "__main__":
    main()
