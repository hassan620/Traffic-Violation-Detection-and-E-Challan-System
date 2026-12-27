"""Detect the machine's hardware and recommend training settings for it.

Nothing here is tuned to one computer: the training script asks this module
on whichever machine it runs.
"""
from __future__ import annotations

import os
import platform


def detect() -> dict:
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": None,
        "device": "cpu",
        "gpu": None,
        "vram_gb": 0.0,
        "torch": None,
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(device="0", gpu=props.name, vram_gb=round(props.total_memory / 1e9, 1))
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info.update(device="mps", gpu="Apple GPU (MPS)")
    except Exception:
        pass
    return info


def recommend(info: dict) -> dict:
    """Model size, batch, workers for this machine (YOLOv8 at imgsz 640)."""
    vram, dev = info["vram_gb"], info["device"]
    if dev == "cpu":
        rec = {"model": "yolov8n.pt", "batch": 4, "note": "No GPU found: training will be very slow. Use Google Colab (free T4 GPU) instead."}
    elif dev == "mps":
        rec = {"model": "yolov8s.pt", "batch": 8, "note": "Apple GPU: works, slower than CUDA."}
    elif vram < 4:
        rec = {"model": "yolov8n.pt", "batch": 8, "note": "Small GPU: nano model."}
    elif vram < 7:
        rec = {"model": "yolov8s.pt", "batch": 8, "note": ""}
    elif vram < 11:
        rec = {"model": "yolov8s.pt", "batch": 16, "note": ""}
    elif vram < 20:
        rec = {"model": "yolov8m.pt", "batch": 16, "note": ""}
    else:
        rec = {"model": "yolov8m.pt", "batch": 32, "note": "Large GPU: yolov8l.pt is also an option."}
    rec["device"] = dev
    rec["workers"] = max(1, min(8, (info["cpu_cores"] or 2) - 1))
    # AutoBatch (batch=-1) only works on CUDA GPUs
    rec["autobatch_ok"] = dev not in ("cpu", "mps")
    ram = info.get("ram_gb") or 0
    rec["cache"] = "ram" if ram >= 32 else False
    return rec


def describe(info: dict, rec: dict) -> str:
    lines = [
        f"OS          : {info['os']}  (Python {info['python']}, torch {info['torch']})",
        f"CPU cores   : {info['cpu_cores']}   RAM: {info['ram_gb']} GB",
        f"Device      : {info['device']}  {info['gpu'] or ''}  VRAM: {info['vram_gb']} GB",
        f"Recommended : --model {rec['model']} --batch {rec['batch']} --workers {rec['workers']} --device {rec['device']}"
        + (f" --cache {rec['cache']}" if rec["cache"] else ""),
    ]
    if rec["note"]:
        lines.append(f"Note        : {rec['note']}")
    return "\n".join(lines)
