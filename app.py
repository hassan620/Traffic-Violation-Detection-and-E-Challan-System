"""Streamlit dashboard: upload a video, run wrong-lane detection, review results.

    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from wld.detector import VehicleDetector
from wld.engine import h264_copy, run_video
from wld.lanes import LaneLayout

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
UPLOADS = OUT / "uploads"

st.set_page_config(page_title="Wrong-Lane Detection", layout="wide")
st.title("Vehicle-type-based wrong-lane detection")


@st.cache_resource(show_spinner="Loading model ...")
def load_detector(weights, conf, imgsz):
    return VehicleDetector(weights, conf=conf, imgsz=imgsz)


def show_results(run_dir: Path):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    c = st.columns(4)
    c[0].metric("Violations", summary["violations"])
    c[1].metric("Video length", f"{summary['duration_s']:.0f} s")
    c[2].metric("Inference speed", f"{summary['inference_fps']} FPS")
    c[3].metric("Grace period", f"{summary['grace_seconds']:g} s")

    video = run_dir / "annotated.mp4"
    if video.exists():
        playable = run_dir / "annotated_h264.mp4"
        if not playable.exists():
            playable = h264_copy(video) or video
        st.video(str(playable))
        st.download_button("Download annotated video", video.read_bytes(), file_name=f"{run_dir.name}_annotated.mp4")

    df = pd.read_csv(run_dir / "violations.csv")
    st.subheader("Violation log")
    if df.empty:
        st.info("No violations in this video.")
        return
    st.dataframe(df.drop(columns=["snapshot"]))
    st.download_button("Download CSV", (run_dir / "violations.csv").read_bytes(), file_name=f"{run_dir.name}_violations.csv")
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Violations per lane")
        st.bar_chart(df.groupby("lane").size().rename("violations"))
    with right:
        st.subheader("Snapshots")
        cols = st.columns(3)
        for i, (_, r) in enumerate(df.iterrows()):
            snap = run_dir / str(r["snapshot"])
            if snap.exists():
                cols[i % 3].image(str(snap), caption=f"#{r['event_id']} lane {r['lane']} {r['vehicle_classes']} at {r['alert_s']}s")


with st.sidebar:
    st.header("Settings")
    default_w = ROOT / "models/best.pt"
    weights = st.text_input("Model weights", str(default_w) if default_w.exists() else "yolov8s.pt",
                            help="models/best.pt after training; yolov8s.pt = COCO baseline")
    lanes_path = st.text_input("Lanes config", str(ROOT / "configs/lanes.json"))
    lanes_file = st.file_uploader("...or upload a lanes JSON", type=["json"])
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.5, 0.05)
    grace = st.slider("Grace period (s)", 0, 30, 10)
    stride = st.number_input("Process every Nth frame", 1, 10, 1)
    imgsz = st.selectbox("Image size", [640, 960, 1280], 0)

tab_run, tab_old = st.tabs(["Run detection", "Previous results"])

with tab_run:
    up = st.file_uploader("Traffic video", type=["mp4", "avi", "mov", "mkv"])
    if up and st.button("Run detection", type="primary"):
        UPLOADS.mkdir(parents=True, exist_ok=True)
        video_path = UPLOADS / up.name
        video_path.write_bytes(up.getbuffer())
        if lanes_file is not None:
            lanes_path = str(UPLOADS / lanes_file.name)
            Path(lanes_path).write_bytes(lanes_file.getbuffer())
        if not Path(lanes_path).exists():
            st.error(f"Lanes config not found: {lanes_path}. Draw one with scripts/10_draw_lanes.py.")
            st.stop()
        layout = LaneLayout.load(lanes_path)
        det = load_detector(weights, conf, imgsz)
        bar = st.progress(0.0, text="Processing ...")

        def progress(n, total):
            if total and n % 10 == 0:
                bar.progress(min(1.0, n / total), text=f"Frame {n}/{total}")

        res = run_video(video_path, layout, OUT, det, grace=grace, stride=stride, save_video=True, progress=progress)
        bar.progress(1.0, text="Done")
        show_results(res.out_dir)

with tab_old:
    runs = sorted((p for p in OUT.glob("*") if (p / "summary.json").exists()), key=lambda p: p.stat().st_mtime, reverse=True)
    if not runs:
        st.info("No results yet. Run detection here or with scripts/11_detect_violations.py.")
    else:
        pick = st.selectbox("Result folder", runs, format_func=lambda p: p.name)
        show_results(pick)
