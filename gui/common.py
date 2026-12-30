"""Shared look, settings and helpers of the GUI pages (lane_gui.py is the entry point)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import streamlit as st

from wld.detector import VehicleDetector

ROOT = Path(__file__).resolve().parents[1]
LANES_DIR = ROOT / "configs/auto"
OUT = ROOT / "outputs_gui"
SAMPLE_DIRS = (ROOT / "data/samples", ROOT / "data/raw/test_videos")  # videos offered in "or try a sample video"
HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None  # the light web install has no PyTorch/Ultralytics
ACCENT = "#2563EB"
CLASS_COLORS = {"Bike": "#1baf7a", "LTV": "#2a78d6", "HTV": "#eb6834"}   # same colours in every chart
OFFENCE_COLORS = {"wrong_lane": "#e03131", "wrong_way": "#c026d3", "speeding": "#f08c00"}
OFFENCE_NAMES = {"wrong_lane": "Wrong lane", "wrong_way": "Wrong way", "speeding": "Speeding"}
TRACKERS = {"Off": None, "BoT-SORT (recommended)": "botsort", "ByteTrack": "bytetrack", "OC-SORT": "ocsort"}
DIRECTION_CHOICES = {"toward camera": "coming", "away from camera": "going", "learn from traffic": None}
DIRECTION_TEXT = {"coming": "toward camera", "going": "away from camera"}

# sidebar settings: key -> default. Their values are kept when you switch pages.
DEFAULTS = {"s_conf": 0.4, "s_way": "One way: coming toward the camera", "s_outside": False, "s_tracking": "Off",
            "s_wrongway": False, "s_speed": False, "s_limit": 60, "s_plates": False, "s_challans": False,
            "s_weights": "", "s_imgsz": 960}

CSS = f"""
<style>
.block-container {{padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1200px;}}
.hero {{background: linear-gradient(120deg, #1e3a8a 0%, {ACCENT} 55%, #0ea5e9 100%); color: #fff;
        border-radius: 16px; padding: 1.15rem 1.4rem; margin-bottom: .9rem; box-shadow: 0 6px 22px rgba(37,99,235,.25);}}
.hero h1 {{color: #fff; font-size: 1.75rem; margin: 0; padding: 0; line-height: 1.25;}}
.hero p {{margin: .25rem 0 .55rem; opacity: .92;}}
.chip {{display: inline-block; padding: .14rem .62rem; margin: 0 .35rem .3rem 0; border-radius: 999px; font-size: .78rem;
        background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); color: #fff;}}
.chip.off {{opacity: .55;}}
.app-sub {{opacity: .75; margin-top: -.6rem; margin-bottom: .4rem;}}
.steps {{display: flex; gap: .5rem; flex-wrap: wrap; margin: .3rem 0 .8rem;}}
.steps span {{padding: .2rem .7rem; border-radius: 999px; font-size: .85rem; border: 1px solid rgba(128,128,128,.35);}}
.steps span.done {{background: rgba(34,197,94,.15); border-color: rgba(34,197,94,.6);}}
.steps span.now {{background: rgba(37,99,235,.15); border-color: {ACCENT};}}
.step {{display: flex; align-items: center; gap: .65rem; margin: 1.6rem 0 .5rem;}}
.step .num {{background: {ACCENT}; color: #fff; border-radius: 50%; min-width: 2rem; height: 2rem; display: flex;
            align-items: center; justify-content: center; font-weight: 700;}}
.step .title {{font-size: 1.35rem; font-weight: 700;}}
.legend span {{display: inline-block; margin-right: .9rem; font-size: .85rem;}}
.legend i {{display: inline-block; width: .8rem; height: .8rem; border-radius: 3px; margin-right: .3rem;
           vertical-align: -1px;}}
div[data-testid="stMetric"] {{background: rgba(37,99,235,.06); border: 1px solid rgba(37,99,235,.18);
                              border-radius: 12px; padding: .55rem .8rem;}}
div[data-testid="stMetricValue"] {{font-size: 1.55rem;}}
section[data-testid="stSidebar"] h3 {{font-size: 1rem; margin: .9rem 0 .2rem;}}
.phone {{max-width: 380px; margin: 0 auto; border: 10px solid #111827; border-radius: 34px; background: #f3f4f6;
         padding: .9rem .7rem 1.2rem; min-height: 520px; box-shadow: 0 10px 30px rgba(0,0,0,.25); color: #111827;}}
.phone .bar {{text-align: center; font-weight: 700; font-size: .95rem; margin-bottom: .2rem;}}
.phone .num {{text-align: center; font-size: .78rem; opacity: .65; margin-bottom: .8rem;}}
.bubble {{background: #fff; border-radius: 16px 16px 16px 4px; padding: .6rem .75rem; margin: .45rem 0; font-size: .84rem;
          box-shadow: 0 1px 2px rgba(0,0,0,.12); line-height: 1.35;}}
.bubble .meta {{font-size: .7rem; opacity: .6; margin-top: .3rem;}}
.bubble.new {{border-left: 4px solid {ACCENT};}}
.badge {{display: inline-block; padding: .05rem .45rem; border-radius: 6px; font-size: .72rem; font-weight: 600;}}
.badge.sent {{background: #d3f9d8; color: #2b8a3e;}} .badge.demo {{background: #e7f5ff; color: #1971c2;}}
.badge.failed {{background: #ffe3e3; color: #c92a2a;}}
</style>"""

LEGEND = ('<div class="legend"><span><i style="background:#3cc83c"></i>all vehicles</span>'
          '<span><i style="background:#e62828"></i>LTV only</span>'
          '<span><i style="background:#ff9600"></i>other mix</span></div>')


def page(name: str) -> str:
    """Absolute path of a GUI page file (the app is also started from web/streamlit_app.py)."""
    return str(ROOT / "gui" / name)


def sample_videos() -> list[Path]:
    """Sample videos by file name (data/samples first; the same clip is listed once)."""
    found = {}
    for d in SAMPLE_DIRS:
        for p in sorted(d.glob("*.mp4")) if d.exists() else []:
            found.setdefault(p.name, p)
    return [found[k] for k in sorted(found)]


def is_web(weights: str) -> bool:
    """An .onnx model = the light version that runs on a CPU without PyTorch."""
    return str(weights).lower().endswith(".onnx")


def keep_settings() -> None:
    """Keep the sidebar values when a page without the sidebar widgets is shown (Streamlit would reset them)."""
    for k, v in DEFAULTS.items():
        st.session_state[k] = st.session_state.get(k, v)
    if not st.session_state["s_weights"]:
        order = ("best.pt", "best.onnx") if HAS_ULTRALYTICS else ("best.onnx", "best.pt")
        w = next((ROOT / "models" / n for n in order if (ROOT / "models" / n).exists()), None)
        st.session_state["s_weights"] = str(w) if w else "yolov8s.pt"
    web = is_web(st.session_state["s_weights"])
    if web != st.session_state.get("_web_mode", False):  # switched to / from the light ONNX model: its own image size
        st.session_state["s_imgsz"] = 640 if web else 960
    st.session_state["_web_mode"] = web


def settings() -> dict:
    s = {k[2:]: st.session_state.get(k, v) for k, v in DEFAULTS.items()}
    s["web"] = is_web(s["weights"])
    if not HAS_ULTRALYTICS:  # the trackers come with Ultralytics
        s.update(tracking="Off", wrongway=False, speed=False, plates=False, challans=False)
    s["direction"] = "coming" if "coming" in s["way"] else "going" if "going" in s["way"] else "both"
    s["challans"] = bool(s["challans"])
    s["plates"] = bool(s["plates"] or s["challans"])
    s["tracker"] = TRACKERS.get(s["tracking"])
    s["needs_tracking"] = bool(s["wrongway"] or s["speed"] or s["plates"])
    s["auto_tracker"] = s["needs_tracking"] and s["tracker"] is None
    if s["auto_tracker"]:
        s["tracker"] = "botsort"
    return s


def hero(title: str, subtitle: str, chips: bool = True) -> None:
    s = settings()
    html = ""
    if chips:
        feats = [("🎯 Tracking", s["tracker"] is not None), ("↩️ Wrong way", s["wrongway"]),
                 ("⏱️ Speed", s["speed"]), ("🔢 Plates", s["plates"]), ("🧾 E-challan", s["challans"])]
        html = "".join(f'<span class="chip {"" if on else "off"}">{t}{" on" if on else " off"}</span>' for t, on in feats)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{html}</div>', unsafe_allow_html=True)


def step(num: int, title: str) -> None:
    st.markdown(f'<div class="step"><div class="num">{num}</div><div class="title">{title}</div></div>',
                unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the detection model ...")
def get_detector(weights: str, conf: float, imgsz: int) -> VehicleDetector:
    return VehicleDetector(weights, conf=conf, imgsz=imgsz, bike_assist="yolov8s.pt", bike_conf=0.25)


def device_text() -> str:
    try:
        import torch

        return f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU (no CUDA GPU found)"
    except Exception:
        return "unknown"


def runs() -> list[Path]:
    """Result folders of earlier GUI runs, newest first."""
    if not OUT.exists():
        return []
    out = [p.parent for p in OUT.glob("*/summary.json") if p.parent.name != "uploads"]
    return sorted(out, key=lambda p: (p / "summary.json").stat().st_mtime, reverse=True)


def summary(run: Path) -> dict:
    return json.loads((run / "summary.json").read_text(encoding="utf-8"))


def lane_configs() -> list[Path]:
    """Saved lane configs (one per camera / video) in configs/auto/."""
    return sorted(p for p in LANES_DIR.glob("*.json") if not p.stem.endswith("_geom"))


def save_lanes(cfg_path: Path, layout, meta: dict) -> None:
    """Write a lane config + its picture, keeping the lane table in `meta` in step with the layout."""
    import cv2

    from wld.autolanes import AutoLaneResult, save_result
    from wld.lanes import LaneLayout, rule_text

    cfg_path = Path(cfg_path)
    old = {l["id"]: l for l in meta.get("lanes", [])}
    meta["lanes"] = [dict(old.get(l.id, {"vehicles_seen": None}), id=l.id, name=l.label, rule=rule_text(l.allowed),
                          direction=l.direction, speed_limit_kmh=l.speed_limit) for l in layout.lanes]
    if cfg_path.exists():  # new lanes for the same camera keep the speed calibration
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not layout.calibration:
            layout.calibration = dict(saved.get("calibration") or {})
        if not layout.zones and saved.get("exempt_zones"):  # ... and its exempt zones (bus stops)
            layout.zones = LaneLayout.load(cfg_path).zones
    bg_path = cfg_path.with_name(cfg_path.stem + "_background.jpg")
    bg = cv2.imread(str(bg_path)) if bg_path.exists() else None
    if bg is not None:
        save_result(AutoLaneResult(layout, meta, [], bg), cfg_path)
    else:  # config without a saved road picture: rules only, picture unchanged
        cfg_path.write_text(json.dumps(dict(layout.to_dict(), auto=meta), indent=2), encoding="utf-8")
