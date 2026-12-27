"""Simple local GUI: upload a video -> mark the lanes -> wrong-lane violations.

    conda activate Lane_voilation
    cd <the unzipped wrong_lane_detection folder>
    streamlit run lane_gui.py          # then open http://localhost:8501
    (Windows: double-click run_gui.bat)

See GUI_README.md for setup and details.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from wld.autolanes import DIRECTION_LABEL, AutoLaneResult, LanesNotFound, auto_lanes, save_result
from wld.classes import CLASSES
from wld.detector import VehicleDetector
from wld.engine import h264_copy, run_video
from wld.lanes import Lane, LaneLayout, rule_text

ROOT = Path(__file__).resolve().parent
LANES_DIR = ROOT / "configs/auto"
OUT = ROOT / "outputs_gui"
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "m4v"]
DIRECTION_TEXT = {"coming": "toward camera", "going": "away from camera"}
# fixed settings (no longer in the sidebar):
DRIVING_SIDE = "right"  # right-hand traffic (UA-DETRAC, China); "left" for Pakistan. Only used by automatic lanes
OPEN_LANES = 2          # new lanes start as: L1, L2 open to all, L3+ LTV only (proposal rule) - edit in the table
MANUAL_4 = "manual lane marking (4 corners per lane)"
LANE_COLORS = [(255, 160, 0), (60, 200, 60), (0, 140, 255), (200, 0, 200), (0, 200, 255), (255, 255, 0)]
ACCENT = "#2563EB"

st.set_page_config(page_title="Wrong-Lane Detection", page_icon="🚦", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}}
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
</style>""", unsafe_allow_html=True)


def step(num: int, title: str) -> None:
    st.markdown(f'<div class="step"><div class="num">{num}</div><div class="title">{title}</div></div>',
                unsafe_allow_html=True)


LEGEND = ('<div class="legend"><span><i style="background:#3cc83c"></i>all vehicles</span>'
          '<span><i style="background:#e62828"></i>LTV only</span>'
          '<span><i style="background:#ff9600"></i>other mix</span></div>')


@st.cache_resource(show_spinner="Loading the detection model ...")
def get_detector(weights: str, conf: float, imgsz: int) -> VehicleDetector:
    return VehicleDetector(weights, conf=conf, imgsz=imgsz)


def device_text() -> str:
    try:
        import torch

        return f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU (no CUDA GPU found)"
    except Exception:
        return "unknown"


def lane_files(stem: str):
    return (LANES_DIR / f"{stem}.json", LANES_DIR / f"{stem}_preview.jpg",
            LANES_DIR / f"{stem}_background.jpg", LANES_DIR / f"{stem}_geom.json")


def video_info(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {"fps": fps, "frames": n, "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    info["seconds"] = n / fps if fps else 0
    return info


def video_frame(path, index):
    """One real (sharp) frame of the video."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def clearest_frame(path, detector, n=20):
    """Index of the frame (of n spread over the video) with the fewest vehicles: best view of the road to mark on."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    best, best_n = 0, None
    for i in np.linspace(0, total - 1, min(n, total)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        k = sum(1 for d in detector(f) if d.y2 > 0.3 * f.shape[0])  # vehicles on the near part of the road
        if best_n is None or k < best_n:
            best, best_n = int(i), k
    cap.release()
    return best, total


def snap_bottom(poly, h, margin=0.06):
    """Corners within `margin` of the bottom edge go onto it. Vehicles there are judged by the bottom of their
    box, which is at the image edge - a lane that stops a few pixels short would miss them."""
    poly = np.asarray(poly, float).copy()
    poly[poly[:, 1] >= (1 - margin) * h, 1] = h - 1
    return poly


def corner_order(pts):
    """Corners in order around their centre, so any click order gives a proper (non-crossing) lane shape."""
    p = np.asarray(pts, float)
    c = p.mean(axis=0)
    return p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]


# ------------------------------------------------------------------ settings
with st.sidebar:
    st.header("⚙️ Settings")
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.4, 0.05,
                     help="Lower = more vehicles found, higher = fewer false boxes.")
    way = st.radio("Traffic to check (automatic lanes)",
                   ["One way: coming toward the camera", "One way: going away from the camera", "Both directions"],
                   help="Only used by 🤖 Automatic lane detection: lanes (L1, L2, ...) are made only for this "
                        "direction and the other side of the road is ignored. Manually marked lanes are always "
                        "exactly the lanes you mark.")
    direction = "coming" if "coming" in way else "going" if "going" in way else "both"
    show_outside = st.checkbox("Show vehicles outside the lanes", False,
                               help="Off: the result video only boxes vehicles inside your lanes (other side of the "
                                    "road, pavements and parking are not shown). They are never checked either way.")
    with st.expander("Advanced"):
        has_torch = importlib.util.find_spec("ultralytics") is not None  # light web install has no PyTorch/Ultralytics
        order = ("best.pt", "best.onnx") if has_torch else ("best.onnx", "best.pt")
        default_w = next((ROOT / "models" / n for n in order if (ROOT / "models" / n).exists()), None)
        weights = st.text_input("Model weights", str(default_w) if default_w else "yolov8s.pt",
                                help="models/best.pt or best.onnx = the trained Bike/LTV/HTV model; yolov8s.pt = COCO baseline")
        web_mode = weights.lower().endswith(".onnx")  # ONNX model = light web version running on a CPU
        imgsz = st.selectbox("Image size", [640, 960] if web_mode else [640, 960, 1280], 0 if web_mode else 1,
                             help="Larger finds small, far vehicles better (slower).")
    st.caption(f"Running on: {'CPU (ONNX Runtime, web version)' if web_mode else device_text()}")

if not Path(weights).exists() and Path(weights).parent != Path("."):
    st.error(f"Model weights not found: {weights}")
    st.stop()
det = get_detector(weights, conf, imgsz)

# ------------------------------------------------------------------ header
st.title("🚦 Wrong-Lane Detection")
st.markdown('<div class="app-sub">Detects Bikes, LTVs and HTVs and raises an alarm when a vehicle stays in a lane '
            'its class may not use.</div>', unsafe_allow_html=True)
progress_box = st.empty()


def show_progress(video_ok: bool, lanes_ok: bool, result_ok: bool) -> None:
    parts = [("1 Upload video", video_ok), ("2 Mark lanes & rules", lanes_ok), ("3 Detect violations", result_ok)]
    now = next((i for i, (_, ok) in enumerate(parts) if not ok), None)
    html = "".join(f'<span class="{"done" if ok else "now" if i == now else ""}">{"✓ " if ok else ""}{t}</span>'
                   for i, (t, ok) in enumerate(parts))
    progress_box.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ 1. video
step(1, "Upload a video")
up = st.file_uploader("Traffic video from a fixed camera looking along the road", type=VIDEO_TYPES)
SAMPLE_DIR = ROOT / "data/samples"
samples = sorted(SAMPLE_DIR.glob("*.mp4")) if SAMPLE_DIR.exists() else []
sample = None
if samples:
    pick = st.selectbox("...or try a sample video", ["(none)"] + [p.name for p in samples])
    if pick != "(none)":
        sample = SAMPLE_DIR / pick
if up is None and sample is None:
    show_progress(False, False, False)
    st.info("Upload a video or pick a sample to start.")
    st.stop()
if up is not None:
    video = OUT / "uploads" / up.name
    video.parent.mkdir(parents=True, exist_ok=True)
    if not video.exists() or video.stat().st_size != up.size:
        video.write_bytes(up.getbuffer())
    video_name = up.name
else:
    video, video_name = sample, sample.name
vi = video_info(video)
st.caption(f"🎞️ **{video_name}** · {vi['seconds']:.1f} s · {vi['fps']:g} fps · {vi['w']}×{vi['h']} · {vi['frames']} frames")

stem = Path(video).stem
cfg_path, prev_path, bg_path, geom_path = lane_files(stem)
mode_key, polys_key = f"lane_mode_{stem}", f"polys_{stem}"
# every click picture gets a never-reused key: a reused key would hand back its old click and re-add points that
# were undone or cleared
ver_key = f"clickver_{stem}"


def new_click_picture():
    st.session_state[ver_key] = st.session_state.get(ver_key, 0) + 1


def open_manual():
    st.session_state[mode_key] = "manual"
    st.session_state.setdefault(polys_key, [])
    new_click_picture()


def watch_traffic(text):
    """Run the automatic lane finder; returns (result or None, meta, background)."""
    bar = st.progress(0.0, text=text)

    def progress(n, total):
        if total and n % 20 < 2:
            bar.progress(min(1.0, n / total), text=f"{text} frame {n}/{total}")

    try:
        res = auto_lanes(video, det, driving_side=DRIVING_SIDE, open_lanes=OPEN_LANES, progress=progress,
                         direction=direction)
        res.meta["weights"] = weights
        return res, res.meta, res.frame
    except LanesNotFound as e:  # no usable lanes, but the road geometry is known
        e.meta["weights"] = weights
        e.meta["error"] = str(e)
        return None, e.meta, e.background
    except ValueError as e:
        st.error(f"Not enough moving traffic to find the road: {e}")
        st.stop()
    finally:
        bar.empty()


def save_layout(layout: LaneLayout, meta: dict) -> None:
    """Write a lane config + picture, keeping the lane table in `meta` in step with the layout."""
    old = {l["id"]: l for l in meta.get("lanes", [])}
    meta["lanes"] = [dict(old.get(l.id, {"direction": None, "vehicles_seen": None}), id=l.id, name=l.label,
                          rule=rule_text(l.allowed)) for l in layout.lanes]
    bg = cv2.imread(str(bg_path)) if bg_path.exists() else None
    if bg is not None:
        save_result(AutoLaneResult(layout, meta, [], bg), cfg_path)
    else:  # config without a saved road picture: rules only, picture unchanged
        cfg_path.write_text(json.dumps(dict(layout.to_dict(), auto=meta), indent=2), encoding="utf-8")


# ------------------------------------------------------------------ 2. lanes
step(2, "Mark the lanes and their rules")
cached = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else None
auto = (cached or {}).get("auto", {})
if f"opened_{stem}" not in st.session_state:  # manual marking is open by default for every new video
    st.session_state[f"opened_{stem}"] = True
    open_manual()
b_manual, b_auto = st.columns(2)
if b_manual.button("✏️ Manual lane marking", type="primary", width="stretch",
                   help="You choose how many lanes, then click the 4 corners of each lane, lane by lane."):
    open_manual()
run_auto = b_auto.button("🤖 Automatic lane detection", width="stretch",
                         help="Watches the traffic and works out the lanes by itself (needs busy traffic).")
stale = (cached is not None and auto.get("confidence") in ("high", "low") and not auto.get("rules_edited")
         and (Path(str(auto.get("weights", ""))).name != Path(weights).name  # name only: paths differ per PC
              or auto.get("direction_mode", "both") != direction))
stale_note = st.empty()
if stale:
    stale_note.warning("Settings changed since these lanes were found - run automatic lane detection again.")

if run_auto:
    stale_note.empty()
    st.session_state.pop(mode_key, None)
    st.session_state.pop(polys_key, None)
    res, meta, bg = watch_traffic("Watching the traffic ...")
    LANES_DIR.mkdir(parents=True, exist_ok=True)
    if res is not None:
        save_result(res, cfg_path)
        geom_path.unlink(missing_ok=True)
        cached = json.loads(cfg_path.read_text(encoding="utf-8"))
        auto = cached["auto"]
    else:  # keep geometry so the lanes can be marked by hand; existing lanes stay as they are
        geom_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        open_manual()
        st.warning(f"No usable lanes in the traffic ({meta.get('error', 'too little traffic')}). Please mark the "
                   "lanes yourself below" + (" - your previous lanes are kept until you do." if cached else "."))

# ---- manual lane marking
if st.session_state.get(mode_key) == "manual":
    frame_key, total_key = f"markframe_{stem}", f"markframes_{stem}"
    if total_key not in st.session_state:  # a real, sharp frame with as few vehicles as possible
        with st.spinner("Finding a clear view of the road ..."):
            st.session_state[frame_key], st.session_state[total_key] = clearest_frame(video, det)
    with st.container(border=True):
        st.markdown("#### ✏️ Manual lane marking")
        if cached is not None:
            st.caption("This video already has saved lanes (shown below). Mark new ones here to replace them, or "
                       "press **Cancel** to keep them.")
        c1, c2 = st.columns([3, 1])
        c1.slider("Picture to mark on (video frame)", 0, max(1, st.session_state[total_key] - 1), key=frame_key,
                  help="Starts at the frame with the fewest vehicles. Pick one where the lane lines are easy to see "
                       "- your points stay when you change the picture.")
        n_lanes = int(c2.number_input("Number of lanes", 1, 12, 3, key=f"nlanes_{stem}"))
        with st.expander("How to mark", expanded=cached is None):
            st.markdown(
                "- Click the **4 corners of lane 1** (any order), then the 4 corners of lane 2, and so on. Lanes are "
                "numbered in the order you mark them: **start with the kerb (slow) lane**.\n"
                "- Put the **bottom corners on the bottom edge** of the picture (corners close to it snap onto it) and "
                "the **top corners as far up the road as you can still see the lane lines** - a vehicle is only "
                "checked while it is inside a marked lane.\n"
                "- Neighbouring lanes should share their edge: click the same painted line.\n"
                f"- New lanes start as: L1-L{OPEN_LANES} all vehicles, the rest LTV only. Change any lane in the "
                "rules table after pressing **Use these lanes**.")
        polys = st.session_state.setdefault(polys_key, [])  # list of point lists; only the last can be unfinished
        done = [p for p in polys if len(p) == 4]
        cur = polys[-1] if polys and len(polys[-1]) < 4 else []
        if len(done) < n_lanes:
            st.info(f"**Lane {len(done) + 1} of {n_lanes}:** click corner {len(cur) + 1} of 4.")
        else:
            st.success(f"All {n_lanes} lanes marked - check the picture, then press **Use these lanes**.")
        mark_frame = video_frame(video, st.session_state[frame_key])
        if mark_frame is None:
            st.error(f"Cannot read frame {st.session_state[frame_key]} of {video}")
            st.stop()
        img = mark_frame.copy()
        h, w = img.shape[:2]
        overlay = img.copy()
        for i, p in enumerate(done):
            cv2.fillPoly(overlay, [snap_bottom(corner_order(p), h).round().astype(np.int32)], LANE_COLORS[i % len(LANE_COLORS)])
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        for i, p in enumerate(done):
            q = snap_bottom(corner_order(p), h).round().astype(np.int32)
            cv2.polylines(img, [q], True, (255, 255, 255), 2, cv2.LINE_AA)
            cx, cy = q.mean(axis=0).astype(int)
            cv2.putText(img, f"L{i + 1}", (int(cx) - 14, int(cy) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, f"L{i + 1}", (int(cx) - 14, int(cy) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)
        for a, b in zip(cur[:-1], cur[1:]):  # the lane being marked
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 255), 2, cv2.LINE_AA)
        for x, y in cur:
            cv2.circle(img, (int(x), int(y)), 6, (0, 255, 255), -1)
        # fit the column (a fixed width gets cut off in narrow windows); clicks come back in displayed pixels
        val = streamlit_image_coordinates(img[:, :, ::-1], width="stretch",
                                          key=f"img4_{stem}_{st.session_state.get(ver_key, 0)}")
        if val and len(done) < n_lanes:
            if not polys or len(polys[-1]) == 4:
                polys.append([])
            polys[-1].append((val["x"] * w / (val.get("width") or w), val["y"] * h / (val.get("height") or h)))
            new_click_picture()
            st.rerun()
        m1, m2, m3, m4 = st.columns(4)
        if m1.button("↶ Undo last point", width="stretch") and polys:
            polys[-1].pop()
            if not polys[-1]:
                polys.pop()
            new_click_picture()
            st.rerun()
        if m2.button("🧹 Clear all lanes", width="stretch"):
            st.session_state[polys_key] = []
            new_click_picture()
            st.rerun()
        if m3.button("✖ Cancel", width="stretch"):
            st.session_state.pop(mode_key, None)
            st.session_state.pop(polys_key, None)
            new_click_picture()
            st.rerun()
        if m4.button("✔ Use these lanes", type="primary", width="stretch"):
            if len(done) < n_lanes:
                st.error(f"Only {len(done)} of {n_lanes} lanes are complete - finish them or lower the number of lanes.")
                st.stop()
            lanes = [Lane(i + 1, snap_bottom(corner_order(p), h).round().astype(np.int32),
                          set(CLASSES) if i + 1 <= OPEN_LANES else {"LTV"}, f"L{i + 1}")
                     for i, p in enumerate(done[:n_lanes])]
            layout = LaneLayout(lanes, (w, h), grace_seconds=10.0, max_missed_frames=5, name=f"{stem}_manual")
            base = auto if cached is not None else (json.loads(geom_path.read_text(encoding="utf-8")) if geom_path.exists() else {})
            meta = {k: v for k, v in base.items() if k in ("typical_lane_time_s", "suggested_grace_s", "video", "fps", "weights")}
            meta.update(lanes_from=MANUAL_4, confidence="user", driving_side=DRIVING_SIDE, open_lanes=OPEN_LANES,
                        lanes=[{"id": l.id, "direction": None, "vehicles_seen": None} for l in lanes])
            LANES_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(bg_path), mark_frame)  # the lane picture is drawn on the same sharp frame
            save_layout(layout, meta)
            geom_path.unlink(missing_ok=True)
            st.session_state.pop(mode_key, None)
            st.session_state.pop(polys_key, None)
            new_click_picture()
            st.rerun()

result = st.session_state.get("result")
has_result = bool(result and Path(result).name == stem and (Path(result) / "summary.json").exists())
show_progress(True, cached is not None, has_result and cached is not None)
if cached is None:
    st.stop()

# ---- current lanes + editable rules
with st.container(border=True):
    st.markdown("#### 🛣️ Lanes in use")
    left, right = st.columns([3, 2], gap="medium")
    if prev_path.exists():
        left.image(str(prev_path))
        left.markdown(LEGEND, unsafe_allow_html=True)
    with right:
        conf_level = auto.get("confidence")
        if conf_level == "high":
            mode = auto.get("direction_mode", "both")
            n_used = sum(g.get("vehicles_followed", 0) for g in auto.get("directions", {}).values())
            st.success(f"🤖 Found automatically from **{n_used} moving vehicles**"
                       + (f" (one way: traffic {DIRECTION_LABEL[mode]})." if mode != "both" else " (both directions)."))
        elif conf_level == "user":
            st.success(f"✏️ Marked by hand: **{len(auto.get('lanes', []))} lanes**.")
        else:
            st.warning("🤖 **Low confidence:** not enough main-road traffic close to the camera to be sure of the "
                       "lanes. Check the picture - if it is wrong, use **✏️ Manual lane marking**.")
        lt = auto.get("typical_lane_time_s")
        if lt:
            st.caption(f"Vehicles stay inside one lane area for about {lt['median']} s in this view "
                       f"(90%: {lt['p90']} s).")

    st.markdown("**Lane rules** - tick which vehicles may use each lane (you can also rename a lane). Tick **🗑** to "
                "remove a lane that was added or detected wrongly. Then press **Save lane rules**.")
    lay = LaneLayout.load(cfg_path)
    info = {l["id"]: l for l in auto.get("lanes", [])}
    rows = [{"id": l.id, "lane": l.label, "direction": DIRECTION_TEXT.get(info.get(l.id, {}).get("direction"), "-"),
             **{c: c in l.allowed for c in CLASSES}, "rule": rule_text(l.allowed),
             "vehicles seen": "-" if info.get(l.id, {}).get("vehicles_seen") is None else str(info[l.id]["vehicles_seen"]),
             "delete": False}
            for l in lay.lanes]
    extra = [c for c in ("direction", "vehicles seen") if any(r[c] != "-" for r in rows)]  # automatic lanes only
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, key=f"rules_{stem}_{cfg_path.stat().st_mtime_ns}",
        disabled=["id", "direction", "rule", "vehicles seen"],
        column_order=["delete", "lane", *CLASSES, "rule", *extra],
        column_config={"lane": st.column_config.TextColumn("lane", help="lane name (editable)"),
                       **{c: st.column_config.CheckboxColumn(c, help=f"{c} may use this lane", width="small") for c in CLASSES},
                       "delete": st.column_config.CheckboxColumn(
                           "🗑", width="small",
                           help="tick, then press Save, to remove a lane that was added or detected wrongly")})
    if msg := st.session_state.pop(f"lane_msg_{stem}", None):
        st.success(msg)
    if st.button("💾 Save lane rules", type="primary"):
        gone = [r for _, r in edited.iterrows() if bool(r["delete"])]
        keep = [r for _, r in edited.iterrows() if not bool(r["delete"])]
        bad = [r["lane"] for r in keep if not any(bool(r[c]) for c in CLASSES)]
        if not keep:
            st.error("At least one lane must stay - to start again use ✏️ Manual lane marking.")
        elif bad:
            st.error(f"Tick at least one vehicle class for: {', '.join(bad)}")
        else:
            for r in keep:
                lane = lay.lane(int(r["id"]))
                lane.allowed = {c for c in CLASSES if bool(r[c])}
                lane.name = str(r["lane"]).strip() or lane.name
            if gone:
                lay = LaneLayout([lay.lane(int(r["id"])) for r in keep], lay.frame_size, lay.grace_seconds,
                                 lay.max_missed_frames, lay.name)
                st.session_state[f"lane_msg_{stem}"] = (
                    f"Deleted {', '.join(str(r['lane']) for r in gone)} - {len(keep)} lane(s) left. "
                    "Run **Detect violations** again to use the new lanes.")
            else:
                st.session_state[f"lane_msg_{stem}"] = "Lane rules saved."
            save_layout(lay, dict(auto, rules_edited=True))
            st.rerun()

# ------------------------------------------------------------------ 3. violations
step(3, "Detect violations")
suggested = float(auto.get("suggested_grace_s") or 3.0)
g1, g2 = st.columns([3, 1])
grace = g1.slider("Grace period (s): how long a vehicle may stay in a lane not allowed for its class", 0.5, 15.0,
                  min(15.0, max(0.5, round(suggested * 2) / 2)), 0.5,
                  help="10 s is the policy for slow traffic / long views. In these videos vehicles cross the view in "
                       "a few seconds, so the suggested value is 40% of the time vehicles stay in one lane area.")
stride = int(g2.number_input("Use every Nth frame", 1, 5, 3 if web_mode else 1, help="2 = twice as fast, slightly less exact."))
max_frames = 0
if web_mode:  # free web hosting runs on a shared CPU: keep each run short
    max_s = g1.number_input("Check only the first N seconds of the video (free web version runs on a slow CPU)",
                            5, 300, 20, 5)
    max_frames = int(max_s * vi["fps"])
g1.caption(f"Suggested for this video: {suggested:g} s")

if st.button("▶ Detect violations", type="primary", width="stretch"):
    layout = LaneLayout.load(cfg_path)
    bar = st.progress(0.0, text="Detecting ...")

    def det_progress(n, total):
        if total and n % 10 < stride:
            bar.progress(min(1.0, n / total), text=f"Frame {n}/{total}")

    res = run_video(video, layout, OUT, det, grace=grace, stride=stride, save_video=True, progress=det_progress,
                    show_outside=show_outside, max_frames=max_frames)
    bar.progress(1.0, text="Making a browser-playable video ...")
    h264_copy(res.out_dir / "annotated.mp4")
    bar.empty()
    st.session_state["result"] = str(res.out_dir)
    st.rerun()

if has_result:
    rd = Path(result)
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    names = {l.id: l.label for l in LaneLayout.load(cfg_path).lanes}
    with st.container(border=True):
        m = st.columns(4)
        m[0].metric("🚨 Violations", s["violations"])
        m[1].metric("Video length", f"{s['duration_s']:.0f} s")
        m[2].metric("Detection speed", f"{s['inference_fps']:.0f} FPS")
        m[3].metric("Grace period", f"{s['grace_seconds']:g} s")
        df = pd.read_csv(rd / "violations.csv")
        vcol, rcol = st.columns([3, 2], gap="medium")
        playable = rd / "annotated_h264.mp4"
        vcol.video(str(playable if playable.exists() else rd / "annotated.mp4"))
        with rcol:
            if df.empty:
                st.success("No violations: no vehicle stayed in a lane not allowed for its class longer than the "
                           "grace period.")
                near = s.get("longest_restricted_stay")
                if near:
                    st.markdown(f"**Closest cases** - shorter than the grace period ({s['grace_seconds']:g} s):")
                    st.dataframe(pd.DataFrame([{"lane": k, "class": "/".join(v["classes"]), "from (s)": v["from_s"],
                                                "stayed (s)": v["seconds"]} for k, v in near.items()]), hide_index=True)
                    st.caption("A vehicle only counts while most of its box is inside a marked lane. Mark lanes "
                               "further up the road or lower the grace period if these should be violations.")
                elif near is not None:
                    st.caption("No vehicle of a not-allowed class was ever inside a lane where it is not allowed.")
            else:
                df.insert(2, "lane_name", df["lane"].map(names))
                for _, r in df.iterrows():
                    st.error(f"**#{r['event_id']} {r['vehicle_classes']} in lane {r['lane_name']}** - "
                             f"{r['start_s']:.1f}-{r['end_s']:.1f} s (alarm at {r['alert_s']:.1f} s)")
                st.download_button("⬇ Download violations (CSV)", (rd / "violations.csv").read_bytes(),
                                   file_name=f"{stem}_violations.csv", mime="text/csv", width="stretch")
        if not df.empty:
            st.markdown("**Snapshots**")
            cols = st.columns(3)
            for i, (_, r) in enumerate(df.iterrows()):
                snap = rd / str(r["snapshot"])
                if snap.exists():
                    cols[i % 3].image(str(snap), caption=f"#{r['event_id']} {r['vehicle_classes']} in lane "
                                                         f"{r['lane_name']} at {r['alert_s']} s")
        st.caption(f"Saved in {rd}")
