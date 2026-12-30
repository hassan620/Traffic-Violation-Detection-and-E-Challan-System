"""Detect page: upload a video -> mark the lanes and their rules -> detect violations (+ optional features)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from gui.common import (DIRECTION_CHOICES, DIRECTION_TEXT, LANES_DIR, LEGEND, OUT, get_detector, hero, page,
                        sample_videos, save_lanes, settings, step)
from wld.autolanes import DIRECTION_LABEL, LanesNotFound, auto_lanes, save_result
from wld.classes import CLASSES
from wld.engine import h264_copy, run_video
from wld.lanes import Lane, LaneLayout, rule_text

VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "m4v"]
# fixed settings (no longer in the sidebar):
DRIVING_SIDE = "right"  # right-hand traffic (UA-DETRAC, China); "left" for Pakistan. Only used by automatic lanes
OPEN_LANES = 2          # new lanes start as: L1, L2 open to all, L3+ LTV only (proposal rule) - edit in the table
MANUAL_4 = "manual lane marking (4 corners per lane)"
LANE_COLORS = [(255, 160, 0), (60, 200, 60), (0, 140, 255), (200, 0, 200), (0, 200, 255), (255, 255, 0)]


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


@st.cache_data(show_spinner=False, max_entries=6)
def video_frame(path, index):
    """One real (sharp) frame of the video (cached: every click redraws the marking picture)."""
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


S = settings()
conf, direction, show_outside, tracker = S["conf"], S["direction"], S["outside"], S["tracker"]
weights, imgsz = S["weights"], int(S["imgsz"])
if not Path(weights).exists() and Path(weights).parent != Path("."):
    st.error(f"Model weights not found: {weights}")
    st.stop()
det = get_detector(weights, conf, imgsz)
if getattr(det, "cpu_fallback", False):
    st.warning("⚠️ The GPU is out of memory - another program is using it (for example a local AI model server). "
               "Detection runs on the **CPU** now, which is much slower. Close that program and restart the GUI to "
               "use the GPU again.")

# ------------------------------------------------------------------ header
hero("🚦 Traffic Violation Detection & E-Challan System", "Detects Bikes, LTVs and HTVs and raises an alarm when a vehicle stays in a lane its "
     "class may not use - plus wrong-way driving, speeding, number plates and e-challans when switched on.")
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
sample = None
last_video = st.session_state.get("last_video")  # survives page changes (widget values do not)
if samples := {p.name: p for p in sample_videos()}:
    options = ["(none)", *samples]
    start = options.index(Path(last_video).name) if last_video and Path(last_video).name in samples else 0
    sample = samples.get(st.selectbox("...or try a sample video", options, index=start, key="sample_video",
                                      help="An uploaded video is used first."))
if up is None and sample is None and last_video and Path(last_video).exists():
    sample = Path(last_video)  # back from another page (e.g. E-challans): show the same video and its results
if up is None and sample is None:
    show_progress(False, False, False)
    st.info("Upload a video or pick a sample to start.")
    st.stop()
if up is not None:
    video, video_name = OUT / "uploads" / up.name, up.name
    video.parent.mkdir(parents=True, exist_ok=True)
    if not video.exists() or video.stat().st_size != up.size:
        video.write_bytes(up.getbuffer())
else:
    video, video_name = sample, sample.name
st.session_state["last_video"] = str(video)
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
    """Write a lane config + picture (shared with the Dashboard's rules tab)."""
    save_lanes(cfg_path, layout, meta)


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
        # fixed key: the picture stays on screen between clicks (a new key per click made it vanish and reappear).
        # A click is told apart from the old one the widget still remembers by its time stamp.
        val = streamlit_image_coordinates(img[:, :, ::-1], width="stretch", key=f"img5_{stem}")
        click_id = (val.get("unix_time"), val["x"], val["y"]) if val else None
        if val and click_id != st.session_state.get(f"lastclick_{stem}") and len(done) < n_lanes:
            st.session_state[f"lastclick_{stem}"] = click_id
            if not polys or len(polys[-1]) == 4:
                polys.append([])
            polys[-1].append((val["x"] * w / (val.get("width") or w), val["y"] * h / (val.get("height") or h)))
            st.rerun()
        elif val:
            st.session_state[f"lastclick_{stem}"] = click_id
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
            meta["mark_sec"] = round(int(st.session_state[frame_key]) / (vi["fps"] or 30.0), 3)  # for camera stabilization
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

    st.markdown("**Lane rules** - tick which vehicles may use each lane (you can also rename a lane) and set its "
                "**direction of travel** (used by wrong-way detection). Tick **🗑** to remove a lane that was added "
                "or detected wrongly. Then press **Save lane rules**.")
    lay = LaneLayout.load(cfg_path)
    info = {l["id"]: l for l in auto.get("lanes", [])}
    rows = [{"id": l.id, "lane": l.label, "direction": DIRECTION_TEXT.get(l.direction, "learn from traffic"),
             **{c: c in l.allowed for c in CLASSES}, "rule": rule_text(l.allowed),
             "vehicles seen": "-" if info.get(l.id, {}).get("vehicles_seen") is None else str(info[l.id]["vehicles_seen"]),
             "delete": False}
            for l in lay.lanes]
    extra = ["vehicles seen"] if any(r["vehicles seen"] != "-" for r in rows) else []  # automatic lanes only
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, key=f"rules_{stem}_{cfg_path.stat().st_mtime_ns}",
        disabled=["id", "rule", "vehicles seen"],
        column_order=["delete", "lane", *CLASSES, "rule", "direction", *extra],
        column_config={"lane": st.column_config.TextColumn("lane", help="lane name (editable)"),
                       **{c: st.column_config.CheckboxColumn(c, help=f"{c} may use this lane", width="small") for c in CLASSES},
                       "direction": st.column_config.SelectboxColumn(
                           "direction", options=list(DIRECTION_CHOICES), required=True,
                           help="Direction of travel in this lane, for wrong-way detection. 'learn from traffic' = "
                                "taken from the first vehicles that drive through the lane."),
                       "delete": st.column_config.CheckboxColumn(
                           "🗑", width="small",
                           help="tick, then press Save, to remove a lane that was added or detected wrongly")})
    if lay.zones:
        st.caption("🟦 Exempt zones: " + "; ".join(f"**{z.name}** - {', '.join(c for c in CLASSES if c in z.allowed)} never "
                                                 "flagged inside it" for z in lay.zones)
                   + ". Set in the lane file (`exempt_zones`, docs/GUIDE.md section 11).")
    if msg := st.session_state.pop(f"lane_msg_{stem}", None):
        st.success(msg)
    d1, d2, d3 = st.columns([2, 1, 2], vertical_alignment="bottom")
    all_dir = d1.selectbox("Traffic direction of all lanes", list(DIRECTION_CHOICES), key=f"alldir_{stem}",
                           help="Sets the direction column for every lane at once. Wrong way = a vehicle moving "
                                "against its lane's traffic: if the traffic comes toward the camera, a vehicle moving "
                                "away from the camera is on the wrong way (and the other way round).")
    if d2.button("Apply to all lanes", width="stretch"):
        for l in lay.lanes:
            l.direction = DIRECTION_CHOICES[all_dir]
        save_layout(lay, dict(auto, rules_edited=True))
        st.session_state[f"lane_msg_{stem}"] = f"All lanes: traffic {all_dir}."
        st.rerun()
    d3.caption("**Wrong way** = moving against the lane's traffic direction. Traffic toward the camera → a vehicle "
               "moving away is wrong-way. Changing lanes or standing still never counts.")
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
                lane.direction = DIRECTION_CHOICES.get(str(r["direction"]))
            if gone:
                lay = LaneLayout([lay.lane(int(r["id"])) for r in keep], lay.frame_size, lay.grace_seconds,
                                 lay.max_missed_frames, lay.name, dict(lay.calibration), lay.zones)
                st.session_state[f"lane_msg_{stem}"] = (
                    f"Deleted {', '.join(str(r['lane']) for r in gone)} - {len(keep)} lane(s) left. "
                    "Run **Detect violations** again to use the new lanes.")
            else:
                st.session_state[f"lane_msg_{stem}"] = "Lane rules saved."
            save_layout(lay, dict(auto, rules_edited=True))
            st.rerun()

    with st.expander("📏 Speed calibration (for speed estimation)", expanded=bool(S["speed"]) and not lay.calibration):
        st.markdown("Speeds need two real distances for this camera. Measure the road length once, e.g. in **Google "
                    "Maps → right-click → Measure distance** between a landmark at the **bottom** edge of your lanes "
                    "and one at their **top** edge. Speeds scale with this number.")
        cal = lay.calibration or {}
        k1, k2, k3 = st.columns([1, 1, 1])
        lw = k1.number_input("Lane width (m)", 2.5, 5.0, float(cal.get("lane_width_m") or 3.5), 0.05,
                             key=f"lw_{stem}", help="Pakistan: about 3.5-3.65 m on highways, 3.0-3.5 m in cities.")
        rl = k2.number_input("Road length covered by the lanes (m)", 0.0, 500.0, float(cal.get("road_length_m") or 0.0),
                             1.0, key=f"rl_{stem}", help="0 = not calibrated (speed estimation stays off).")
        k3.write("")
        if k3.button("💾 Save calibration", width="stretch"):
            lay.calibration = {"lane_width_m": float(lw), "road_length_m": float(rl)} if rl > 0 else {}
            save_layout(lay, dict(auto))
            st.session_state[f"lane_msg_{stem}"] = "Speed calibration saved." if rl > 0 else "Speed calibration removed."
            st.rerun()
        if cal.get("road_length_m"):
            st.caption(f"Saved: lane width {cal.get('lane_width_m', 3.5)} m, road length {cal['road_length_m']} m.")

# ------------------------------------------------------------------ 3. violations
step(3, "Detect violations")
suggested = float(auto.get("suggested_grace_s") or 3.0)
saved_grace = auto.get("grace_user")
start_grace = float(saved_grace) if saved_grace else suggested
g1, g2 = st.columns([3, 1])
grace = g1.slider("Grace period (s): how long a vehicle may stay in a lane not allowed for its class", 0.5, 15.0,
                  min(15.0, max(0.5, round(start_grace * 2) / 2)), 0.5, key=f"grace_{stem}_{saved_grace}",
                  help="10 s is the policy for slow traffic / long views. In these videos vehicles cross the view in "
                       "a few seconds, so the suggested value is 40% of the time vehicles stay in one lane area.")
stride = int(g2.number_input("Use every Nth frame", 1, 5, 3 if S["web"] else 1, key=f"stride_{S['web']}",
                             help="2 = twice as fast, slightly less exact."))
max_frames = 0
if S["web"]:  # free web hosting runs on a shared CPU: keep each run short
    max_s = g1.number_input("Check only the first N seconds of the video (the light version runs on a slow CPU)",
                            5, 300, 20, 5)
    max_frames = int(max_s * vi["fps"])
g1.caption(f"Suggested for this video: {suggested:g} s" + (f" · saved for this camera on the Dashboard: {saved_grace:g} s"
                                                         if saved_grace else ""))

s1, s2 = st.columns([3, 1])
stabilize = s1.checkbox("🎥 The camera moves or shakes - keep the lanes on the road (slower)", key=f"stab_{stem}",
                        help="Every frame is aligned to the frame the lanes were marked on, so the lane lines stay on "
                             "the road. The output video is the steadied picture.")
mark_sec = auto.get("mark_sec")  # second of the frame the lanes were marked on (saved by manual marking)
stab_sec = s2.number_input("Lanes marked at (s)", 0.0, 3600.0, float(mark_sec or 0.0), 0.05,
                           key=f"stabsec_{stem}_{mark_sec}", disabled=not stabilize,
                           help="Filled in automatically from the frame you marked the lanes on.")
if stabilize and mark_sec is None:
    st.caption("These lanes were not marked on one picture here (automatic detection or an old file): mark them "
               "manually once so the frame is remembered, or enter the second yourself.")

if st.button("▶ Detect violations", type="primary", width="stretch"):
    layout = LaneLayout.load(cfg_path)
    if S["speed"] and not layout.calibration.get("road_length_m"):
        st.error("⏱️ Speed estimation is on, but this camera has no speed calibration. Set the road length in step 2 "
                 "(📏 Speed calibration), or switch speed estimation off in the sidebar.")
        st.stop()
    if S["plates"]:
        from wld.plates import available
        ok, why = available()
        if not ok:
            st.error(f"Number-plate reading is not available: {why}")
            st.stop()
    bar = st.progress(0.0, text="Detecting ...")

    def det_progress(n, total):
        if total and n % 10 < stride:
            bar.progress(min(1.0, n / total), text=f"Frame {n}/{total}")

    res = run_video(video, layout, OUT, det, grace=grace, stride=stride, save_video=True, progress=det_progress,
                    show_outside=show_outside, tracker=tracker, wrong_way=S["wrongway"], speed=S["speed"],
                    speed_limit=(S["limit"] or None) if S["speed"] else None, plates=S["plates"],
                    challans=S["challans"], max_frames=max_frames,
                    stabilize=stabilize, stabilize_ref_sec=float(stab_sec))
    bar.progress(1.0, text="Making a browser-playable video ...")
    h264_copy(res.out_dir / "annotated.mp4")
    bar.empty()
    st.session_state["result"] = str(res.out_dir)
    st.rerun()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()


if has_result:
    rd = Path(result)
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    names = {l.id: l.label for l in LaneLayout.load(cfg_path).lanes}
    df = read_csv(rd / "violations.csv")
    ww = read_csv(rd / "wrong_way.csv")
    speeds = read_csv(rd / "speeds.csv")
    speeding = read_csv(rd / "speeding.csv")
    offences = read_csv(rd / "offences.csv")
    counts = s.get("vehicle_counts_per_lane")
    with st.container(border=True):
        st.markdown(f"#### 📋 Results - {s['video']}")
        cards = [("🚨 Violations", s["violations"], "Vehicles that stayed in a lane not allowed for their class "
                                                     "longer than the grace period.")]
        if "wrong_way" in s:
            cards.append(("↩️ Wrong way", s["wrong_way"], "Vehicles driving against their lane's direction."))
        if "speed" in s:
            sp = s["speed"]
            cards.append(("⏱️ Speed", f"{sp['median_kmh']:g} km/h" if sp["median_kmh"] is not None else "-",
                          f"median speed of the {sp['vehicles_measured']} vehicles measured"))
            if sp.get("limit_kmh") or sp.get("lane_limits_kmh"):
                lim = (f"limit {max(sp['limit_kmh'].values()):g} km/h" if sp.get("limit_kmh") else "") + \
                      (" · own limits in lanes " + ", ".join(f"{k} {v:g}" for k, v in sp["lane_limits_kmh"].items())
                       if sp.get("lane_limits_kmh") else "")
                cards.append(("🏎️ Speeding", sp["speeding"], lim.strip(" ·")))
        if counts is not None:
            cards.append(("🚗 Vehicles", sum(sum(c.values()) for c in counts.values()),
                          f"Counted with {s.get('tracker')}: each tracked vehicle once, in the lane it used most."))
        if "offences" in s and "challans_sent" in s["offences"]:
            o = s["offences"]
            cards.append(("🧾 Challans", o["offences"], f"{o['challans_sent']} sent, {o['challans_manual_review']} "
                                                       "waiting for manual review, "
                                                       f"{o.get('challans_awaiting_registration', 0)} waiting for "
                                                       "the vehicle to be registered"))
        m = st.columns(len(cards))
        for col, (label, value, helptext) in zip(m, cards):
            col.metric(label, value, help=helptext)
        st.caption(f"Video {s['duration_s']:.0f} s · detection {s['inference_fps']:.0f} FPS · end-to-end "
                   f"{s['end_to_end_fps']:.0f} FPS · grace period {s['grace_seconds']:g} s"
                   + (f" · tracking: {s['tracker']}" if s.get("tracker") else ""))
        who = lambda r: f" vehicle #{int(r['track_id'])}" if "track_id" in r and pd.notna(r["track_id"]) else ""  # noqa: E731
        vcol, rcol = st.columns([3, 2], gap="medium")
        playable = rd / "annotated_h264.mp4"
        vcol.video(str(playable if playable.exists() else rd / "annotated.mp4"))
        tab_names = ["🚨 Violations"] + (["↩️ Wrong way"] if "wrong_way" in s else []) + \
                    (["⏱️ Speeds"] if "speed" in s else []) + (["🧾 Offences"] if "offences" in s else []) + \
                    (["🚗 Counts"] if counts else [])
        with rcol:
            tabs = dict(zip(tab_names, st.tabs(tab_names)))
            with tabs["🚨 Violations"]:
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
                        st.error(f"**#{r['event_id']} {r['vehicle_classes']}{who(r)} in lane {r['lane_name']}** - "
                                 f"{r['start_s']:.1f}-{r['end_s']:.1f} s (alarm at {r['alert_s']:.1f} s)")
                    st.download_button("⬇ Download violations (CSV)", (rd / "violations.csv").read_bytes(),
                                       file_name=f"{stem}_violations.csv", mime="text/csv", width="stretch")
            if "↩️ Wrong way" in tabs:
                with tabs["↩️ Wrong way"]:
                    if ww.empty:
                        st.success("No vehicle drove against its lane's direction.")
                    for _, r in ww.iterrows():
                        st.error(f"**#{r['event_id']} {r['vehicle_class']} vehicle #{r['track_id']}** drove the wrong "
                                 f"way in lane {r['lane']} - alarm at {r['alert_s']:.1f} s")
                    dirs = s.get("lane_directions", {})
                    st.markdown("**Direction of each lane**")
                    st.dataframe(pd.DataFrame([{"lane": k, "direction": DIRECTION_TEXT.get(v["direction"], "unknown"),
                                                "from": v["from"]} for k, v in dirs.items()]), hide_index=True)
                    if any(v["direction"] is None for v in dirs.values()):
                        st.caption("Lanes without a direction were not checked: too few vehicles drove through them "
                                   "to learn it. Set the direction in the lane table (step 2).")
            if "⏱️ Speeds" in tabs:
                with tabs["⏱️ Speeds"]:
                    sp = s["speed"]
                    st.caption(f"Calibration: lane width {sp['calibration'].get('lane_width_m', 3.5)} m, road length "
                               f"{sp['calibration'].get('road_length_m')} m.")
                    if not speeding.empty:
                        for _, r in speeding.iterrows():
                            st.warning(f"**#{r['event_id']} {r['vehicle_class']} vehicle #{r['track_id']}**: "
                                       f"{r['max_speed_kmh']:.0f} km/h (limit {r['limit_kmh']:.0f}) in lane {r['lane']}")
                    if not speeds.empty:
                        st.dataframe(speeds.rename(columns={"speed_kmh": "km/h", "max_kmh": "max km/h"}), hide_index=True,
                                     height=240)
                    else:
                        st.info("No vehicle stayed long enough inside the lanes to be measured (at least 1 s).")
            if "🧾 Offences" in tabs:
                with tabs["🧾 Offences"]:
                    if offences.empty:
                        st.success("No offences - no plates to read and no challans.")
                    else:
                        show = offences[[c for c in ("offence", "track_id", "vehicle_class", "lanes", "plate",
                                                     "plate_status", "challan_id", "challan_status", "fine_rs")
                                         if c in offences]]
                        st.dataframe(show, hide_index=True)
                        st.page_link(page("challans.py"), label="Open the e-challans", icon="🧾")
            if "🚗 Counts" in tabs:
                with tabs["🚗 Counts"]:
                    st.dataframe(pd.DataFrame([{"lane": lane, **c, "total": sum(c.values())} for lane, c in counts.items()]),
                                 hide_index=True)
        pics = []
        for _, r in df.iterrows():
            pics.append((r["snapshot"], f"🚨 #{r['event_id']} {r['vehicle_classes']}{who(r)} in lane "
                                        f"{names.get(r['lane'], r['lane'])} at {r['alert_s']} s"))
        for _, r in ww.iterrows():
            pics.append((r["snapshot"], f"↩️ wrong way: {r['vehicle_class']} vehicle #{r['track_id']} in lane "
                                        f"{r['lane']} at {r['alert_s']} s"))
        for _, r in speeding.iterrows():
            pics.append((r["snapshot"], f"🏎️ {r['max_speed_kmh']:.0f} km/h: {r['vehicle_class']} vehicle "
                                        f"#{r['track_id']} at {r['alert_s']} s"))
        pics = [(rd / str(p), c) for p, c in pics if isinstance(p, str) and (rd / p).exists()]
        if pics:
            st.markdown("**Snapshots**")
            cols = st.columns(3)
            for i, (pth, cap) in enumerate(pics):
                cols[i % 3].image(str(pth), caption=cap)
        c1, c2 = st.columns([1, 3])
        c1.page_link(page("dashboard.py"), label="Charts on the Dashboard", icon="📊")
        c2.caption(f"Saved in {rd}")
