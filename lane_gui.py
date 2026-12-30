"""Local GUI: upload a video -> mark the lanes -> violations, plus wrong-way, speed, plates, e-challans and SMS.

    conda activate Lane_voilation
    cd <the unzipped wrong_lane_detection folder>
    streamlit run lane_gui.py          # then open http://localhost:8501
    (Windows: double-click run_gui.bat)

Pages (top bar): Detect | Dashboard | E-challans | Register vehicle | SMS inbox | Evaluation  (files in gui/).
See GUI_README.md for setup and details.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.common import CSS, HAS_ULTRALYTICS, TRACKERS, device_text, is_web, keep_settings, page, settings  # noqa: E402

st.set_page_config(page_title="Traffic Violation Detection & E-Challan System", page_icon="🚦", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
keep_settings()

pg = st.navigation([
    st.Page(page("detect.py"), title="Detect", icon="🚦", default=True),
    st.Page(page("dashboard.py"), title="Dashboard", icon="📊"),
    st.Page(page("challans.py"), title="E-challans", icon="🧾"),
    st.Page(page("register.py"), title="Register vehicle", icon="📝"),
    st.Page(page("inbox.py"), title="SMS inbox", icon="📱"),
    st.Page(page("evaluation.py"), title="Evaluation", icon="📈"),
], position="top")

with st.sidebar:
    if pg.title == "Detect":
        st.header("⚙️ Settings")
        st.markdown("### 🎯 Detection")
        st.slider("Detection confidence", 0.1, 0.9, step=0.05, key="s_conf",
                  help="Lower = more vehicles found, higher = fewer false boxes.")
        st.markdown("### 🛣️ Lanes")
        st.radio("Traffic to check (automatic lanes)",
                 ["One way: coming toward the camera", "One way: going away from the camera", "Both directions"],
                 key="s_way",
                 help="Only used by 🤖 Automatic lane detection: lanes (L1, L2, ...) are made only for this direction "
                      "and the other side of the road is ignored. Manually marked lanes are always exactly the lanes "
                      "you mark.")
        st.checkbox("Show vehicles outside the lanes", key="s_outside",
                    help="Off: the result video only boxes vehicles inside your lanes (other side of the road, "
                         "pavements and parking are not shown). They are never checked either way.")
        st.markdown("### 🧠 Smart features")
        off = not HAS_ULTRALYTICS
        if off:
            st.caption("Not available in the light web version: tracking needs the full installation (Ultralytics).")
        st.selectbox("Vehicle tracking", list(TRACKERS), key="s_tracking", disabled=off,
                     help="Off: one timer per lane (original system). On: every vehicle gets an ID that it keeps, a "
                          "violation is ONE vehicle's stay (two HTVs one after another = two violations), the class is "
                          "voted over all of the vehicle's frames, and vehicles are counted per lane and class. In the "
                          "evaluation (reports/EVALUATION.md) tracking raised the F1 score from 0.56 to 0.91 in dense "
                          "traffic.")
        st.toggle("↩️ Wrong-way detection", key="s_wrongway", disabled=off,
                  help="Alarm when a vehicle drives against the traffic direction of its lane: if the lane's traffic "
                       "comes toward the camera, a vehicle moving away from the camera is on the wrong way (and the "
                       "other way round). Changing lanes or standing still never counts. Set the direction in the "
                       "lane table (step 2), or each lane learns it from the first vehicles that use it.")
        st.toggle("⏱️ Speed estimation", key="s_speed", disabled=off,
                  help="Speed of every vehicle in km/h from the lane geometry. Needs the real lane width and the road "
                       "length your lanes cover - set them once under 'Speed calibration' in step 2.")
        if st.session_state["s_speed"]:
            st.number_input("Speed limit (km/h) - 0 = only measure", 0, 200, step=5, key="s_limit",
                            help="Vehicles faster than this for at least half a second get a speeding alarm.")
        st.toggle("🔢 Number-plate reading", key="s_plates", disabled=off,
                  help="Reads the plate of every vehicle that broke a rule (pretrained models, CPU). Needs close, "
                       "sharp footage: plates in the UA-DETRAC test videos are too small to read.")
        st.toggle("🧾 E-challan + SMS", key="s_challans", disabled=off,
                  help="Every offence gets an e-challan in the local database and an SMS to the owner (SMS inbox "
                       "page; real SMS for vehicles you register, if an SMS gateway is set up). Reads plates too.")
        s = settings()
        if s["auto_tracker"]:
            st.info("These features need vehicle tracking - **BoT-SORT** is switched on for them.")
        with st.expander("Advanced"):
            st.text_input("Model weights", key="s_weights",
                          help="models/best.pt or best.onnx = your trained Bike/LTV/HTV model (.onnx = light version for "
                               "a CPU, no PyTorch); yolov8s.pt = COCO baseline")
            web = is_web(st.session_state["s_weights"])
            sizes = [640, 960] if web else [640, 960, 1280]
            if st.session_state["s_imgsz"] not in sizes:
                st.session_state["s_imgsz"] = sizes[0]
            st.selectbox("Image size", sizes, key="s_imgsz", help="Larger finds small, far vehicles better (slower).")
        st.caption(f"Running on: {'CPU (ONNX Runtime, web version)' if web else device_text()}")
    else:
        s = settings()
        st.header("🚦 Traffic Violation Detection & E-Challan System")
        st.caption("Settings are on the **Detect** page. Currently on:")
        on = [t for t, v in (("Tracking", s["tracker"]), ("Wrong way", s["wrongway"]), ("Speed", s["speed"]),
                             ("Plates", s["plates"]), ("E-challan", s["challans"])) if v]
        st.markdown("\n".join(f"- {t}" for t in on) or "- only the wrong-lane check (default)")

pg.run()
