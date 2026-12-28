"""Evaluation page: how the system was tested and the headline results (read from reports/)."""
from __future__ import annotations

import csv
import json
import re

import streamlit as st

from gui.common import ROOT, hero

REP = ROOT / "reports"
hero("📈 Evaluation", "Measured on UA-DETRAC videos the model never trained on - ground truth comes from the dataset's "
     "own annotations, so nothing was labelled by hand.", chips=False)


def load(path):
    p = REP / path
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else list(csv.DictReader(open(p, encoding="utf-8")))
    except (OSError, ValueError):
        return None


def f(x, nd=2):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


with st.container(border=True):
    st.markdown("#### How the system works")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eef4ff", color="#2563EB", fontname="Helvetica", fontsize=11];
  edge [color="#64748b"];
  v [label="Video\\n(file / camera)"]; d [label="YOLOv8s\\nBike / LTV / HTV"]; t [label="Tracking\\nBoT-SORT + class vote"];
  l [label="Lane of each vehicle\\n(lower half of the box)"];
  r1 [label="Wrong lane\\n(class rule + grace)", fillcolor="#fff0f0", color="#e03131"];
  r2 [label="Wrong way\\n(motion vs lane direction)", fillcolor="#fdf0ff", color="#c026d3"];
  r3 [label="Speed\\n(lane homography)", fillcolor="#fff6e6", color="#f08c00"];
  p [label="Plate reader\\n(ONNX, CPU)"]; c [label="E-challan DB\\n(SQLite)"]; s [label="SMS\\ninbox / gateway"];
  v -> d -> t -> l; l -> r1; l -> r2; l -> r3; r1 -> p; r2 -> p; r3 -> p; p -> c -> s; }""")
    st.caption("Tracking, wrong way, speed, plates and e-challans are optional switches (sidebar on the Detect page). "
               "With everything off the system is exactly the original wrong-lane detector.")

sysm = load("system/variants.csv")
trk = load("tracking/summary.csv")
ww = load("wrong_way/metrics.json")
sp = load("speed/metrics.json")
pl = load("plates/metrics.json")

st.markdown("#### Headline results")
c = st.columns(4)
if sysm:
    get = {(r["scenario"], r["variant"], r["group"]): r for r in sysm}
    a, b = get.get(("bus_lane", "yolo_no_tracking", "all")), get.get(("bus_lane", "yolo_botsort", "all"))
    if a and b:
        c[0].metric("Wrong-lane F1, dense traffic", f(b["f1"]), f"{float(b['f1']) - float(a['f1']):+.2f} with tracking",
                    help="Kerb lane = bus lane rule set, 19 videos: YOLO without tracking vs. YOLO + BoT-SORT.")
if trk:
    r = next((x for x in trk if x.get("tracker") == "botsort" and x.get("weather") == "all"), None)
    if r:
        c[1].metric("Tracking IDF1 (BoT-SORT)", f(r["IDF1"], 3), help=f"MOTA {f(r['MOTA'], 3)} on 17 held-out sequences")
if ww:
    h = ww["results"].get("yolo_botsort", {}).get("held-out", {})
    c[2].metric("Wrong-way recall (held-out)", f(h.get("recall"), 3),
                help=f"precision {f(h.get('precision'), 3)} ({f(h.get('precision_annotated_only'), 3)} counting only "
                     f"annotated vehicles), F1 {f(h.get('f1'), 3)}, median alarm delay {h.get('median_delay_s')} s; "
                     f"{h.get('forward_false_alarms')} false alarms in the forward clips")
if pl:
    c[3].metric("Plates read (>= 12 px letters)", f"{100 * pl['per_char_height']['12']['exact']:.0f} %",
                help=f"synthetic test; needs >= {pl['min_char_height_for_90pct_exact']} px tall characters for 90 % "
                     "exact reads")

tabs = st.tabs(["🚨 Wrong lane", "🎯 Tracking & counting", "↩️ Wrong way", "⏱️ Speed", "🔢 Plates", "📄 Full report"])
FIG = REP / "figures"


def fig(name, caption):
    if (FIG / name).exists():
        st.image(str(FIG / name), caption=caption)


with tabs[0]:
    fig("violation_f1.png", "Violation F1 by rule set: tracking fixes the tracking-free logic's weakness in dense traffic")
    fig("grace_sweep.png", "F1 against the grace period")
with tabs[1]:
    fig("tracking_by_weather.png", "Tracking accuracy by weather (BoT-SORT)")
    if trk:
        st.dataframe([{k: r[k] for k in ("tracker", "weather", "sequences", "MOTA", "IDF1", "ID_switches") if k in r}
                      for r in trk if r.get("weather") == "all"], hide_index=True)
with tabs[2]:
    fig("wrong_way.png", "Wrong-way detection: clips played backwards (every moving vehicle drives against its lane)")
    if ww:
        rows = [{"setting": v["label"], "group": g, "true": s.get("true_wrong_way"), "precision": f(s.get("precision"), 3),
                 "precision (annotated only)": f(s.get("precision_annotated_only"), 3), "recall": f(s.get("recall"), 3),
                 "F1": f(s.get("f1"), 3), "median delay (s)": s.get("median_delay_s"),
                 "false alarms, normal traffic": s.get("forward_false_alarms")}
                for v in ww["results"].values() for g, s in v.items() if g in ("held-out", "seen")]
        st.dataframe(rows, hide_index=True)
        dl = ww.get("direction_learning", {})
        st.caption(f"Thresholds chosen on the 4 seen videos: {ww['chosen_thresholds']}. Lane direction learnt from "
                   f"traffic: {dl.get('learned_correct')}/{dl.get('learned')} lanes correct (median "
                   f"{dl.get('median_time_to_learn_s')} s to learn); automatic-lane directions "
                   f"{dl.get('config_direction_correct')}/{dl.get('lanes_with_config_direction')} correct.")
with tabs[3]:
    fig("speed.png", "Speed estimation checks")
    if sp:
        st.dataframe([{"box noise": k, **v} for k, v in sp["synthetic"].items()], hide_index=True)
        st.dataframe([{"tracks": k, **v} for k, v in sp["consistency"].items()], hide_index=True)
with tabs[4]:
    fig("plates.png", "Plate reading against character height (synthetic Pakistani-style plates)")
    if (REP / "plates/examples.jpg").exists():
        st.image(str(REP / "plates/examples.jpg"), caption="Test views and what was read")
with tabs[5]:
    md = REP / "EVALUATION.md"
    if md.exists():
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)\n?", "", md.read_text(encoding="utf-8"))
        st.markdown(text)
