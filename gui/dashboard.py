"""Dashboard page: results of a processed video, and the rules, speed limits and fines you can change yourself."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from gui.common import (CLASS_COLORS, DIRECTION_CHOICES, DIRECTION_TEXT, OFFENCE_COLORS, OFFENCE_NAMES, hero,
                        lane_configs, page, runs, save_lanes, summary)
from wld import challan
from wld.classes import CLASSES
from wld.lanes import LaneLayout

hero("📊 Dashboard", "Results of a processed video, and the rules you set yourself: which vehicles may use each lane, "
     "each lane's speed limit and the challan amount of every violation.", chips=False)

AXIS = dict(labelColor="#6b7280", titleColor="#6b7280", gridColor="#e5e7eb", domainColor="#9ca3af")
tab_results, tab_rules = st.tabs(["📊 Results", "⚙️ Rules, speed limits & fines"])


# ------------------------------------------------------------------ results of one run
def results():
    all_runs = runs()
    if not all_runs:
        st.info("No results yet - process a video on the **Detect** page first.")
        st.page_link(page("detect.py"), label="Go to Detect", icon="🚦")
        return
    current = st.session_state.get("result")
    names = [r.name for r in all_runs]
    idx = names.index(Path(current).name) if current and Path(current).name in names else 0
    run = all_runs[st.selectbox("Video", range(len(all_runs)), index=idx, format_func=lambda i: names[i])]
    s = summary(run)

    def csv(name: str) -> pd.DataFrame:
        p = run / name
        return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()

    viol, ww, speeds, speeding, offences = (csv(n) for n in ("violations.csv", "wrong_way.csv", "speeds.csv",
                                                             "speeding.csv", "offences.csv"))
    counts = s.get("vehicle_counts_per_lane")
    total = sum(sum(c.values()) for c in counts.values()) if counts else None

    c = st.columns(5)
    c[0].metric("🚗 Vehicles", total if total is not None else "-", help="needs tracking")
    c[1].metric("🚨 Wrong lane", s["violations"])
    c[2].metric("↩️ Wrong way", s.get("wrong_way", "-"), help="needs wrong-way detection")
    c[3].metric("⏱️ Median speed", f"{s['speed']['median_kmh']:g} km/h" if s.get("speed", {}).get("median_kmh") else "-",
                help="needs speed estimation")
    c[4].metric("🧾 Challans", s.get("offences", {}).get("offences", "-"), help="needs e-challans")
    st.caption(f"{s['video']} · {s['duration_s']:.0f} s · processed {s.get('finished', '')[:16].replace('T', ' ')} · "
               f"grace {s['grace_seconds']:g} s · tracking: {s.get('tracker') or 'off'}")

    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        st.markdown("**Vehicles per lane and class**")
        if counts:
            rows = [{"lane": lane, "class": k, "vehicles": v} for lane, cc in counts.items() for k, v in cc.items() if v]
            chart = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, stroke="white",
                                                           strokeWidth=1).encode(
                x=alt.X("lane:N", sort=list(counts), title=None),
                y=alt.Y("vehicles:Q", title="vehicles"),
                color=alt.Color("class:N", scale=alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values())),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["lane", "class", "vehicles"]).properties(height=260)
            st.altair_chart(chart.configure_axis(**AXIS).configure_view(stroke=None), width="stretch")
        else:
            st.caption("Switch on vehicle tracking to count vehicles.")

    with right.container(border=True):
        st.markdown("**Speed of each vehicle**")
        if not speeds.empty:
            lim = s.get("speed", {}).get("limit_kmh")
            lane_lim = s.get("speed", {}).get("lane_limits_kmh")
            base = alt.Chart(speeds).mark_bar(color="#2a78d6", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("speed_kmh:Q", bin=alt.Bin(step=5), title="km/h"),
                y=alt.Y("count():Q", title="vehicles"), tooltip=[alt.Tooltip("count():Q", title="vehicles")])
            layers = [base]
            if lim:
                layers.append(alt.Chart(pd.DataFrame({"limit": [max(lim.values())]})).mark_rule(
                    color="#e03131", strokeDash=[5, 3], strokeWidth=2).encode(x="limit:Q", tooltip=["limit"]))
            st.altair_chart(alt.layer(*layers).properties(height=260).configure_axis(**AXIS).configure_view(stroke=None),
                            width="stretch")
            if lim:
                st.caption(f"Red line: speed limit {max(lim.values()):g} km/h.")
            if lane_lim:
                st.caption("Own limits: " + ", ".join(f"lane {k} {v:g} km/h" for k, v in lane_lim.items()))
        else:
            st.caption("Switch on speed estimation (and calibrate the lanes) to measure speeds.")

    with st.container(border=True):
        st.markdown("**Timeline of alarms**")
        ev = []
        for _, r in viol.iterrows():
            ev.append({"offence": "wrong_lane", "time (s)": r["alert_s"], "lane": r["lane"],
                       "vehicle": r.get("track_id", ""), "what": f"{r['vehicle_classes']} in a lane not allowed for it"})
        for _, r in ww.iterrows():
            ev.append({"offence": "wrong_way", "time (s)": r["alert_s"], "lane": r["lane"], "vehicle": r["track_id"],
                       "what": f"{r['vehicle_class']} driving the wrong way"})
        for _, r in speeding.iterrows():
            ev.append({"offence": "speeding", "time (s)": r["alert_s"], "lane": r["lane"], "vehicle": r["track_id"],
                       "what": f"{r['vehicle_class']} at {r['max_speed_kmh']:.0f} km/h (limit {r['limit_kmh']:.0f})"})
        if ev:
            df = pd.DataFrame(ev)
            df["type"] = df["offence"].map(OFFENCE_NAMES)
            chart = alt.Chart(df).mark_circle(size=140, opacity=0.9, stroke="white", strokeWidth=1.5).encode(
                x=alt.X("time (s):Q", scale=alt.Scale(domain=[0, max(s["duration_s"], 1)])),
                y=alt.Y("type:N", title=None, sort=list(OFFENCE_NAMES.values())),
                color=alt.Color("type:N", scale=alt.Scale(domain=list(OFFENCE_NAMES.values()),
                                                          range=list(OFFENCE_COLORS.values())), legend=None),
                tooltip=["type", "time (s)", "lane", "vehicle", "what"]).properties(height=170)
            st.altair_chart(chart.configure_axis(**AXIS).configure_view(stroke=None), width="stretch")
        else:
            st.success("No alarms in this video.")

    if not offences.empty:
        with st.container(border=True):
            st.markdown("**Offences, plates and challans**")
            st.dataframe(offences, hide_index=True)

    with st.expander("All files of this run"):
        for p in sorted(run.glob("*")):
            if p.is_file():
                st.write(f"`{p.name}` - {p.stat().st_size / 1024:.0f} KB")
        st.caption(str(run))


# ------------------------------------------------------------------ rules, speed limits, fines
def rules():
    if msg := st.session_state.pop("rules_msg", None):
        st.success(msg)
    cfgs = lane_configs()
    with st.container(border=True):
        st.markdown("#### 🛣️ Lane rules and speed limits")
        if not cfgs:
            st.info("No lanes yet - upload a video on the **Detect** page and mark its lanes first.")
        else:
            names = [p.stem for p in cfgs]
            current = Path(st.session_state.get("result", "")).name
            cam = st.selectbox("Camera / video", names, index=names.index(current) if current in names else 0,
                               help="Every video (camera view) has its own lanes and rules, saved in configs/auto/.")
            cfg_path = cfgs[names.index(cam)]
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            auto = cfg.get("auto", {})
            lay = LaneLayout.load(cfg_path)
            pic, form = st.columns([2, 3], gap="medium")
            prev = cfg_path.with_name(cfg_path.stem + "_preview.jpg")
            if prev.exists():
                pic.image(str(prev), caption="green = all vehicles, red = LTV only, orange = other mix")
            with form:
                sidebar_limit = st.session_state.get("s_limit", 60)
                st.markdown("Tick which vehicles may use each lane, set the lane's traffic direction (for wrong-way "
                            "detection) and its **speed limit**. A speed limit of **0** means the lane uses the "
                            f"*Speed limit* of the Detect sidebar (now {sidebar_limit:g} km/h).")
                rows = [{"id": l.id, "lane": l.label, **{c: c in l.allowed for c in CLASSES},
                         "direction": DIRECTION_TEXT.get(l.direction, "learn from traffic"),
                         "limit km/h": float(l.speed_limit or 0)} for l in lay.lanes]
                edited = st.data_editor(
                    pd.DataFrame(rows), hide_index=True, key=f"dash_rules_{cam}_{cfg_path.stat().st_mtime_ns}",
                    disabled=["id"], column_order=["lane", *CLASSES, "direction", "limit km/h"],
                    column_config={
                        "lane": st.column_config.TextColumn("lane", help="lane name (editable)"),
                        **{c: st.column_config.CheckboxColumn(c, help=f"{c} may use this lane", width="small")
                           for c in CLASSES},
                        "direction": st.column_config.SelectboxColumn(
                            "direction", options=list(DIRECTION_CHOICES), required=True,
                            help="Traffic direction of the lane. Wrong way = moving against it: traffic toward the "
                                 "camera -> a vehicle moving away is wrong-way."),
                        "limit km/h": st.column_config.NumberColumn(
                            "limit km/h", min_value=0, max_value=200, step=5, format="%d",
                            help="0 = use the Speed limit of the Detect sidebar")})
                suggested = float(auto.get("suggested_grace_s") or 3.0)
                g = st.number_input("Grace period for this camera (s)", 0.5, 15.0,
                                    float(auto.get("grace_user") or round(suggested * 2) / 2), 0.5,
                                    key=f"dash_grace_{cam}_{cfg_path.stat().st_mtime_ns}",
                                    help="How long a vehicle may stay in a lane not allowed for its class. Becomes the "
                                         f"default on the Detect page (suggested for this video: {suggested:g} s).")
                if st.button("💾 Save rules for this camera", type="primary"):
                    rows_ok = [r for _, r in edited.iterrows()]
                    bad = [r["lane"] for r in rows_ok if not any(bool(r[c]) for c in CLASSES)]
                    if bad:
                        st.error(f"Tick at least one vehicle class for: {', '.join(bad)}")
                    else:
                        for r in rows_ok:
                            lane = lay.lane(int(r["id"]))
                            lane.allowed = {c for c in CLASSES if bool(r[c])}
                            lane.name = str(r["lane"]).strip() or lane.name
                            lane.direction = DIRECTION_CHOICES.get(str(r["direction"]))
                            v = r["limit km/h"]
                            lane.speed_limit = float(v) if pd.notna(v) and float(v) > 0 else None
                        save_lanes(cfg_path, lay, dict(auto, rules_edited=True, grace_user=float(g)))
                        st.session_state["rules_msg"] = (f"Rules of {cam} saved - run **Detect violations** again to "
                                                         "use them.")
                        st.rerun()
            st.caption("The same lanes appear in step 2 of the Detect page. Speed limits need ⏱️ Speed estimation "
                       "switched on (and the lanes' speed calibration).")

    with st.container(border=True):
        st.markdown("#### 💰 Challan amount per violation (Rs)")
        fines = challan.fines_table()
        rows = [{"violation": OFFENCE_NAMES[o], "key": o, **{c: int(fines.get(o, {}).get(c, 0)) for c in CLASSES}}
                for o in challan.OFFENCES]
        edited = st.data_editor(
            pd.DataFrame(rows), hide_index=True, key=f"fines_{json.dumps(fines, sort_keys=True)}",
            disabled=["violation"], column_order=["violation", *CLASSES],
            column_config={c: st.column_config.NumberColumn(f"{c} (Rs)", min_value=0, max_value=1_000_000, step=500,
                                                            format="%d") for c in CLASSES})
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("💾 Save amounts", type="primary", width="stretch"):
            table = {r["key"]: {c: int(r[c]) if pd.notna(r[c]) else 0 for c in CLASSES} for _, r in edited.iterrows()}
            challan.save_fines(table)
            st.session_state["rules_msg"] = "Challan amounts saved - new challans use them."
            st.rerun()
        if b2.button("↺ Default amounts", width="stretch"):
            challan.reset_fines()
            st.session_state["rules_msg"] = "Challan amounts reset to the defaults."
            st.rerun()
        st.caption("Demo amounts, saved in configs/fines.json. Every new challan uses these amounts; challans already "
                   "issued keep theirs.")


with tab_results:
    results()
with tab_rules:
    rules()
