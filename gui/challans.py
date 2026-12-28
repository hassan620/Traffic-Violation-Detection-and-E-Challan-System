"""E-challans page: every challan in the local database, its evidence, and manual review of unread plates."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from gui.common import OFFENCE_NAMES, hero, page
from wld import challan
from wld.plates import pretty

hero("🧾 E-challans", "One challan per offence of one vehicle, with the evidence picture and the plate that was read. "
     "Challans whose plate could not be read wait here for manual review.", chips=False)

con = challan.connect()
rows = challan.table(con, "SELECT c.*, o.name AS owner, o.phone AS phone, o.registered AS registered FROM challans c "
                          "LEFT JOIN owners o ON o.id = c.owner_id ORDER BY c.id DESC")
if not rows:
    st.info("No challans yet. On the **Detect** page switch on **🧾 E-challan + SMS** in the sidebar and process a "
            "video - or try one on the **Register vehicle** page (send a test challan).")
    st.page_link(page("detect.py"), label="Go to Detect", icon="🚦")
    st.stop()

df = pd.DataFrame(rows)
sent, review = (df["status"] == "sent").sum(), (df["status"] == "manual review").sum()
m = st.columns(4)
m[0].metric("Challans", len(df))
m[1].metric("✅ Sent", int(sent))
m[2].metric("🔎 Manual review", int(review), help="the plate could not be read with enough confidence")
m[3].metric("💰 Fines sent", f"Rs {int(df.loc[df['status'] == 'sent', 'amount'].sum()):,}")

f1, f2, f3 = st.columns(3)
status = f1.selectbox("Status", ["all", "sent", "manual review"])
offence = f2.selectbox("Offence", ["all", *OFFENCE_NAMES], format_func=lambda k: OFFENCE_NAMES.get(k, k))
video = f3.selectbox("Video", ["all", *sorted(df["video"].unique())])
view = df
if status != "all":
    view = view[view["status"] == status]
if offence != "all":
    view = view[view["offence"] == offence]
if video != "all":
    view = view[view["video"] == video]

table = pd.DataFrame({
    "challan": view["id"].map(lambda i: f"EC-{i:06d}"), "issued": view["issued"].str.replace("T", " "),
    "offence": view["offence"].map(OFFENCE_NAMES), "class": view["vehicle_class"],
    "plate": view["plate"].map(lambda p: pretty(p) if p else "-"), "owner": view["owner"].fillna("-"),
    "fine (Rs)": view["amount"], "status": view["status"], "video": view["video"], "time (s)": view["video_time_s"]})
pick = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", key="challan_table")
sel = pick.selection.rows if pick and pick.selection else []
if not sel:
    st.caption("Click a row to see the challan.")
else:
    c = view.iloc[sel[0]].to_dict()
    rd = Path(c["run_dir"])
    with st.container(border=True):
        st.markdown(f"#### EC-{c['id']:06d} · {OFFENCE_NAMES.get(c['offence'], c['offence'])} · Rs {c['amount']:,}")
        a, b = st.columns([3, 2], gap="medium")
        snap = rd / str(c["snapshot"]) if c["snapshot"] else None
        if snap and snap.exists():
            a.image(str(snap), caption=f"{c['video']} at {c['video_time_s']:.1f} s")
        with b:
            st.markdown(f"**Details:** {c['detail']}  \n**Lane:** {c['lanes']}  \n**Vehicle:** {c['vehicle_class']}, "
                        f"track #{c['track_id']}  \n**Plate:** {pretty(c['plate']) or 'not read'} "
                        f"({c['plate_status']}, confidence {c['plate_confidence']:.2f})  \n"
                        f"**Owner:** {c['owner'] or '-'} {('· ' + c['phone']) if c['phone'] else ''}  \n"
                        f"**Issued:** {c['issued'].replace('T', ' ')} · **pay by** {c['due']}")
            pimg = rd / str(c["plate_image"]) if c["plate_image"] else None
            if pimg and pimg.exists():
                st.image(str(pimg), caption="plate as read", width=220)
            if c.get("html") and Path(c["html"]).exists():
                st.download_button("⬇ Printable challan (HTML)", Path(c["html"]).read_bytes(),
                                   file_name=Path(c["html"]).name, mime="text/html", width="stretch")
            if c["status"] == "manual review":
                st.warning("The plate could not be read automatically. Type the plate you can see in the picture to "
                           "send the challan.")
                plate = st.text_input("Plate number", key=f"plate_{c['id']}", placeholder="e.g. LEA-1234")
                if st.button("✅ Confirm plate and send", type="primary", key=f"send_{c['id']}"):
                    try:
                        r = challan.resolve(con, int(c["id"]), plate)
                        note = {"sent": "SMS sent to the phone", "failed": "SMS gateway failed - see the SMS inbox",
                                "demo": "SMS in the inbox (demo)"}.get(r.get("delivery"), "")
                        st.session_state["challan_msg"] = f"EC-{c['id']:06d} sent to {pretty(r['plate'])}: {note}."
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
if msg := st.session_state.pop("challan_msg", None):
    st.success(msg)

with st.expander("🗑️ Clear the database"):
    st.caption("Deletes every challan and SMS (registered vehicles and fines stay). Printable challan files in the "
               "result folders stay too.")
    if st.checkbox("Yes, delete all challans and messages") and st.button("Delete"):
        con.close()
        challan.reset()
        st.rerun()
with st.expander("💰 Fines (demo amounts)"):
    st.dataframe(pd.DataFrame(challan.table(con, "SELECT offence, vehicle_class AS class, amount AS 'Rs' FROM fines "
                                                 "ORDER BY offence, amount")), hide_index=True)
    st.caption("Edit configs/fines.json to change them, e.g. {\"wrong_way\": {\"LTV\": 4000}}.")
