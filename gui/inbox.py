"""SMS inbox page: the challan messages each phone number received (demo phone screen)."""
from __future__ import annotations

import html

import streamlit as st

from gui.common import hero
import pandas as pd

from wld import challan
from wld.plates import pretty

hero("📱 SMS inbox", "Every challan SMS, shown the way the owner's phone receives it. Messages to registered vehicles "
     "are also sent for real when an SMS gateway is set up.", chips=False)

con = challan.connect()
phones = challan.table(con, """SELECT s.phone, o.name, o.registered, COUNT(*) AS n, SUM(1 - s.read) AS unread,
                               MAX(s.sent) AS last FROM sms s LEFT JOIN owners o ON o.id = s.owner_id
                               GROUP BY s.phone ORDER BY last DESC""")
if not phones:
    st.info("No messages yet. Challans with a readable (or manually entered) plate send an SMS to the owner.")
    st.stop()

left, right = st.columns([2, 3], gap="large")
with left:
    st.markdown("**Phones**")
    labels = [f"{'🔵 ' if p['unread'] else ''}{p['name'] or 'unknown'} · {p['phone']}"
              f"{' · registered' if p['registered'] else ''} ({p['n']})" for p in phones]
    i = st.radio("Phone", range(len(phones)), format_func=lambda k: labels[k], label_visibility="collapsed")
    st.caption("🔵 = unread messages. Registered = added on the Register vehicle page (real SMS possible).")
    total = con.execute("SELECT COUNT(*) FROM sms").fetchone()[0]
    real = con.execute("SELECT COUNT(*) FROM sms WHERE delivery = 'sent'").fetchone()[0]
    failed = con.execute("SELECT COUNT(*) FROM sms WHERE delivery = 'failed'").fetchone()[0]
    st.metric("Messages", total)
    st.caption(f"{real} sent for real, {failed} failed, {total - real - failed} demo only.")

p = phones[i]
msgs = challan.table(con, "SELECT * FROM sms WHERE phone = ? ORDER BY id DESC", (p["phone"],))
badge = {"sent": ('sent', "delivered to the SMS gateway"), "failed": ("failed", "real SMS failed"),
         "demo": ("demo", "demo - inbox only")}
PAID = '<span class="badge" style="background:#d3f9d8;color:#2b8a3e">✔ paid</span>'
with right:
    st.markdown(f'<div class="bar" style="text-align:center;font-weight:700">✉️ Messages</div>'
                f'<div class="num" style="text-align:center;font-size:.8rem;opacity:.65">'
                f'{html.escape(p["name"] or "")} · {html.escape(p["phone"])}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        for m in msgs:
            cls, txt = badge.get(m["delivery"] or "demo", badge["demo"])
            info = f' title="{html.escape(m["delivery_info"] or "")}"' if m["delivery_info"] else ""
            ch = con.execute("SELECT paid, paid_at FROM challans WHERE id = ?", (m["challan_id"],)).fetchone() \
                if m["challan_id"] else None
            paid = bool(ch and ch["paid"])
            st.markdown(f'<div class="bubble {"new" if not m["read"] else ""}">{html.escape(m["text"])}'
                        f'<div class="meta">{m["sent"].replace("T", " ")[:16]} · <span class="badge {cls}"{info}>{txt}'
                        f'</span>{" · " + PAID if paid else ""}</div></div>', unsafe_allow_html=True)
            if ch is not None and not paid:
                if st.button("✅ Ack - challan paid", key=f"ack_{m['id']}"):
                    challan.acknowledge(con, int(m["challan_id"]))
                    st.session_state["ack_phone"] = p["phone"]
                    st.rerun()
    fails = [m for m in msgs if m["delivery"] == "failed"]
    if fails:
        st.error(f"Real SMS failed: {fails[0]['delivery_info']}")

# ---- the vehicle's challan records: load after an Ack
st.markdown("---")
if st.session_state.get("ack_phone") != p["phone"]:
    st.caption("Press **Ack** under a message when the challan is paid: the vehicle's challan records load here.")
else:
    recs = challan.records_for_phone(con, p["phone"])
    for plate in dict.fromkeys(r["plate"] for r in recs):
        mine = [r for r in recs if r["plate"] == plate]
        total = sum(r["amount"] for r in mine)
        paid_amt = sum(r["amount"] for r in mine if r["paid"])
        types = {}
        for r in mine:
            key = f"{challan.OFFENCES.get(r['offence'], r['offence']).split(' (')[0]} ({r['vehicle_class']})"
            types[key] = types.get(key, 0) + 1
        with st.container(border=True):
            st.markdown(f"#### 🚗 {pretty(plate)} · {mine[0]['name']} · {p['phone']}")
            a, b, c, d = st.columns(4)
            a.metric("Challans", len(mine), help=", ".join(f"{n} × {k}" for k, n in types.items()))
            b.metric("Total fine", f"Rs {total:,}")
            c.metric("Paid", f"Rs {paid_amt:,}")
            d.metric("Still to pay", f"Rs {total - paid_amt:,}")
            st.caption("Types: " + ", ".join(f"{n} × {k}" for k, n in types.items()))
            st.dataframe(pd.DataFrame([{
                "challan": f"EC-{r['id']:06d}", "issued": r["issued"].replace("T", " ")[:16],
                "offence": challan.OFFENCES.get(r["offence"], r["offence"]).split(" (")[0],
                "type": r["vehicle_class"], "fine (Rs)": r["amount"],
                "status": f"✔ paid {r['paid_at'][:16].replace('T', ' ')}" if r["paid"] else "⏳ unpaid"} for r in mine]),
                hide_index=True)
con.execute("UPDATE sms SET read = 1 WHERE phone = ?", (p["phone"],))
con.commit()
