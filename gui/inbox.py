"""SMS inbox page: the challan messages each phone number received (demo phone screen)."""
from __future__ import annotations

import html

import streamlit as st

from gui.common import hero
from wld import challan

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
bubbles = []
for m in msgs:
    cls, txt = badge.get(m["delivery"] or "demo", badge["demo"])
    info = f' title="{html.escape(m["delivery_info"] or "")}"' if m["delivery_info"] else ""
    bubbles.append(f'<div class="bubble {"new" if not m["read"] else ""}">{html.escape(m["text"])}'
                   f'<div class="meta">{m["sent"].replace("T", " ")[:16]} · <span class="badge {cls}"{info}>{txt}</span>'
                   f'</div></div>')
with right:
    st.markdown(f'<div class="phone"><div class="bar">✉️ Messages</div><div class="num">{html.escape(p["name"] or "")} · '
                f'{html.escape(p["phone"])}</div>{"".join(bubbles)}</div>', unsafe_allow_html=True)
    fails = [m for m in msgs if m["delivery"] == "failed"]
    if fails:
        st.error(f"Real SMS failed: {fails[0]['delivery_info']}")
con.execute("UPDATE sms SET read = 1 WHERE phone = ?", (p["phone"],))
con.commit()
