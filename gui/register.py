"""Register vehicle page: link any plate to any phone number; set up a real SMS gateway."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from gui.common import hero
from wld import challan, sms
from wld.classes import CLASSES
from wld.plates import clean, pretty

hero("📝 Register vehicle", "Link a number plate to an owner and a phone number. When that vehicle breaks a rule, "
     "its challan SMS goes to this number - for real, once an SMS gateway is set up below.", chips=False)

con = challan.connect()
cfg = sms.load_config()
real = cfg.get("provider", "demo") != "demo"
if real:
    st.success(f"📶 Real SMS is **on** ({sms.PROVIDERS[cfg['provider']]}). Registered vehicles get a real SMS.")
else:
    st.info("📭 SMS gateway: **demo** - messages only appear in the 📱 SMS inbox. Set up a gateway at the bottom of "
            "this page to send real SMS.")

waiting = challan.pending_vehicles(con)
if waiting:
    with st.container(border=True):
        st.markdown(f"#### 🚨 Vehicles with challans waiting for registration ({len(waiting)})")
        st.caption("The plate and vehicle type come from the e-challan. The owner name and phone number are "
                   "**made-up suggestions** - change them if you like. Registering sends the challan SMS to the 📱 SMS "
                   "inbox" + (" and as a real SMS (use a real number)." if real else "."))
        for w in waiting:
            with st.form(f"pend_{w['plate']}"):
                st.markdown(f"**{pretty(w['plate'])}** · {w['vehicle_class']} · {w['challans']} challan(s) "
                            f"({w['ids']}) · fine Rs {int(w['fine']):,}")
                a, b = st.columns(2)
                n = a.text_input("Owner name", w["name"], key=f"pn_{w['plate']}")
                ph = b.text_input("Phone number", w["phone"], key=f"pp_{w['plate']}")
                cty = a.text_input("City", w["city"] or "", key=f"pc_{w['plate']}")
                b.write("")
                if b.form_submit_button("✅ Register vehicle and send challan SMS", type="primary", width="stretch"):
                    if not n.strip() or not sms.valid_phone(ph):
                        st.error("Enter the owner's name and a valid phone number (e.g. 0300-1234567).")
                    else:
                        o = challan.register(con, w["plate"], n.strip(), ph.strip(), cty.strip(), w["vehicle_class"])
                        st.session_state["reg_msg"] = (f"Registered {pretty(o['plate'])} → {o['name']}, {o['phone']}. "
                                                       f"{o['released']} challan SMS now in the 📱 SMS inbox.")
                        st.rerun()
if m := st.session_state.pop("reg_msg", None):
    st.success(m)

with st.container(border=True):
    st.markdown("#### ➕ Register a vehicle")
    with st.form("register", clear_on_submit=True):
        a, b = st.columns(2)
        plate = a.text_input("Number plate", placeholder="e.g. LEA-1234 (letters and digits as on the plate)")
        vclass = b.selectbox("Vehicle type", CLASSES, index=1)
        name = a.text_input("Owner name")
        phone = b.text_input("Phone number", placeholder="e.g. 0300-1234567 or +923001234567")
        city = a.text_input("City", placeholder="optional")
        b.write("")
        go = b.form_submit_button("💾 Register", type="primary", width="stretch")
    if go:
        if not clean(plate):
            st.error("Enter the number plate.")
        elif not name.strip():
            st.error("Enter the owner's name.")
        elif not sms.valid_phone(phone):
            st.error("Enter a valid phone number (e.g. 0300-1234567).")
        else:
            o = challan.register(con, plate, name.strip(), phone.strip(), city.strip(), vclass)
            st.success(f"Registered **{pretty(o['plate'])}** → {o['name']}, {o['phone']} "
                       f"({sms.to_e164(o['phone'], cfg.get('country_code', '+92'))})."
                       + (f" {o['released']} waiting challan SMS sent to the inbox." if o["released"] else ""))
    st.caption("The plate is stored without spaces or dashes (LEA-1234 → LEA1234), the same way the plate reader "
               "writes it, so a read plate matches its registration.")

reg = challan.table(con, "SELECT * FROM owners WHERE registered = 1 ORDER BY id DESC")
with st.container(border=True):
    st.markdown(f"#### 🚗 Registered vehicles ({len(reg)})")
    if not reg:
        st.caption("None yet.")
    else:
        df = pd.DataFrame([{"plate": pretty(r["plate"]), "owner": r["name"], "phone": r["phone"], "city": r["city"],
                            "type": r["vehicle_class"], "registered": (r["created"] or "")[:16].replace("T", " ")}
                           for r in reg])
        pick = st.dataframe(df, hide_index=True, on_select="rerun", selection_mode="single-row", key="reg_table")
        sel = [i for i in (pick.selection.rows if pick and pick.selection else []) if i < len(reg)]
        if sel:
            r = reg[sel[0]]
            c1, c2, c3 = st.columns(3)
            off = c1.selectbox("Test offence", list(challan.OFFENCES), format_func=lambda k: challan.OFFENCES[k].split(" (")[0])
            if c2.button("🧪 Send a test challan", width="stretch",
                         help="Makes a challan for this vehicle without a video - to try the SMS chain end to end."):
                from types import SimpleNamespace
                from gui.common import OUT
                p = SimpleNamespace(text=r["plate"], confidence=1.0, status="read")
                c = challan.issue(con, video="test (no video)", run_dir=OUT / "test_challans", offence=off,
                                  vehicle_class=r["vehicle_class"] or "LTV", lanes="-", video_time_s=0.0, track_id=None,
                                  detail="test challan from the Register page", plate=p)
                d = c.get("delivery")
                if d == "sent":
                    st.success(f"EC-{c['id']:06d}: SMS sent to {r['phone']}.")
                elif d == "failed":
                    st.error(f"EC-{c['id']:06d}: the SMS gateway failed - details in the 📱 SMS inbox.")
                else:
                    st.info(f"EC-{c['id']:06d}: message in the 📱 SMS inbox (demo mode).")
            if c3.button("🗑️ Remove registration", width="stretch"):
                challan.unregister(con, r["id"])
                st.rerun()

with st.expander(f"👥 Demo owners ({con.execute('SELECT COUNT(*) FROM owners WHERE registered = 0').fetchone()[0]}) - "
                 "inbox only, never a real SMS"):
    demo = challan.table(con, "SELECT plate, name, phone, city, demo_assigned FROM owners WHERE registered = 0 ORDER BY id")
    st.dataframe(pd.DataFrame([{"plate": pretty(r["plate"]), "owner": r["name"], "phone": r["phone"], "city": r["city"],
                                "how": "added by the demo for an unknown plate" if r["demo_assigned"] else "demo data"}
                               for r in demo]), hide_index=True)
    st.caption("Made-up people and numbers. A plate that is not registered is given one of them so the demo works "
               "with any plate. Their numbers could belong to real people, so they never get a real SMS.")

if sms.PUBLIC:
    st.caption("🌐 Public mode: this GUI is shared with a link, so the SMS gateway is off and everything here goes into a "
               "separate demo database. Do not enter real phone numbers.")
    st.stop()
with st.container(border=True):
    st.markdown("#### 📶 SMS gateway (for real SMS)")
    provider = st.radio("Send SMS with", list(sms.PROVIDERS), format_func=sms.PROVIDERS.get,
                        index=list(sms.PROVIDERS).index(cfg.get("provider", "demo")))
    new = {**cfg, "provider": provider}
    if provider == "android":
        st.markdown(
            "1. Install **SMS Gateway for Android** (free, open source - sms-gate.app) on an Android phone with a SIM "
            "card and SMS balance.\n2. In the app switch on **Local Server** and press **Start**. It shows the phone's "
            "address (e.g. `192.168.1.50:8080`) and a **username** and **password**.\n3. Keep the phone and this "
            "computer on the **same Wi-Fi**, fill in the fields below, save, and send a test challan above.\n\n"
            "Not on the same network? Use the app's cloud server: URL `https://api.sms-gate.app/3rdparty/v1/message` "
            "with the cloud username and password from the app.")
        a = dict(cfg.get("android", {}))
        u1, u2 = st.columns([2, 1])
        a["url"] = u1.text_input("Gateway URL", a.get("url", ""))
        new["country_code"] = u2.text_input("Country code", cfg.get("country_code", "+92"))
        u3, u4 = st.columns(2)
        a["username"] = u3.text_input("Username", a.get("username", ""))
        a["password"] = u4.text_input("Password", a.get("password", ""), type="password")
        new["android"] = a
    elif provider == "twilio":
        t = dict(cfg.get("twilio", {}))
        u1, u2 = st.columns(2)
        t["account_sid"] = u1.text_input("Account SID", t.get("account_sid", ""))
        t["auth_token"] = u2.text_input("Auth token", t.get("auth_token", ""), type="password")
        t["from_number"] = u1.text_input("Twilio phone number (from)", t.get("from_number", ""))
        new["country_code"] = u2.text_input("Country code", cfg.get("country_code", "+92"))
        new["twilio"] = t
    else:
        st.caption("Demo: nothing leaves this computer; every message appears in the 📱 SMS inbox.")
    if st.button("💾 Save SMS settings", type="primary"):
        sms.save_config(new)
        st.success("Saved in configs/sms.json.")
        st.rerun()
    st.caption("⚠️ The login is saved on this computer in configs/sms.json - do not share that file or put it in a zip.")
