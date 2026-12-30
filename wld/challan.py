"""E-challan: a local SQLite database of vehicle owners, fines, challans and an SMS inbox.

Every challan SMS is written into the `sms` table, and the GUI's SMS inbox shows it the way the owner's phone
would. By default nothing leaves this computer. For owners registered by hand in the GUI ("Register vehicle":
any plate, any phone number) the SMS can also be sent for real through an SMS gateway (wld/sms.py).

Tables (data/echallan.db, created and filled with dummy owners on first use):
  owners   plate -> owner name, phone, city, vehicle class; "registered" = added by hand in the GUI (real
           numbers, may get real SMS); the rest are made-up demo owners (numbers 0300-00000xx, inbox only)
  fines    offence + vehicle class -> amount in rupees               (demo amounts, edit configs/fines.json)
  challans one row per offence of one vehicle: plate read, owner, fine, evidence (snapshot, plate picture), status
  sms      message text sent to the owner's phone for every challan that could be sent

A plate that is not in the database is registered to one of the dummy owners (picked from the plate text, so the
same plate always gets the same owner): the demo then works with any plate number, as asked.
A plate that could not be read with enough confidence gives a challan with status "manual review" and no SMS.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = os.environ.get("WLD_PUBLIC", "") == "1"  # GUI shared with a public link (see wld/sms.py)
DB_PATH = ROOT / "data" / ("echallan_public.db" if PUBLIC else "echallan.db")
FINES_PATH = ROOT / "configs" / "fines.json"

OFFENCES = {"wrong_lane": "Wrong lane (lane not allowed for this vehicle type)",
            "wrong_way": "Driving the wrong way (against the lane's direction)",
            "speeding": "Over-speeding"}
DEFAULT_FINES = {  # rupees, demo values
    "wrong_lane": {"Bike": 1000, "LTV": 2000, "HTV": 5000},
    "wrong_way": {"Bike": 2000, "LTV": 5000, "HTV": 10000},
    "speeding": {"Bike": 1500, "LTV": 3000, "HTV": 6000},
}
PAY_DAYS = 10

_FIRST = ["Ali", "Ayesha", "Bilal", "Fatima", "Haris", "Hina", "Imran", "Kiran", "Usman", "Maryam", "Omar", "Sana",
          "Zain", "Nida", "Saad", "Amna", "Fahad", "Rabia", "Talha", "Mehwish", "Hassan", "Iqra", "Danish", "Sadia"]
_LAST = ["Khan", "Ahmed", "Raza", "Malik", "Hussain", "Butt", "Qureshi", "Sheikh", "Chaudhry", "Abbasi", "Siddiqui",
         "Javed"]
_CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar", "Quetta"]
_SEED_PLATES = ["LEA1234", "LEB4521", "LHR7788", "ICT2025", "KHI3344", "BKA612", "RIM909", "FDA4410", "MNA228",
                "PSH1590", "LEC9021", "AKX774"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS owners (
    id INTEGER PRIMARY KEY, plate TEXT UNIQUE, name TEXT, phone TEXT, city TEXT, vehicle_class TEXT,
    demo_assigned INTEGER DEFAULT 0, created TEXT, registered INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS fines (offence TEXT, vehicle_class TEXT, amount INTEGER, PRIMARY KEY (offence, vehicle_class));
CREATE TABLE IF NOT EXISTS challans (
    id INTEGER PRIMARY KEY, issued TEXT, due TEXT, video TEXT, run_dir TEXT, offence TEXT, vehicle_class TEXT,
    lanes TEXT, video_time_s REAL, track_id INTEGER, detail TEXT, plate TEXT, plate_confidence REAL,
    plate_status TEXT, owner_id INTEGER, amount INTEGER, status TEXT, snapshot TEXT, plate_image TEXT, html TEXT);
CREATE TABLE IF NOT EXISTS sms (
    id INTEGER PRIMARY KEY, phone TEXT, owner_id INTEGER, challan_id INTEGER, sent TEXT, text TEXT, read INTEGER DEFAULT 0,
    delivery TEXT DEFAULT 'demo', delivery_info TEXT DEFAULT '');
"""
_MIGRATE = {"owners": {"registered": "INTEGER DEFAULT 0"},
            "challans": {"paid": "INTEGER DEFAULT 0", "paid_at": "TEXT"},
            "sms": {"delivery": "TEXT DEFAULT 'demo'", "delivery_info": "TEXT DEFAULT ''"}}


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    for tbl, cols in _MIGRATE.items():  # databases made by an older version
        have = {r[1] for r in con.execute(f"PRAGMA table_info({tbl})")}
        for col, typ in cols.items():
            if col not in have:
                con.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {typ}")
    if not con.execute("SELECT COUNT(*) FROM owners").fetchone()[0]:
        _seed(con)
    _load_fines(con)
    return con


def _owner_for(seed: str) -> dict:
    h = int(hashlib.sha1(seed.encode()).hexdigest(), 16)
    return {"name": f"{_FIRST[h % len(_FIRST)]} {_LAST[(h // 31) % len(_LAST)]}",
            "city": _CITIES[(h // 977) % len(_CITIES)]}


def _seed(con):
    now = datetime.now().isoformat(timespec="seconds")
    for i, plate in enumerate(_SEED_PLATES, start=1):
        o = _owner_for(plate)
        con.execute("INSERT INTO owners (plate, name, phone, city, vehicle_class, created) VALUES (?,?,?,?,?,?)",
                    (plate, o["name"], f"0300-00000{i:02d}", o["city"], "LTV", now))
    con.commit()


def fines_table() -> dict:
    if FINES_PATH.exists():
        try:
            data = json.loads(FINES_PATH.read_text(encoding="utf-8"))
            return {k: {**DEFAULT_FINES.get(k, {}), **v} for k, v in {**DEFAULT_FINES, **data}.items()
                    if not k.startswith("_")}
        except (ValueError, AttributeError):
            pass
    return DEFAULT_FINES


def save_fines(table: dict) -> None:
    """Write fine amounts {offence: {class: rupees}} to configs/fines.json (used for every new challan)."""
    clean = {off: {cls: int(round(float(v))) for cls, v in per.items() if v is not None and float(v) >= 0}
             for off, per in table.items() if off in OFFENCES}
    FINES_PATH.parent.mkdir(parents=True, exist_ok=True)
    FINES_PATH.write_text(json.dumps({"_note": "fine in rupees per offence and vehicle class (edit in the GUI: "
                                               "Dashboard -> Rules, speed limits & fines)", **clean}, indent=2),
                          encoding="utf-8")


def reset_fines() -> None:
    FINES_PATH.unlink(missing_ok=True)


def _load_fines(con):
    for offence, per in fines_table().items():
        for cls, amount in per.items():
            con.execute("INSERT OR REPLACE INTO fines VALUES (?,?,?)", (offence, cls, int(amount)))
    con.commit()


def owner_of(con, plate: str, vehicle_class: str) -> sqlite3.Row:
    """The owner of `plate`; an unknown plate is registered to a dummy owner (demo)."""
    row = con.execute("SELECT * FROM owners WHERE plate = ?", (plate,)).fetchone()
    if row:
        return row
    n = con.execute("SELECT COUNT(*) FROM owners").fetchone()[0] + 1
    o = _owner_for(plate)
    con.execute("INSERT INTO owners (plate, name, phone, city, vehicle_class, demo_assigned, created) "
                "VALUES (?,?,?,?,?,1,?)", (plate, o["name"], f"0300-0000{n:03d}", o["city"], vehicle_class,
                                            datetime.now().isoformat(timespec="seconds")))
    con.commit()
    return con.execute("SELECT * FROM owners WHERE plate = ?", (plate,)).fetchone()


AWAITING = "awaiting registration"


def _owner_and_status(row):
    """(owner, challan status) for the owner row found for a read plate.

    A plate that is registered, or one of the built-in demo plates, gets its challan and SMS at once. A plate seen
    for the first time only has a made-up suggestion (demo_assigned = 1): the challan waits on the Register vehicle
    page until someone registers the vehicle, and only then is the SMS sent.
    """
    if row["demo_assigned"] and not row["registered"]:
        return None, AWAITING
    return row, "sent"


def pending_vehicles(con) -> list[dict]:
    """Vehicles with challans waiting for registration, with the made-up owner details to pre-fill the form."""
    return table(con, """SELECT c.plate, c.vehicle_class, COUNT(*) AS challans, SUM(c.amount) AS fine,
                         GROUP_CONCAT('EC-' || printf('%06d', c.id), ', ') AS ids, MAX(c.issued) AS last,
                         o.name, o.phone, o.city
                         FROM challans c JOIN owners o ON o.id = c.owner_id
                         WHERE c.status = ? GROUP BY c.plate ORDER BY last DESC""", (AWAITING,))


def release_pending(con, plate: str) -> int:
    """After a vehicle is registered: send the challans (and SMS) that were waiting for it. Returns how many."""
    owner = con.execute("SELECT * FROM owners WHERE plate = ? AND registered = 1", (plate,)).fetchone()
    if owner is None:
        return 0
    rows = con.execute("SELECT * FROM challans WHERE plate = ? AND status = ?", (plate, AWAITING)).fetchall()
    for r in rows:
        c = dict(r)
        c.update(status="sent", owner_id=owner["id"])
        con.execute("UPDATE challans SET status='sent', owner_id=? WHERE id=?", (owner["id"], c["id"]))
        rd = Path(c["run_dir"])
        c["snapshot_abs"] = rd / c["snapshot"] if c["snapshot"] else None
        c["plate_abs"] = rd / c["plate_image"] if c["plate_image"] else None
        if c.get("html"):
            _challan_html(c, owner, Path(c["html"]))
        c["delivery"] = notify(con, c, owner)
    con.commit()
    return len(rows)


def _img_tag(path: Path, alt: str, width: int) -> str:
    if not path or not Path(path).exists():
        return ""
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/jpeg;base64,{b64}" style="width:{width}px;max-width:100%">'


def _challan_html(c: dict, owner, out_path: Path) -> None:
    from .plates import pretty
    rows = [("Challan no.", f"EC-{c['id']:06d}"), ("Issued", c["issued"].replace("T", " ")),
            ("Pay by", c["due"]), ("Offence", OFFENCES.get(c["offence"], c["offence"])),
            ("Details", c["detail"]), ("Vehicle", f"{pretty(c['plate']) or 'not read'} ({c['vehicle_class']})"),
            ("Camera / video", f"{c['video']} at {c['video_time_s']:.1f} s, lane {c['lanes']}"),
            ("Owner", f"{owner['name']}, {owner['city']}" if owner else "-"),
            ("Fine", f"Rs {c['amount']:,}"), ("Status", c["status"])]
    body = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
    out_path.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>E-challan EC-{c['id']:06d}</title>
<style>body{{font-family:Arial,sans-serif;max-width:760px;margin:24px auto;color:#1d2430}}
.head{{background:#0f5132;color:#fff;padding:14px 18px;border-radius:8px 8px 0 0}}
.head h1{{margin:0;font-size:20px}} .demo{{background:#fff3cd;padding:6px 18px;font-size:13px}}
table{{width:100%;border-collapse:collapse}} th{{text-align:left;width:32%;background:#f3f5f7}}
th,td{{padding:8px 12px;border-bottom:1px solid #e3e6ea;font-size:14px}} .ev{{display:flex;gap:12px;margin-top:14px}}</style>
</head><body><div class="head"><h1>Traffic e-challan</h1>Automatic violation record</div>
<div class="demo">DEMO DOCUMENT - generated by the Traffic Violation Detection and E-Challan System project, not a real challan.</div>
<table>{body}</table><div class="ev">{_img_tag(c.get('snapshot_abs'), 'evidence', 470)}{_img_tag(c.get('plate_abs'), 'plate', 220)}</div>
</body></html>""", encoding="utf-8")


def sms_text(c: dict, owner) -> str:
    from .plates import pretty
    return (f"E-CHALLAN EC-{c['id']:06d}: Dear {owner['name']}, vehicle {pretty(c['plate'])} ({c['vehicle_class']}) "
            f"was recorded: {OFFENCES.get(c['offence'], c['offence']).split(' (')[0].lower()} ({c['detail']}) on "
            f"{c['issued'][:16].replace('T', ' ')}. Fine Rs {c['amount']:,}, pay by {c['due']}. "
            "[DEMO message - not a real challan]")


def issue(con, *, video: str, run_dir: Path, offence: str, vehicle_class: str, lanes: str, video_time_s: float,
          track_id: int | None, detail: str, plate=None, snapshot: str = "", plate_image: str = "") -> dict:
    """Write one challan (+ an SMS when the plate was read) and its printable HTML page. Returns the challan."""
    now = datetime.now()
    row = con.execute("SELECT amount FROM fines WHERE offence = ? AND vehicle_class = ?", (offence, vehicle_class)).fetchone()
    amount = int(row[0]) if row else 0
    text = plate.text if plate else ""
    status_plate = plate.status if plate else "manual review"
    owner, status = None, "manual review"
    suggested = None
    if status_plate == "read":
        suggested = owner_of(con, text, vehicle_class)
        owner, status = _owner_and_status(suggested)
    c = {"issued": now.isoformat(timespec="seconds"), "due": (now + timedelta(days=PAY_DAYS)).date().isoformat(),
         "video": video, "run_dir": str(run_dir), "offence": offence, "vehicle_class": vehicle_class, "lanes": lanes,
         "video_time_s": float(video_time_s), "track_id": track_id, "detail": detail, "plate": text,
         "plate_confidence": float(plate.confidence) if plate else 0.0, "plate_status": status_plate,
         "owner_id": suggested["id"] if suggested else None, "amount": amount, "status": status,
         "snapshot": snapshot, "plate_image": plate_image}
    cur = con.execute(f"INSERT INTO challans ({', '.join(c)}) VALUES ({', '.join('?' * len(c))})", tuple(c.values()))
    c["id"] = cur.lastrowid
    rd = Path(run_dir)
    (rd / "challans").mkdir(parents=True, exist_ok=True)
    html_path = rd / "challans" / f"challan_EC-{c['id']:06d}.html"
    c["snapshot_abs"] = rd / snapshot if snapshot else None
    c["plate_abs"] = rd / plate_image if plate_image else None
    _challan_html(c, owner, html_path)
    con.execute("UPDATE challans SET html = ? WHERE id = ?", (str(html_path), c["id"]))
    if owner:
        c["delivery"] = notify(con, c, owner)
    con.commit()
    c["html"] = str(html_path)
    c["owner"] = dict(owner) if owner else None
    return c


def notify(con, c: dict, owner) -> str:
    """Put the SMS in the inbox; for a hand-registered owner also send it with the configured gateway."""
    from . import sms
    text = sms_text(c, owner)
    if owner["registered"]:
        delivery, info = sms.send(owner["phone"], text)
    else:
        delivery, info = "demo", "demo owner: inbox only"
    con.execute("INSERT INTO sms (phone, owner_id, challan_id, sent, text, delivery, delivery_info) VALUES (?,?,?,?,?,?,?)",
                (owner["phone"], owner["id"], c["id"], datetime.now().isoformat(timespec="seconds"), text, delivery,
                 info[:300]))
    return delivery


def register(con, plate: str, name: str, phone: str, city: str = "", vehicle_class: str = "LTV") -> dict:
    """Add or update a vehicle owner by hand (any plate, any phone). Returns the owner row."""
    from .plates import clean
    p = clean(plate)
    if not p:
        raise ValueError("enter a plate number")
    now = datetime.now().isoformat(timespec="seconds")
    if con.execute("SELECT id FROM owners WHERE plate = ?", (p,)).fetchone():
        con.execute("UPDATE owners SET name=?, phone=?, city=?, vehicle_class=?, demo_assigned=0, registered=1 "
                    "WHERE plate=?", (name, phone, city, vehicle_class, p))
    else:
        con.execute("INSERT INTO owners (plate, name, phone, city, vehicle_class, demo_assigned, created, registered) "
                    "VALUES (?,?,?,?,?,0,?,1)", (p, name, phone, city, vehicle_class, now))
    con.commit()
    out = dict(con.execute("SELECT * FROM owners WHERE plate = ?", (p,)).fetchone())
    out["released"] = release_pending(con, p)  # challans that were waiting for this vehicle are sent now
    return out


def acknowledge(con, challan_id: int) -> None:
    """The owner acknowledged the challan SMS (= the challan is paid)."""
    con.execute("UPDATE challans SET paid = 1, paid_at = ? WHERE id = ? AND COALESCE(paid, 0) = 0",
                (datetime.now().isoformat(timespec="seconds"), challan_id))
    con.commit()


def records_for_phone(con, phone: str) -> list[dict]:
    """Every sent challan of the vehicle(s) registered to this phone, oldest first."""
    return table(con, """SELECT c.id, c.issued, c.offence, c.vehicle_class, c.plate, c.amount, c.lanes,
                         COALESCE(c.paid, 0) AS paid, c.paid_at, o.name
                         FROM challans c JOIN owners o ON o.id = c.owner_id
                         WHERE o.phone = ? AND c.status = 'sent' ORDER BY c.plate, c.id""", (phone,))


def unregister(con, owner_id: int) -> None:
    con.execute("DELETE FROM owners WHERE id = ? AND registered = 1", (owner_id,))
    con.commit()


def resolve(con, challan_id: int, plate: str) -> dict:
    """Manual review: an operator typed the plate seen in the evidence picture -> challan sent + SMS."""
    from .plates import clean
    row = con.execute("SELECT * FROM challans WHERE id = ?", (challan_id,)).fetchone()
    if row is None:
        raise ValueError(f"no challan {challan_id}")
    c = dict(row)
    c["plate"] = clean(plate)
    if not c["plate"]:
        raise ValueError("enter the plate number")
    suggested = owner_of(con, c["plate"], c["vehicle_class"])
    owner, status = _owner_and_status(suggested)
    con.execute("UPDATE challans SET plate=?, plate_status='entered by operator', plate_confidence=1.0, owner_id=?, "
                "status=? WHERE id=?", (c["plate"], suggested["id"], status, challan_id))
    c.update(status=status, owner_id=suggested["id"], plate_status="entered by operator")
    rd = Path(c["run_dir"])
    c["snapshot_abs"] = rd / c["snapshot"] if c["snapshot"] else None
    c["plate_abs"] = rd / c["plate_image"] if c["plate_image"] else None
    if c.get("html"):
        _challan_html(c, owner, Path(c["html"]))
    c["delivery"] = notify(con, c, owner) if owner else "awaiting"
    con.commit()
    return c


def table(con, sql: str, args=()) -> list[dict]:
    return [dict(r) for r in con.execute(sql, args).fetchall()]


def reset(db_path: Path = DB_PATH) -> None:
    """Delete all challans and messages (owners and fines stay)."""
    con = connect(db_path)
    con.execute("DELETE FROM challans")
    con.execute("DELETE FROM sms")
    con.execute("DELETE FROM owners WHERE demo_assigned = 1")
    con.commit()
    con.close()
