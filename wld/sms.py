"""Sending the challan SMS for real (optional). Default: demo only - messages go to the local inbox.

Providers (set in the GUI, E-challan -> SMS settings; saved in configs/sms.json, which holds your login - keep it
private and do not share it):
  demo     nothing is sent; the message only appears in the GUI's SMS inbox (default)
  android  an Android phone with the free open-source app "SMS Gateway for Android" (sms-gate.app) sends the SMS
           from its own SIM card. In the app: Local Server -> on -> Start; it shows the phone's address and a
           username / password. URL: http://<phone-ip>:8080/message (PC and phone on the same Wi-Fi), or the app's
           cloud server https://api.sms-gate.app/3rdparty/v1/message with the cloud username / password.
  twilio   Twilio account SID, auth token and a Twilio "from" number (paid service).

Safety: a real SMS is only ever sent to an owner registered by hand in the GUI ("Register vehicle"). The made-up
demo owners (and plates the demo assigns to them) only get inbox messages, because their numbers are invented and
could belong to someone.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "sms.json"
# WLD_PUBLIC=1 (set by run_ngrok.* and web/streamlit_app.py): strangers can open the GUI, so SMS stays in demo mode,
# the gateway login is never loaded, and wld/challan.py uses a separate demo database without real phone numbers
PUBLIC = os.environ.get("WLD_PUBLIC", "") == "1"
PROVIDERS = {"demo": "Demo only (local inbox, nothing is sent)",
             "android": "Android phone (SMS Gateway app, free, uses the phone's SIM)",
             "twilio": "Twilio (paid SMS service)"}
DEFAULTS = {"provider": "demo", "country_code": "+92",
            "android": {"url": "http://192.168.1.50:8080/message", "username": "", "password": ""},
            "twilio": {"account_sid": "", "auth_token": "", "from_number": ""}}
TIMEOUT_S = 10


def load_config(path: Path | None = None) -> dict:
    path = Path(path or CONFIG_PATH)
    cfg = json.loads(json.dumps(DEFAULTS))
    if path.exists() and not PUBLIC:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for k, v in data.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        except ValueError:
            pass
    return cfg


def save_config(cfg: dict, path: Path | None = None) -> None:
    if PUBLIC:
        raise RuntimeError("SMS settings cannot be changed in public mode (WLD_PUBLIC=1)")
    path = Path(path or CONFIG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def to_e164(phone: str, country_code: str = "+92") -> str:
    """0300-1234567 / 923001234567 / +92 300 1234567 -> +923001234567."""
    digits = re.sub(r"[^\d+]", "", phone or "")
    cc = country_code if country_code.startswith("+") else "+" + country_code
    if digits.startswith("+"):
        return digits
    if digits.startswith("00"):
        return "+" + digits[2:]
    if digits.startswith(cc[1:]):
        return "+" + digits
    if digits.startswith("0"):
        return cc + digits[1:]
    return cc + digits


def valid_phone(phone: str) -> bool:
    return bool(re.fullmatch(r"\+\d{10,15}", to_e164(phone)))


def _post(url, data: bytes, headers: dict, user: str, password: str) -> tuple[bool, str]:
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    if user or password:
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        req.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            body = r.read(400).decode("utf-8", "replace")
            return 200 <= r.status < 300, f"HTTP {r.status} {body}".strip()
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read(300).decode('utf-8', 'replace')}"
    except (urllib.error.URLError, OSError) as e:
        return False, f"could not reach the SMS service: {getattr(e, 'reason', e)}"


def send(phone: str, text: str, cfg: dict | None = None) -> tuple[str, str]:
    """Send one SMS with the configured provider. Returns (status, info); status = "demo" / "sent" / "failed"."""
    cfg = cfg or load_config()
    provider = "demo" if PUBLIC else cfg.get("provider", "demo")
    if provider == "demo":
        return "demo", "demo mode: shown in the inbox only"
    number = to_e164(phone, cfg.get("country_code", "+92"))
    if not valid_phone(number):
        return "failed", f"not a valid phone number: {phone}"
    if provider == "android":
        a = cfg.get("android", {})
        body = json.dumps({"textMessage": {"text": text}, "phoneNumbers": [number]}).encode()
        ok, info = _post(a.get("url", ""), body, {"Content-Type": "application/json"}, a.get("username", ""),
                         a.get("password", ""))
    elif provider == "twilio":
        t = cfg.get("twilio", {})
        url = f"https://api.twilio.com/2010-04-01/Accounts/{t.get('account_sid', '')}/Messages.json"
        body = urllib.parse.urlencode({"To": number, "From": t.get("from_number", ""), "Body": text}).encode()
        ok, info = _post(url, body, {"Content-Type": "application/x-www-form-urlencoded"}, t.get("account_sid", ""),
                         t.get("auth_token", ""))
    else:
        return "failed", f"unknown SMS provider '{provider}'"
    return ("sent" if ok else "failed"), info
