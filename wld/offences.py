"""From alarms to challans: one record per offence of one vehicle, with its plate read and (optionally) an e-challan.

Used by the video engine when plate reading or e-challans are switched on (both need tracking):
  * every frame: the largest views of each tracked vehicle are kept (wld/plates.PlateCollector)
  * when a lane violation, wrong-way or speeding event of a vehicle ends it is queued here; once the vehicle has
    left the picture (not seen for LEAVE_S) its plate is read from all kept views and the challan is issued
  * one challan per vehicle per offence type: a bus that drifts from one restricted lane into the next gets one
    wrong-lane challan listing both lanes, not two
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2

LEAVE_S = 1.0


class OffenceDesk:
    def __init__(self, out_dir: Path, video: str, read_plates: bool, issue_challans: bool, fields: list,
                 class_of=None, db_path=None):
        from .plates import PlateCollector

        self.out_dir, self.video = Path(out_dir), video
        self.read_plates, self.issue_challans = read_plates, issue_challans
        self.class_of = class_of or (lambda tid, fallback: fallback)
        self.collector = PlateCollector()
        self.reader = None
        self.con = None
        if issue_challans:
            from .challan import DB_PATH, connect
            self.con = connect(db_path or DB_PATH)
        self.pending: list[dict] = []
        self.issued: dict = {}          # (track id, offence) -> record
        self.last_seen: dict = {}
        self.plate_labels: dict = {}    # track id -> plate text to draw
        self.records: list[dict] = []
        self.file = open(self.out_dir / "offences.csv", "w", newline="", encoding="utf-8")
        self.log = csv.DictWriter(self.file, fieldnames=fields)
        self.log.writeheader()

    def observe(self, frame, items, t: float) -> None:
        """Call before drawing on the frame: keeps clean views of the vehicles."""
        for d, _, _ in items:
            tid = getattr(d, "tid", None)
            if tid is None:
                continue
            self.last_seen[tid] = t
            if self.read_plates:
                self.collector.offer(frame, d)

    def add(self, offence: str, event_id: int, tid: int, vehicle_class: str, lane_label: str, time_s: float,
            detail: str, snapshot: str) -> None:
        key = (tid, offence)
        if key in self.issued:  # same vehicle, same offence: one challan, add the lane
            rec = self.issued[key]
            if lane_label not in rec["lanes"].split("+"):
                rec["lanes"] += "+" + lane_label
            return
        rec = {"offence": offence, "event_id": event_id, "video": self.video, "track_id": tid,
               "vehicle_class": vehicle_class, "lanes": lane_label, "time_s": round(time_s, 2), "detail": detail,
               "snapshot": snapshot}
        self.issued[key] = rec
        self.pending.append(rec)

    def process(self, t: float, force: bool = False) -> list[dict]:
        """Finish the offences of vehicles that have left (or all, at the end). Returns the finished records."""
        done = []
        for rec in list(self.pending):
            tid = rec["track_id"]
            if force or t - self.last_seen.get(tid, -1e9) >= LEAVE_S:
                self.pending.remove(rec)
                self._finish(rec)
                done.append(rec)
        if not force:  # forget views of vehicles long gone without an offence
            for tid in [k for k, v in self.last_seen.items() if t - v > 10.0]:
                if not any(r["track_id"] == tid for r in self.pending):
                    self.collector.drop(tid)
                    del self.last_seen[tid]
        return done

    def _finish(self, rec: dict) -> None:
        from .plates import PlateReader, pretty

        tid = rec["track_id"]
        rec["vehicle_class"] = self.class_of(tid, rec["vehicle_class"])
        plate = None
        if self.read_plates:
            if self.reader is None:
                self.reader = PlateReader()
            plate = self.reader.read_vehicle(self.collector.crops(tid))
            rec.update(plate=plate.text, plate_confidence=plate.confidence, plate_status=plate.status)
            if plate.image is not None:
                name = f"snapshots/plate_{rec['offence']}_{rec['event_id']:03d}.jpg"
                cv2.imwrite(str(self.out_dir / name), plate.image)
                rec["plate_image"] = name
            if plate.text:
                self.plate_labels[tid] = pretty(plate.text)
        if self.issue_challans:
            from .challan import issue
            c = issue(self.con, video=self.video, run_dir=self.out_dir, offence=rec["offence"],
                      vehicle_class=rec["vehicle_class"], lanes=rec["lanes"], video_time_s=rec["time_s"], track_id=tid,
                      detail=rec["detail"], plate=plate, snapshot=rec["snapshot"], plate_image=rec.get("plate_image", ""))
            rec.update(challan_id=f"EC-{c['id']:06d}", challan_status=c["status"], fine_rs=c["amount"],
                       owner=(c["owner"] or {}).get("name", ""), phone=(c["owner"] or {}).get("phone", ""))
        self.records.append(rec)
        self.log.writerow({k: rec.get(k, "") for k in self.log.fieldnames})
        self.file.flush()

    def close(self) -> None:
        self.process(0.0, force=True)
        self.file.close()
        if self.con is not None:
            self.con.close()

    def summary(self) -> dict:
        out = {"offences": len(self.records)}
        if self.read_plates:
            out["plates_read"] = sum(r.get("plate_status") == "read" for r in self.records)
            out["plates_manual_review"] = sum(r.get("plate_status") != "read" for r in self.records)
        if self.issue_challans:
            out["challans_sent"] = sum(r.get("challan_status") == "sent" for r in self.records)
            out["challans_manual_review"] = sum(r.get("challan_status") == "manual review" for r in self.records)
            out["challans_awaiting_registration"] = sum(r.get("challan_status") == "awaiting registration"
                                                        for r in self.records)
            out["fines_rs"] = sum(int(r.get("fine_rs") or 0) for r in self.records if r.get("challan_status") == "sent")
        return out
