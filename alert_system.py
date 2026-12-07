# Alert system: snapshots, CSV/JSON incident logging and worker stats
import csv
import datetime
import json
import os
import threading

import cv2

import config

# One schema for both rows: a "fall" row at alert time and an "injury_update"
# row when the possible-injury estimate is decided (same incident_id).
CSV_COLUMNS = [
    "incident_id", "event_type", "date", "time", "camera_id", "location",
    "person_id", "fall_status", "injury_status", "injury_regions",
    "bbox", "snapshot_path",
]
FALL_STATUS = "Fall Detected"
PENDING = "Pending"
UNKNOWN = "Unknown"


def write_json_atomic(path, data):
    """Write JSON through a temp file so readers never see a half-written file."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
    os.replace(tmp, path)


def _csv_row(incident, event_type, injury_status, injury_regions, when):
    return [
        incident["incident_id"],
        event_type,
        when.strftime("%Y-%m-%d"),
        when.strftime("%H:%M:%S"),
        incident["camera_id"],
        incident["location"],
        incident["person_id"],
        incident["fall_status"],
        injury_status,
        "; ".join(injury_regions),
        " ".join(str(int(v)) for v in incident["bbox"]),
        incident.get("snapshot_path") or "",
    ]


class AlertSystem:
    def __init__(self):
        self.incidents = []
        self._sequence = 1
        self._ensure_files()

    # ------------------------------------------------------------------ setup
    def _ensure_files(self):
        os.makedirs(config.ALERTS_DIR, exist_ok=True)
        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
        self._archive_legacy_log(config.CSV_LOG, "csv")
        self._archive_legacy_log(config.JSON_LOG, "json")

        if not os.path.exists(config.CSV_LOG):
            with open(config.CSV_LOG, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)
        if not os.path.exists(config.JSON_LOG):
            write_json_atomic(config.JSON_LOG, [])

        self._sequence = self._read_last_sequence()

    @staticmethod
    def _archive_legacy_log(path, kind):
        """Move a log written by the old schema aside (data is kept, new file starts clean)."""
        if not os.path.exists(path):
            return
        legacy = False
        try:
            if kind == "csv":
                with open(path, newline="", encoding="utf-8") as f:
                    legacy = next(csv.reader(f), []) != CSV_COLUMNS
            else:
                with open(path, encoding="utf-8") as f:
                    rows = json.load(f)
                legacy = bool(rows) and any(
                    not isinstance(r, dict) or "event_type" not in r for r in rows
                )
        except (OSError, ValueError):
            legacy = True
        if not legacy:
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base, ext = os.path.splitext(path)
        archive = f"{base}_legacy_{stamp}{ext}"
        os.replace(path, archive)
        print(f"[ALERT] Archived log with the old format: {os.path.basename(archive)}")

    def _read_last_sequence(self):
        """Continue INC-000001 numbering across runs so incident_ids stay unique."""
        rows = self._load_json()
        highest = 0
        for row in rows:
            incident_id = str(row.get("incident_id", ""))
            if incident_id.startswith("INC-"):
                try:
                    highest = max(highest, int(incident_id.split("-")[-1]))
                except ValueError:
                    pass
        return highest + 1

    def _load_json(self):
        try:
            with open(config.JSON_LOG, encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, ValueError):
            return []
        return rows if isinstance(rows, list) else []

    def _write_json(self):
        write_json_atomic(config.JSON_LOG, self.incidents)

    def _append_csv(self, incident, event_type, injury_status, injury_regions, when):
        with open(config.CSV_LOG, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                _csv_row(incident, event_type, injury_status, injury_regions, when)
            )

    # --------------------------------------------------------------- snapshots
    def snapshot_path(self, person_id):
        """Target path for this alert: <YYYYMMDD>_<HHMMSS>_<CAMERA_ID>_ID<pid>.jpg"""
        now = datetime.datetime.now()
        name = f"{now:%Y%m%d}_{now:%H%M%S}_{config.CAMERA_ID}_ID{person_id}.jpg"
        return os.path.join(config.SNAPSHOT_DIR, name)

    def save_snapshot(self, frame, person_id):
        """Save the annotated frame as a JPEG; returns path relative to the project."""
        path = self.snapshot_path(person_id)
        cv2.imwrite(path, frame)
        return os.path.relpath(path, config.BASE_DIR).replace(os.sep, "/")

    # ------------------------------------------------------------------ beeps
    @staticmethod
    def _beep():
        """Audible alert in a background daemon thread so the video loop never blocks."""

        def _sound():
            try:
                if os.name == "nt":
                    import winsound
                    for _ in range(3):
                        winsound.Beep(880, 250)
                else:
                    print("\a", end="", flush=True)
            except Exception:
                print("\a", end="", flush=True)

        threading.Thread(target=_sound, daemon=True).start()

    # ---------------------------------------------------------------- logging
    @staticmethod
    def format_incident_id(sequence):
        return f"INC-{sequence:06d}"

    def next_incident_id(self):
        """Id of the incident that will be logged next (used for review lookup)."""
        return self.format_incident_id(self._sequence)

    def log_incident(self, person_id, frame_idx, fps, box, posture, conf,
                     snapshot_path=None, review=None):
        """Log one confirmed fall: CSV + JSON row with injury_status 'Pending'."""
        now = datetime.datetime.now()
        incident_id = self.next_incident_id()
        self._sequence += 1
        vid_time = frame_idx / fps if fps and fps > 0 else 0.0

        incident = {
            "incident_id": incident_id,
            "event_type": "fall",
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "camera_id": config.CAMERA_ID,
            "location": config.CAMERA_LOCATION,
            "person_id": person_id,
            "fall_status": FALL_STATUS,
            "injury_status": PENDING,
            "injury_regions": [],
            "bbox": [int(v) for v in box],
            "snapshot_path": snapshot_path or "",
            "frame": frame_idx,
            "video_time_sec": round(vid_time, 3),
            "posture": posture,
            "confidence": round(float(conf), 3),
            "reviewed_body_part": review["body_part"] if review else None,
            "review_note": review["note"] if review else None,
            "created_at": now.isoformat(timespec="seconds"),
        }
        self.incidents.append(incident)
        self._append_csv(incident, "fall", PENDING, [], now)
        self._write_json()
        self._beep()
        return incident

    def update_injury(self, incident_id, injury_status, injury_regions):
        """Append an injury_update row and update the same JSON incident in place."""
        incident = next(
            (i for i in self.incidents if i["incident_id"] == incident_id), None
        )
        if incident is None:
            return None
        regions = list(injury_regions or [])
        incident["injury_status"] = injury_status
        incident["injury_regions"] = regions
        incident["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        self._append_csv(incident, "injury_update", injury_status, regions,
                         datetime.datetime.now())
        self._write_json()
        return incident

    def finalize_pending(self):
        """Close incidents whose observation window never completed (run ended)."""
        for incident in list(self.incidents):
            if incident["injury_status"] == PENDING:
                self.update_injury(incident["incident_id"], UNKNOWN, [])

    # ------------------------------------------------------------------- stats
    def write_stats(self, total_workers, active_persons):
        """Write worker counters atomically every 30 frames and at the end of a run."""
        data = {
            "total_workers": int(total_workers),
            "total_fall_incidents": len(self.incidents),
            "active_persons": int(active_persons),
            "camera_id": config.CAMERA_ID,
            "location": config.CAMERA_LOCATION,
            "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        write_json_atomic(config.STATS_FILE, data)
        return data
