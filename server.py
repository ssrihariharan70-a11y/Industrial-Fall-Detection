# server.py - read-only Flask backend for the dashboard.
# It only reads files written by main.py; no detection runs here.
import json
import os

from flask import Flask, jsonify, request, send_from_directory

import config

app = Flask(__name__, static_folder=None)


def _read_json(path, default):
    """Return default (never an error) when the file is missing or half-written."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


@app.route("/")
def index():
    return send_from_directory(config.BASE_DIR, "dashboard.html")


@app.route("/api/stats")
def stats():
    data = _read_json(config.STATS_FILE, {})
    if not isinstance(data, dict):
        data = {}
    return jsonify({
        "total_workers": data.get("total_workers", 0),
        "total_fall_incidents": data.get("total_fall_incidents", 0),
        "active_persons": data.get("active_persons", 0),
        "camera_id": data.get("camera_id", config.CAMERA_ID),
        "location": data.get("location", config.CAMERA_LOCATION),
        "updated_at": data.get("updated_at"),
    })


@app.route("/api/incidents")
def incidents():
    limit = request.args.get("limit", 20, type=int) or 20
    limit = max(1, min(limit, 200))

    rows = _read_json(config.JSON_LOG, [])
    if not isinstance(rows, list):
        rows = []

    # one object per incident_id, keeping the latest injury_status
    newest_by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        incident_id = row.get("incident_id")
        if incident_id in newest_by_id:
            del newest_by_id[incident_id]   # re-insert so newest stays last
        newest_by_id[incident_id] = row

    ordered = list(newest_by_id.values())
    ordered.reverse()   # log is append-ordered -> newest first
    return jsonify(ordered[:limit])


@app.route("/api/snapshot/<filename>")
def snapshot(filename):
    # block path traversal: only bare filenames inside SNAPSHOT_DIR
    name = os.path.basename(filename.replace("\\", "/"))
    if name != filename or name in ("", ".", ".."):
        return jsonify({"error": "invalid snapshot name"}), 404
    return send_from_directory(config.SNAPSHOT_DIR, name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
