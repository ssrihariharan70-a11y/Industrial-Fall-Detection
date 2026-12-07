# Industrial Fall Detection System

## Project Overview

An AI-assisted computer vision application for detecting potential worker falls in video streams. It distinguishes a sudden fall followed by sustained horizontal posture from normal standing, walking, bending, sitting, and crouching. Confirmed events can trigger an audible alert, be recorded locally, and appear on a Flask-backed HTML dashboard.

## Project Objective

Provide a practical, configurable fall-monitoring prototype for recorded video, webcams, and RTSP streams. The system supports safety monitoring; pose-based estimates are not medical diagnoses and must not be used to rule out an injury.

## Technologies Used

- Python
- OpenCV and NumPy for video and image processing
- Ultralytics YOLOv8-Pose for person detection and pose keypoints
- ByteTrack (through Ultralytics) for person tracking
- Flask for the dashboard and read-only JSON API
- HTML, CSS, and vanilla JavaScript for the dashboard
- CSV and JSON for local incident data

## System Architecture

```text
Video file / webcam / RTSP
            |
            v
 YOLO person + pose estimation
            |
            v
  ByteTrack person tracking
            |
            v
 Fall state machine and pose-based possible-injury estimate
            |
            +----> Local alerts, snapshots, CSV/JSON stats
            |
            +----> Annotated video

Local incident data <----> Flask JSON API <----> HTML dashboard
```

`main.py` coordinates the video pipeline. Detection, tracking, pose estimation, and fall-state logic are separated into their own modules. `alert_system.py` manages local event outputs, while `server.py` serves dashboard data and `dashboard.html` renders it.

## Features

- Detects potential falls using bounding-box shape, pose, motion, and temporal persistence.
- Tracks multiple people and maintains state across short tracking gaps.
- Raises a non-blocking audible alert and captures a snapshot for a confirmed fall.
- Records incident events and worker statistics locally.
- Serves a live dashboard with incident summaries and snapshot links.
- Supports optional human review of possible injury categories.
- Includes unit tests for injury estimation, review handling, and display behavior.

## Project Folder Structure
```
industrial_fall_detection/
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- alert_system.py       # Local alerts, incident logs, snapshots, and stats
|-- config.py             # Thresholds, paths, camera metadata, and colors
|-- dashboard.html        # Browser dashboard
|-- dashboard.png         # Dashboard image asset
|-- detector.py           # YOLO person detector
|-- fall_detector.py      # Fall state machine and possible-injury estimate
|-- injury_review.py      # Human-review data validation and formatting
|-- main.py               # Video processing entry point
|-- pose_estimator.py     # YOLOv8-Pose keypoint estimation
|-- server.py             # Flask dashboard and JSON API
|-- tracker.py            # ByteTrack integration
|-- tests/
|   `-- test_injury_review.py
|-- alerts/               # Created at runtime; contents are git-ignored
|-- input_videos/         # Add local input videos; contents are git-ignored
`-- output_videos/        # Generated outputs; contents are git-ignored
```

Runtime incident records, snapshots, input/output videos, model weights, caches, and local environment files are intentionally excluded from version control. Ultralytics downloads model weights when first needed.

## Detection Logic (reduces false positives)
The system uses multiple indicators instead of classifying "lying down" alone:
- Bounding-box aspect ratio (width/height)
- Torso angle from vertical using shoulder-to-hip keypoints
- Centroid velocity (sudden downward movement)
- Temporal persistence (person must stay horizontal for N frames to confirm)

States:
- `normal`: standing/walking/bending/sitting
- `possible`: sudden drop detected, awaiting confirmation
- `confirmed`: person remains horizontal after a sudden drop → alert

Sitting/crouching/bending are NOT classified as accidents unless preceded by a sudden drop and followed by sustained lying.

One alert fires per fall episode; the flag resets only when the person stands up again. A lost track keeps its state for `TRACK_LOST_GRACE_FRAMES` before it is dropped.

## Possible injury estimate - one function only
`fall_detector.estimate_injury_regions(history, confirmed_frame_idx, frame_idx, feat, min_frames)`
is the **only** place an injury estimate is produced, so a trained model can replace it later without touching the state machine, the logger or the dashboard.

How it works:
- Regions come from YOLO COCO keypoints: Right arm `6,8,10`, Left arm `5,7,9`, Right leg `12,14,16`, Left leg `11,13,15`, Body `5,6,11,12`.
- Per region it takes the mean keypoint movement between frames divided by the person's box height `h`; only keypoints with confidence > 0.3 are used.
- If a region stays below `MOVE_THRESHOLD_RATIO` (2% of body height per frame) for `INJURY_NO_MOVE_SECONDS` after confirmation, it becomes a candidate.
- `Back` is a rough guess: the **Body** region is still **and** the person is lying (`feat["horizontal"]`).
- A region with no valid keypoint is `Unknown` and is never reported as an injury.

Injury status values:
| Status | Meaning |
|--------|---------|
| `Pending` | fall confirmed, the 5-second observation window is still running |
| `Possible Injury: <region1>; <region2>` | at least one region stayed still |
| `No Injury` | measurable, but nothing stayed still |
| `Unknown` | no measurable region (occlusion, no pose) |

Everything is worded as **possible**; the words "injured" and "fracture" are never shown in code output, logs or UI. Pose-based estimates are not medical advice.

## Alerts, snapshots and logs
On a confirmed fall the system:
1. beeps in a background daemon thread (never blocks the video loop),
2. saves the annotated frame to `alerts/snapshots/<YYYYMMDD>_<HHMMSS>_<CAMERA_ID>_ID<pid>.jpg`,
3. writes one incident with a unique `incident_id` (`INC-000001`, continuing across runs),
4. writes the fall row with `injury_status = "Pending"`.

### Why one row plus an update row
The fall is known immediately, but the possible-injury estimate needs `INJURY_NO_MOVE_SECONDS` of observation after confirmation. So the log keeps **one row per event, not one rewritten row**:
- a `fall` row at alert time with `injury_status = "Pending"`,
- an `injury_update` row appended later with the **same** `incident_id` and the final `injury_status`.

The CSV therefore keeps a complete audit trail (you can see *when* the fall happened and *when* the estimate was decided), while `fall_incidents.json` stores **one object per incident that is updated in place** - that is what the dashboard reads, so it never shows duplicate incidents. The update row's `date`/`time` are the moment the estimate was decided.

CSV columns: `incident_id, event_type, date, time, camera_id, location, person_id, fall_status, injury_status, injury_regions, bbox, snapshot_path`
(`event_type` is `fall` or `injury_update`, `injury_regions` is `"; "`-separated text.)

## Worker stats
- `total_workers`: unique person IDs seen in the session
- `total_fall_incidents`: incidents logged
- `active_persons`: IDs seen in the current frame

`alerts/stats.json` is written every 30 frames and at the end of the run, through a temp file + `os.replace()` so the server never reads a half-written file.

## Installation

```powershell
cd C:\Users\ssrih\industrial_fall_detection
pip install -r requirements.txt
```

The Ultralytics model weights are not stored in this repository. Ultralytics downloads the selected weights (including `yolov8n-pose.pt`) when the application first loads the model.

## Execution Instructions

```powershell
# Terminal 1 - detection on a file, webcam or RTSP stream
python main.py --input input_videos/sample.mp4
python main.py --input 0                      # webcam (index 0)
python main.py --input rtsp://user:pass@ip/stream

# Terminal 2 - dashboard backend
python server.py
```

Then open <http://127.0.0.1:5000>.

The dashboard shows total detected workers, total fall incidents, active persons, and the last 20 incidents (newest first) with fall status, injury status, injury-region chips, location, camera, time and a snapshot link. It auto-refreshes every 3 seconds.

### Outputs
- `output_videos/<name>_annotated.mp4`: annotated video with boxes, IDs, posture, fall status, injury overlay.
- `alerts/fall_incidents.csv`: one row per event (`fall` / `injury_update`).
- `alerts/fall_incidents.json`: one object per incident, updated in place.
- `alerts/snapshots/*.jpg`: frame captured at each confirmed fall.
- `alerts/stats.json`: worker counters for the dashboard.

### API
| Route | Returns |
|-------|---------|
| `GET /` | `dashboard.html` |
| `GET /api/stats` | `{total_workers, total_fall_incidents, active_persons, camera_id, location}` |
| `GET /api/incidents?limit=20` | latest incidents, newest first, one object per incident_id |
| `GET /api/snapshot/<filename>` | snapshot JPEG (path traversal blocked) |

Missing files return empty data instead of errors, so the dashboard works before the first run.

## Visual Indicators
| Status | Box Color | Label |
|--------|-----------|-------|
| Normal | Green | `No Fall`, `Injury: Not assessed` |
| Possible fall | Yellow | `Possible Fall` |
| Confirmed fall | Red, thick box | `Fall Detected`, `Injury: Pending` → `Possible Injury: ...` / `No Injury` / `Unknown` |

Text lines are always, in order: `ID: <pid>`, `Fall detection: <status>`, `Injury: <status>`.

A fall prompts a medical check; do not use the system to rule out an injury.

## Human review (optional)
For a human review, edit `alerts/injury_reviews.json` as a JSON sidecar keyed by the incident number from `alerts/fall_incidents.json` (the numeric part of `INC-000007` → `7`). Supported selections: `head`, `leg`, `left_hand`, `right_hand`, `left_leg`, `right_leg`, `body_injured`, plus legacy `torso`, `left_arm`, `right_arm`, `left_foot`, `right_foot`, `unknown`, `no_injury_observed`. They render as `Possible Injury: <part>`, `Unknown` or `No Injury` and override the pose estimate on the overlay.

```json
{
  "1": {"body_part": "left_leg", "note": "Possible injury; needs assessment"},
  "2": {"body_part": "head", "note": "Reviewed by site responder"}
}
```

```powershell
python main.py --input input_videos/my_video.mp4 --output output_videos/reviewed.mp4 --injury-reviews alerts/injury_reviews.json
```

## Testing
```powershell
python -m unittest discover -s tests
python -m py_compile main.py fall_detector.py alert_system.py config.py server.py
```
Test scenarios: walking, standing, bending, sitting, crouching, sudden fall, lying down, multiple people.

## Known Limitations
- **Pose-based estimate only, not a medical diagnosis.** It reads keypoint movement, it does not examine anyone.
- **Back detection is a rough guess** - there is no "back" keypoint, it is inferred from a still torso while lying.
- **Rule-based fall logic**; lighting and camera angle affect results. Tune thresholds in `config.py` (aspect ratio, torso angle, confirmation frames, drop ratio) for your camera.
- **Occluded body parts show as `Unknown`** - no confident keypoints means no estimate for that region.

## Extending to Real-time CCTV
Replace `cv2.VideoCapture(file)` with an RTSP URL or a webcam index (`cv2.VideoCapture(0)`). The same `track → fall_detect → alert` loop runs frame-by-frame and the dashboard keeps reading the same files.
