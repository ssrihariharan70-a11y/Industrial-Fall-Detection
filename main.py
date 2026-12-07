# Main entry point for Industrial Fall Detection System
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from tracker import PersonTracker
from fall_detector import FallDetector
from alert_system import AlertSystem
from injury_review import format_reviewed_injury, load_injury_reviews

# COCO skeleton connections for drawing
SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (0, 5), (0, 6),
]

STATS_WRITE_EVERY = 30   # frames between stats.json writes


def format_time(seconds):
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:05.2f}"


def draw_person(frame, person, status, feat, review=None):
    box = person["box"]
    pid = person["id"]
    kps = person["keypoints"]
    conf = person["conf"]
    x1, y1, x2, y2 = [int(v) for v in box]

    if status == "confirmed":
        color = config.COLOR_CONFIRMED
        fall_label = "Fall Detected"
        person_label = "Person (Accident / Fall)"
    elif status == "possible":
        color = config.COLOR_POSSIBLE
        fall_label = "Possible Fall"
        person_label = "Person (Possible Fall)"
    else:
        color = config.COLOR_NORMAL
        fall_label = "No Fall"
        person_label = f"Person {conf:.0%}"

    thickness = config.CONFIRMED_BOX_THICKNESS if status == "confirmed" else (
        3 if status == "possible" else 2
    )
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    caption_size = cv2.getTextSize(
        person_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )[0]
    caption_height = caption_size[1] + 10
    caption_y = max(0, y1 - caption_height)
    cv2.rectangle(
        frame, (x1, caption_y), (x1 + caption_size[0] + 10, y1), color, -1
    )
    cv2.putText(
        frame, person_label, (x1 + 5, max(caption_size[1] + 2, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
    )

    # human review wins over the pose estimate when a reviewer selected a region
    if review:
        injury_label = format_reviewed_injury(review)
    else:
        injury_label = feat.get("injury_status") or "Not assessed"

    lines = (
        f"ID: {pid:03d}",
        f"Fall detection: {fall_label}",
        f"Injury: {injury_label}",
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    line_height = 28
    icon_width = 42 if status in ("possible", "confirmed") else 12
    text_width = max(cv2.getTextSize(line, font, font_scale, 1)[0][0] for line in lines)
    card_width = text_width + icon_width + 24
    card_height = line_height * len(lines) + 18
    frame_height, frame_width = frame.shape[:2]
    card_x = min(max(x1, 0), max(0, frame_width - card_width))
    card_y = max(0, y1 - card_height - 8)
    card_bottom = min(frame_height - 1, card_y + card_height)
    card_right = min(frame_width - 1, card_x + card_width)
    cv2.rectangle(frame, (card_x, card_y), (card_right, card_bottom), (24, 24, 24), -1)
    cv2.rectangle(frame, (card_x, card_y), (card_right, card_bottom), color, 2)

    text_x = card_x + icon_width
    if status in ("possible", "confirmed"):
        icon_x = card_x + 12
        icon_y = card_y + 17
        cv2.line(frame, (icon_x, icon_y + 23), (icon_x + 12, icon_y), color, 2)
        cv2.line(frame, (icon_x + 12, icon_y), (icon_x + 24, icon_y + 23), color, 2)
        cv2.line(frame, (icon_x + 24, icon_y + 23), (icon_x, icon_y + 23), color, 2)
        cv2.putText(
            frame, "!", (icon_x + 9, icon_y + 19), font, 0.5, color, 2, cv2.LINE_AA
        )

    text_y = card_y + 25
    for line in lines:
        cv2.putText(
            frame, line, (text_x, text_y), font, font_scale, color, 1, cv2.LINE_AA
        )
        text_y += line_height

    # pose skeleton
    if config.SHOW_POSE and kps is not None:
        for idx, (x, yy, c) in enumerate(kps):
            if c > 0.3:
                cv2.circle(frame, (int(x), int(yy)), 3, config.COLOR_KEYPOINT, -1)
        for a, b in SKELETON:
            if a < len(kps) and b < len(kps):
                if kps[a][2] > 0.3 and kps[b][2] > 0.3:
                    cv2.line(frame, (int(kps[a][0]), int(kps[a][1])),
                             (int(kps[b][0]), int(kps[b][1])), (200, 200, 200), 1)


def review_key(incident_id):
    """Reviews are keyed by the numeric part of an incident id (INC-000007 -> 7)."""
    if not incident_id:
        return None
    try:
        return int(str(incident_id).split("-")[-1])
    except ValueError:
        return None


def run(input_path, output_path, injury_reviews_path=None):
    # "0", "1", ... are webcam indices, everything else is a file or RTSP URL
    is_camera = str(input_path).isdigit()
    if not is_camera and not os.path.exists(input_path):
        print(f"Input video not found: {input_path}")
        return 1

    injury_reviews = load_injury_reviews(injury_reviews_path)
    cap = cv2.VideoCapture(int(input_path) if is_camera else input_path)
    if not cap.isOpened():
        print(f"Cannot open video: {input_path}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_fps = config.OUTPUT_FPS or fps
    fourcc = cv2.VideoWriter_fourcc(*config.OUTPUT_VIDEO_CODEC)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    writer = cv2.VideoWriter(output_path, fourcc, out_fps, (width, height))

    tracker = PersonTracker()
    fall_detector = FallDetector(fps=fps)
    alert_system = AlertSystem()
    person_incident_ids = {}    # pid -> incident_id (str)
    person_injury_status = {}   # pid -> last rendered injury status (to catch "Pending" ending)
    person_last_seen_frames = {}
    seen_worker_ids = set()     # every unique person id seen this session
    used_review_ids = set()

    frame_idx = 0
    t0 = time.time()
    print(f"Processing: {input_path} ({width}x{height}, {fps:.2f}fps, {total} frames)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        persons = tracker.track(frame)

        active_ids = set()
        new_alerts = []        # (person, feat) confirmed on this frame
        injury_updates = []    # (incident_id, status, regions) decided on this frame

        for p in persons:
            pid = p["id"]
            if pid < 0:
                continue
            active_ids.add(pid)
            seen_worker_ids.add(pid)
            status, feat, alert_triggered = fall_detector.update(
                pid, p["box"], p["keypoints"], frame_idx
            )

            if alert_triggered:
                new_alerts.append((p, feat))

            incident_id = person_incident_ids.get(pid)
            if incident_id is not None:
                person_last_seen_frames[pid] = frame_idx

            injury_status = feat.get("injury_status", "Not assessed")
            if incident_id is not None and \
                    person_injury_status.get(pid) == "Pending" and \
                    injury_status != "Pending":
                injury_updates.append(
                    (incident_id, injury_status, feat.get("injury_regions", []))
                )
            person_injury_status[pid] = injury_status

            review = injury_reviews.get(review_key(incident_id))
            draw_person(frame, p, status, feat, review)

        fall_detector.cleanup(active_ids, frame_idx)
        for pid, last_seen_frame in list(person_last_seen_frames.items()):
            if pid not in active_ids and \
                    frame_idx - last_seen_frame > config.TRACK_LOST_GRACE_FRAMES:
                person_incident_ids.pop(pid, None)
                person_injury_status.pop(pid, None)
                person_last_seen_frames.pop(pid, None)

        # HUD
        elapsed = frame_idx / fps if fps > 0 else 0
        cv2.putText(frame, f"Industrial Fall Detection System", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Frame: {frame_idx}/{total}  Time: {format_time(elapsed)}  Persons: {len(persons)}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Confirmed falls: {len(alert_system.incidents)}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_CONFIRMED, 1, cv2.LINE_AA)

        # Frame is fully annotated now: snapshot, then log one incident per alert.
        for p, feat in new_alerts:
            snapshot = alert_system.save_snapshot(frame, p["id"])
            review = injury_reviews.get(review_key(alert_system.next_incident_id()))
            incident = alert_system.log_incident(
                p["id"], frame_idx, fps, p["box"], feat["posture"], p["conf"],
                snapshot_path=snapshot, review=review,
            )
            person_incident_ids[p["id"]] = incident["incident_id"]
            person_injury_status[p["id"]] = incident["injury_status"]
            if review:
                used_review_ids.add(review_key(incident["incident_id"]))
            print(f"[ALERT] Frame {frame_idx} | Person {p['id']} | FALL DETECTED | "
                  f"{incident['incident_id']} | video time {format_time(incident['video_time_sec'])}")

        # Injury estimate decided -> append an update row for the same incident.
        for incident_id, injury_status, regions in injury_updates:
            alert_system.update_injury(incident_id, injury_status, regions)
            print(f"[INJURY] {incident_id} -> {injury_status}")

        writer.write(frame)
        frame_idx += 1

        if frame_idx % STATS_WRITE_EVERY == 0:
            alert_system.write_stats(len(seen_worker_ids), len(active_ids))

        if frame_idx % 50 == 0:
            dt = time.time() - t0
            print(f"  processed {frame_idx}/{total} frames ({frame_idx/max(dt,1e-6):.1f} fps)")

    cap.release()
    writer.release()

    # close incidents whose observation window never completed, then write final stats
    alert_system.finalize_pending()
    alert_system.write_stats(len(seen_worker_ids), 0)

    print(f"Done. Output: {output_path}")
    print(f"Workers seen: {len(seen_worker_ids)}")
    print(f"Total incidents logged: {len(alert_system.incidents)}")
    print(f"CSV: {config.CSV_LOG}")
    print(f"JSON: {config.JSON_LOG}")
    print(f"Stats: {config.STATS_FILE}")
    print(f"Snapshots: {config.SNAPSHOT_DIR}")
    unused_review_ids = sorted(set(injury_reviews) - used_review_ids)
    if unused_review_ids:
        print(f"[REVIEW] No matching detected incidents for review IDs: {unused_review_ids}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Industrial Workplace Accident & Fall Detection System")
    parser.add_argument("--input", "-i", type=str, default=None, help="Input video path")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output video path")
    parser.add_argument(
        "--injury-reviews",
        type=str,
        default=None,
        help="JSON file with human-reviewed body parts, keyed by incident ID",
    )
    args = parser.parse_args()

    if args.input is None:
        # default sample
        candidates = [
            os.path.join(config.INPUT_DIR, "sample.mp4"),
            os.path.join(config.INPUT_DIR, "sample3.mp4"),
        ]
        for c in candidates:
            if os.path.exists(c):
                args.input = c
                break
        if args.input is None:
            print("No input video provided and no default found in input_videos/.")
            print("Usage: python main.py --input path/to/video.mp4 --output path/to/out.mp4")
            return 1

    if args.output is None:
        if str(args.input).isdigit():
            base = f"webcam_{args.input}"
        else:
            base = os.path.splitext(os.path.basename(args.input))[0]
        args.output = os.path.join(config.OUTPUT_DIR, f"{base}_annotated.mp4")

    return run(args.input, args.output, args.injury_reviews)


if __name__ == "__main__":
    sys.exit(main())
