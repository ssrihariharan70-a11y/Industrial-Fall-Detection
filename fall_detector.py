# fall_detector.py (fixed)
import math
from collections import deque

import numpy as np

import config

KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_CONF_MIN = 0.3

# YOLO COCO keypoint indices for every reportable body region.
# "Back" is not in this map: it is a rough guess made in estimate_injury_regions().
REGION_KEYPOINTS = {
    "Right arm": (6, 8, 10),
    "Left arm": (5, 7, 9),
    "Right leg": (12, 14, 16),
    "Left leg": (11, 13, 15),
    "Body": (5, 6, 11, 12),
}

# Injury status values (mirrors config.INJURY_REGIONS order when reported)
PENDING = "Pending"        # fall confirmed, observation window still running
UNKNOWN = "Unknown"        # nothing measurable - never worded as an injury
NO_INJURY = "No Injury"


def _valid(kp, idx):
    """Keypoint irukka, confidence sariya-nu check pannum."""
    if kp is None or idx >= len(kp):
        return False
    if kp.shape[-1] < 3:
        return True
    return kp[idx][2] > KP_CONF_MIN


def _mid(kp, i, j):
    """Rendu keypoint-oda midpoint (x, y)."""
    return (np.array(kp[i][:2]) + np.array(kp[j][:2])) / 2.0


def compute_features(box, keypoints):
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    aspect = w / h
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    angle = None
    if keypoints is not None:
        if all(_valid(keypoints, i) for i in
               (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP)):
            sm = _mid(keypoints, KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER)
            hm = _mid(keypoints, KP_LEFT_HIP, KP_RIGHT_HIP)
            dx = float(hm[0] - sm[0])
            dy = float(hm[1] - sm[1])
            # vertical-la irundhu angle (0 = nimirndhu irukkaru)
            angle = abs(math.degrees(math.atan2(dx, dy))) if (dx or dy) else 0.0

    if angle is None:
        # keypoint illana box aspect vachu guess pannum
        angle = 90.0 if aspect > 1.0 else 0.0

    horizontal = (aspect >= config.FALL_ASPECT_RATIO_THRESHOLD) or \
                 (angle >= config.FALL_ANGLE_THRESHOLD_DEG)

    posture = "standing"
    if horizontal:
        posture = "lying"
    elif angle >= 30:
        posture = "bending"
    elif h < w * 1.4 and keypoints is not None and \
            all(_valid(keypoints, i) for i in
                (KP_LEFT_KNEE, KP_LEFT_HIP, KP_RIGHT_KNEE, KP_RIGHT_HIP)):
        # sitting/crouching: knees hip level-kku irukka-nu check
        knee_y = _mid(keypoints, KP_LEFT_KNEE, KP_RIGHT_KNEE)[1]
        hip_y = _mid(keypoints, KP_LEFT_HIP, KP_RIGHT_HIP)[1]
        # margin box height-la irundhu varudhu, camera distance-ku independent
        if knee_y < hip_y + 0.1 * h:
            posture = "sitting/crouching"

    return {
        "box": (x1, y1, x2, y2),
        "w": w, "h": h, "aspect": aspect,
        "cx": cx, "cy": cy, "angle": angle,
        "horizontal": horizontal, "posture": posture,
    }


def _sudden_drop(history):
    """Check for downward movement relative to the person's box height."""
    n = config.SUDDEN_DROP_WINDOW
    if len(history) < n + 1:
        return False
    recent = list(history)[-(n + 1):]
    drops = [
        recent[i][1]["cy"] - recent[i - 1][1]["cy"]
        for i in range(1, len(recent))
    ]
    box_height = max(recent[0][1]["h"], 1.0)
    return all(drop > 0 for drop in drops) and \
        sum(drops) >= config.SUDDEN_DROP_RATIO * box_height


def estimate_injury_regions(history, confirmed_frame_idx, frame_idx, feat, min_frames):
    """Estimate which body regions may be hurt, from pose stillness after a fall.

    This is the ONLY place an injury estimate is produced, so it can later be
    swapped for a trained model without touching the state machine, the logger
    or the dashboard.

    history: iterable of (frame_idx, feat, keypoints) as stored by FallDetector.
    feat: current frame features (needs "h" and "horizontal").
    min_frames: INJURY_NO_MOVE_SECONDS converted to frames by FallDetector.

    Returns (status, regions) where status is one of
      "Pending"                      -> observation window still running
      "Possible Injury: a; b"        -> region(s) stayed still for the window
      "No Injury"                    -> measurable, but nothing stayed still
      "Unknown"                      -> no measurable region at all
    """
    if frame_idx - confirmed_frame_idx < min_frames:
        return PENDING, []

    window = [e for e in history if confirmed_frame_idx <= e[0] <= frame_idx]
    if len(window) < 2:
        return UNKNOWN, []

    # mean keypoint movement per frame, divided by the person's box height
    still_frames = {}   # region -> [per-frame mean normalised movement]
    for prev, cur in zip(window, window[1:]):
        prev_kp, cur_kp = prev[2], cur[2]
        height = cur[1].get("h", 0.0)
        if prev_kp is None or cur_kp is None or height <= 0:
            continue
        for region, indices in REGION_KEYPOINTS.items():
            deltas = [
                float(np.linalg.norm(
                    np.array(cur_kp[i][:2]) - np.array(prev_kp[i][:2]))) / height
                for i in indices
                if _valid(cur_kp, i) and _valid(prev_kp, i)
            ]
            if deltas:
                still_frames.setdefault(region, []).append(sum(deltas) / len(deltas))

    if not still_frames:
        return UNKNOWN, []      # no valid keypoint anywhere -> report nothing

    still = {
        region for region, values in still_frames.items()
        if (sum(values) / len(values)) < config.MOVE_THRESHOLD_RATIO
    }
    # "Back" is a rough guess: torso still AND the person is lying down.
    if "Body" in still and feat.get("horizontal"):
        still.add("Back")

    regions = [r for r in config.INJURY_REGIONS if r in still]
    if regions:
        return f"Possible Injury: {'; '.join(regions)}", regions
    return NO_INJURY, []


class PersonFallState:
    """Oru person-oda fall state machine."""

    def __init__(self, pid, history_len=60):
        self.pid = pid
        self.history = deque(maxlen=history_len)
        self.status = "normal"  # normal / possible / confirmed
        self.possible_start = None
        self.horizontal_run = 0
        self.not_horizontal_run = 0
        self.alerted = False  # oru fall episode-ku oru alert mattum
        self.cooldown_until = 0
        # possible-injury episode (reset when a new fall starts)
        self.injury_confirmed_frame = None
        self.injury_status = None   # None = no fall episode yet
        self.injury_regions = []
        self.injury_final = False

    def reset_injury_episode(self):
        self.injury_confirmed_frame = None
        self.injury_status = None
        self.injury_regions = []
        self.injury_final = False


class FallDetector:
    """Multiple persons-ah track panni fall detect pannum."""

    def __init__(self, fps=25.0):
        self.fps = fps if fps and fps > 0 else 25.0
        # INJURY_NO_MOVE_SECONDS -> frames, so the window matches the real video
        self.injury_no_move_frames = max(
            1, int(round(self.fps * config.INJURY_NO_MOVE_SECONDS))
        )
        # history must cover the whole injury window plus a few pre-fall frames
        self.history_len = max(60, self.injury_no_move_frames + 20)
        self.states = {}
        self.last_seen = {}

    def get_state(self, pid):
        if pid not in self.states:
            self.states[pid] = PersonFallState(pid, self.history_len)
        return self.states[pid]

    def cleanup(self, active_ids, frame_idx):
        """Keep a lost person's state for TRACK_LOST_GRACE_FRAMES, then drop it."""
        for pid in list(self.states.keys()):
            if pid not in active_ids and \
                    frame_idx - self.last_seen.get(pid, frame_idx) > config.TRACK_LOST_GRACE_FRAMES:
                self.states.pop(pid, None)
                self.last_seen.pop(pid, None)

    def update(self, pid, box, keypoints, frame_idx):
        st = self.get_state(pid)
        self.last_seen[pid] = frame_idx
        feat = compute_features(box, keypoints)
        stored_keypoints = keypoints.copy() if keypoints is not None else None
        st.history.append((frame_idx, feat, stored_keypoints))

        sudden_drop = _sudden_drop(st.history)

        # upright-la irundhu horizontal aana (sudden illana slow-aana) fall
        was_upright = any(not h[1]["horizontal"] for h in list(st.history)[-4:-1])

        if feat["horizontal"]:
            st.horizontal_run += 1
            st.not_horizontal_run = 0
        else:
            st.not_horizontal_run += 1
            st.horizontal_run = 0

        alert_triggered = False

        if st.status == "normal":
            # sudden drop illana slow-slide, rendum horizontal-ah irukkanum
            if feat["horizontal"] and (sudden_drop or was_upright):
                st.status = "possible"
                st.possible_start = frame_idx
                st.reset_injury_episode()   # new fall episode, fresh estimate

        elif st.status == "possible":
            if st.horizontal_run >= config.CONFIRM_FRAMES_LYING:
                st.status = "confirmed"
            elif (frame_idx - st.possible_start) > config.POSSIBLE_FALL_TIMEOUT_FRAMES:
                st.status = "normal"
                st.possible_start = None
            elif st.not_horizontal_run >= 5:
                st.status = "normal"
                st.possible_start = None

        elif st.status == "confirmed":
            # person thirumba nirndhaa episode mudiyum
            if st.not_horizontal_run >= config.CONFIRM_FRAMES_LYING:
                st.status = "normal"
                st.alerted = False
                st.possible_start = None
                st.cooldown_until = 0   # next episode must alert again
                if not st.injury_final:
                    # observation window cut short by recovery -> nothing measurable
                    st.injury_status = UNKNOWN
                    st.injury_regions = []
                    st.injury_final = True

        # confirm aana udane alert; episode-ku oru thadava mattum
        if st.status == "confirmed" and not st.alerted:
            st.alerted = True
            if frame_idx >= st.cooldown_until:
                alert_triggered = True
                st.cooldown_until = frame_idx + config.ALERT_COOLDOWN_FRAMES

        # possible-injury estimate: starts at confirmation, decided once
        if st.status == "confirmed" and st.injury_confirmed_frame is None:
            st.injury_confirmed_frame = frame_idx
            st.injury_status = PENDING
            st.injury_regions = []
            st.injury_final = False

        if st.injury_confirmed_frame is not None and not st.injury_final:
            status_text, regions = estimate_injury_regions(
                st.history, st.injury_confirmed_frame, frame_idx,
                feat, self.injury_no_move_frames,
            )
            if status_text != PENDING:
                st.injury_status = status_text
                st.injury_regions = regions
                st.injury_final = True

        feat["injury_status"] = st.injury_status or "Not assessed"
        feat["injury_regions"] = list(st.injury_regions)

        return st.status, feat, alert_triggered
