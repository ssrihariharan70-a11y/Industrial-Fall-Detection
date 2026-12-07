# Industrial Workplace Accident & Fall Detection System - Configuration
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input_videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_videos")
ALERTS_DIR = os.path.join(BASE_DIR, "alerts")

# Model settings
MODEL_POSE = "yolov8n-pose.pt"  # YOLOv8 Pose model for detection + keypoints
MODEL_DETECTION = "yolov8n.pt"  # Optional detection model
CONF_THRESHOLD = 0.45
IOU_THRESHOLD = 0.5

# Tracking
TRACKER = "bytetrack.yaml"  # ByteTrack for person tracking

# Fall detection thresholds (tunable)
FALL_ASPECT_RATIO_THRESHOLD = 1.15  # width/height > 1.15 suggests horizontal
FALL_ANGLE_THRESHOLD_DEG = 55       # torso angle > 55° from vertical
SUDDEN_DROP_PIXELS_PER_FRAME = 25   # centroid y drop per frame considered sudden
SUDDEN_DROP_CONFIRM_FRAMES = 3     # consecutive frames of sudden drop
CONFIRM_FRAMES_LYING = 8           # frames person stays horizontal to confirm fall
POSSIBLE_FALL_TIMEOUT_FRAMES = 30  # clear possible state if not confirmed
MIN_TRACK_HISTORY = 3
ALERT_COOLDOWN_FRAMES = 120

# Visualization colors (BGR)
COLOR_NORMAL = (34, 197, 94)       # Green
COLOR_POSSIBLE = (234, 179, 8)     # Yellow
COLOR_CONFIRMED = (40, 40, 230)   # Red (BGR)
COLOR_KEYPOINT = (255, 255, 255)
CONFIRMED_BOX_THICKNESS = 6
ALERT_BOX_ALPHA = 0.18
ALERT_BANNER_HEIGHT = 48

# Output settings
OUTPUT_FPS = None  # Match input if None
OUTPUT_VIDEO_CODEC = "mp4v"
SHOW_POSE = True
SHOW_TRACK_ID = True
SHOW_POSTURE = True

# Camera / site metadata (written with every incident and shown on the dashboard)
CAMERA_ID = "CAM-01"
CAMERA_LOCATION = "Warehouse Zone A"

# Alerts
CSV_LOG = os.path.join(ALERTS_DIR, "fall_incidents.csv")
JSON_LOG = os.path.join(ALERTS_DIR, "fall_incidents.json")
SNAPSHOT_DIR = os.path.join(ALERTS_DIR, "snapshots")   # JPEG frames saved on each fall
STATS_FILE = os.path.join(ALERTS_DIR, "stats.json")    # worker counters for the dashboard

# Create directories (SNAPSHOT_DIR too, so the first alert never fails)
for d in [INPUT_DIR, OUTPUT_DIR, ALERTS_DIR, SNAPSHOT_DIR]:
    os.makedirs(d, exist_ok=True)

# Fall detection - updated
SUDDEN_DROP_WINDOW = 4           # average panna frames count
SUDDEN_DROP_RATIO = 0.05         # per-frame drop, person height-oda 5%
TRACK_LOST_GRACE_FRAMES = 30     # person miss aana state evlo frames varai irukkum

# Possible injury estimate (pose stillness after a confirmed fall)
INJURY_NO_MOVE_SECONDS = 5       # stillness observation window after confirmation
MOVE_THRESHOLD_RATIO = 0.02       # per-frame keypoint move < 2% of body height = still
INJURY_REGIONS = ["Right arm", "Left arm", "Right leg", "Left leg", "Body", "Back"]