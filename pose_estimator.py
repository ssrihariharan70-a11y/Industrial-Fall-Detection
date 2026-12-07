# Human pose estimation module using YOLOv8-Pose
import numpy as np
from ultralytics import YOLO
import config

# COCO keypoint indices
KP_NOSE = 0
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16


class PoseEstimator:
    """Estimates human pose keypoints using YOLOv8-Pose."""

    def __init__(self, model_path=None, conf_threshold=None):
        self.model_path = model_path or config.MODEL_POSE
        self.conf_threshold = conf_threshold or config.CONF_THRESHOLD
        self.model = YOLO(self.model_path)

    def estimate(self, frame):
        """Return list of dicts: {box, keypoints (17x3), conf}."""
        results = self.model(frame, conf=self.conf_threshold, classes=[0], verbose=False)
        out = []
        for r in results:
            if r.boxes is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
            for i in range(len(boxes)):
                kp = kps[i] if kps is not None else None
                out.append({
                    "box": boxes[i],
                    "keypoints": kp,
                    "conf": float(confs[i]),
                })
        return out
