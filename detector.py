# Person detection module using YOLOv8
import numpy as np
from ultralytics import YOLO
import config

class PersonDetector:
    """Detects persons in a frame using YOLOv8."""

    def __init__(self, model_path=None, conf_threshold=None):
        self.model_path = model_path or config.MODEL_DETECTION
        self.conf_threshold = conf_threshold or config.CONF_THRESHOLD
        self.model = YOLO(self.model_path)

    def detect(self, frame):
        """Return list of (box_xyxy, conf)."""
        results = self.model(frame, conf=self.conf_threshold, classes=[0], verbose=False)
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                detections.append((xyxy, conf))
        return detections
