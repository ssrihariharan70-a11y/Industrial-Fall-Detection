# Person tracking module using ByteTrack (via Ultralytics)
import numpy as np
from ultralytics import YOLO
import config

class PersonTracker:
    """Tracks persons across frames using ByteTrack."""

    def __init__(self, model_path=None, conf_threshold=None):
        self.model_path = model_path or config.MODEL_POSE
        self.conf_threshold = conf_threshold or config.CONF_THRESHOLD
        self.model = YOLO(self.model_path)

    def track(self, frame):
        """Return list of tracked person dicts with id, box, keypoints, conf."""
        results = self.model.track(
            frame,
            persist=True,
            tracker=config.TRACKER,
            conf=self.conf_threshold,
            iou=config.IOU_THRESHOLD,
            classes=[0],
            verbose=False,
        )
        out = []
        for r in results:
            if r.boxes is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            ids = r.boxes.id
            ids = ids.cpu().numpy().astype(int) if ids is not None else [None] * len(boxes)
            kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
            for i in range(len(boxes)):
                kp = kps[i] if kps is not None else None
                out.append({
                    "id": int(ids[i]) if ids[i] is not None else -1,
                    "box": boxes[i],
                    "keypoints": kp,
                    "conf": float(confs[i]),
                })
        return out
