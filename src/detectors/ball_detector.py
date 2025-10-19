"""
BallDetector
-------------
Wrapper around a YOLO model fine-tuned to detect tennis balls.

Keeps YOLO API details encapsulated, returning clean detection data.
Each detection is a small yellow-green object in motion; we filter
by confidence and optionally limit total boxes per frame.

Returns a simple list of detections for a single frame:
[
  { "bbox": [x1, y1, x2, y2], "conf": 0.92 },
  ...
]
"""

from __future__ import annotations
from typing import List, Dict
from ultralytics import YOLO

from src.config import BALL_CONF, MAX_BALL_DETECTIONS


class BallDetector:
    """
    Loads a YOLO model (typically fine-tuned on tennis balls) and runs
    predictions on individual frames.

    Notes:
      - If your weights were trained with only one class ('ball'),
        the class filtering is trivial.
      - If the model includes multiple classes, we enforce name=='ball'.
    """

    def __init__(self, weights: str):
        self.model = YOLO(weights)

    def detect(self, frame) -> List[Dict]:
        """
        Run inference on a single BGR frame and return bounding boxes.

        Args:
            frame (np.ndarray): OpenCV image array.

        Returns:
            List[dict]: Each dict contains:
                - 'bbox': [x1, y1, x2, y2]  (floats, pixel coords)
                - 'conf': confidence score (float)
        """
        results = self.model.predict(frame, conf=BALL_CONF, verbose=False)
        if not results:
            return []

        r = results[0]
        names = r.names  # mapping id -> class name

        detections: List[Dict] = []
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = names.get(cls_id, str(cls_id))
            if cls_name != "ball":
                # If model has multiple classes, we keep only 'ball'
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            detections.append({"bbox": [x1, y1, x2, y2], "conf": conf})

        detections.sort(key=lambda d: d["conf"], reverse=True)
        return detections[:MAX_BALL_DETECTIONS]
