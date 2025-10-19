"""
PlayerDetector
--------------
A thin, predictable wrapper around an Ultralytics YOLO model for detecting *players*.

Why a wrapper?
- Keeps YOLO-specific details in one place.
- Provides a stable return type for the rest of the pipeline.
- Handles class-name filtering ('person') and confidence limiting.

Returns a simple list of detections for a single frame:
[
  { "bbox": [x1, y1, x2, y2], "conf": 0.87 },
  ...
]
"""

from __future__ import annotations

from typing import List, Dict
from ultralytics import YOLO

from src.config import PLAYER_CONF, MAX_PLAYER_DETECTIONS


class PlayerDetector:
    """
    Wraps an Ultralytics YOLO model configured to return only 'person' detections.
    You can pass either a local weights path or a model name (e.g., 'yolov8x.pt').
    """

    def __init__(self, weights: str):
        # Loading can pull a local .pt or download a hub model by name.
        self.model = YOLO(weights)

    def detect(self, frame) -> List[Dict]:
        """
        Run detection on a single BGR frame (numpy array, as read by OpenCV).

        Filtering:
          - Keep only detections whose class name is 'person'.
          - Apply confidence threshold (PLAYER_CONF).
          - Limit to MAX_PLAYER_DETECTIONS, highest-confidence first.

        Returns:
            List[dict]: Each dict has:
              - 'bbox': [x1, y1, x2, y2] in pixel coords (float)
              - 'conf': float (0..1)
        """
        # Run YOLO predict on the frame.
        # We keep verbose=False to reduce console noise.
        results = self.model.predict(frame, conf=PLAYER_CONF, verbose=False)
        if not results:
            return []

        r = results[0]  # single image inference
        names = r.names  # id -> class name mapping

        detections: List[Dict] = []
        # Iterate model outputs (Boxes object)
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = names.get(cls_id, str(cls_id))

            # Only keep people; for general YOLO this is 'person'
            if cls_name != "person":
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            detections.append({"bbox": [x1, y1, x2, y2], "conf": conf})

        # Sort by confidence (desc) and cap the count
        detections.sort(key=lambda d: d["conf"], reverse=True)
        return detections[:MAX_PLAYER_DETECTIONS]
