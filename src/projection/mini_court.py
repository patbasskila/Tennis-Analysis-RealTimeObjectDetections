"""
MiniCourt
---------
Projects image-space detections (players, ball) onto a normalized, top-down
"mini-court" using a homography computed from court keypoints.

What this does:
- Builds a mapping (homography) from the original frame to a canonical court.
- Converts player/ball bounding boxes into (x,y) points in that mini-court space.
- Returns per-frame projected coordinates for downstream stats/visualization.

Assumptions:
- Your keypoint detector returns NUM_COURT_KEYPOINTS (K) points as a flat list
  [x1, y1, x2, y2, ..., xK, yK] in the *original image* coordinates.
- We assume a consistent ordering of those K points that matches the canonical
  reference defined here (see _canonical_court_points()).

If your trained keypoint model uses a different order, update the canonical
point order (and/or reorder the detected points) to match.

Outputs:
    player_coords, ball_coords  (two lists, both aligned with frames)
    - player_coords[t] -> {track_id: (u, v)} in mini-court pixel coords
    - ball_coords[t]   -> {1: (u, v)}       in mini-court pixel coords
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import cv2

from src.config import DOUBLE_LINE_WIDTH_M, NUM_COURT_KEYPOINTS


class MiniCourt:
    def __init__(self, width: int = 1000, height: int = 500):
        """
        Args:
            width:  pixel width of the mini-court canvas (arbitrary but consistent).
            height: pixel height of the mini-court canvas.
        """
        self.width = int(width)
        self.height = int(height)
        self._H_img_to_mini: np.ndarray | None = None  # homography from image -> mini-court

    # ---------- public API ----------

    def project(
        self,
        player_detections: List[Dict[int, List[float]]],
        ball_detections: List[Dict[int, List[float]]],
        court_keypoints: List[float],
    ) -> Tuple[List[Dict[int, Tuple[float, float]]], List[Dict[int, Tuple[float, float]]]]:
        """
        Compute (once) a homography from the given court keypoints,
        then project all player/ball centers into the mini-court coordinates.

        Args:
            player_detections: per-frame dict {track_id: [x1,y1,x2,y2]}
            ball_detections:   per-frame dict {1: [x1,y1,x2,y2]}
            court_keypoints:   flat list [x1,y1,...,xK,yK] (image coordinates)

        Returns:
            (player_coords, ball_coords)
            player_coords[t] -> {track_id: (u, v)}
            ball_coords[t]   -> {1: (u, v)}
        """
        # Build homography once from the first-frame geometry
        self._H_img_to_mini = self._build_homography(court_keypoints)

        player_coords: List[Dict[int, Tuple[float, float]]] = []
        ball_coords: List[Dict[int, Tuple[float, float]]] = []

        for p_frame, b_frame in zip(player_detections, ball_detections):
            # Project player centers
            p_out: Dict[int, Tuple[float, float]] = {}
            for tid, bbox in p_frame.items():
                cx, cy = _center(bbox)
                u, v = self._warp_point(cx, cy)
                p_out[tid] = (u, v)

            # Project ball center
            b_out: Dict[int, Tuple[float, float]] = {}
            if 1 in b_frame:
                cx, cy = _center(b_frame[1])
                u, v = self._warp_point(cx, cy)
                b_out[1] = (u, v)

            player_coords.append(p_out)
            ball_coords.append(b_out)

        return player_coords, ball_coords

    def get_width_of_mini_court(self) -> int:
        """Convenience accessor used by some downstream conversions."""
        return self.width

    # ---------- internals ----------

    def _build_homography(self, court_keypoints: List[float]) -> np.ndarray:
        """
        Compute an image->mini-court homography based on detected keypoints and
        a fixed canonical court defined in _canonical_court_points().
        """
        pts_img = np.array(court_keypoints, dtype=np.float32).reshape(-1, 2)
        K = pts_img.shape[0]
        if K != NUM_COURT_KEYPOINTS:
            raise ValueError(
                f"Expected {NUM_COURT_KEYPOINTS} keypoints, got {K}. "
                "Make sure NUM_COURT_KEYPOINTS matches your trained model."
            )

        # Canonical reference points in mini-court pixel coords (same ordering as pts_img)
        pts_ref = np.array(self._canonical_court_points(K), dtype=np.float32)

        # Compute homography (image -> mini); RANSAC helps tolerate minor noise
        H, mask = cv2.findHomography(pts_img, pts_ref, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if H is None:
            raise RuntimeError("Homography estimation failed. Check keypoint ordering/quality.")
        return H

    def _canonical_court_points(self, K: int) -> List[Tuple[float, float]]:
        """
        Returns a list of K canonical points (u, v) on the mini-court canvas.

        IMPORTANT: The order must match the order of the detected court keypoints.
        Adjust this to mirror your labeling order during training.

        Below is a simple, consistent 8-point layout:
          0: near-left  baseline corner
          1: near-right baseline corner
          2: far-left   baseline corner
          3: far-right  baseline corner
          4: near-left  service-line intersection with singles line
          5: near-right service-line intersection with singles line
          6: far-left   service-line intersection with singles line
          7: far-right  service-line intersection with singles line

        The geometry here is *not to scale* with real meters — it’s a clean,
        rectangular canvas meant for stable visualization and relative distances.
        """
        if K != 8:
            # If you trained with a different number of keypoints, define them here.
            raise NotImplementedError("Canonical layout provided for K=8. Update this if K differs.")

        W, H = float(self.width), float(self.height)

        # Margins for visual breathing room on the canvas
        mx, my = 60.0, 40.0
        left, right = mx, W - mx
        near_y, far_y = H - my, my

        # Service line positions as a fraction between baselines.
        # You can tweak these visually if your keypoints match different anchors.
        svc_y_near = near_y - 0.33 * (near_y - far_y)
        svc_y_far  = far_y  + 0.33 * (near_y - far_y)

        # Singles line (in from the doubles sideline). Approx fractional inset.
        singles_inset = 0.1 * (right - left)
        singles_left  = left  + singles_inset
        singles_right = right - singles_inset

        return [
            (left,  near_y),   # 0
            (right, near_y),   # 1
            (left,  far_y),    # 2
            (right, far_y),    # 3
            (singles_left,  svc_y_near),  # 4
            (singles_right, svc_y_near),  # 5
            (singles_left,  svc_y_far),   # 6
            (singles_right, svc_y_far),   # 7
        ]

    def _warp_point(self, x: float, y: float) -> Tuple[float, float]:
        """
        Apply the image->mini-court homography to a single (x,y) point.
        """
        if self._H_img_to_mini is None:
            raise RuntimeError("Homography not initialized. Call project() first.")

        src = np.array([[x, y]], dtype=np.float32).reshape(1, 1, 2)  # (1,1,2)
        dst = cv2.perspectiveTransform(src, self._H_img_to_mini)     # (1,1,2)
        u, v = float(dst[0, 0, 0]), float(dst[0, 0, 1])
        return u, v


# ---------- small helpers ----------

def _center(bbox: List[float]) -> Tuple[float, float]:
    """Return bbox center (cx, cy) from [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))
