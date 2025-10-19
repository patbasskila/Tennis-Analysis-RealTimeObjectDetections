"""
PlayerTracker
-------------
Tracks players across frames by calling a YOLO-based PlayerDetector and
assigning stable track IDs (1, 2 by default) via a simple, readable matcher.

Design goals:
- Keep it small and predictable.
- Prefer clarity over cleverness.
- Be resilient to brief detector dropouts without adding heavy dependencies.

How it works (per frame):
  1) Detect 'person' boxes with PlayerDetector.
  2) Keep the top-K by confidence (players are typically the largest, most confident persons).
  3) Match detections to existing tracks by nearest-center distance (with optional IOU gating).
  4) Update track states and output {track_id: bbox} for this frame.

You can tune:
- max_tracks: how many players to track (usually 2)
- dist_gate_px: maximum center distance to accept a match
- iou_gate: optional minimum IOU required to accept a match
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import math

from src.detectors.player_detector import PlayerDetector
from src.config import MAX_PLAYER_DETECTIONS


class PlayerTracker:
    def __init__(
        self,
        weights: str,
        max_tracks: int = 2,
        dist_gate_px: float = 300.0,
        iou_gate: float | None = 0.05,
    ):
        """
        Args:
            weights: path or model name for the YOLO player detector.
            max_tracks: number of players to maintain IDs for (default: 2).
            dist_gate_px: max allowed center distance (in pixels) to associate a detection to an existing track.
            iou_gate: optional minimum IOU to accept a match. Set to None to disable.
        """
        self.detector = PlayerDetector(weights)
        self.max_tracks = max_tracks
        self.dist_gate_px = dist_gate_px
        self.iou_gate = iou_gate

        # Track state: id -> {"bbox": [x1,y1,x2,y2], "last_seen": frame_idx}
        self.tracks: Dict[int, Dict] = {}
        self.next_id = 1  # assigns 1..max_tracks, then reuses

    # -------- public API --------

    def detect_frames(self, frames: List) -> List[Dict[int, List[float]]]:
        """
        Run tracking over a list of frames.

        Returns:
            List[Dict[int, List[float]]]: for each frame, a dict {track_id: bbox}.
        """
        outputs: List[Dict[int, List[float]]] = []
        for t, frame in enumerate(frames):
            detections = self.detector.detect(frame)
            # keep top detections to reduce noise; we'll track at most max_tracks
            detections = detections[: max(self.max_tracks, 2)]
            frame_assignments = self._update_tracks(detections, frame_index=t)
            outputs.append(frame_assignments)
        return outputs

    # -------- internal helpers --------

    def _update_tracks(self, detections: List[Dict], frame_index: int) -> Dict[int, List[float]]:
        """
        Match current detections to existing tracks and update track states.
        Returns the per-frame dict {track_id: bbox}.
        """
        # Prepare working copies
        remaining_det_idxs = list(range(len(detections)))
        unmatched_track_ids = list(self.tracks.keys())
        assignments: List[Tuple[int, int]] = []  # (track_id, det_idx)

        # Greedy nearest-center matching with optional IOU gating.
        # For each track, find the closest detection (by center distance) that passes gates.
        for track_id in list(unmatched_track_ids):
            tr_bbox = self.tracks[track_id]["bbox"]
            tr_cx, tr_cy = _center(tr_bbox)

            best_det = None
            best_dist = float("inf")

            for di in remaining_det_idxs:
                det_bbox = detections[di]["bbox"]
                det_cx, det_cy = _center(det_bbox)
                d = _euclid(tr_cx, tr_cy, det_cx, det_cy)

                if d > self.dist_gate_px:
                    continue
                if self.iou_gate is not None and _iou(tr_bbox, det_bbox) < self.iou_gate:
                    continue

                if d < best_dist:
                    best_dist = d
                    best_det = di

            if best_det is not None:
                assignments.append((track_id, best_det))
                remaining_det_idxs.remove(best_det)
                unmatched_track_ids.remove(track_id)

        # Create new tracks for any strong leftover detections (until we hit max_tracks).
        for di in remaining_det_idxs:
            if len(self.tracks) >= self.max_tracks:
                break
            det_bbox = detections[di]["bbox"]
            track_id = self._assign_new_id()
            self.tracks[track_id] = {"bbox": det_bbox, "last_seen": frame_index}
            assignments.append((track_id, di))

        # Update track states for assigned pairs
        frame_out: Dict[int, List[float]] = {}
        for track_id, di in assignments:
            det_bbox = detections[di]["bbox"]
            self.tracks[track_id]["bbox"] = det_bbox
            self.tracks[track_id]["last_seen"] = frame_index
            frame_out[track_id] = det_bbox

        # (Optional) prune long-unseen tracks if you want to recycle IDs more aggressively.
        # Here we keep them around lightly; they just won't appear in this frame_out.

        # If we have more tracks than allowed (e.g., after transient growth), drop the oldest.
        if len(self.tracks) > self.max_tracks:
            # sort by last_seen (older first) and drop extras
            for tid, _ in sorted(self.tracks.items(), key=lambda kv: kv[1]["last_seen"])[:-self.max_tracks]:
                self.tracks.pop(tid, None)

        return frame_out

    def _assign_new_id(self) -> int:
        """
        Assign the next available track ID in [1..max_tracks].
        If we exceed max_tracks, wrap around to the least-recently-seen one.
        """
        # Prefer fresh IDs up to max_tracks
        if self.next_id <= self.max_tracks:
            tid = self.next_id
            self.next_id += 1
            return tid

        # Reuse an existing ID that is least recently seen
        if self.tracks:
            tid = sorted(self.tracks.items(), key=lambda kv: kv[1]["last_seen"])[0][0]
            return tid

        # Fallback (shouldn't happen)
        return 1


# -------- geometry helpers (kept local for readability) --------

def _center(b: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = b
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _euclid(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def _iou(a: List[float], b: List[float]) -> float:
    """
    Intersection over Union between two [x1,y1,x2,y2] boxes.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = a_area + b_area - inter + 1e-6

    return inter / denom
