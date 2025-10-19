"""
BallTracker
-----------
Tracks the tennis ball by calling a YOLO-based BallDetector per frame.
Because YOLO can briefly miss a tiny, fast ball, we:
  - keep the most confident ball box per frame,
  - interpolate missing frames to make a continuous trajectory, and
  - detect "hits/bounces" via spikes in acceleration of speed (camera-orientation agnostic).

Public API:
    detect_frames(frames) -> List[Dict[int, List[float]]]
    interpolate_ball_positions(ball_dets) -> List[Dict[int, List[float]]]
    get_ball_shot_frames(ball_dets, fps=24, ...) -> List[int]
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd

from src.detectors.ball_detector import BallDetector
from src.config import SHOT_DET


class BallTracker:
    def __init__(self, weights: str):
        """
        Args:
            weights: path or model name for the YOLO ball detector (ideally fine-tuned).
        """
        self.detector = BallDetector(weights)

    # -------- detection --------

    def detect_frames(self, frames: List) -> List[Dict[int, List[float]]]:
        """
        Run ball detection on a list of frames.

        Returns:
            List[Dict[int, List[float]]]: one dict per frame, with at most a single entry {1: bbox}.
            We use track ID 1 for the ball to keep downstream code simple.
        """
        outputs: List[Dict[int, List[float]]] = []
        for frame in frames:
            outputs.append(self.detect_frame(frame))
        return outputs

    def detect_frame(self, frame) -> Dict[int, List[float]]:
        """
        Detect the ball on a single frame and return {1: bbox} for the best (highest-confidence) box.
        If nothing looks like a ball, return {}.
        """
        dets = self.detector.detect(frame)  # List[{"bbox": [...], "conf": float}]
        if not dets:
            return {}

        best = max(dets, key=lambda d: d["conf"])
        return {1: best["bbox"]}

    # -------- interpolation --------

    def interpolate_ball_positions(self, ball_positions: List[Dict[int, List[float]]]) -> List[Dict[int, List[float]]]:
        """
        Fill short gaps where the detector missed the ball so we have a continuous trajectory.
        We interpolate the bounding box corners (kept simple on purpose). For more stability you
        could interpolate the center only; this version mirrors the original code spirit.

        Args:
            ball_positions: per-frame dicts like {1: [x1,y1,x2,y2]} or {} if missing.

        Returns:
            A list in the same shape, but with gaps filled via linear interpolation
            (and early/late gaps filled via bfill/ffill).
        """
        # Flatten to rows of [x1,y1,x2,y2] or NaNs if missing
        rows = []
        for d in ball_positions:
            if 1 in d:
                rows.append(d[1])
            else:
                rows.append([np.nan, np.nan, np.nan, np.nan])

        df = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2"])

        # Interpolate internal NaNs, then backfill leading NaNs and forward-fill trailing NaNs
        df = df.interpolate().bfill().ffill()

        # Rewrap
        out: List[Dict[int, List[float]]] = []
        for row in df.to_numpy().tolist():
            out.append({1: row})
        return out

    # -------- shot detection (orientation-agnostic) --------

    def get_ball_shot_frames(
        self,
        ball_positions: List[Dict[int, List[float]]],
        fps: int = 24,
        smooth_win_seconds: float | None = None,
        z_thresh: float | None = None,
        refractory_seconds: float | None = None,
    ) -> List[int]:
        """
        Detect hit/bounce frames by looking for spikes in acceleration of the ball's speed magnitude.
        This works regardless of camera orientation because it uses both axes (x and y).

        Steps:
            1) Build a smoothed center trajectory (cx, cy).
            2) Compute velocity (dx, dy), speed = sqrt(dx^2 + dy^2), and acceleration = diff(speed).
            3) Standardize accel using robust z-scores (MAD).
            4) Flag frames with |z| >= threshold, with a short refractory window to avoid double-counts.
            5) Optionally require a small local sign flip in dx or dy near the peak (keeps plausible events).

        Returns:
            List[int]: frame indices likely corresponding to hits/bounces.
        """
        # Use defaults from config if not provided
        smooth_win_seconds = smooth_win_seconds if smooth_win_seconds is not None else SHOT_DET.smooth_win_seconds
        z_thresh = z_thresh if z_thresh is not None else SHOT_DET.z_thresh
        refractory_seconds = refractory_seconds if refractory_seconds is not None else SHOT_DET.refractory_seconds

        # Flatten to a simple bbox table (NaNs for missing)
        rows = []
        for d in ball_positions:
            rows.append(d.get(1, [np.nan, np.nan, np.nan, np.nan]))
        df = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2"])

        # If truly empty, nothing to detect
        if df.isna().all().all():
            return []

        # Fill gaps (use the same strategy as interpolation for consistency)
        df = df.interpolate().bfill().ffill()

        # Centers
        df["cx"] = (df["x1"] + df["x2"]) / 2.0
        df["cy"] = (df["y1"] + df["y2"]) / 2.0

        # Smooth centers over a short window to reduce jitter, keep events sharp
        smooth_w = max(3, int(round(smooth_win_seconds * fps)))
        df["cx_s"] = df["cx"].rolling(smooth_w, min_periods=1).mean()
        df["cy_s"] = df["cy"].rolling(smooth_w, min_periods=1).mean()

        # Velocity components (pixels per frame)
        df["dx"] = df["cx_s"].diff()
        df["dy"] = df["cy_s"].diff()

        # Speed and acceleration
        df["speed"] = np.sqrt(df["dx"] ** 2 + df["dy"] ** 2)
        df["accel"] = df["speed"].diff()

        # Robust z-score on acceleration using MAD (resistant to outliers, non-Gaussian noise)
        accel = df["accel"].fillna(0).to_numpy()
        med = np.median(accel)
        mad = np.median(np.abs(accel - med)) + 1e-6  # avoid divide-by-zero
        z = (accel - med) / (1.4826 * mad)

        # Candidate peaks with a small refractory window to avoid duplicates
        refractory = max(3, int(round(refractory_seconds * fps)))
        candidates: List[int] = []
        i = 1  # start at 1 because we used diff()
        while i < len(z) - 1:
            if abs(z[i]) >= z_thresh and df["speed"].iloc[i] > 0:
                candidates.append(i)
                i += refractory
            else:
                i += 1

        # Optional refinement: require a tiny sign flip in either axis near the peak
        # (keeps changes in direction that are plausible for hits/bounces)
        refined: List[int] = []
        for h in candidates:
            lo = max(1, h - 2)
            hi = min(len(df) - 2, h + 2)
            flip_x = np.sign(df["dx"].iloc[lo]) != np.sign(df["dx"].iloc[hi])
            flip_y = np.sign(df["dy"].iloc[lo]) != np.sign(df["dy"].iloc[hi])
            if flip_x or flip_y:
                refined.append(h)

        return refined
