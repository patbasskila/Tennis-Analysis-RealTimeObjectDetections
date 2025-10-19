"""
Drawing utilities
-----------------
Handles all visual overlays for the tennis analysis pipeline:
- Player and ball bounding boxes
- Optional shot markers (detected hit/bounce frames)
- Mini-court visualization (optional side overlay)
"""

from __future__ import annotations

from typing import List, Dict, Tuple
import cv2
import numpy as np

from src.config import (
    DRAW_PLAYER_LABELS,
    DRAW_BALL_LABELS,
    DRAW_STATS_OVERLAY,
    FONT_SCALE,
    FONT_THICKNESS,
)


# ---------- color palette ----------

COLORS = {
    "player1": (255, 0, 0),     # blue
    "player2": (0, 0, 255),     # red
    "ball": (0, 255, 255),      # yellow
    "shot": (0, 255, 0),        # green
}


# ---------- main drawing entry ----------

def draw_overlays(
    frames: List[np.ndarray],
    player_detections: List[Dict[int, List[float]]],
    ball_detections: List[Dict[int, List[float]]],
    mini_court_coords: Tuple[List[Dict[int, Tuple[float, float]]], List[Dict[int, Tuple[float, float]]]] | None = None,
    shot_frames: List[int] | None = None,
) -> List[np.ndarray]:
    """
    Draw all overlays on a list of frames.

    Args:
        frames: list of BGR images.
        player_detections: [{track_id: [x1,y1,x2,y2]}, ...]
        ball_detections:   [{1: [x1,y1,x2,y2]}, ...]
        mini_court_coords: optional (player_coords, ball_coords) tuple from MiniCourt.project().
        shot_frames: list of frame indices where a shot/bounce was detected.

    Returns:
        Annotated frames (same shape).
    """
    annotated_frames: List[np.ndarray] = []
    total_frames = len(frames)
    player_coords, ball_coords = (None, None)
    if mini_court_coords:
        player_coords, ball_coords = mini_court_coords

    for idx, frame in enumerate(frames):
        out = frame.copy()
        out = _draw_players(out, player_detections[idx])
        out = _draw_ball(out, ball_detections[idx])

        # Optional: mark detected shot frames
        if shot_frames and idx in shot_frames:
            cv2.putText(out, "SHOT!", (40, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, COLORS["shot"], 4)

        # Optional: draw mini-court projection
        if mini_court_coords is not None:
            out = _draw_mini_court_overlay(out, player_coords[idx], ball_coords[idx])

        annotated_frames.append(out)

    return annotated_frames


# ---------- sub-draw functions ----------

def _draw_players(frame: np.ndarray, detections: Dict[int, List[float]]) -> np.ndarray:
    """Draw player bounding boxes and labels."""
    for tid, bbox in detections.items():
        x1, y1, x2, y2 = map(int, bbox)
        color = COLORS["player1"] if tid == 1 else COLORS["player2"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if DRAW_PLAYER_LABELS:
            cv2.putText(frame, f"Player {tid}",
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        FONT_SCALE, color, FONT_THICKNESS)
    return frame


def _draw_ball(frame: np.ndarray, ball_dict: Dict[int, List[float]]) -> np.ndarray:
    """Draw ball bounding box and label."""
    if 1 not in ball_dict:
        return frame
    x1, y1, x2, y2 = map(int, ball_dict[1])
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS["ball"], 2)
    if DRAW_BALL_LABELS:
        cv2.putText(frame, "Ball",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    FONT_SCALE, COLORS["ball"], FONT_THICKNESS)
    return frame


def _draw_mini_court_overlay(frame: np.ndarray, player_coords: Dict[int, Tuple[float, float]], ball_coords: Dict[int, Tuple[float, float]]) -> np.ndarray:
    """
    Draw a small mini-court overlay in the bottom-right corner of the frame.

    - Green court background
    - Red/blue dots for players
    - Yellow dot for ball
    """
    h, w = frame.shape[:2]
    overlay_w, overlay_h = 250, 125
    pad = 20

    # Bottom-right anchor
    x0, y0 = w - overlay_w - pad, h - overlay_h - pad
    x1, y1 = w - pad, h - pad

    # Draw court rectangle
    cv2.rectangle(frame, (x0, y0), (x1, y1), (50, 150, 50), -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 2)

    # Projected coordinate scaling (mini-court normalized to overlay area)
    def scale_to_overlay(u, v, mini_w=1000, mini_h=500):
        ox = int(x0 + (u / mini_w) * overlay_w)
        oy = int(y0 + (v / mini_h) * overlay_h)
        return ox, oy

    # Draw players
    for tid, (u, v) in player_coords.items():
        px, py = scale_to_overlay(u, v)
        color = COLORS["player1"] if tid == 1 else COLORS["player2"]
        cv2.circle(frame, (px, py), 6, color, -1)

    # Draw ball
    if 1 in ball_coords:
        bx, by = scale_to_overlay(*ball_coords[1])
        cv2.circle(frame, (bx, by), 4, COLORS["ball"], -1)

    return frame
