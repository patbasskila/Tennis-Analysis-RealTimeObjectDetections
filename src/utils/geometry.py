"""
Geometry utilities
------------------
Small, self-contained math helpers for:
- bounding box centers and areas
- pixel <-> meter conversions (approximate)
- 2D distances on image or mini-court space
"""

from __future__ import annotations
from typing import List, Tuple
import math

from src.config import DOUBLE_LINE_WIDTH_M


# ---------- basic bbox geometry ----------

def bbox_center(bbox: List[float]) -> Tuple[float, float]:
    """Return (cx, cy) for [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def bbox_area(bbox: List[float]) -> float:
    """Return area of a [x1, y1, x2, y2] bbox."""
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: List[float], b: List[float]) -> float:
    """Compute Intersection-over-Union between two bboxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = a_area + b_area - inter_area + 1e-6

    return inter_area / denom


# ---------- 2D distances ----------

def euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Simple Euclidean distance between (x,y) points."""
    x1, y1 = p1
    x2, y2 = p2
    return math.hypot(x2 - x1, y2 - y1)


def pixel_to_meter(px_distance: float, mini_court_width_px: float) -> float:
    """
    Convert pixel distance in the mini-court space to real-world meters
    using the standard doubles court width as reference.

    Args:
        px_distance: distance in mini-court pixels.
        mini_court_width_px: width of doubles lines in mini-court pixels.

    Returns:
        approximate distance in meters.
    """
    if mini_court_width_px <= 0:
        raise ValueError("mini_court_width_px must be positive.")
    return (px_distance / mini_court_width_px) * DOUBLE_LINE_WIDTH_M
