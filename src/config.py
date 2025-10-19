"""
Centralized configuration for the tennis analysis pipeline.

Keep this small and obvious. Anything that a typical user might want
to tweak (paths, fps, thresholds, model names) should live here.
"""

from dataclasses import dataclass
from pathlib import Path


# ---------- Paths (relative to repo root) ----------

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
INPUT_VIDEOS_DIR = DATA_DIR / "input_videos"
OUTPUT_VIDEOS_DIR = DATA_DIR / "output_videos"
DATASETS_DIR = DATA_DIR / "datasets"

MODELS_DIR = REPO_ROOT / "models"

# Default model files (users can replace with their own)
PLAYER_WEIGHTS = MODELS_DIR / "player_yolo.pt"         # e.g., yolov8x or any player-capable model
BALL_WEIGHTS   = MODELS_DIR / "ball_yolo.pt"           # fine-tuned on tennis balls
COURT_WEIGHTS  = MODELS_DIR / "court_keypoints.pth"    # CNN for court keypoints


# ---------- Video / Timing ----------

DEFAULT_FPS = 24  # set to your video FPS; impacts speed & timing calculations


# ---------- Detection thresholds ----------

# YOLO confidence thresholds (0..1). Start conservative; loosen only if needed.
PLAYER_CONF = 0.25
BALL_CONF   = 0.15

# Maximum detections per frame (safety cap)
MAX_PLAYER_DETECTIONS = 10
MAX_BALL_DETECTIONS   = 5


# ---------- Tracking / Shot detection ----------

@dataclass
class ShotDetectionParams:
    """
    Parameters for robust, orientation-agnostic shot/bounce detection.
    We look for spikes in acceleration of speed magnitude with a short refractory window.
    """
    smooth_win_seconds: float = 0.12   # ~3 frames @ 24 fps; reduces single-frame jitter
    z_thresh: float = 3.0             # robust z-score threshold on acceleration
    refractory_seconds: float = 0.25  # minimum time between detected hits

SHOT_DET = ShotDetectionParams()


# ---------- Court / Projection ----------

# Real doubles court width in meters (used for px→m conversion on the mini-court)
DOUBLE_LINE_WIDTH_M = 10.97

# Sanity: number of keypoints the court model predicts (must match your training setup)
NUM_COURT_KEYPOINTS = 8


# ---------- Drawing / Visualization ----------

DRAW_PLAYER_LABELS = True
DRAW_BALL_LABELS   = True
DRAW_STATS_OVERLAY = True

# Font scale & thickness for overlays (OpenCV units)
FONT_SCALE = 0.6
FONT_THICKNESS = 2


# ---------- Helper: resolve paths from CLI strings ----------

def as_path(p: str | Path) -> Path:
    """Resolve a user-supplied path to an absolute Path within the repo."""
    return (REPO_ROOT / p).resolve() if isinstance(p, str) else p
