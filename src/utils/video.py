"""
Video utilities
---------------
Tiny helpers to read a whole video into memory (list of BGR frames) and
to write an annotated list of frames back to disk.

Design choices:
- Keep it small and explicit.
- Assume OpenCV BGR throughout (consistent with YOLO & drawing).
- Fail early with clear errors if paths are wrong or frames are empty.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import cv2


def read_video(path: str | Path, max_frames: int | None = None) -> List:
    """
    Read a video file into memory as a list of BGR frames (numpy arrays).

    Args:
        path: video file path.
        max_frames: optional cap (useful for quick tests).

    Returns:
        List of frames in BGR order.

    Raises:
        FileNotFoundError: if the file does not exist.
        RuntimeError: if OpenCV cannot open the file or no frames are read.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video not found: {p}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {p}")

    frames = []
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        count += 1
        if max_frames is not None and count >= max_frames:
            break

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames read from: {p}")

    return frames


def get_video_props(path: str | Path) -> Tuple[int, int, float]:
    """
    Return (width, height, fps) from a video file.

    Args:
        path: video file path.

    Returns:
        (width, height, fps)
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    cap.release()
    return w, h, fps


def save_video(frames: List, out_path: str | Path, fps: int = 24) -> None:
    """
    Write a list of BGR frames to an MP4 file.

    Args:
        frames: list of frames (all same size, BGR).
        out_path: target file path ('.mp4' recommended).
        fps: frames per second to encode (should match input if you care about timing).

    Raises:
        ValueError: if frames list is empty.
        RuntimeError: if writer cannot be opened.
    """
    if not frames:
        raise ValueError("No frames to save.")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # widely supported
    writer = cv2.VideoWriter(str(out_p), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for: {out_p}")

    for f in frames:
        if f.shape[0] != h or f.shape[1] != w:
            # Keep it strict. If you need resizing, do it explicitly before saving.
            raise ValueError("All frames must have identical dimensions.")
        writer.write(f)

    writer.release()
