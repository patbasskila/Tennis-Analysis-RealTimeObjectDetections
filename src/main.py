"""
Main entry point for Tennis Analysis.

This script runs the full inference pipeline:
  1. Read video frames
  2. Detect players and tennis ball
  3. Detect court keypoints
  4. Project detections to a normalized mini-court
  5. Track ball motion and detect shots
  6. Draw overlays and export annotated video

Example:
    python -m src.main \
        --video data/input_videos/match.mp4 \
        --out data/output_videos/match_out.mp4 \
        --player-weights models/player_yolo.pt \
        --ball-weights models/ball_yolo.pt \
        --court-weights models/court_keypoints.pth \
        --fps 24
"""

import argparse
from pathlib import Path

from config import (
    DEFAULT_FPS,
    as_path,
    PLAYER_WEIGHTS,
    BALL_WEIGHTS,
    COURT_WEIGHTS,
    INPUT_VIDEOS_DIR,
    OUTPUT_VIDEOS_DIR,
)
from utils.video import read_video, save_video
from utils.drawing import draw_overlays
from tracking.player_tracker import PlayerTracker
from tracking.ball_tracker import BallTracker
from court.court_line_detector import CourtLineDetector
from projection.mini_court import MiniCourt


def parse_args():
    parser = argparse.ArgumentParser(description="Run tennis match analysis pipeline.")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--out", help="Path to output annotated video")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Video FPS (default from config)")
    parser.add_argument("--player-weights", default=str(PLAYER_WEIGHTS), help="Path to YOLO player model")
    parser.add_argument("--ball-weights", default=str(BALL_WEIGHTS), help="Path to YOLO ball model")
    parser.add_argument("--court-weights", default=str(COURT_WEIGHTS), help="Path to court keypoints model (.pth)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve paths
    video_path = as_path(args.video)
    out_path = as_path(args.out or (OUTPUT_VIDEOS_DIR / f"{video_path.stem}_annotated.mp4"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading video: {video_path}")
    frames = read_video(video_path)
    print(f"[INFO] Total frames: {len(frames)}")

    # Initialize detectors / trackers
    print("[INFO] Initializing models...")
    player_tracker = PlayerTracker(args.player_weights)
    ball_tracker = BallTracker(args.ball_weights)
    court_detector = CourtLineDetector(args.court_weights)
    mini_court = MiniCourt()

    # Detect players
    print("[INFO] Detecting players...")
    player_detections = player_tracker.detect_frames(frames)

    # Detect ball
    print("[INFO] Detecting ball...")
    ball_detections = ball_tracker.detect_frames(frames)

    # Interpolate missing ball positions
    print("[INFO] Interpolating ball trajectory...")
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)

    # Detect shot frames
    shot_frames = ball_tracker.get_ball_shot_frames(ball_detections, fps=args.fps)
    print(f"[INFO] Shots detected at frames: {shot_frames[:10]}{'...' if len(shot_frames) > 10 else ''}")

    # Detect court keypoints (usually per frame or at intervals)
    print("[INFO] Detecting court keypoints...")
    court_keypoints = court_detector.detect(frames[0])  # single frame detection for geometry

    # Project detections to mini-court coordinates
    print("[INFO] Projecting detections onto mini-court...")
    mini_court_coords = mini_court.project(player_detections, ball_detections, court_keypoints)

    # Draw overlays
    print("[INFO] Drawing overlays and saving video...")
    annotated_frames = draw_overlays(frames, player_detections, ball_detections, mini_court_coords, shot_frames)

    save_video(annotated_frames, out_path, fps=args.fps)
    print(f"[DONE] Annotated video saved to: {out_path}")


if __name__ == "__main__":
    main()
