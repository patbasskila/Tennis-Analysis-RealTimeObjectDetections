"""
CourtLineDetector
-----------------
Loads a lightweight CNN (trained via the keypoints notebook) that regresses
the 2D coordinates of N tennis court keypoints from a single RGB frame.

Design notes:
- Keep preprocessing minimal and explicit.
- Predict in a fixed network input size, then scale back to the original image size.
- Return a flat list [x1, y1, x2, y2, ..., xN, yN] in pixel coordinates.

Expected model:
- A torch.nn.Module whose final layer outputs 2 * NUM_COURT_KEYPOINTS values.
- The training notebook should match NUM_COURT_KEYPOINTS in src/config.py.

Usage:
    detector = CourtLineDetector("models/court_keypoints.pth")
    kps = detector.detect(frame_bgr)  # flat list of length 2*N in original pixel coords
"""

from __future__ import annotations

from typing import List
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.config import NUM_COURT_KEYPOINTS


# ---- Minimal inference-time model skeleton ----------------------------------
# If your saved .pth was created from a different class definition, make sure
# this module's architecture matches the one used during training (same layers
# and output dimension). This class mirrors the simple CNN used in the notebook.
class _KeypointCNN(nn.Module):
    def __init__(self, num_keypoints: int):
        super().__init__()
        # Input: 3xH'xW' tensor in [0,1]
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 1/2
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 1/4
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 1/8
        )
        # We will infer the flattened size at runtime with a dummy pass in loader.
        # To avoid a dummy pass here, we assume a fixed input size and compute it directly.
        # We'll set that size in CourtLineDetector (default 320x320).
        self._flatten_dim = None  # filled in after we see input size
        self.fc1 = None
        self.fc2 = None
        self.num_keypoints = num_keypoints

    def build_classifier(self, in_h: int, in_w: int):
        # After 3x maxpools (stride=2), spatial dims are /8
        h8, w8 = in_h // 8, in_w // 8
        self._flatten_dim = 64 * h8 * w8
        self.fc1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self._flatten_dim, 256),
            nn.ReLU(),
        )
        self.fc2 = nn.Linear(256, 2 * self.num_keypoints)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        if self.fc1 is None or self.fc2 is None:
            raise RuntimeError("Classifier heads not built. Call build_classifier(input_h, input_w) first.")
        x = self.fc1(x)
        x = self.fc2(x)  # (B, 2*K)
        return x


class CourtLineDetector:
    """
    Thin wrapper around a keypoint regression CNN.

    - Handles model loading (CPU/GPU).
    - Handles preprocessing (resize, to tensor, normalize to [0,1]).
    - Scales predictions back to the original frame size.
    """

    def __init__(self, weights_path: str | Path, input_size: int = 320, device: str | None = None):
        """
        Args:
            weights_path: path to .pth weights saved by your training notebook.
            input_size: square side (pixels) for network input. Must match training.
            device: 'cuda', 'cpu', or None to auto-select.
        """
        self.weights_path = Path(weights_path)
        self.input_size = int(input_size)

        # Choose device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Build model and load weights
        self.model = _KeypointCNN(NUM_COURT_KEYPOINTS)
        self.model.build_classifier(self.input_size, self.input_size)
        self.model.to(self.device).eval()

        # Load weights (state_dict) saved by the notebook
        state = torch.load(self.weights_path, map_location=self.device)
        # Either the notebook saved state_dict directly or inside a dict (e.g., {"model": state_dict})
        if isinstance(state, dict) and all(isinstance(k, str) for k in state.keys()) and "state_dict" in state:
            self.model.load_state_dict(state["state_dict"])
        elif isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            self.model.load_state_dict(state["model"])
        else:
            # Assume it's a raw state_dict
            self.model.load_state_dict(state)

        # No gradients during inference
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ---- public API ----------------------------------------------------------

    def detect(self, frame_bgr) -> List[float]:
        """
        Predict court keypoints on a single frame.

        Args:
            frame_bgr (np.ndarray): OpenCV BGR image (H, W, 3).

        Returns:
            List[float]: flat list [x1, y1, x2, y2, ..., xK, yK] in pixel coords
                         of the *original* frame size.
        """
        # Cache original size
        h, w = frame_bgr.shape[:2]

        # Preprocess: BGR -> RGB, resize square, to float [0,1], CHW tensor
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        inp = resized.astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))  # CHW
        tensor = torch.from_numpy(inp).unsqueeze(0).to(self.device)  # (1,3,H,W)

        # Forward
        with torch.no_grad():
            pred = self.model(tensor)  # (1, 2*K)
            pred = pred.squeeze(0).detach().cpu().numpy()

        # Preds are in the resized space. Scale back to original HxW.
        # We assume training used absolute pixel coords relative to the preprocessed input size.
        coords = pred.reshape(-1, 2)  # (K, 2) -> (x, y) in [0..input_size]
        scale_x = w / float(self.input_size)
        scale_y = h / float(self.input_size)
        coords[:, 0] = coords[:, 0] * scale_x
        coords[:, 1] = coords[:, 1] * scale_y

        # Return as flat list
        return coords.reshape(-1).tolist()
