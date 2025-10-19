# 🎾 Model Weights Directory

This folder stores the trained (or pretrained) models used by the Tennis Analysis pipeline.

You can either:
- **Train your own models** using the notebooks in `notebooks/`, or  
- **Download existing pretrained weights** (if available to you) and place them here.

---

## 📦 Expected files

| File | Description | Source / How to Obtain |
|------|--------------|------------------------|
| `player_yolo.pt` | YOLO model for detecting *players* (people on court). | You can use a pretrained YOLOv8 model, e.g. `yolov8x.pt` or `yolov8m.pt`. |
| `ball_yolo.pt` | YOLO model fine-tuned for *tennis ball detection*. | Train with your own ball dataset using `notebooks/tennis_ball_detector_training.ipynb`. |
| `court_keypoints.pth` | CNN regression model predicting tennis court keypoints. | Train using `notebooks/tennis_court_keypoints_training.ipynb`. |

---

## 🧭 Example folder structure

models/
├── player_yolo.pt
├── ball_yolo.pt
└── court_keypoints.pth


---

## 🧠 Notes

- File names above are the **defaults** expected by the pipeline (`src/config.py`).  
  You can use different names if you pass them via command line:

  ```bash
  python -m src.main \
      --video data/input_videos/match.mp4 \
      --out data/output_videos/match_out.mp4 \
      --player-weights models/my_player_model.pt \
      --ball-weights models/ball_detector.pt \
      --court-weights models/keypoints_latest.pth

Ensure your YOLO weights are compatible with Ultralytics ≥ 8.x.

If you retrain on your own footage, prefer models with small receptive fields (e.g., yolov8s or yolov8n) for faster inference.


That’s it — once you have these models here, the full pipeline will run out of the box.
