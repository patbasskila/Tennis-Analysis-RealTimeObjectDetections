# Tennis Analysis — Train & Run (Simple, End-to-End)

This repo shows a clean, minimal pipeline for:
1) training a tennis ball detector and a court keypoints model on **your own datasets**, and  
2) running **inference** on match videos to detect players/ball, map them onto a mini-court, and render annotated output.

---

## Quickstart

### 1) Install
```bash
python -m venv .venv && source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

2) Put your data in place

Input video(s) → data/input_videos/your_match.mp4

Models → place weights in models/:

models/player_yolo.pt # YOLO player detector (pretrained)

models/ball_yolo.pt # YOLO (fine-tuned on tennis balls)

models/court_keypoints.pth # CNN that predicts court keypoints

You can use the notebooks in notebooks/ to train your own ball_yolo.pt and court_keypoints.pth from scratch.

3) Run inference

python -m src.main \
  --video data/input_videos/your_match.mp4 \
  --out data/output_videos/your_match_annotated.mp4 \
  --player-weights models/player_yolo.pt \
  --ball-weights models/ball_yolo.pt \
  --court-weights models/court_keypoints.pth \
  --fps 24


Training Your Own Models
A) Tennis Ball Detector (YOLO)

Expected dataset layout (YOLO format):

data/datasets/ball/
├─ data.yaml
├─ train/
│  ├─ images/  # .jpg/.png
│  └─ labels/  # .txt files (YOLO normalized bboxes)
└─ valid/
   ├─ images/
   └─ labels/


data.yaml example:

train: train/images
val: valid/images
nc: 1
names: ['ball']


Run the notebook:

Open notebooks/tennis_ball_detector_training.ipynb.

Update dataset_path to data/datasets/ball.

Choose a base model (e.g., yolov8n.pt) and train.

When done, copy runs/.../weights/best.pt → models/ball_yolo.pt


B) Court Keypoints Model (CNN Regression)

Expected dataset layout:

data/datasets/court_keypoints/
├─ images/
│  ├─ 0001.jpg
│  ├─ 0002.jpg
│  └─ ...
└─ labels.csv     # Each row: x1,y1,x2,y2,...,xN,yN for N keypoints


Run the notebook:

Open notebooks/tennis_court_keypoints_training.ipynb.

Update the image and label paths to data/datasets/court_keypoints/.

Train the model and copy the resulting keypoints_model.pth → models/court_keypoints.pth.

How many keypoints? Keep it consistent between labeling, notebook output size, and src/court/court_line_detector.py.



How the Inference Pipeline Works:

Read frames from --video (src/utils/video.py).

Detect players with a YOLO model (src/detectors/player_detector.py + src/tracking/player_tracker.py).

Detect ball with a (fine-tuned) YOLO model (src/detectors/ball_detector.py + src/tracking/ball_tracker.py).

Predict court keypoints (src/court/court_line_detector.py).

Project to mini-court (src/projection/mini_court.py).

Compute stats (movement, simple shot detection).

Draw overlays and write video (src/utils/drawing.py, src/utils/video.py).



Notes & Tips

FPS matters: pass --fps to match your video’s frame rate (default 24). This affects speed/shot timing.

Weights: you may use off-the-shelf YOLO for players, but the ball detector benefits greatly from domain fine-tuning on tennis footage.

Shot detection: we include a robust, orientation-agnostic method based on acceleration spikes of the ball’s speed (see src/tracking/ball_tracker.py).

Customization: thresholds and windows live in src/config.py.