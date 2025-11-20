## Real-Time Emotion Detector

This mini project opens your webcam, detects faces, and classifies each detected face as **Happy**, **Neutral**, or **Sad** by running the `fer` deep-learning model on every frame. Results are shown live on the video stream with colored boxes and confidence scores.

### Requirements
- Python 3.10+ (tested on 3.13)
- Webcam access
- Pip packages: `opencv-python`, `fer`, `mtcnn`, `tensorflow` (CPU build is fine), plus their transitive dependencies.

### Quick Start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install opencv-python fer mtcnn tensorflow
python3 emotion_detector.py
```

### Usage
- A window named `Duygu Tespiti` will appear with live video.
- Each face gets an overlay such as `Mutlu 😊 (92.4%)`, color-coded (green for happy, yellow for neutral, red for sad).
- Press `q` to exit.

### Notes
- The first run may download model weights; a stable internet connection helps.
- Lighting and camera angle affect accuracy. Try to keep faces well lit and facing forward.
- You might see a `pkg_resources is deprecated` warning from the `fer` library; it is harmless and can be ignored.


