# 🧑‍💻 Face Mesh — Real-Time Facial Landmark Detection

A Python project using **MediaPipe Face Mesh** and **OpenCV** to detect 468+ facial landmarks in real-time from webcam, images, or video files.

## ✨ Features

- **Real-time webcam** face mesh detection with FPS overlay
- **Image mode** — process any single image
- **Video mode** — process and save annotated video files
- **Toggle overlays** — tesselation, contours, irises (keyboard shortcuts)
- **Screenshot capture** and **landmark CSV export**
- **Multi-face support** — detect up to 2 faces simultaneously
- **Modular design** — reusable `FaceMeshDetector` class

## 📁 Project Structure

```
Face Mesh/
├── main.py               # Real-time webcam detection (entry point)
├── face_mesh_module.py   # Reusable FaceMeshDetector class
├── face_mesh_image.py    # Process a single image
├── face_mesh_video.py    # Process a video file
├── config.py             # All configurable settings
├── utils.py              # FPS counter, screenshots, CSV export
├── requirements.txt      # Python dependencies
├── .gitignore
└── output/               # Screenshots & exports (auto-created)
```

## 🚀 Getting Started

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run real-time detection

```bash
python main.py
```

### 4. Process a single image

```bash
python face_mesh_image.py path/to/photo.jpg
```

### 5. Process a video file

```bash
python face_mesh_video.py path/to/video.mp4
```

## ⌨️ Keyboard Controls (Webcam Mode)

| Key       | Action               |
|-----------|----------------------|
| `Q` / ESC | Quit                 |
| `S`       | Save screenshot      |
| `T`       | Toggle tesselation   |
| `C`       | Toggle contours      |
| `I`       | Toggle irises        |
| `L`       | Log landmarks to CSV |

## ⚙️ Configuration

Edit `config.py` to customize:
- Camera index and resolution
- Max faces and confidence thresholds
- Drawing colors and thickness
- Output directory

## 📦 Dependencies

- `opencv-python` — Video capture and display
- `mediapipe` — Face mesh ML model
- `numpy` — Array operations
- `Pillow` — Image handling
