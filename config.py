# ============================================================
# config.py -- Central configuration for the Face Mesh project
# ============================================================

import os

# ── Model Path ───────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

# ── Camera Settings ──────────────────────────────────────────
CAMERA_INDEX = 0           # Default webcam
FRAME_WIDTH  = 1280        # Capture width  (pixels)
FRAME_HEIGHT = 720         # Capture height (pixels)

# ── MediaPipe Face Landmarker Settings ───────────────────────
MAX_NUM_FACES               = 2       # Max faces to detect simultaneously
MIN_DETECTION_CONF          = 0.5     # Minimum detection confidence  [0.0-1.0]
MIN_FACE_PRESENCE_CONF      = 0.5     # Minimum face presence confidence [0.0-1.0]
MIN_TRACKING_CONF           = 0.5     # Minimum tracking confidence   [0.0-1.0]
OUTPUT_FACE_BLENDSHAPES     = False   # Enable blendshapes output
OUTPUT_TRANSFORMATION_MATRIXES = False  # Enable transformation matrices

# ── Drawing / Visualization ─────────────────────────────────
# Tesselation (full mesh) settings
TESSELATION_COLOR     = (200, 200, 200)  # BGR - light grey
TESSELATION_THICKNESS = 1

# Contour settings
CONTOUR_COLOR     = (0, 255, 255)   # BGR - yellow
CONTOUR_THICKNESS = 1

# Iris settings
IRIS_COLOR     = (255, 0, 255)      # BGR - magenta
IRIS_THICKNESS = 1

# Landmark dot settings
LANDMARK_COLOR       = (0, 255, 0)    # BGR - green
LANDMARK_THICKNESS   = 1
LANDMARK_RADIUS      = 1

# ── Display Settings ────────────────────────────────────────
WINDOW_NAME       = "Face Mesh - Real Time"
FPS_COLOR         = (0, 255, 255)   # BGR - yellow
FPS_FONT_SCALE    = 0.8
FPS_THICKNESS     = 2
FPS_POSITION      = (10, 30)

# ── Screenshot / Output ────────────────────────────────────
OUTPUT_DIR         = "output"
SCREENSHOT_PREFIX  = "face_mesh_"
LANDMARK_CSV_FILE  = "landmarks.csv"
