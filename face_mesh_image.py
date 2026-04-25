# ============================================================
# face_mesh_image.py -- Face Mesh detection on a single image
# ============================================================
"""
Usage:
    python face_mesh_image.py <path_to_image>

Detects face mesh landmarks on a static image, displays the
annotated result, and saves it to the output directory.
"""

import sys
import os

import cv2
import mediapipe as mp

import config as cfg
from face_mesh_module import FaceMeshDetector, VisionRunningMode
from utils import save_landmarks_csv


def process_image(image_path: str):
    if not os.path.isfile(image_path):
        print(f"[ERROR] File not found: {image_path}")
        sys.exit(1)

    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        sys.exit(1)

    print(f"[INFO] Processing: {image_path}")
    print(f"[INFO] Image size: {image.shape[1]}x{image.shape[0]}")

    # Use IMAGE running mode for single images
    detector = FaceMeshDetector(running_mode=VisionRunningMode.IMAGE)
    result = detector.detect(image)

    if not result.face_landmarks:
        print("[WARN] No faces detected in the image.")
        detector.close()
        return

    face_count = len(result.face_landmarks)
    print(f"[OK] Detected {face_count} face(s).")

    # Draw mesh
    annotated = image.copy()
    annotated = detector.draw_mesh(annotated, result)

    # Save landmarks
    all_faces = detector.get_landmarks(result, image.shape)
    save_landmarks_csv(all_faces, frame_number=0)
    print(f"[OK] Landmarks saved to {cfg.OUTPUT_DIR}/{cfg.LANDMARK_CSV_FILE}")

    # Save annotated image
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(cfg.OUTPUT_DIR, f"{base}_mesh.png")
    cv2.imwrite(output_path, annotated)
    print(f"[OK] Annotated image saved -> {output_path}")

    # Display
    cv2.imshow("Face Mesh - Image", annotated)
    print("[INFO] Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Cleanup
    detector.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python face_mesh_image.py <path_to_image>")
        sys.exit(1)

    process_image(sys.argv[1])
