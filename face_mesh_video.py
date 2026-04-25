# ============================================================
# face_mesh_video.py — Face Mesh detection on a video file
# ============================================================
"""
Usage:
    python face_mesh_video.py <path_to_video>

Processes a video file, overlays face mesh, and saves the
annotated output video.
"""

import sys
import os

import cv2

import config as cfg
from face_mesh_module import FaceMeshDetector
from utils import FPSCounter, draw_fps, draw_face_count


def process_video(video_path: str):
    if not os.path.isfile(video_path):
        print(f"[ERROR] File not found: {video_path}")
        sys.exit(1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        sys.exit(1)

    # Video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {video_path}")
    print(f"[INFO] Resolution: {width}x{height} @ {fps_original:.1f} FPS")
    print(f"[INFO] Total frames: {total_frames}")

    # Output video
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(cfg.OUTPUT_DIR, f"{base}_mesh.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps_original, (width, height))

    detector = FaceMeshDetector()
    fps_counter = FPSCounter()
    frame_number = 0

    print("[INFO] Processing... Press 'Q' to stop early.\n")

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_number += 1
        results = detector.detect(frame)
        frame = detector.draw_mesh(frame, results)

        face_count = (
            len(results.multi_face_landmarks) if results.multi_face_landmarks else 0
        )

        fps = fps_counter.update()
        draw_fps(frame, fps)
        draw_face_count(frame, face_count)

        writer.write(frame)

        # Progress
        progress = (frame_number / total_frames) * 100 if total_frames > 0 else 0
        print(f"\r[INFO] Frame {frame_number}/{total_frames}  ({progress:.1f}%)", end="")

        # Optional: display while processing
        cv2.imshow("Face Mesh - Video", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            print("\n[INFO] Stopped early by user.")
            break

    # Cleanup
    detector.close()
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"\n[OK] Output saved -> {output_path}")
    print(f"[OK] Processed {frame_number} frames.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python face_mesh_video.py <path_to_video>")
        sys.exit(1)

    process_video(sys.argv[1])
