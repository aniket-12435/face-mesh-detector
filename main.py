# ============================================================
# main.py — Real-time Face Mesh Detection (Entry Point)
# ============================================================
"""
Run this file to start real-time face mesh detection using your webcam.

Controls:
    Q / ESC  — Quit
    S        — Save screenshot
    T        — Toggle tesselation mesh
    C        — Toggle face contours
    I        — Toggle iris landmarks
    L        — Log current landmarks to CSV
"""

import sys
import cv2

import config as cfg
from face_mesh_module import FaceMeshDetector
from utils import (
    FPSCounter,
    draw_fps,
    draw_face_count,
    draw_instructions,
    save_screenshot,
    save_landmarks_csv,
)


def main():
    # ── Initialise camera ───────────────────────────────────
    cap = cv2.VideoCapture(cfg.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check your camera connection.")
        sys.exit(1)

    print("[OK] Camera opened successfully.")
    print("[INFO] Press 'Q' or ESC to quit.\n")

    # ── Initialise detector & helpers ───────────────────────
    detector = FaceMeshDetector()
    fps_counter = FPSCounter()
    frame_number = 0

    # Toggle flags
    show_tesselation = True
    show_contours = True
    show_irises = True

    # ── Main loop ───────────────────────────────────────────
    while True:
        success, frame = cap.read()
        if not success:
            print("[WARN] Failed to grab frame. Retrying...")
            continue

        frame = cv2.flip(frame, 1)  # Mirror for natural interaction
        frame_number += 1

        # Detect face mesh
        results = detector.detect(frame)

        # Draw mesh
        frame = detector.draw_mesh(
            frame,
            results,
            draw_tesselation=show_tesselation,
            draw_contours=show_contours,
            draw_irises=show_irises,
        )

        # Count faces
        face_count = (
            len(results.face_landmarks) if results.face_landmarks else 0
        )

        # Overlay HUD
        fps = fps_counter.update()
        draw_fps(frame, fps)
        draw_face_count(frame, face_count)
        draw_instructions(frame)

        # Display
        cv2.imshow(cfg.WINDOW_NAME, frame)

        # ── Keyboard Input ──────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):       # Quit
            break
        elif key in (ord("s"), ord("S")):          # Screenshot
            save_screenshot(frame)
        elif key in (ord("t"), ord("T")):          # Toggle tesselation
            show_tesselation = not show_tesselation
            print(f"[INFO] Tesselation: {'ON' if show_tesselation else 'OFF'}")
        elif key in (ord("c"), ord("C")):          # Toggle contours
            show_contours = not show_contours
            print(f"[INFO] Contours: {'ON' if show_contours else 'OFF'}")
        elif key in (ord("i"), ord("I")):          # Toggle irises
            show_irises = not show_irises
            print(f"[INFO] Irises: {'ON' if show_irises else 'OFF'}")
        elif key in (ord("l"), ord("L")):          # Log landmarks
            all_faces = detector.get_landmarks(results, frame.shape)
            save_landmarks_csv(all_faces, frame_number)
            print(f"[OK] Landmarks logged for frame {frame_number}")

    # ── Cleanup ─────────────────────────────────────────────
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\n[OK] Face Mesh stopped. Goodbye!")


if __name__ == "__main__":
    main()
