# ============================================================
# app.py -- Gradio Web App for Face Mesh (Deployable Online)
# ============================================================
"""
Web-based Face Mesh detector using Gradio.
- Works in any browser (no install needed)
- Supports webcam and image upload
- Deployable on Hugging Face Spaces for free

Run locally:   python app.py
Deploy:        Push to Hugging Face Spaces
"""

import os
import cv2
import numpy as np
import mediapipe as mp
import gradio as gr

# ── MediaPipe Setup ─────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarksConnections = mp.tasks.vision.FaceLandmarksConnections
DrawingSpec = mp.tasks.vision.drawing_utils.DrawingSpec
draw_landmarks_fn = mp.tasks.vision.drawing_utils.draw_landmarks


def create_landmarker():
    """Create a FaceLandmarker instance in IMAGE mode."""
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=3,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return FaceLandmarker.create_from_options(options)


def process_face_mesh(input_image, show_tesselation, show_contours, show_irises):
    """
    Process an image and draw face mesh landmarks.
    Called by Gradio for each frame/image.
    """
    if input_image is None:
        return None, "No image provided"

    # Gradio gives RGB numpy array
    image_rgb = input_image.copy()
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Detect landmarks
    landmarker = create_landmarker()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result = landmarker.detect(mp_image)
    landmarker.close()

    if not result.face_landmarks:
        return input_image, "No faces detected. Try a clearer photo or better lighting."

    face_count = len(result.face_landmarks)
    annotated = image_bgr.copy()

    for face_landmarks in result.face_landmarks:
        # Tesselation mesh
        if show_tesselation:
            draw_landmarks_fn(
                image=annotated,
                landmark_list=face_landmarks,
                connections=FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=DrawingSpec(
                    color=(200, 200, 200), thickness=1,
                ),
            )

        # Face contours
        if show_contours:
            draw_landmarks_fn(
                image=annotated,
                landmark_list=face_landmarks,
                connections=FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=DrawingSpec(
                    color=(0, 255, 255), thickness=1,
                ),
            )

        # Iris landmarks
        if show_irises:
            draw_landmarks_fn(
                image=annotated,
                landmark_list=face_landmarks,
                connections=FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
                landmark_drawing_spec=None,
                connection_drawing_spec=DrawingSpec(
                    color=(255, 0, 255), thickness=2,
                ),
            )
            draw_landmarks_fn(
                image=annotated,
                landmark_list=face_landmarks,
                connections=FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
                landmark_drawing_spec=None,
                connection_drawing_spec=DrawingSpec(
                    color=(255, 0, 255), thickness=2,
                ),
            )

    # Convert back to RGB for Gradio
    result_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # Build info text
    h, w = input_image.shape[:2]
    info = (
        f"Faces Detected: {face_count}\n"
        f"Image Size: {w} x {h}\n"
        f"Total Landmarks: {face_count * 478} points\n"
        f"Tesselation: {'ON' if show_tesselation else 'OFF'}\n"
        f"Contours: {'ON' if show_contours else 'OFF'}\n"
        f"Irises: {'ON' if show_irises else 'OFF'}"
    )

    return result_rgb, info


# ── Gradio Interface ────────────────────────────────────────
with gr.Blocks(title="Face Mesh Detector") as demo:

    gr.Markdown(
        """
        # Face Mesh Detector
        ### Real-time 478-point facial landmark detection using MediaPipe

        Upload an image or use your webcam to detect face mesh landmarks.
        Toggle the options below to customize the visualization.

        ---
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                label="Input (Upload or Webcam)",
                sources=["upload", "webcam"],
                type="numpy",
            )

            with gr.Row():
                show_tess = gr.Checkbox(value=True, label="Tesselation Mesh")
                show_cont = gr.Checkbox(value=True, label="Face Contours")
                show_iris = gr.Checkbox(value=True, label="Iris Landmarks")

            run_btn = gr.Button("Detect Face Mesh", variant="primary", size="lg")

        with gr.Column(scale=1):
            output_image = gr.Image(label="Face Mesh Output", type="numpy")
            info_text = gr.Textbox(
                label="Detection Info",
                lines=6,
                interactive=False,
                elem_classes=["info-box"],
            )

    # Connect
    run_btn.click(
        fn=process_face_mesh,
        inputs=[input_image, show_tess, show_cont, show_iris],
        outputs=[output_image, info_text],
    )

    gr.Markdown(
        """
        ---
        **Built with:** Python, MediaPipe, OpenCV, Gradio |
        **Landmarks:** 478 points per face (including iris) |
        **By:** Aniket Sharma
        """
    )


if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="purple",
        ),
        css="""
        .gradio-container { max-width: 1200px !important; }
        h1 { text-align: center; }
        .info-box { font-family: monospace; }
        """,
    )

