# ============================================================
# face_mesh_module.py -- Reusable Face Mesh detection class
# ============================================================
"""
Encapsulates MediaPipe FaceLandmarker (Tasks API) into a clean,
reusable class. Detects and draws 478 facial landmarks.
"""

import cv2
import numpy as np
import mediapipe as mp

import config as cfg

# MediaPipe Tasks Vision API
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarksConnections = mp.tasks.vision.FaceLandmarksConnections
DrawingSpec = mp.tasks.vision.drawing_utils.DrawingSpec
draw_landmarks = mp.tasks.vision.drawing_utils.draw_landmarks


class FaceMeshDetector:
    """Detects 478 facial landmarks using the MediaPipe Tasks API."""

    def __init__(
        self,
        model_path: str = cfg.MODEL_PATH,
        max_num_faces: int = cfg.MAX_NUM_FACES,
        min_detection_confidence: float = cfg.MIN_DETECTION_CONF,
        min_face_presence_confidence: float = cfg.MIN_FACE_PRESENCE_CONF,
        min_tracking_confidence: float = cfg.MIN_TRACKING_CONF,
        running_mode=VisionRunningMode.VIDEO,
    ):
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=running_mode,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=cfg.OUTPUT_FACE_BLENDSHAPES,
            output_facial_transformation_matrixes=cfg.OUTPUT_TRANSFORMATION_MATRIXES,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self.running_mode = running_mode
        self._timestamp_ms = 0

    # ── Core Detection ──────────────────────────────────────
    def detect(self, frame: np.ndarray):
        """
        Run face landmark detection on a BGR frame.
        Returns a FaceLandmarkerResult object.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.running_mode == VisionRunningMode.IMAGE:
            result = self.landmarker.detect(mp_image)
        else:
            self._timestamp_ms += 33  # ~30 FPS
            result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        return result

    # ── Drawing Helpers ─────────────────────────────────────
    def draw_mesh(self, frame: np.ndarray, result,
                  draw_tesselation=True, draw_contours=True,
                  draw_irises=True) -> np.ndarray:
        """
        Draw detected face mesh landmarks onto the frame.
        Returns the annotated frame.
        """
        if not result.face_landmarks:
            return frame

        for face_landmarks in result.face_landmarks:
            # Full tesselation (triangle mesh)
            if draw_tesselation:
                draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=DrawingSpec(
                        color=cfg.TESSELATION_COLOR,
                        thickness=cfg.TESSELATION_THICKNESS,
                    ),
                )

            # Face contours (eyes, eyebrows, lips, face oval)
            if draw_contours:
                draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=DrawingSpec(
                        color=cfg.CONTOUR_COLOR,
                        thickness=cfg.CONTOUR_THICKNESS,
                    ),
                )

            # Iris landmarks
            if draw_irises:
                draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=DrawingSpec(
                        color=cfg.IRIS_COLOR,
                        thickness=cfg.IRIS_THICKNESS,
                    ),
                )
                draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=DrawingSpec(
                        color=cfg.IRIS_COLOR,
                        thickness=cfg.IRIS_THICKNESS,
                    ),
                )

        return frame

    # ── Landmark Extraction ─────────────────────────────────
    def get_landmarks(self, result, frame_shape: tuple) -> list:
        """
        Extract all detected face landmarks as a list of faces,
        where each face is a list of (id, x_px, y_px, z) tuples.
        """
        all_faces = []
        if not result.face_landmarks:
            return all_faces

        h, w, _ = frame_shape
        for face_landmarks in result.face_landmarks:
            single_face = []
            for idx, lm in enumerate(face_landmarks):
                x_px = int(lm.x * w)
                y_px = int(lm.y * h)
                single_face.append((idx, x_px, y_px, lm.z))
            all_faces.append(single_face)

        return all_faces

    # ── Specific Feature Points ─────────────────────────────
    @staticmethod
    def get_face_oval_indices() -> list:
        """Return landmark indices that form the face oval contour."""
        return [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]

    @staticmethod
    def get_lips_indices() -> list:
        """Return landmark indices for inner and outer lips."""
        outer = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                 409, 270, 269, 267, 0, 37, 39, 40, 185]
        inner = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
                 324, 318, 402, 317, 14, 87, 178, 88, 95]
        return outer + inner

    @staticmethod
    def get_left_eye_indices() -> list:
        """Return landmark indices for the left eye."""
        return [362, 382, 381, 380, 374, 373, 390, 249, 263, 466,
                388, 387, 386, 385, 384, 398]

    @staticmethod
    def get_right_eye_indices() -> list:
        """Return landmark indices for the right eye."""
        return [33, 7, 163, 144, 145, 153, 154, 155, 133, 173,
                157, 158, 159, 160, 161, 246]

    # ── Cleanup ─────────────────────────────────────────────
    def close(self):
        """Release MediaPipe resources."""
        self.landmarker.close()
