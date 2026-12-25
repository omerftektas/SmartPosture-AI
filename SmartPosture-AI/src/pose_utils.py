import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from .common import ensure_pose_model

# MediaPipe Pose Landmarker: 33 vücut noktası, görüntü ve 3B dünya koordinatları.
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)
]


def create_landmarker():
    model_path = ensure_pose_model()
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def detect_pose(landmarker, frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(mp_image, timestamp_ms)


def draw_pose(frame, landmarks):
    h, w = frame.shape[:2]
    pts = []
    for lm in landmarks:
        pts.append((int(lm.x * w), int(lm.y * h)))
    for a, b in CONNECTIONS:
        if landmarks[a].visibility > 0.35 and landmarks[b].visibility > 0.35:
            cv2.line(frame, pts[a], pts[b], (60, 220, 80), 2)
    for i, lm in enumerate(landmarks):
        if lm.visibility > 0.35:
            cv2.circle(frame, pts[i], 4, (30, 80, 255), -1)
    return frame
