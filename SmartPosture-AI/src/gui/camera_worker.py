
import time
from collections import deque, Counter

import cv2
import numpy as np

from PyQt6.QtCore import QThread, pyqtSignal

from src.model_manager import ModelManager
from src.features import extract_features
from src.pose_utils import (
    create_landmarker,
    detect_pose,
    draw_pose
)
from src.analytics.posture_angles import PostureAngles
from src.posture_timer import PostureTimer
from src.analytics.posture_alert import PostureAlert


class CameraWorker(QThread):

    frame_ready = pyqtSignal(object)
    analysis_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)
    camera_started = pyqtSignal()
    camera_stopped = pyqtSignal()

    def __init__(self, camera_source=0, model_name="best", parent=None):
        super().__init__(parent)

        self.camera_source = camera_source
        self.model_name = model_name
        self.running = False

        self.history = deque(maxlen=15)

        self.model_manager = ModelManager()
        self.angles = PostureAngles()
        self.timer = PostureTimer(warning_seconds=5)
        self.alert = PostureAlert()

        self.landmarker = None
        self.cap = None

        self.start_time = None
        self.previous_time = None
        self.fps = 0.0

    def run(self):
        try:
            self.model_manager.load_model(self.model_name)

            self.cap = cv2.VideoCapture(self.camera_source)

            if not self.cap.isOpened():
                raise RuntimeError("Kamera acilamadi.")

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.landmarker = create_landmarker()

            self.running = True
            self.start_time = time.monotonic()
            self.previous_time = self.start_time

            self.camera_started.emit()

            while self.running:

                success, frame = self.cap.read()

                if not success:
                    raise RuntimeError("Kameradan goruntu alinamadi.")

                now = time.monotonic()

                dt = max(now - self.previous_time, 1e-6)
                current_fps = 1.0 / dt

                self.fps = (
                    0.9 * self.fps + 0.1 * current_fps
                    if self.fps else current_fps
                )

                self.previous_time = now

                timestamp_ms = int(
                    (now - self.start_time) * 1000
                )

                result = detect_pose(
                    self.landmarker,
                    frame,
                    timestamp_ms
                )

                label = None
                confidence = 0.0
                probabilities = {}
                angle_data = None
                warning_data = None

                if result.pose_landmarks and result.pose_world_landmarks:

                    landmarks = result.pose_landmarks[0]
                    world_landmarks = result.pose_world_landmarks[0]

                    frame = draw_pose(frame, landmarks)

                    features = extract_features(world_landmarks)

                    if features is not None:

                        prediction = self.model_manager.predict(features)

                        raw_label = prediction["prediction"]

                        self.history.append(raw_label)

                        label = Counter(
                            self.history
                        ).most_common(1)[0][0]

                        probabilities = {
                            name: float(value)
                            for name, value in zip(
                                prediction["classes"],
                                prediction["probabilities"] or []
                            )
                        }

                        confidence = probabilities.get(label, 0.0)

                        angle_data = self.angles.calculate(
                            world_landmarks
                        )

                        timer_result = self.timer.update(label, now)

                        warning_data = self.alert.process(timer_result)

                    else:
                        timer_result = self.timer.update(None, now)
                        self.history.clear()

                else:
                    timer_result = self.timer.update(None, now)
                    self.history.clear()

                self.analysis_ready.emit({
                    "posture": label,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "angles": angle_data,
                    "timer": timer_result,
                    "warning": warning_data,
                    "fps": self.fps,
                    "model": self.model_name,
                })

                self.frame_ready.emit(frame)

        except Exception as error:
            self.error_occurred.emit(str(error))

        finally:
            self.running = False

            if self.cap is not None:
                self.cap.release()
                self.cap = None

            if self.landmarker is not None:
                self.landmarker.close()
                self.landmarker = None

            self.camera_stopped.emit()

    def stop(self):
        self.running = False

        if self.isRunning():
            self.wait()
