
import cv2
import time

from src.pose_utils import (
    create_landmarker,
    detect_pose,
    draw_pose
)

# PC kamerasını aç
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera açılamadı!")
    exit()

# MediaPipe modelini yükle
print("MediaPipe Pose modeli hazırlanıyor...")

landmarker = create_landmarker()

print("Model hazır! Vücudunu kameraya göster.")

start_time = time.monotonic()

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Görüntü alınamadı!")
            break

        # MediaPipe için zaman damgası
        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        # Vücut noktalarını algıla
        result = detect_pose(
            landmarker,
            frame,
            timestamp
        )

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            # Vücut iskeletini çiz
            frame = draw_pose(frame, landmarks)

            cv2.putText(
                frame,
                "BODY DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        else:
            cv2.putText(
                frame,
                "BODY NOT DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "SmartPosture AI - Pose Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()

    print("Kamera kapatildi.")
