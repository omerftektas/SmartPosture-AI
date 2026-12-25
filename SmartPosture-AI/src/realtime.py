
import argparse
import json
import time

from collections import deque, Counter

import cv2
import joblib
import numpy as np

from .common import ROOT
from .pose_utils import (
    create_landmarker,
    detect_pose,
    draw_pose
)
from .features import extract_features


LABEL_NAMES = {
    "dik_oturma": "DIK OTURMA",
    "one_egilme": "ONE EGILME",
    "kambur": "KAMBUR",
    "ayakta": "AYAKTA"
}


def draw_panel(frame, label, confidence, model_name, fps):

    height, width = frame.shape[:2]

    # Bilgi paneli
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (width - 10, 145),
        (20, 20, 20),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.78,
        frame,
        0.22,
        0
    )

    display_label = LABEL_NAMES.get(label, label)

    cv2.putText(
        frame,
        "SMARTPOSTURE AI",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Durus: {display_label}",
        (25, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (80, 240, 120),
        2
    )

    cv2.putText(
        frame,
        f"Model: {model_name} | Olasilik: {confidence:.1%} | FPS: {fps:.1f}",
        (25, 119),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Q: Cikis",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    return frame


def main():

    parser = argparse.ArgumentParser(
        description="SmartPosture AI - Gercek zamanli durus analizi"
    )

    parser.add_argument(
        "--camera",
        default="0",
        help="Webcam 0/1 veya telefon IP kamera URL'si"
    )

    parser.add_argument(
        "--model",
        default="best",
        choices=["best", "knn", "svm", "mlp"],
        help="Kullanilacak model"
    )

    args = parser.parse_args()

    # Model dosyası
    if args.model == "best":
        model_path = ROOT / "models" / "best_posture_model.joblib"
    else:
        model_path = ROOT / "models" / f"{args.model}_model.joblib"

    meta_path = ROOT / "models" / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model bulunamadi: {model_path}"
        )

    model = joblib.load(model_path)

    metadata = json.loads(
        meta_path.read_text(encoding="utf-8")
    )

    # Kamera bağlantısı
    source = args.camera

    try:
        source = int(source)
    except ValueError:
        pass

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(
            "Kamera acilamadi. Kamera numarasini veya URL'yi kontrol et."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    landmarker = create_landmarker()

    # Son tahminleri tut
    history = deque(maxlen=15)

    start = time.monotonic()
    previous = start

    fps = 0.0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                print("Kameradan goruntu alinamadi.")
                break

            # FPS hesaplama
            now = time.monotonic()

            dt = max(now - previous, 1e-6)

            current_fps = 1.0 / dt

            fps = (
                0.9 * fps + 0.1 * current_fps
                if fps else current_fps
            )

            previous = now

            # MediaPipe
            result = detect_pose(
                landmarker,
                frame,
                int((now - start) * 1000)
            )

            label = "Vucut bekleniyor"
            confidence = 0.0

            if result.pose_landmarks and result.pose_world_landmarks:

                frame = draw_pose(
                    frame,
                    result.pose_landmarks[0]
                )

                features = extract_features(
                    result.pose_world_landmarks[0]
                )

                if features is not None:

                    expected_features = metadata["feature_count"]

                    if len(features) != expected_features:
                        raise ValueError(
                            f"Feature uyumsuzlugu! "
                            f"Beklenen: {expected_features}, "
                            f"Gelen: {len(features)}"
                        )

                    probabilities = model.predict_proba(
                        features.reshape(1, -1)
                    )[0]

                    classes = model.classes_

                    index = int(np.argmax(probabilities))

                    predicted_label = str(classes[index])

                    history.append(predicted_label)

                    label = Counter(
                        history
                    ).most_common(1)[0][0]

                    confidence = float(probabilities[index])

            else:
                history.clear()

            # Arayüz
            frame = draw_panel(
                frame,
                label,
                confidence,
                metadata["model_name"],
                fps
            )

            cv2.imshow(
                "SmartPosture AI - Real Time",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()

        print("SmartPosture AI kapatildi.")


if __name__ == "__main__":
    main()
