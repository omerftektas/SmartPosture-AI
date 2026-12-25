
import argparse
import csv
import time

from collections import defaultdict
from datetime import datetime

import cv2

from .common import ROOT
from .pose_utils import (
    create_landmarker,
    detect_pose,
    draw_pose
)
from .features import extract_features


FEATURE_COUNT = 138

LABEL_KEYS = {
    ord("1"): "dik_oturma",
    ord("2"): "one_egilme",
    ord("3"): "kambur",
    ord("4"): "ayakta"
}

LABEL_NAMES = {
    "dik_oturma": "DIK OTURMA",
    "one_egilme": "ONE EGILME",
    "kambur": "KAMBUR",
    "ayakta": "AYAKTA"
}

VIEW_NAMES = {
    "front": "ONDEN",
    "side": "YANDAN"
}

CSV_HEADER = (
    [f"f{i}" for i in range(FEATURE_COUNT)]
    + ["label", "session_id", "captured_at"]
)


def open_camera(source):

    try:
        source = int(source)
    except ValueError:
        pass

    cap = cv2.VideoCapture(source)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    return cap


def get_csv_path():

    output = (
        ROOT
        / "data"
        / "raw"
        / "posture_samples.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return output


def validate_csv(output):

    if not output.exists() or output.stat().st_size == 0:
        return True

    with output.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.reader(file)
        existing_header = next(reader, None)

    if existing_header != CSV_HEADER:

        raise ValueError(
            "CSV sütun yapısı beklenen formatla uyuşmuyor. "
            "Mevcut veri dosyasını değiştirmedim."
        )

    return False


def create_session_id(base_session_id, camera_view):

    return f"{base_session_id}_{camera_view}"


def draw_text(
    frame,
    text,
    position,
    color=(255, 255, 255),
    scale=0.58
):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA
    )


def draw_information_panel(
    frame,
    current_label,
    camera_view,
    counts,
    total_count,
    session_id,
    pose_detected
):

    height, width = frame.shape[:2]

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (8, 8),
        (min(width - 8, 760), 280),
        (15, 20, 30),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.84,
        frame,
        0.16,
        0
    )

    label_text = (
        LABEL_NAMES.get(
            current_label,
            "ETIKET SECILMEDI"
        )
    )

    view_text = VIEW_NAMES[camera_view]

    draw_text(
        frame,
        "SMARTPOSTURE AI - DATA COLLECTION",
        (20, 40),
        (80, 220, 255),
        0.65
    )

    draw_text(
        frame,
        f"KAMERA ACISI: {view_text}",
        (20, 78),
        (100, 255, 120),
        0.65
    )

    draw_text(
        frame,
        f"Aktif sinif: {label_text}",
        (20, 114),
        (255, 255, 255)
    )

    draw_text(
        frame,
        f"Toplam kayit: {total_count}",
        (20, 148),
        (255, 255, 255)
    )

    draw_text(
        frame,
        (
            f"Dik: {counts['dik_oturma']} | "
            f"One egilme: {counts['one_egilme']}"
        ),
        (20, 182),
        (255, 255, 255),
        0.52
    )

    draw_text(
        frame,
        (
            f"Kambur: {counts['kambur']} | "
            f"Ayakta: {counts['ayakta']}"
        ),
        (20, 214),
        (255, 255, 255),
        0.52
    )

    draw_text(
        frame,
        "1 Dik | 2 One egilme | 3 Kambur | 4 Ayakta",
        (20, 246),
        (100, 230, 255),
        0.48
    )

    draw_text(
        frame,
        "F: ONDEN | S: YANDAN | Q: CIKIS",
        (20, 274),
        (100, 230, 255),
        0.48
    )

    if not pose_detected:

        draw_text(
            frame,
            "VUCUT ALGILANAMADI - KADRAJA GIRIN",
            (20, height - 25),
            (0, 0, 255),
            0.65
        )

    return frame


def main():

    parser = argparse.ArgumentParser(
        description=(
            "SmartPosture AI - "
            "Önden ve yandan veri toplama"
        )
    )

    parser.add_argument(
        "--camera",
        default="0",
        help="Webcam 0/1 veya telefon IP kamera URL'si"
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=0.35,
        help="Örnek kaydetme aralığı (saniye)"
    )

    parser.add_argument(
        "--view",
        choices=["front", "side"],
        default="front",
        help="Başlangıç kamera açısı"
    )

    args = parser.parse_args()

    if args.interval <= 0:

        raise ValueError(
            "Kayıt aralığı sıfırdan büyük olmalı."
        )

    cap = open_camera(args.camera)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "Kamera açılamadı. Kamera numarasını veya URL'yi kontrol et."
        )

    output = get_csv_path()

    write_header = validate_csv(output)

    base_session_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    camera_view = args.view

    session_id = create_session_id(
        base_session_id,
        camera_view
    )

    current_label = None

    last_save = 0.0

    total_count = 0

    counts = defaultdict(int)

    landmarker = None

    start = time.monotonic()

    print("\nSMARTPOSTURE AI - VERI TOPLAMA")
    print("----------------------------------------")
    print("1 : Dik oturma")
    print("2 : Öne eğilme")
    print("3 : Kambur")
    print("4 : Ayakta")
    print("F : Önden kamera")
    print("S : Yandan kamera")
    print("Q : Çıkış")
    print("----------------------------------------")
    print(f"Başlangıç açısı: {VIEW_NAMES[camera_view]}")
    print(f"Oturum: {session_id}")
    print(f"CSV: {output}")
    print("\nHer açı için dört sınıfı da kaydet.")
    print("Kamera konumunu değiştirdikten sonra F veya S tuşuna bas.\n")

    try:

        landmarker = create_landmarker()

        with output.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if write_header:

                writer.writerow(CSV_HEADER)
                file.flush()

            while True:

                success, frame = cap.read()

                if not success:

                    print(
                        "Kameradan görüntü alınamadı."
                    )

                    break

                now = time.monotonic()

                timestamp_ms = int(
                    (now - start) * 1000
                )

                result = detect_pose(
                    landmarker,
                    frame,
                    timestamp_ms
                )

                pose_detected = False

                if (
                    result.pose_landmarks
                    and result.pose_world_landmarks
                ):

                    pose_detected = True

                    frame = draw_pose(
                        frame,
                        result.pose_landmarks[0]
                    )

                    if (
                        current_label is not None
                        and now - last_save >= args.interval
                    ):

                        features = extract_features(
                            result.pose_world_landmarks[0]
                        )

                        if features is not None:

                            if len(features) != FEATURE_COUNT:

                                raise ValueError(
                                    "Özellik sayısı uyuşmuyor. "
                                    f"Beklenen: {FEATURE_COUNT}, "
                                    f"Gelen: {len(features)}"
                                )

                            captured_at = datetime.now().isoformat(
                                timespec="seconds"
                            )

                            writer.writerow(
                                features.tolist()
                                + [
                                    current_label,
                                    session_id,
                                    captured_at
                                ]
                            )

                            file.flush()

                            last_save = now

                            total_count += 1
                            counts[current_label] += 1

                frame = draw_information_panel(
                    frame,
                    current_label,
                    camera_view,
                    counts,
                    total_count,
                    session_id,
                    pose_detected
                )

                cv2.imshow(
                    "SmartPosture AI - Veri Toplama",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

                elif key in LABEL_KEYS:

                    current_label = LABEL_KEYS[key]

                    # Yeni sınıfa geçince ilk örnek bekletilmez.
                    last_save = 0.0

                    print(
                        f"Aktif sinif: {current_label}"
                    )

                elif key in (ord("f"), ord("F")):

                    camera_view = "front"

                    session_id = create_session_id(
                        base_session_id,
                        camera_view
                    )

                    current_label = None
                    last_save = 0.0

                    print(
                        "\nKamera açısı: ONDEN"
                    )

                    print(
                        "Kamerayı önden konumlandır. "
                        "Ardından sınıf tuşlarından birine bas."
                    )

                elif key in (ord("s"), ord("S")):

                    camera_view = "side"

                    session_id = create_session_id(
                        base_session_id,
                        camera_view
                    )

                    current_label = None
                    last_save = 0.0

                    print(
                        "\nKamera açısı: YANDAN"
                    )

                    print(
                        "Kamerayı yan profile konumlandır. "
                        "Ardından sınıf tuşlarından birine bas."
                    )

    finally:

        cap.release()

        if landmarker is not None:
            landmarker.close()

        cv2.destroyAllWindows()

    print("\nVERI TOPLAMA TAMAMLANDI")
    print("----------------------------------------")

    print(f"Toplam yeni örnek: {total_count}")

    for label in LABEL_NAMES:

        print(
            f"{LABEL_NAMES[label]}: {counts[label]}"
        )

    print(f"\nDosya: {output}")


if __name__ == "__main__":
    main()
