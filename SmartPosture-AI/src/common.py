from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

LABELS = {
    "1": "dik_oturma",
    "2": "one_egilme",
    "3": "kambur",
    "4": "ayakta",
}


def ensure_pose_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print("MediaPipe Pose modeli indiriliyor...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Model kaydedildi: {MODEL_PATH}")
    return MODEL_PATH
