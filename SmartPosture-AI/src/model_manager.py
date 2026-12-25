
from pathlib import Path
import json
import joblib
import numpy as np


class ModelManager:
    def __init__(self, models_dir=None):
        project_root = Path(__file__).resolve().parent.parent

        self.models_dir = (
            Path(models_dir) if models_dir
            else project_root / "models"
        )

        self.metadata_path = self.models_dir / "metadata.json"

        self.model_files = {
            "best": "best_posture_model.joblib",
            "knn": "knn_model.joblib",
            "svm": "svm_model.joblib",
            "mlp": "mlp_model.joblib",
        }

        self.metadata = self._load_metadata()
        self.model = None
        self.current_model_name = None

        self.feature_count = self.metadata.get("feature_count")
        self.class_names = self.metadata.get("classes", [])

    def _load_metadata(self):
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata bulunamadi: {self.metadata_path}"
            )

        with open(self.metadata_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def load_model(self, model_name="best"):
        model_name = model_name.lower()

        if model_name not in self.model_files:
            raise ValueError(
                f"Gecersiz model: {model_name}. "
                f"Secenekler: {list(self.model_files)}"
            )

        model_path = self.models_dir / self.model_files[model_name]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model dosyasi bulunamadi: {model_path}"
            )

        self.model = joblib.load(model_path)
        self.current_model_name = model_name

        expected_features = getattr(
            self.model, "n_features_in_", None
        )

        if (
            expected_features is not None
            and self.feature_count is not None
            and expected_features != self.feature_count
        ):
            self.model = None
            self.current_model_name = None

            raise ValueError(
                f"Model ozellik sayisi uyusmuyor! "
                f"Model: {expected_features}, "
                f"Metadata: {self.feature_count}"
            )

        return self.model

    def predict(self, features):
        if self.model is None:
            raise RuntimeError("Once bir model yuklemelisin.")

        features = np.asarray(features, dtype=float)

        if features.ndim == 1:
            features = features.reshape(1, -1)

        if features.ndim != 2:
            raise ValueError("Ozellik verisi 2 boyutlu olmali.")

        if (
            self.feature_count is not None
            and features.shape[1] != self.feature_count
        ):
            raise ValueError(
                f"Beklenen ozellik: {self.feature_count}, "
                f"Gelen: {features.shape[1]}"
            )

        prediction = self.model.predict(features)[0]

        probabilities = None

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)[0]

        return {
            "prediction": str(prediction),
            "probabilities": (
                probabilities.tolist()
                if probabilities is not None else None
            ),
            "classes": (
                [str(c) for c in self.model.classes_]
                if hasattr(self.model, "classes_") else []
            ),
            "model_name": self.current_model_name,
        }

    def get_available_models(self):
        return {
            name: (self.models_dir / filename).exists()
            for name, filename in self.model_files.items()
        }
