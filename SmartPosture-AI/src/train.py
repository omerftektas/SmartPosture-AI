
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    adjusted_rand_score,
    silhouette_score
)

from .common import ROOT


DATA = ROOT / "data" / "raw" / "posture_samples.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def main():

    # 1. Veri setini yükle
    if not DATA.exists():
        raise FileNotFoundError("Veri seti bulunamadı!")

    df = pd.read_csv(DATA)

    feature_cols = [c for c in df.columns if c.startswith("f")]

    if not feature_cols:
        raise ValueError("Özellik sütunları bulunamadı!")

    df = df.dropna(subset=feature_cols + ["label"])

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()

    print("\nVERI SETI")
    print("Toplam örnek:", len(df))
    print("\nSınıf dağılımı:")
    print(df["label"].value_counts())

    if len(np.unique(y)) < 2:
        raise ValueError("En az iki sınıf gerekli!")

    # 2. Eğitim ve test ayrımı
    # Bu deneyde sınıfların dağılımını koruyoruz.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nEğitim örneği:", len(X_train))
    print("Test örneği:", len(X_test))

    print("\nEğitim sınıfları:")
    print(pd.Series(y_train).value_counts())

    print("\nTest sınıfları:")
    print(pd.Series(y_test).value_counts())

    # 3. Modeller
    candidates = {

        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance"
        ),

        "SVM": SVC(
            kernel="rbf",
            C=3.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.001,
            max_iter=700,
            early_stopping=True,
            random_state=42
        )
    }

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    results = []

    best_name = None
    best_model = None
    best_f1 = -1

    # 4. Eğitim ve değerlendirme
    for name, estimator in candidates.items():

        print(f"\n{'=' * 40}")
        print(f"{name} EĞİTİLİYOR")
        print(f"{'=' * 40}")

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator)
        ])

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            model.fit(X_train, y_train)

        # Her eğitilmiş modeli ayrı kaydet; PyQt arayüzü bunlar arasında seçim yapacak.
        joblib.dump(
            model,
            MODELS / f"{name.lower()}_model.joblib"
        )

        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_test,
                pred,
                average="weighted",
                zero_division=0
            )
        )

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                pred,
                zero_division=0
            )
        )

        print("Accuracy:", round(acc, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))

        results.append({
            "model": name,
            "accuracy": acc,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1
        })

        # Her model için Confusion Matrix
        cm = confusion_matrix(
            y_test,
            pred,
            labels=model.classes_
        )

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=model.classes_
        )

        disp.plot(xticks_rotation=30)

        plt.title(f"{name} - Confusion Matrix")
        plt.tight_layout()

        plt.savefig(
            REPORTS / f"confusion_matrix_{name.lower()}.png",
            dpi=160
        )

        plt.close()

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = model

    # 5. Sonuçları kaydet
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS / "model_comparison.csv",
        index=False
    )

    joblib.dump(
        best_model,
        MODELS / "best_posture_model.joblib"
    )

    with (MODELS / "metadata.json").open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "model_name": best_name,
                "labels": sorted(np.unique(y).tolist()),
                "feature_count": len(feature_cols),
                "available_models": ["knn", "svm", "mlp"],
                "sample_count": len(df),
                "test_size": 0.20,
                "random_state": 42
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    # 6. Denetimsiz öğrenme: K-Means
    print("\nK-MEANS EĞİTİMİ")

    # Kümeleme ölçekleyicisini sadece X üzerinden öğren.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=len(np.unique(y)),
        n_init=10,
        random_state=42
    )

    clusters = kmeans.fit_predict(X_scaled)

    ari = adjusted_rand_score(y, clusters)

    sil = silhouette_score(
        X_scaled,
        clusters
    ) if len(np.unique(clusters)) > 1 else float("nan")

    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans
        },
        MODELS / "kmeans_unsupervised.joblib"
    )

    # 7. Eğitim özetini kaydet
    summary = {
        "best_model": best_name,
        "best_weighted_f1": float(best_f1),
        "kmeans_adjusted_rand_index": float(ari),
        "kmeans_silhouette": float(sil),
        "sample_count": int(len(df)),
        "class_counts": {
            str(k): int(v)
            for k, v in df["label"].value_counts().items()
        }
    }

    with (REPORTS / "training_summary.json").open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2
        )

    # 8. Sonuçları göster
    print("\n" + "=" * 50)
    print("MODEL KARŞILAŞTIRMASI")
    print("=" * 50)

    print(
        results_df.to_string(index=False)
    )

    print("\nK-Means ARI:", round(ari, 4))
    print("K-Means Silhouette:", round(sil, 4))

    print("\nEn iyi model:", best_name)

    print("\nDosyalar kaydedildi:")
    print("models/")
    print("reports/")


if __name__ == "__main__":
    main()
