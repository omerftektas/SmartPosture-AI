
import cv2

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QMessageBox,
)

from src.gui.camera_worker import CameraWorker


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("SmartPosture AI")
        self.resize(1250, 820)

        self.worker = None

        self.init_ui()

    def init_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        # -------------------------------------------------
        # BAŞLIK
        # -------------------------------------------------

        title = QLabel("SMARTPOSTURE AI")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            "font-size: 26px; font-weight: bold; color: #38bdf8;"
        )

        subtitle = QLabel(
            "AI Powered Real-Time Posture Analysis"
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        # -------------------------------------------------
        # ANA İÇERİK
        # -------------------------------------------------

        content = QHBoxLayout()

        # -------------------------------------------------
        # SOL TARAF: KAMERA
        # -------------------------------------------------

        camera_group = QGroupBox("Canli Kamera")
        camera_layout = QVBoxLayout(camera_group)

        self.camera_label = QLabel("Kamera baslatilmadi")
        self.camera_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.camera_label.setMinimumSize(700, 450)

        self.camera_label.setStyleSheet("""
            background: #111827;
            color: white;
            border-radius: 8px;
        """)

        camera_layout.addWidget(self.camera_label)

        # Kontroller
        controls = QHBoxLayout()

        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "best",
            "knn",
            "svm",
            "mlp"
        ])

        self.start_button = QPushButton("Analizi Baslat")
        self.stop_button = QPushButton("Durdur")

        self.stop_button.setEnabled(False)

        controls.addWidget(QLabel("Model:"))
        controls.addWidget(self.model_combo)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)

        camera_layout.addLayout(controls)

        content.addWidget(camera_group, 3)

        # -------------------------------------------------
        # SAĞ TARAF: ANALİZ
        # -------------------------------------------------

        analysis_group = QGroupBox("Canli Analiz")
        analysis_layout = QVBoxLayout(analysis_group)

        # Duruş bilgileri
        self.posture_label = QLabel(
            "Duruş: Bekleniyor"
        )

        self.confidence_label = QLabel(
            "Olasilik: --"
        )

        self.fps_label = QLabel(
            "FPS: --"
        )

        self.model_label = QLabel(
            "Model: --"
        )

        # Açı ölçümleri
        self.torso_label = QLabel(
            "Dikeyden govde sapmasi: --"
        )

        self.shoulder_label = QLabel(
            "Omuz egimi: --"
        )

        self.hip_label = QLabel(
            "Kalca egimi: --"
        )

        self.neck_label = QLabel(
            "Boyun-govde acisi: --"
        )

        # Süre
        self.duration_label = QLabel(
            "Durus suresi: 0.0 sn"
        )

        # Uyarı
        self.warning_label = QLabel(
            "Uyari: Yok"
        )

        self.warning_label.setStyleSheet("""
            font-weight: bold;
            color: #22c55e;
        """)

        # Analiz bileşenlerini ekle
        widgets = [
            self.posture_label,
            self.confidence_label,
            self.fps_label,
            self.model_label,
            self.torso_label,
            self.shoulder_label,
            self.hip_label,
            self.neck_label,
            self.duration_label,
            self.warning_label,
        ]

        for widget in widgets:
            widget.setStyleSheet(
                "font-size: 14px; padding: 7px;"
            )
            analysis_layout.addWidget(widget)

        analysis_layout.addStretch()

        content.addWidget(analysis_group, 1)

        main_layout.addLayout(content)

        # -------------------------------------------------
        # ALT DURUM ÇUBUĞU
        # -------------------------------------------------

        self.status_label = QLabel(
            "Sistem hazir."
        )

        main_layout.addWidget(self.status_label)

        # -------------------------------------------------
        # BUTON BAĞLANTILARI
        # -------------------------------------------------

        self.start_button.clicked.connect(
            self.start_analysis
        )

        self.stop_button.clicked.connect(
            self.stop_analysis
        )

        # -------------------------------------------------
        # TASARIM
        # -------------------------------------------------

        self.setStyleSheet("""
            QMainWindow {
                background-color: #0f172a;
                color: white;
            }

            QWidget {
                color: white;
            }

            QGroupBox {
                border: 1px solid #334155;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px;
                font-weight: bold;
            }

            QPushButton {
                background-color: #2563eb;
                padding: 10px;
                border-radius: 6px;
            }

            QPushButton:hover {
                background-color: #1d4ed8;
            }

            QPushButton:disabled {
                background-color: #475569;
            }

            QComboBox {
                background-color: #1e293b;
                padding: 7px;
            }
        """)

    # -----------------------------------------------------
    # ANALİZİ BAŞLAT
    # -----------------------------------------------------

    def start_analysis(self):

        if (
            self.worker is not None
            and self.worker.isRunning()
        ):
            return

        model_name = self.model_combo.currentText()

        self.worker = CameraWorker(
            camera_source=0,
            model_name=model_name
        )

        self.worker.frame_ready.connect(
            self.update_frame
        )

        self.worker.analysis_ready.connect(
            self.update_analysis
        )

        self.worker.error_occurred.connect(
            self.show_error
        )

        self.worker.camera_started.connect(
            self.on_camera_started
        )

        self.worker.camera_stopped.connect(
            self.on_camera_stopped
        )

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        self.status_label.setText(
            "Kamera baslatiliyor..."
        )

        self.worker.start()

    # -----------------------------------------------------
    # ANALİZİ DURDUR
    # -----------------------------------------------------

    def stop_analysis(self):

        if self.worker is not None:
            self.worker.stop()

    # -----------------------------------------------------
    # KAMERA GÖRÜNTÜSÜ
    # -----------------------------------------------------

    def update_frame(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        height, width, channels = rgb.shape

        bytes_per_line = channels * width

        image = QImage(
            rgb.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(image)

        self.camera_label.setPixmap(
            pixmap.scaled(
                self.camera_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

    # -----------------------------------------------------
    # CANLI ANALİZ SONUÇLARI
    # -----------------------------------------------------

    def update_analysis(self, data):

        posture_names = {
            "dik_oturma": "Dik Oturma",
            "one_egilme": "Öne Eğilme",
            "kambur": "Kambur",
            "ayakta": "Ayakta"
        }

        # Duruş
        posture = data.get("posture")

        self.posture_label.setText(
            "Durus: " + posture_names.get(
                posture,
                "Vucut Bekleniyor"
            )
        )

        # Model olasılığı
        confidence = data.get(
            "confidence",
            0
        )

        self.confidence_label.setText(
            f"Olasilik: {confidence:.1%}"
        )

        # FPS
        fps = data.get("fps", 0)

        self.fps_label.setText(
            f"FPS: {fps:.1f}"
        )

        # Model
        model = data.get("model", "--")

        self.model_label.setText(
            f"Model: {model.upper()}"
        )

        # -------------------------------------------------
        # AÇI ÖLÇÜMLERİ
        # -------------------------------------------------

        angles = data.get("angles")

        if angles:

            self.torso_label.setText(
                "Dikeyden govde sapmasi: "
                + self.format_angle(
                    angles.get("torso_angle")
                )
            )

            self.shoulder_label.setText(
                "Omuz egimi: "
                + self.format_angle(
                    angles.get("shoulder_tilt")
                )
            )

            self.hip_label.setText(
                "Kalca egimi: "
                + self.format_angle(
                    angles.get("hip_tilt")
                )
            )

            self.neck_label.setText(
                "Boyun-govde acisi: "
                + self.format_angle(
                    angles.get("neck_angle")
                )
            )

        else:

            self.torso_label.setText(
                "Dikeyden govde sapmasi: --"
            )

            self.shoulder_label.setText(
                "Omuz egimi: --"
            )

            self.hip_label.setText(
                "Kalca egimi: --"
            )

            self.neck_label.setText(
                "Boyun-govde acisi: --"
            )

        # -------------------------------------------------
        # DURUŞ SÜRESİ
        # -------------------------------------------------

        timer = data.get("timer") or {}

        duration = timer.get(
            "duration",
            0
        )

        self.duration_label.setText(
            f"Durus suresi: {duration:.1f} sn"
        )

        # -------------------------------------------------
        # UYARI
        # -------------------------------------------------

        warning = data.get("warning")

        if warning:

            self.warning_label.setText(
                warning["title"]
                + ": "
                + warning["message"]
            )

            self.warning_label.setStyleSheet("""
                font-weight: bold;
                color: #ef4444;
                padding: 7px;
            """)

        elif timer.get("warning"):

            self.warning_label.setText(
                "Uyari: Durusunu kontrol et!"
            )

            self.warning_label.setStyleSheet("""
                font-weight: bold;
                color: #f59e0b;
                padding: 7px;
            """)

        else:

            self.warning_label.setText(
                "Uyari: Yok"
            )

            self.warning_label.setStyleSheet("""
                font-weight: bold;
                color: #22c55e;
                padding: 7px;
            """)

    # -----------------------------------------------------
    # AÇI FORMATLAMA
    # -----------------------------------------------------

    @staticmethod
    def format_angle(value):

        if value is None:
            return "--"

        return f"{value:.1f}°"

    # -----------------------------------------------------
    # KAMERA DURUMU
    # -----------------------------------------------------

    def on_camera_started(self):

        self.status_label.setText(
            "Kamera aktif - Analiz devam ediyor."
        )

    def on_camera_stopped(self):

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

        self.status_label.setText(
            "Analiz durduruldu."
        )

    # -----------------------------------------------------
    # HATA YÖNETİMİ
    # -----------------------------------------------------

    def show_error(self, message):

        self.status_label.setText(
            "Hata: " + message
        )

        QMessageBox.warning(
            self,
            "SmartPosture AI",
            message
        )

    # -----------------------------------------------------
    # UYGULAMA KAPATMA
    # -----------------------------------------------------

    def closeEvent(self, event):

        if (
            self.worker is not None
            and self.worker.isRunning()
        ):
            self.worker.stop()

        event.accept()
