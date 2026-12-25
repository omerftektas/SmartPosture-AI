
import numpy as np


class PostureAngles:

    def __init__(self, visibility_threshold=0.5):
        self.visibility_threshold = visibility_threshold

    @staticmethod
    def _angle(a, b, c):
        """B noktasındaki üç boyutlu açıyı hesaplar."""

        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        c = np.asarray(c, dtype=float)

        ba = a - b
        bc = c - b

        denominator = (
            np.linalg.norm(ba) * np.linalg.norm(bc)
        )

        if denominator < 1e-8:
            return None

        cosine = np.clip(
            np.dot(ba, bc) / denominator,
            -1.0,
            1.0
        )

        return float(
            np.degrees(np.arccos(cosine))
        )

    @staticmethod
    def _tilt_from_vertical(vector):
        """
        Dikey eksenden sapma açısı.
        0 derece = dikey.
        """

        vector = np.asarray(vector, dtype=float)

        horizontal = np.sqrt(
            vector[0] ** 2 + vector[2] ** 2
        )

        vertical = abs(vector[1])

        if horizontal < 1e-8 and vertical < 1e-8:
            return None

        return float(
            np.degrees(
                np.arctan2(horizontal, vertical)
            )
        )

    @staticmethod
    def _line_tilt(a, b):
        """
        İki nokta arasındaki doğrunun yatay düzlemden
        sapmasını hesaplar.

        0 derece = aynı seviyede.
        """

        vector = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)

        horizontal = np.sqrt(
            vector[0] ** 2 + vector[2] ** 2
        )

        if horizontal < 1e-8:
            return None

        return float(
            np.degrees(
                np.arctan2(
                    abs(vector[1]),
                    horizontal
                )
            )
        )

    def _visible(self, landmarks, indexes):
        """İstenen landmark noktalarının görünürlüğünü kontrol eder."""

        for index in indexes:

            visibility = getattr(
                landmarks[index],
                "visibility",
                1.0
            )

            if visibility < self.visibility_threshold:
                return False

        return True

    @staticmethod
    def _point(landmarks, index):
        """Landmark noktasını NumPy koordinatına dönüştürür."""

        landmark = landmarks[index]

        return np.array(
            [
                landmark.x,
                landmark.y,
                landmark.z
            ],
            dtype=float
        )

    def calculate(self, world_landmarks):

        if world_landmarks is None or len(world_landmarks) < 33:
            return None

        # Başlangıçta bütün ölçümler boş.
        results = {
            "torso_angle": None,
            "shoulder_tilt": None,
            "hip_tilt": None,
            "neck_angle": None
        }

        # ---------------------------------------------
        # 1. OMUZ EĞİMİ
        # ---------------------------------------------

        if self._visible(world_landmarks, [11, 12]):

            left_shoulder = self._point(
                world_landmarks, 11
            )

            right_shoulder = self._point(
                world_landmarks, 12
            )

            results["shoulder_tilt"] = self._line_tilt(
                left_shoulder,
                right_shoulder
            )

        # ---------------------------------------------
        # 2. KALÇA EĞİMİ
        # ---------------------------------------------

        if self._visible(world_landmarks, [23, 24]):

            left_hip = self._point(
                world_landmarks, 23
            )

            right_hip = self._point(
                world_landmarks, 24
            )

            results["hip_tilt"] = self._line_tilt(
                left_hip,
                right_hip
            )

        # ---------------------------------------------
        # 3. GÖVDE DİKEYDEN SAPMA
        # ---------------------------------------------

        if self._visible(
            world_landmarks,
            [11, 12, 23, 24]
        ):

            left_shoulder = self._point(
                world_landmarks, 11
            )

            right_shoulder = self._point(
                world_landmarks, 12
            )

            left_hip = self._point(
                world_landmarks, 23
            )

            right_hip = self._point(
                world_landmarks, 24
            )

            shoulder_mid = (
                left_shoulder + right_shoulder
            ) / 2.0

            hip_mid = (
                left_hip + right_hip
            ) / 2.0

            torso_vector = shoulder_mid - hip_mid

            results["torso_angle"] = (
                self._tilt_from_vertical(
                    torso_vector
                )
            )

        # ---------------------------------------------
        # 4. BOYUN-GÖVDE AÇISI
        # ---------------------------------------------

        neck_angles = []

        # Sol taraf
        if self._visible(
            world_landmarks,
            [7, 11, 23]
        ):

            left_ear = self._point(
                world_landmarks, 7
            )

            left_shoulder = self._point(
                world_landmarks, 11
            )

            left_hip = self._point(
                world_landmarks, 23
            )

            angle = self._angle(
                left_ear,
                left_shoulder,
                left_hip
            )

            if angle is not None:
                neck_angles.append(angle)

        # Sağ taraf
        if self._visible(
            world_landmarks,
            [8, 12, 24]
        ):

            right_ear = self._point(
                world_landmarks, 8
            )

            right_shoulder = self._point(
                world_landmarks, 12
            )

            right_hip = self._point(
                world_landmarks, 24
            )

            angle = self._angle(
                right_ear,
                right_shoulder,
                right_hip
            )

            if angle is not None:
                neck_angles.append(angle)

        if neck_angles:
            results["neck_angle"] = float(
                np.mean(neck_angles)
            )

        return results
