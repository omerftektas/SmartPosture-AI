
import time
from collections import defaultdict


class PostureTimer:

    def __init__(self, warning_seconds=5.0):
        self.warning_seconds = warning_seconds

        self.current_posture = None
        self.posture_start_time = None

        self.last_update_time = None
        self.posture_durations = defaultdict(float)

        self.warning_triggered = False

    def update(self, posture, timestamp=None):
        """
        Yeni duruş tahminini işler.

        posture: dik_oturma, kambur, one_egilme, ayakta
        timestamp: test için isteğe bağlı zaman damgası
        """

        now = time.monotonic() if timestamp is None else timestamp

        if self.last_update_time is None:
            self.last_update_time = now

        elapsed = max(0.0, now - self.last_update_time)
        self.last_update_time = now

        # Algılama kaybolduğunda yanlış süre sayma.
        if posture is None:
            self.current_posture = None
            self.posture_start_time = None
            self.warning_triggered = False

            return self._result(None, 0.0, False)

        # Yeni duruş başladı.
        if posture != self.current_posture:
            self.current_posture = posture
            self.posture_start_time = now
            self.warning_triggered = False

        # Toplam duruş süresi.
        self.posture_durations[posture] += elapsed

        duration = max(0.0, now - self.posture_start_time)

        warning = (
            posture in ("kambur", "one_egilme")
            and duration >= self.warning_seconds
        )

        # Uyarı yalnızca bir defa tetiklenir.
        if warning and not self.warning_triggered:
            self.warning_triggered = True
            triggered_now = True
        else:
            triggered_now = False

        return self._result(posture, duration, triggered_now)

    def _result(self, posture, duration, triggered):
        return {
            "posture": posture,
            "duration": duration,
            "warning": self.warning_triggered,
            "warning_triggered_now": triggered,
            "durations": dict(self.posture_durations),
        }

    def reset(self):
        self.current_posture = None
        self.posture_start_time = None
        self.last_update_time = None
        self.posture_durations.clear()
        self.warning_triggered = False
