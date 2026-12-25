
class PostureAlert:

    MESSAGES = {
        "kambur": "Dik oturmaya dikkat et. Sırt pozisyonunu kontrol et.",
        "one_egilme": "Öne eğilme tespit edildi. Oturma pozisyonunu düzelt.",
    }

    def get_message(self, posture):
        return self.MESSAGES.get(
            posture,
            "Duruşunu kontrol et."
        )

    def process(self, timer_result):
        if not timer_result:
            return None

        if not timer_result.get("warning_triggered_now", False):
            return None

        posture = timer_result.get("posture")

        return {
            "title": "Duruş Hatırlatması",
            "message": self.get_message(posture),
            "posture": posture,
            "duration": timer_result.get("duration", 0)
        }
