import numpy as np

# Landmark indexleri: omuz 11/12, kulak 7/8, kalça 23/24, diz 25/26, ayak bileği 27/28.
# Dünya koordinatları kullanılır; koordinatlar kalça merkezine göre merkezlenir ve
# omuz genişliğine bölünerek kişiden/kameradan kaynaklanan ölçek farkı azaltılır.

def _angle(a, b, c):
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def extract_features(world_landmarks):
    if world_landmarks is None or len(world_landmarks) < 33:
        return None
    p = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks], dtype=np.float32)
    vis = np.array([getattr(lm, "visibility", 1.0) for lm in world_landmarks], dtype=np.float32)

    hip_mid = (p[23] + p[24]) / 2.0
    shoulder_mid = (p[11] + p[12]) / 2.0
    shoulder_width = np.linalg.norm(p[11] - p[12])
    if shoulder_width < 1e-5:
        shoulder_width = 1.0
    p = (p - hip_mid) / shoulder_width

    # Sağ/sol gövde ve bacak açıları. Üç boyutlu dünya koordinatları kullanılır.
    angles = [
        _angle(p[7], p[11], p[23]),    # sol boyun-omuz-kalça
        _angle(p[8], p[12], p[24]),    # sağ boyun-omuz-kalça
        _angle(p[11], p[23], p[25]),   # sol omuz-kalça-diz
        _angle(p[12], p[24], p[26]),   # sağ omuz-kalça-diz
        _angle(p[23], p[25], p[27]),   # sol kalça-diz-ayak bileği
        _angle(p[24], p[26], p[28]),   # sağ kalça-diz-ayak bileği
    ]
    # 33x3 koordinat + 6 açı + 33 görünürlük = 138 özellik.
    return np.concatenate([p.flatten(), np.array(angles, dtype=np.float32), vis]).astype(np.float32)
