# SmartPosture AI — Akıllı Duruş Analiz ve Sınıflandırma Sistemi

MediaPipe Pose Landmarker ile vücut noktalarını çıkaran, özel toplanan duruş verileri üzerinde makine öğrenmesi modelleri eğiten ve kamera görüntüsünden gerçek zamanlı duruş sınıflandırması yapan Python projesi.

## Özellikler

- MediaPipe Pose Landmarker ile 33 vücut landmark'ının algılanması
- KNN, RBF-SVM ve MLP sınıflandırma modelleri
- K-Means denetimsiz kümeleme deneyi
- PyQt6 masaüstü arayüzü
- Webcam ve telefon IP kamera akışı desteği
- Duruş açıları, duruş süresi ve uyarı analizi
- Model karşılaştırma ve karmaşıklık matrisi raporları

## Teknolojiler

Python, MediaPipe, OpenCV, NumPy, Pandas, scikit-learn, Joblib, Matplotlib ve PyQt6.

## Kurulum (Windows PowerShell)

Python 3.11 veya 3.12 önerilir.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

MediaPipe Pose Landmarker dosyası ilk çalıştırmada otomatik olarak `models/` klasörüne indirilir. Bunun için internet bağlantısı gerekir.

## 1. Veri toplama

```powershell
python -m src.collect_data --camera 0
```

Kısayollar:

| Tuş | Sınıf |
|---|---|
| `1` | Dik oturma |
| `2` | Öne eğilme |
| `3` | Kambur oturma |
| `4` | Ayakta durma |
| `q` | Çıkış |

Telefon kamerası kullanmak için `0` yerine kamera uygulamanızın video akış URL'sini yazın:

```powershell
python -m src.collect_data --camera "http://TELEFON_IP:8080/video"
```

Telefon ve bilgisayarın aynı Wi-Fi ağına bağlı olması gerekir. URL, kullandığınız kamera uygulamasına göre değişebilir.

## 2. Modelleri eğitme

Veri topladıktan sonra:

```powershell
python -m src.train
```

Eğitim sonucunda sınıflandırma modelleri ve raporlar `models/` ve `reports/` klasörlerine kaydedilir. Bu üretilen dosyalar `.gitignore` kapsamındadır; GitHub'a yüklenmez.

## 3. Masaüstü arayüzünü çalıştırma

En az bir kez model eğitimi tamamlandıktan sonra:

```powershell
python -m src.main
```

## 4. Komut satırından gerçek zamanlı analiz

```powershell
python -m src.realtime --camera 0
```

Telefon IP kamera akışı için:

```powershell
python -m src.realtime --camera "http://TELEFON_IP:8080/video"
```

## Proje yapısı

```text
SmartPosture-AI/
├── data/
│   ├── raw/                 # Yerel olarak toplanan veri setleri
│   └── processed/
├── models/                  # Eğitim çıktıları ve MediaPipe modeli
├── reports/                 # Eğitim raporları
├── src/
│   ├── analytics/            # Duruş açısı ve uyarı analizleri
│   ├── gui/                  # PyQt6 arayüzü ve kamera işçisi
│   ├── collect_data.py       # Veri toplama
│   ├── train.py              # Model eğitimi
│   ├── realtime.py           # Gerçek zamanlı analiz
│   └── main.py               # Masaüstü uygulaması
├── .gitignore
└── requirements.txt
```

## Veri ve model dosyaları hakkında

Toplanan CSV veri setleri, eğitilmiş `.joblib` modelleri ve MediaPipe `.task` dosyası depoya eklenmez. Veri setleri kişiye ait duruş/hareket bilgileri içerebileceğinden yerel tutulur; model dosyaları ve raporlar ise eğitim sırasında yeniden üretilebilir. Uygulamayı kullanmadan önce kendi verinizi toplamanız ve modelleri eğitmeniz gerekir.

## Not

Bu proje eğitim ve demonstrasyon amaçlıdır. Tıbbi teşhis veya profesyonel ergonomi değerlendirmesi yapmaz.
