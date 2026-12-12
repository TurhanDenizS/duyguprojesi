# Duygu Tespiti (Gerçek Zamanlı Yüz Duygu Sınıflandırma)

Kamera görüntüsünden yüzleri algılayan ve eğitilmiş derin öğrenme modeliyle yüz ifadelerini gerçek zamanlı olarak sınıflandıran Python + OpenCV + TensorFlow/Keras uygulaması.

## Özellikler

- **Gerçek Zamanlı Yüz Algılama ve Duygu Tahmini:** OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) ile yüzleri bulur ve `48x48` gri tonlamalı kırpılmış görüntüleri model ile sınıflandırır.
- **Çoklu Yüz Desteği ve Olasılık Yumuşatma:** Birden fazla yüz tespit edildiğinde yüz merkezlerine göre eşleştirme yaparak olasılıkları yumuşatır ve etiket geçişlerini daha kararlı hale getirir.
- **Türkçe Etiket ve Renk Kodlama:** Algılanan duyguları Türkçe etiket ve yüzdelik güven değeriyle ekranda gösterir (`Kizgin`, `Igrenme`, `Korku`, `Mutlu`, `Notr`, `Uzgun`, `Saskin`).
- **Esnek Kamera ve Pencere Kontrolü:** Otomatik kamera seçimi, çözünürlük ayarı, ayna modu, tam ekran geçişi ve canlı FPS göstergesi sunar.

## Proje Yapısı

```text
duygu_projesi/
├── kamera.py            # Ana uygulama ve görüntü işleme/tahmin döngüsü
├── duygu_modeli.keras   # Eğitilmiş Keras duygu sınıflandırma modeli
├── siniflar.json        # Model sınıf isimleri listesi (isteğe bağlı)
├── venv/                # Sanal Python ortamı
└── README.md            # Proje dokümantasyonu
Kurulum 

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install tensorflow opencv-python numpy

Kullanım

python kamera.py

Yazar 

Deniz Solaker