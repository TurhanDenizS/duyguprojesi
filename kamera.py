import json
import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ---------------- AYARLAR ----------------
MODEL_YOLU = "duygu_modeli.keras"
SINIF_YOLU = "siniflar.json"
PENCERE = "Duygu Tespiti"

BASLANGIC_BOYUT: Tuple[int, int] = (960, 540)

# FPS: 1080p yerine 720p'den baslanir (cogu webcam 1080p'de yavaslar)
COZUNURLUKLER: List[Tuple[int, int]] = [
    (1280, 720),
    (640, 480),
]
HEDEF_FPS = 30

# --- Yuz tespiti (hiz) ---
DETEKSIYON_GENISLIGI = 320   # tespit bu genislikte yapilir (kucuk = hizli)
EN_FAZLA_YUZ = 3             # bir karede islenecek en fazla yuz
TESPIT_ARALIGI = 3           # her N karede bir tespit + tahmin (1 = her kare)

# --- Dogruluk ---
TTA_KULLAN = True            # yuzun aynali halini de tahmin edip ortalama alir
YUZ_PAYI = 0.05              # yuz kutusuna eklenen kenar payi (0 = kapali)
ISIK_DUZELT = False          # True: yuz kesitine CLAHE uygular (model buna gore egitildiyse)
MIN_GUVEN = 0.30             # bunun altinda "Belirsiz" yazar (0 = kapali)
YUMUSATMA = 0.6              # 0-1 arasi, buyudukce etiket daha stabil olur
YUZ_ESLESME_MESAFESI = 90.0
AYNA_MODU = True

VARSAYILAN_SINIFLAR = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

TURKCE = {
    "angry": "Kizgin",
    "disgust": "Igrenme",
    "fear": "Korku",
    "happy": "Mutlu",
    "neutral": "Notr",
    "sad": "Uzgun",
    "surprise": "Saskin",
}

RENKLER = {
    "angry": (0, 0, 255),
    "disgust": (0, 128, 0),
    "fear": (128, 0, 128),
    "happy": (0, 200, 0),
    "neutral": (200, 200, 200),
    "sad": (255, 100, 0),
    "surprise": (0, 200, 255),
}

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# ---------------- MODEL VE SINIFLAR ----------------
def siniflari_yukle(yol: str = SINIF_YOLU) -> List[str]:
    if os.path.exists(yol):
        try:
            with open(yol, "r", encoding="utf-8") as dosya:
                veri = json.load(dosya)
                if isinstance(veri, list) and veri:
                    return veri
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Uyari: '{yol}' okunamadi ({exc}). Varsayilan siniflar kullanilacak.")
    return VARSAYILAN_SINIFLAR


def modeli_yukle(yol: str = MODEL_YOLU):
    if not os.path.exists(yol):
        print(f"Hata: Model dosyasi bulunamadi -> '{yol}'")
        return None
    model = load_model(yol)
    # Ilk tahminin yavas olmasini onlemek icin isitma
    try:
        model(np.zeros((1, 48, 48, 1), dtype="float32"), training=False)
    except Exception:
        pass
    return model


def tahmin_et(model, parcalar: List[np.ndarray]) -> np.ndarray:
    x = np.array(parcalar, dtype="float32")
    if not TTA_KULLAN:
        return model(x, training=False).numpy()

    # Orijinal + yatay cevrilmis yuz; tek toplu (batch) cagri ile
    x_ters = np.ascontiguousarray(x[:, :, ::-1, :])
    toplu = np.concatenate([x, x_ters], axis=0)
    p = model(toplu, training=False).numpy()
    n = len(x)
    return (p[:n] + p[n:]) / 2.0


# ---------------- KAMERA ----------------
def kamera_ac(
    baslangic_index: int = 0, max_index: int = 6
) -> Tuple[Optional[cv2.VideoCapture], Optional[int]]:
    if sys.platform.startswith("win"):
        arkalar = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        arkalar = [cv2.CAP_ANY]

    indeksler = list(range(baslangic_index, max_index)) + list(range(0, baslangic_index))
    for indeks in indeksler:
        for arka in arkalar:
            cap = cv2.VideoCapture(indeks, arka)
            if cap.isOpened():
                basarili, kare = cap.read()
                if basarili and kare is not None:
                    return cap, indeks
            cap.release()
    return None, None


def kamerayi_ayarla(cap: cv2.VideoCapture) -> Optional[Tuple[int, int]]:
    try:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    except Exception:
        pass

    # FPS: MJPG formati ve tampon boyutu (gecikmeyi azaltir)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, HEDEF_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    secilen: Optional[Tuple[int, int]] = None
    for genislik, yukseklik in COZUNURLUKLER:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
        basarili, kare = cap.read()
        if basarili and kare is not None:
            h, w = kare.shape[:2]
            secilen = (w, h)
            if w == genislik and h == yukseklik:
                break

    # Otomatik pozlamanin dengelenmesi icin ilk kareleri atla
    for _ in range(10):
        cap.read()

    basarili, kare = cap.read()
    if basarili and kare is not None:
        h, w = kare.shape[:2]
        secilen = (w, h)

    return secilen


# ---------------- GORUNTU ISLEME ----------------
def pencere_boyutu(varsayilan: Tuple[int, int]) -> Tuple[int, int]:
    try:
        _, _, w, h = cv2.getWindowImageRect(PENCERE)
        if w > 10 and h > 10:
            return w, h
    except Exception:
        pass
    return varsayilan


def pencere_acik_mi() -> bool:
    try:
        return cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) >= 1
    except Exception:
        return False


def sigdir(
    kare: np.ndarray, pw: int, ph: int
) -> Tuple[np.ndarray, float, int, int]:
    h, w = kare.shape[:2]
    olcek = min(pw / max(1, w), ph / max(1, h))
    yw = max(1, int(w * olcek))
    yh = max(1, int(h * olcek))

    yontem = cv2.INTER_AREA if olcek < 1 else cv2.INTER_LINEAR
    kucuk = cv2.resize(kare, (yw, yh), interpolation=yontem)

    tuval = np.zeros((ph, pw, 3), dtype=np.uint8)
    x0 = (pw - yw) // 2
    y0 = (ph - yh) // 2
    tuval[y0 : y0 + yh, x0 : x0 + yw] = kucuk
    return tuval, olcek, x0, y0


def yuzleri_bul(
    gri: np.ndarray, yuz_bulucu: cv2.CascadeClassifier
) -> Tuple[List[Tuple[int, int, int, int]], List[np.ndarray]]:
    h, w = gri.shape
    det_olcek = DETEKSIYON_GENISLIGI / w if w > DETEKSIYON_GENISLIGI else 1.0
    if det_olcek != 1.0:
        kucuk_gri = cv2.resize(
            gri, None, fx=det_olcek, fy=det_olcek, interpolation=cv2.INTER_AREA
        )
    else:
        kucuk_gri = gri

    # Sadece tespit icin kontrast dengeleme (modele giden goruntuyu etkilemez)
    kucuk_gri = cv2.equalizeHist(kucuk_gri)

    yuzler = yuz_bulucu.detectMultiScale(
        kucuk_gri, scaleFactor=1.2, minNeighbors=6, minSize=(30, 30)
    )
    if len(yuzler) == 0:
        return [], []

    # Buyuk yuzleri onceliklendir ve sayiyi sinirla
    yuzler = sorted(yuzler, key=lambda r: r[2] * r[3], reverse=True)[:EN_FAZLA_YUZ]

    kutular: List[Tuple[int, int, int, int]] = []
    parcalar: List[np.ndarray] = []

    for x, y, fw, fh in yuzler:
        x = max(0, int(x / det_olcek))
        y = max(0, int(y / det_olcek))
        fw = min(int(fw / det_olcek), w - x)
        fh = min(int(fh / det_olcek), h - y)

        if fw <= 0 or fh <= 0:
            continue

        pay = int(YUZ_PAYI * min(fw, fh))
        x1 = max(0, x - pay)
        y1 = max(0, y - pay)
        x2 = min(w, x + fw + pay)
        y2 = min(h, y + fh + pay)

        yuz = gri[y1:y2, x1:x2]
        if yuz.size == 0:
            continue

        if ISIK_DUZELT:
            yuz = CLAHE.apply(yuz)

        yuz_48 = (
            cv2.resize(yuz, (48, 48), interpolation=cv2.INTER_AREA).astype("float32")
            / 255.0
        )
        parcalar.append(yuz_48.reshape(48, 48, 1))
        kutular.append((x, y, fw, fh))

    return kutular, parcalar


def olasiliklari_yumusat(
    kutular: List[Tuple[int, int, int, int]],
    tahminler: np.ndarray,
    onceki_kayitlar: List[Tuple[Tuple[float, float], np.ndarray]],
) -> Tuple[List[np.ndarray], List[Tuple[Tuple[float, float], np.ndarray]]]:
    kullanilan_onceki = set()
    sonuclar: List[np.ndarray] = []
    yeni_kayitlar: List[Tuple[Tuple[float, float], np.ndarray]] = []

    for (x, y, fw, fh), tahmin in zip(kutular, tahminler):
        merkez = (x + fw / 2.0, y + fh / 2.0)
        en_yakin_idx: Optional[int] = None
        en_kisa_mesafe = YUZ_ESLESME_MESAFESI

        for idx, (o_merkez, _) in enumerate(onceki_kayitlar):
            if idx in kullanilan_onceki:
                continue
            mesafe = float(np.hypot(merkez[0] - o_merkez[0], merkez[1] - o_merkez[1]))
            if mesafe < en_kisa_mesafe:
                en_kisa_mesafe = mesafe
                en_yakin_idx = idx

        if en_yakin_idx is not None:
            kullanilan_onceki.add(en_yakin_idx)
            onceki_tahmin = onceki_kayitlar[en_yakin_idx][1]
            if onceki_tahmin.shape == tahmin.shape:
                tahmin = YUMUSATMA * onceki_tahmin + (1.0 - YUMUSATMA) * tahmin

        sonuclar.append(tahmin)
        yeni_kayitlar.append((merkez, tahmin))

    return sonuclar, yeni_kayitlar


def etiketleri_ciz(
    tuval: np.ndarray,
    kutular: List[Tuple[int, int, int, int]],
    sonuclar: List[np.ndarray],
    siniflar: List[str],
    olcek: float,
    x0: int,
    y0: int,
    ph: int,
) -> None:
    yazi_olcegi = max(0.5, min(1.2, ph / 720.0))
    kalinlik = max(1, int(round(ph / 360.0)))

    for (x, y, fw, fh), tahmin in zip(kutular, sonuclar):
        sira = int(np.argmax(tahmin))
        ad = siniflar[sira] if sira < len(siniflar) else str(sira)
        guven = float(tahmin[sira]) * 100.0

        if guven < MIN_GUVEN * 100.0:
            renk = (150, 150, 150)
            etiket = f"Belirsiz %{guven:.0f}"
        else:
            renk = RENKLER.get(ad, (0, 255, 0))
            etiket = f"{TURKCE.get(ad, ad)} %{guven:.0f}"

        x1 = int(x * olcek) + x0
        y1 = int(y * olcek) + y0
        x2 = int((x + fw) * olcek) + x0
        y2 = int((y + fh) * olcek) + y0

        cv2.rectangle(tuval, (x1, y1), (x2, y2), renk, kalinlik + 1)

        (tw, th), _ = cv2.getTextSize(
            etiket, cv2.FONT_HERSHEY_SIMPLEX, yazi_olcegi, kalinlik
        )
        ust = max(0, y1 - th - 10)
        cv2.rectangle(tuval, (x1, ust), (x1 + tw + 8, ust + th + 10), renk, -1)
        cv2.putText(
            tuval,
            etiket,
            (x1 + 4, ust + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            yazi_olcegi,
            (0, 0, 0),
            kalinlik,
        )


# ---------------- ANA PROGRAM ----------------
def main() -> None:
    model = modeli_yukle(MODEL_YOLU)
    if model is None:
        return

    siniflar = siniflari_yukle(SINIF_YOLU)
    yuz_bulucu = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if yuz_bulucu.empty():
        print("Hata: Yuz bulma dosyasi yuklenemedi.")
        return

    cap, kamera_no = kamera_ac(0)
    if cap is None or kamera_no is None:
        print(
            "Hata: Hicbir kamera acilamadi. Kameranin bagli ve baska programda "
            "kapali oldugundan emin ol."
        )
        return

    cozunurluk = kamerayi_ayarla(cap)
    print(f"Kamera {kamera_no} acildi, cozunurluk: {cozunurluk}")

    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PENCERE, *BASLANGIC_BOYUT)

    tam_ekran = False
    ayna = AYNA_MODU
    onceki_kayitlar: List[Tuple[Tuple[float, float], np.ndarray]] = []
    son_kutular: List[Tuple[int, int, int, int]] = []
    son_sonuclar: List[np.ndarray] = []
    kare_sayac = 0
    fps = 0.0
    son_zaman = time.time()
    hatali_kare = 0

    try:
        while True:
            basarili, kare = cap.read()
            if not basarili or kare is None:
                hatali_kare += 1
                if hatali_kare > 30:
                    print("Kameradan goruntu alinamiyor, yeniden aciliyor...")
                    cap.release()
                    cap, kamera_no = kamera_ac(kamera_no)
                    if cap is None or kamera_no is None:
                        break
                    kamerayi_ayarla(cap)
                    hatali_kare = 0
                continue
            hatali_kare = 0

            if ayna:
                kare = cv2.flip(kare, 1)

            # Tespit ve tahmin her kare yerine TESPIT_ARALIGI karede bir yapilir
            if kare_sayac % max(1, TESPIT_ARALIGI) == 0:
                gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
                kutular, parcalar = yuzleri_bul(gri, yuz_bulucu)

                sonuclar: List[np.ndarray] = []
                if parcalar:
                    tahminler = tahmin_et(model, parcalar)
                    sonuclar, onceki_kayitlar = olasiliklari_yumusat(
                        kutular, tahminler, onceki_kayitlar
                    )
                else:
                    onceki_kayitlar = []

                son_kutular, son_sonuclar = kutular, sonuclar
            else:
                kutular, sonuclar = son_kutular, son_sonuclar
            kare_sayac += 1

            pw, ph = pencere_boyutu((kare.shape[1], kare.shape[0]))
            tuval, olcek, x0, y0 = sigdir(kare, pw, ph)
            etiketleri_ciz(tuval, kutular, sonuclar, siniflar, olcek, x0, y0, ph)

            simdi = time.time()
            anlik_fps = 1.0 / max(1e-6, simdi - son_zaman)
            fps = anlik_fps if fps == 0.0 else (0.9 * fps + 0.1 * anlik_fps)
            son_zaman = simdi

            durum_metni = (
                f"FPS: {fps:.0f} | q: cikis | f: tam ekran | "
                f"m: ayna ({'ACIK' if ayna else 'KAPALI'}) | c: kamera degistir"
            )
            cv2.putText(
                tuval,
                durum_metni,
                (10, max(20, ph - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow(PENCERE, tuval)
            tus = cv2.waitKey(1) & 0xFF

            if tus in (ord("q"), 27):
                break
            if tus == ord("f"):
                tam_ekran = not tam_ekran
                mod = cv2.WINDOW_FULLSCREEN if tam_ekran else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(PENCERE, cv2.WND_PROP_FULLSCREEN, mod)
                if not tam_ekran:
                    cv2.resizeWindow(PENCERE, *BASLANGIC_BOYUT)
            elif tus == ord("m"):
                ayna = not ayna
            elif tus == ord("c"):
                cap.release()
                sonraki_no = (kamera_no + 1) % 6
                yeni_cap, yeni_no = kamera_ac(sonraki_no)
                if yeni_cap is None:
                    yeni_cap, yeni_no = kamera_ac(0)
                cap, kamera_no = yeni_cap, yeni_no
                if cap is None or kamera_no is None:
                    break
                yeni_coz = kamerayi_ayarla(cap)
                print(f"Kamera {kamera_no}, cozunurluk: {yeni_coz}")
                onceki_kayitlar, son_kutular, son_sonuclar = [], [], []

            if not pencere_acik_mi():
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()