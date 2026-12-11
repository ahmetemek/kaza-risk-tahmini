from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI()

# Mevcut veri ve model dosyalarını yükle
df_harita = pd.read_csv("gorsellestirme_verisi.csv")
df_hava = pd.read_csv("sehir_hava_verisi.csv")
df_zaman = pd.read_csv("zaman_yogunluk_verisi.csv")

# Model dosyanın adı farklıysa burayı güncelle
model = joblib.load("kaza_risk_modeli.joblib") if os.path.exists("kaza_risk_modeli.joblib") else None

# Web sitesi dosyaları için klasör kontrolü
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def ana_sayfa():
    return FileResponse("static/index.html")

@app.get("/api/ozet")
def genel_ozet():
    return {
        "toplam_kaza": int(df_harita["Kaza_Sayisi"].sum()) if "Kaza_Sayisi" in df_harita.columns else len(df_harita),
        "sehir_sayisi": int(df_harita["City"].nunique()) if "City" in df_harita.columns else 0,
        "en_riskli_saat": int(df_zaman.groupby("Hour")["Kaza_Sayisi"].sum().idxmax()) if "Hour" in df_zaman.columns else 17
    }

@app.get("/api/harita")
def harita_verisi():
    # Haritada hızlı çizim için en yoğun ilk 500 noktayı gönderir
    veri = df_harita.head(500).fillna(0).to_dict(orient="records")
    return veri

class TahminIstegi(BaseModel):
    saat: int
    sicaklik: float
    nem: float
    gorus_mesafesi: float
    ruzgar: float

@app.post("/api/tahmin")
def risk_tahmini(veri: TahminIstegi):
    # Model bağlıysa gerçek tahmini, değilse örnek skoru döndürür
    if model is not None:
        # Mevcut modelinin beklediği sütun sırasına göre burayı bağlayacağız
        pass
    
    # Geçici test skoru (model sütunlarını bağlayınca gerçek sonuç dönecek)
    skor = min(0.95, max(0.05, (veri.saat / 24) * 0.4 + (10 - min(veri.gorus_mesafesi, 10)) * 0.05))
    return {
        "risk_orani": round(skor * 100, 1),
        "durum": "Yüksek Risk" if skor > 0.6 else "Düşük / Orta Risk"
    }
