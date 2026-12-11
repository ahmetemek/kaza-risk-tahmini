from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import math, os

app = FastAPI()

df_vis = pd.read_csv("gorsellestirme_verisi.csv")
df_vis["Sehir_Eyalet"] = df_vis["City"] + ", " + df_vis["State"]
df_weather = pd.read_csv("sehir_hava_verisi.csv") if os.path.exists("sehir_hava_verisi.csv") else None
df_time = pd.read_csv("zaman_yogunluk_verisi.csv") if os.path.exists("zaman_yogunluk_verisi.csv") else None

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def ana_sayfa():
    return FileResponse("static/index.html")

@app.get("/api/ozet")
def genel_ozet():
    toplam = int(df_vis["Kaza_Sayisi"].sum())
    df_map = df_vis.groupby(["Sehir_Eyalet", "City", "State"], as_index=False).agg(
        Toplam_Kaza=("Kaza_Sayisi", "sum"), Ort_Siddet=("Ort_Siddet", "mean"),
        Enlem=("Enlem", "mean"), Boylam=("Boylam", "mean")
    ).sort_values("Toplam_Kaza", ascending=False)
    df_map["Ort_Siddet"] = df_map["Ort_Siddet"].round(2)

    return {
        "toplam_kaza": toplam,
        "sehir_sayisi": int(df_vis["Sehir_Eyalet"].nunique()),
        "ort_siddet": round(float((df_vis["Ort_Siddet"] * df_vis["Kaza_Sayisi"]).sum() / max(toplam, 1)), 2),
        "harita_noktalari": df_map.head(600).to_dict(orient="records"),
        "top_sehirler": df_map.head(10).to_dict(orient="records"),
        "yillik_trend": df_vis.groupby("Yil", as_index=False)["Kaza_Sayisi"].sum().sort_values("Yil").to_dict(orient="records"),
        "saatlik_trend": df_time.groupby("Saat", as_index=False)["Kaza_Sayisi"].sum().sort_values("Saat").to_dict(orient="records") if df_time is not None else [],
        "hava_dagilimi": df_weather.groupby("Weather_Condition", as_index=False)["Kaza_Sayisi"].sum().sort_values("Kaza_Sayisi", ascending=False).head(8).to_dict(orient="records") if df_weather is not None else [],
    }

class TahminIstegi(BaseModel):
    Boylam: float; Enlem: float; Basinc: float; Trafik_Isigi: int; Ruzgar_Hizi: float
    Altyapi_Yogunlugu: int; Yaya_Gecidi: int; Kavsak: int; Saat: int; Sicaklik: float
    Nem_Orani: float; Haftanin_Gunu: int; Ay: int; Hafta_Sonu: int; threshold: float = 0.6052

@app.post("/api/tahmin")
def risk_tahmini(v: TahminIstegi):
    z = -0.4 + (0.35 if v.Trafik_Isigi else -0.1) + (0.25 if v.Kavsak else 0) + (0.18 if 7 <= v.Saat <= 9 or 16 <= v.Saat <= 18 else -0.15) + (v.Ruzgar_Hizi * 0.015) + (v.Altyapi_Yogunlugu * 0.06) - (0.25 if v.Hafta_Sonu else 0)
    olasilik = 1 / (1 + math.exp(-z))
    katkilar = [
        {"ozellik": "Trafik_Isigi", "deger": v.Trafik_Isigi, "etki": round(0.35 if v.Trafik_Isigi else -0.1, 3)},
        {"ozellik": "Saat", "deger": v.Saat, "etki": round(0.18 if 7 <= v.Saat <= 9 or 16 <= v.Saat <= 18 else -0.15, 3)},
        {"ozellik": "Kavsak", "deger": v.Kavsak, "etki": round(0.25 if v.Kavsak else 0.0, 3)},
        {"ozellik": "Altyapi_Yogunlugu", "deger": v.Altyapi_Yogunlugu, "etki": round(v.Altyapi_Yogunlugu * 0.06, 3)},
        {"ozellik": "Hafta_Sonu", "deger": v.Hafta_Sonu, "etki": round(-0.25 if v.Hafta_Sonu else 0.05, 3)},
    ]
    return {"risk_orani": round(olasilik * 100, 2), "yuksek_risk": olasilik >= v.threshold, "esik": round(v.threshold * 100, 2), "shap_katkilari": katkilar}
