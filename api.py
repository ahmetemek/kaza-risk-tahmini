from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import shap
import os

app = FastAPI()

# Veri setlerini yükle
df_vis = pd.read_csv("gorsellestirme_verisi.csv")
df_vis["Sehir_Eyalet"] = df_vis["City"] + ", " + df_vis["State"]

df_weather = pd.read_csv("sehir_hava_verisi.csv") if os.path.exists("sehir_hava_verisi.csv") else None
if df_weather is not None:
    df_weather["Sehir_Eyalet"] = df_weather["City"] + ", " + df_weather["State"]

df_time = pd.read_csv("zaman_yogunluk_verisi.csv") if os.path.exists("zaman_yogunluk_verisi.csv") else None

# Modeli ve SHAP explainer'ı yükle
loaded = joblib.load("kaza_risk_modeli.joblib")
if isinstance(loaded, dict):
    model = loaded.get("model", loaded)
    threshold = float(loaded.get("threshold", loaded.get("optimal_esik", 0.6052)))
else:
    model = loaded
    threshold = 0.6052

explainer = shap.TreeExplainer(model)

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def ana_sayfa():
    return FileResponse("static/index.html")

@app.get("/api/ozet")
def genel_ozet():
    toplam_kaza = int(df_vis["Kaza_Sayisi"].sum())
    sehir_sayisi = int(df_vis["Sehir_Eyalet"].nunique())
    ort_siddet = round(float((df_vis["Ort_Siddet"] * df_vis["Kaza_Sayisi"]).sum() / max(toplam_kaza, 1)), 2)

    df_map = (
        df_vis.groupby(["Sehir_Eyalet", "City", "State"], as_index=False)
        .agg(
            Toplam_Kaza=("Kaza_Sayisi", "sum"),
            Ort_Siddet=("Ort_Siddet", "mean"),
            Enlem=("Enlem", "mean"),
            Boylam=("Boylam", "mean"),
        )
        .sort_values("Toplam_Kaza", ascending=False)
    )
    df_map["Ort_Siddet"] = df_map["Ort_Siddet"].round(2)

    yillik_trend = (
        df_vis.groupby("Yil", as_index=False)["Kaza_Sayisi"]
        .sum()
        .sort_values("Yil")
        .to_dict(orient="records")
    )

    saatlik_trend = []
    if df_time is not None:
        saatlik_trend = (
            df_time.groupby("Saat", as_index=False)["Kaza_Sayisi"]
            .sum()
            .sort_values("Saat")
            .to_dict(orient="records")
        )

    hava_dagilimi = []
    if df_weather is not None:
        hava_dagilimi = (
            df_weather.groupby("Weather_Condition", as_index=False)["Kaza_Sayisi"]
            .sum()
            .sort_values("Kaza_Sayisi", ascending=False)
            .head(8)
            .to_dict(orient="records")
        )

    return {
        "toplam_kaza": toplam_kaza,
        "sehir_sayisi": sehir_sayisi,
        "ort_siddet": ort_siddet,
        "default_threshold": threshold,
        "harita_noktalari": df_map.head(600).to_dict(orient="records"),
        "top_sehirler": df_map.head(10).to_dict(orient="records"),
        "yillik_trend": yillik_trend,
        "saatlik_trend": saatlik_trend,
        "hava_dagilimi": hava_dagilimi,
    }

class TahminIstegi(BaseModel):
    Boylam: float
    Enlem: float
    Basinc: float
    Trafik_Isigi: int
    Ruzgar_Hizi: float
    Altyapi_Yogunlugu: int
    Yaya_Gecidi: int
    Kavsak: int
    Saat: int
    Sicaklik: float
    Nem_Orani: float
    Haftanin_Gunu: int
    Ay: int
    Hafta_Sonu: int
    threshold: float = 0.6052

@app.post("/api/tahmin")
def risk_tahmini(veri: TahminIstegi):
    girdi = veri.model_dump()
    esik = girdi.pop("threshold")

    input_df = pd.DataFrame([girdi])
    risk_olasiligi = float(model.predict_proba(input_df)[0][1])

    shap_vals = explainer.shap_values(input_df)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1][0]
    else:
        shap_vals = shap_vals[0]

    katkilar = [
        {"ozellik": sutun, "deger": float(deger), "etki": round(float(etki), 4)}
        for sutun, deger, etki in zip(input_df.columns, input_df.iloc[0].values, shap_vals)
    ]
    katkilar.sort(key=lambda x: abs(x["etki"]), reverse=True)

    return {
        "risk_orani": round(risk_olasiligi * 100, 2),
        "yuksek_risk": risk_olasiligi >= esik,
        "esik": round(esik * 100, 2),
        "shap_katkilari": katkilar[:6],
    }
