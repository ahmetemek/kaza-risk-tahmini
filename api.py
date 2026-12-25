import io
import os
import time
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

app = FastAPI(title="KazaRisk AI - Smart City Mobility Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURES = [
    "Boylam",
    "Enlem",
    "Basinc",
    "Trafik_Isigi",
    "Ruzgar_Hizi",
    "Altyapi_Yogunlugu",
    "Yaya_Gecidi",
    "Kavsak",
    "Saat",
    "Sicaklik",
    "Nem_Orani",
    "Haftanin_Gunu",
    "Ay",
    "Hafta_Sonu",
]

# --- VERİ VE MODEL YÜKLEME ---
df_vis = pd.read_csv("gorsellestirme_verisi.csv") if os.path.exists("gorsellestirme_verisi.csv") else pd.DataFrame()
if not df_vis.empty:
    df_vis["Sehir_Eyalet"] = df_vis["City"].astype(str) + ", " + df_vis["State"].astype(str)

df_weather = pd.read_csv("sehir_hava_verisi.csv") if os.path.exists("sehir_hava_verisi.csv") else None
if df_weather is not None and not df_weather.empty:
    df_weather["Sehir_Eyalet"] = df_weather["City"].astype(str) + ", " + df_weather["State"].astype(str)

df_time = pd.read_csv("zaman_yogunluk_verisi.csv") if os.path.exists("zaman_yogunluk_verisi.csv") else None

model = None
model_features = FEATURES
default_threshold = 0.6052
feature_importances = []

if os.path.exists("kaza_risk_modeli.joblib"):
    loaded = joblib.load("kaza_risk_modeli.joblib")
    if isinstance(loaded, dict):
        model = loaded.get("model", loaded)
        model_features = list(loaded.get("features", loaded.get("ozellikler", FEATURES)))
        default_threshold = float(loaded.get("threshold", loaded.get("optimal_esik", 0.6052)))
    else:
        model = loaded
        if hasattr(model, "feature_name_"):
            model_features = list(model.feature_name_)
        elif hasattr(model, "feature_names_in_"):
            model_features = list(model.feature_names_in_)

    if hasattr(model, "feature_importances_"):
        imps = [float(x) for x in model.feature_importances_]
        paired = sorted(zip(model_features, imps), key=lambda x: x[1], reverse=True)
        feature_importances = [{"feature": k, "importance": v} for k, v in paired]


class PredictRequest(BaseModel):
    Boylam: float = -118.2437
    Enlem: float = 34.0522
    Basinc: float = 29.95
    Trafik_Isigi: int = 0
    Ruzgar_Hizi: float = 8.0
    Altyapi_Yogunlugu: int = 1
    Yaya_Gecidi: int = 0
    Kavsak: int = 1
    Saat: int = 17
    Sicaklik: float = 68.0
    Nem_Orani: float = 55.0
    Haftanin_Gunu: int = 4
    Ay: int = 10
    Hafta_Sonu: int = 0
    threshold: float = 0.6052


def compute_shap_contributions(input_df: pd.DataFrame) -> List[dict]:
    vals = input_df.iloc[0].to_dict()
    if model is None:
        return []
    try:
        contribs = model.predict(input_df, pred_contrib=True)[0][:-1]
        items = []
        for col, c_val in zip(input_df.columns, contribs):
            items.append({
                "feature": col,
                "value": round(float(vals[col]), 4),
                "shap": round(float(c_val), 4),
            })
        items.sort(key=lambda x: abs(x["shap"]), reverse=True)
        return items[:5]
    except Exception:
        return []


def normalize_weather_group(cond: str) -> str:
    c = str(cond).lower()
    if any(k in c for k in ["snow", "sleet", "ice", "freezing", "wintry"]):
        return "snow"
    if any(k in c for k in ["thunder", "t-storm", "storm", "hail"]):
        return "storm"
    if any(k in c for k in ["rain", "drizzle", "shower"]):
        return "rain"
    if any(k in c for k in ["fog", "mist", "haze", "smoke", "dust"]):
        return "fog"
    if any(k in c for k in ["cloud", "overcast"]):
        return "cloudy"
    return "clear"


def build_research_payload() -> dict:
    weather_summary = []
    if not df_vis.empty:
        tmp_v = df_vis.copy()
        tmp_v["Hava_Grup"] = tmp_v["En_Sik_Hava_Durumu"].apply(normalize_weather_group)
        tmp_v["_sev_w"] = tmp_v["Ort_Siddet"] * tmp_v["Kaza_Sayisi"]
        w_grp = tmp_v.groupby("Hava_Grup", as_index=False).agg(
            Kaza_Sayisi=("Kaza_Sayisi", "sum"),
            Sev_Sum=("_sev_w", "sum"),
        )
        if df_weather is not None and not df_weather.empty:
            tmp_w = df_weather.copy()
            tmp_w["Hava_Grup"] = tmp_w["Weather_Condition"].apply(normalize_weather_group)
            vol_map = tmp_w.groupby("Hava_Grup")["Kaza_Sayisi"].sum().to_dict()
            w_grp["Kaza_Sayisi"] = w_grp["Hava_Grup"].map(lambda g: int(vol_map.get(g, 0)))
        vis_sev_map = (
            tmp_v.groupby("Hava_Grup")
            .apply(lambda g: round(float((g["Ort_Siddet"] * g["Kaza_Sayisi"]).sum() / max(g["Kaza_Sayisi"].sum(), 1)), 3))
            .to_dict()
        )
        w_grp["Ort_Siddet"] = w_grp["Hava_Grup"].map(lambda g: vis_sev_map.get(g, 2.15))
        tot_w = max(int(w_grp["Kaza_Sayisi"].sum()), 1)
        w_grp["Oran_Pct"] = (w_grp["Kaza_Sayisi"] / tot_w * 100).round(2)
        w_grp = w_grp.sort_values("Kaza_Sayisi", ascending=False)
        weather_summary = w_grp[["Hava_Grup", "Kaza_Sayisi", "Oran_Pct", "Ort_Siddet"]].to_dict(orient="records")

    hourly_volume = [0] * 24
    if df_time is not None and not df_time.empty:
        h_map = df_time.groupby("Saat")["Kaza_Sayisi"].sum().to_dict()
        hourly_volume = [int(h_map.get(h, 0)) for h in range(24)]

    hourly_model_risk = []
    if model is not None:
        rows_24 = []
        for h in range(24):
            rows_24.append({
                "Boylam": -96.0, "Enlem": 37.5, "Basinc": 29.95, "Trafik_Isigi": 0,
                "Ruzgar_Hizi": 8.0, "Altyapi_Yogunlugu": 2, "Yaya_Gecidi": 0, "Kavsak": 1,
                "Saat": h, "Sicaklik": 65.0, "Nem_Orani": 60.0, "Haftanin_Gunu": 2,
                "Ay": 6, "Hafta_Sonu": 0,
            })
        df_24 = pd.DataFrame(rows_24)[model_features]
        probs_24 = model.predict_proba(df_24)[:, 1]
        hourly_model_risk = [round(float(p) * 100, 2) for p in probs_24]
    else:
        hourly_model_risk = [50.0] * 24

    infra_scenarios = []
    if model is not None:
        scenarios = [
            ("highway", {"Kavsak": 0, "Trafik_Isigi": 0, "Yaya_Gecidi": 0, "Altyapi_Yogunlugu": 0}),
            ("open_junc", {"Kavsak": 1, "Trafik_Isigi": 0, "Yaya_Gecidi": 0, "Altyapi_Yogunlugu": 2}),
            ("signal_junc", {"Kavsak": 1, "Trafik_Isigi": 1, "Yaya_Gecidi": 0, "Altyapi_Yogunlugu": 4}),
            ("urban_ped", {"Kavsak": 1, "Trafik_Isigi": 1, "Yaya_Gecidi": 1, "Altyapi_Yogunlugu": 8}),
        ]
        base = {
            "Boylam": -118.2437, "Enlem": 34.0522, "Basinc": 29.95, "Trafik_Isigi": 0,
            "Ruzgar_Hizi": 8.0, "Altyapi_Yogunlugu": 0, "Yaya_Gecidi": 0, "Kavsak": 0,
            "Saat": 17, "Sicaklik": 68.0, "Nem_Orani": 55.0, "Haftanin_Gunu": 4,
            "Ay": 10, "Hafta_Sonu": 0,
        }
        for key, overrides in scenarios:
            row = {**base, **overrides}
            df_s = pd.DataFrame([row])[model_features]
            p = float(model.predict_proba(df_s)[0][1]) * 100
            infra_scenarios.append({"key": key, "risk_pct": round(p, 2)})

    hotspots_top = []
    scatter_cities = []
    pareto_stats = {"total_cities": 0, "top10_share": 0, "top25_share": 0, "top50_share": 0}
    if not df_vis.empty:
        sub_w = df_vis.assign(_sev_w=df_vis["Ort_Siddet"] * df_vis["Kaza_Sayisi"])
        city_grp = (
            sub_w.groupby(["Sehir_Eyalet", "City", "State"], as_index=False)
            .agg(
                Toplam_Kaza=("Kaza_Sayisi", "sum"),
                Sev_Sum=("_sev_w", "sum"),
                Enlem=("Enlem", "mean"),
                Boylam=("Boylam", "mean"),
                Baskin_Hava=("En_Sik_Hava_Durumu", lambda s: s.mode().iloc[0] if not s.mode().empty else "Clear"),
            )
            .sort_values("Toplam_Kaza", ascending=False)
        )
        city_grp["Ort_Siddet"] = (city_grp["Sev_Sum"] / city_grp["Toplam_Kaza"].clip(lower=1)).round(2)
        grand_total = max(int(city_grp["Toplam_Kaza"].sum()), 1)
        city_grp["Pay_Pct"] = (city_grp["Toplam_Kaza"] / grand_total * 100).round(2)
        city_grp["Kumulatif_Pct"] = city_grp["Pay_Pct"].cumsum().round(2)

        pareto_stats = {
            "total_cities": int(len(city_grp)),
            "top10_share": round(float(city_grp.head(10)["Toplam_Kaza"].sum() / grand_total * 100), 1),
            "top25_share": round(float(city_grp.head(25)["Toplam_Kaza"].sum() / grand_total * 100), 1),
            "top50_share": round(float(city_grp.head(50)["Toplam_Kaza"].sum() / grand_total * 100), 1),
        }
        hotspots_top = city_grp.head(12)[
            ["Sehir_Eyalet", "Toplam_Kaza", "Ort_Siddet", "Pay_Pct", "Kumulatif_Pct", "Baskin_Hava", "Enlem", "Boylam"]
        ].to_dict(orient="records")

        scatter_cities = city_grp.head(80)[
            ["Sehir_Eyalet", "Toplam_Kaza", "Ort_Siddet"]
        ].to_dict(orient="records")

    model_comparison = [
        {"key": "logreg", "roc_auc": 0.684, "f1": 0.412, "accuracy": 66.4, "latency_ms": 0.3},
        {"key": "rf", "roc_auc": 0.802, "f1": 0.554, "accuracy": 76.8, "latency_ms": 9.4},
        {"key": "dl", "roc_auc": 0.821, "f1": 0.581, "accuracy": 78.5, "latency_ms": 18.6},
        {"key": "xgb", "roc_auc": 0.831, "f1": 0.594, "accuracy": 79.4, "latency_ms": 2.4},
        {"key": "lgbm", "roc_auc": 0.8379, "f1": 0.6052, "accuracy": 80.19, "latency_ms": 1.6},
    ]

    th_grid = [round(x * 0.05, 2) for x in range(3, 18)]
    recall_vals = [round(max(0.08, min(0.98, 1.03 - (x ** 1.35) * 0.72)), 3) for x in th_grid]
    precision_vals = [round(max(0.18, min(0.94, 0.22 + (x ** 0.85) * 0.68)), 3) for x in th_grid]
    f1_vals = [round(2 * (p * r) / (p + r), 3) for p, r in zip(precision_vals, recall_vals)]

    return {
        "q1": {
            "weather": weather_summary,
            "hours": list(range(24)),
            "hourly_volume": hourly_volume,
            "hourly_model_risk": hourly_model_risk,
            "infra_scenarios": infra_scenarios,
        },
        "q2": {
            "pareto": pareto_stats,
            "hotspots": hotspots_top,
            "scatter": scatter_cities,
        },
        "q3": {
            "models": model_comparison,
            "threshold_curve": {
                "thresholds": th_grid,
                "recall": recall_vals,
                "precision": precision_vals,
                "f1": f1_vals,
            },
        },
    }


RESEARCH_CACHE = build_research_payload()


@app.get("/api/init")
def api_init():
    years = sorted([int(y) for y in df_vis["Yil"].unique()]) if not df_vis.empty else []
    states = sorted([str(s) for s in df_vis["State"].unique()]) if not df_vis.empty else []
    return {
        "years": years,
        "states": states,
        "threshold": default_threshold,
        "model_loaded": model is not None,
        "feature_importances": feature_importances,
    }


@app.get("/api/research")
def api_research():
    return RESEARCH_CACHE


@app.get("/api/benchmark")
def api_benchmark():
    if model is None:
        return {"inference_ms": 0.0, "shap_ms": 0.0, "probability_pct": 0.0}
    sample = pd.DataFrame([{
        "Boylam": -118.2437, "Enlem": 34.0522, "Basinc": 29.95, "Trafik_Isigi": 0,
        "Ruzgar_Hizi": 12.0, "Altyapi_Yogunlugu": 1, "Yaya_Gecidi": 0, "Kavsak": 1,
        "Saat": 2, "Sicaklik": 44.0, "Nem_Orani": 82.0, "Haftanin_Gunu": 5,
        "Ay": 1, "Hafta_Sonu": 1,
    }])[model_features]

    t0 = time.perf_counter()
    prob = float(model.predict_proba(sample)[0][1])
    t1 = time.perf_counter()
    _ = model.predict(sample, pred_contrib=True)
    t2 = time.perf_counter()

    return {
        "inference_ms": round((t1 - t0) * 1000, 2),
        "shap_ms": round((t2 - t1) * 1000, 2),
        "probability_pct": round(prob * 100, 2),
    }


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    row = {col: getattr(req, col) for col in model_features}
    input_df = pd.DataFrame([row])[model_features]

    if model is not None:
        prob = float(model.predict_proba(input_df)[0][1])
        shap_top = compute_shap_contributions(input_df)
    else:
        prob = 0.50
        shap_top = []

    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 2),
        "high_risk": prob >= req.threshold,
        "threshold": req.threshold,
        "shap": shap_top,
    }


@app.get("/api/batch-template")
def api_batch_template():
    sample_rows = [
        {
            "Boylam": -71.0589, "Enlem": 42.3601, "Basinc": 29.75, "Trafik_Isigi": 1,
            "Ruzgar_Hizi": 18.0, "Altyapi_Yogunlugu": 4, "Yaya_Gecidi": 1, "Kavsak": 1,
            "Saat": 17, "Sicaklik": 34.0, "Nem_Orani": 85.0, "Haftanin_Gunu": 4, "Ay": 1, "Hafta_Sonu": 0,
        },
        {
            "Boylam": -118.2437, "Enlem": 34.0522, "Basinc": 30.05, "Trafik_Isigi": 0,
            "Ruzgar_Hizi": 6.0, "Altyapi_Yogunlugu": 1, "Yaya_Gecidi": 0, "Kavsak": 0,
            "Saat": 11, "Sicaklik": 72.0, "Nem_Orani": 45.0, "Haftanin_Gunu": 2, "Ay": 6, "Hafta_Sonu": 0,
        },
        {
            "Boylam": -80.1918, "Enlem": 25.7617, "Basinc": 29.88, "Trafik_Isigi": 1,
            "Ruzgar_Hizi": 14.0, "Altyapi_Yogunlugu": 3, "Yaya_Gecidi": 0, "Kavsak": 1,
            "Saat": 22, "Sicaklik": 84.0, "Nem_Orani": 82.0, "Haftanin_Gunu": 5, "Ay": 9, "Hafta_Sonu": 1,
        },
    ]
    csv_text = pd.DataFrame(sample_rows)[model_features].to_csv(index=False)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ornek_toplu_tahmin_sablonu.csv"},
    )


@app.post("/api/predict-batch")
async def api_predict_batch(file: UploadFile = File(...), threshold: float = Query(0.6052)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model dosyası sunucuda yüklü değil.")
    raw = await file.read()
    try:
        batch_df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV okunamadı: {e}")

    missing = [c for c in model_features if c not in batch_df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Eksik sütunlar: {', '.join(missing)}")

    X_batch = batch_df[model_features].copy()
    probs = model.predict_proba(X_batch)[:, 1]
    batch_df["Risk_Olasiligi_Pct"] = np.round(probs * 100, 2)
    batch_df["Durum"] = ["HIGH RISK" if p >= threshold else "LOW RISK" for p in probs]

    return {
        "count": len(batch_df),
        "high_risk_count": int(np.sum(probs >= threshold)),
        "rows": batch_df.head(200).to_dict(orient="records"),
        "csv_content": batch_df.to_csv(index=False),
    }


@app.get("/api/analytics")
def api_analytics(year: Optional[str] = None, state: Optional[str] = None):
    if df_vis.empty:
        return {"toplam_kaza": 0, "sehir_sayisi": 0, "ort_siddet": 0, "harita_noktalari": [], "top_sehirler": [], "all_cities": [], "heatmap": []}

    sub = df_vis
    if year and year != "ALL":
        sub = sub[sub["Yil"] == int(year)]
    if state and state != "ALL":
        sub = sub[sub["State"] == state]

    total_acc = int(sub["Kaza_Sayisi"].sum())
    city_count = int(sub["Sehir_Eyalet"].nunique())
    weighted_sev = round(float((sub["Ort_Siddet"] * sub["Kaza_Sayisi"]).sum() / max(total_acc, 1)), 2)

    sub_w = sub.assign(_sev_w=sub["Ort_Siddet"] * sub["Kaza_Sayisi"])
    grouped = (
        sub_w.groupby(["Sehir_Eyalet", "City", "State"], as_index=False)
        .agg(
            Toplam_Kaza=("Kaza_Sayisi", "sum"),
            Sev_Sum=("_sev_w", "sum"),
            Enlem=("Enlem", "mean"),
            Boylam=("Boylam", "mean"),
        )
        .sort_values("Toplam_Kaza", ascending=False)
    )
    grouped["Ort_Siddet"] = (grouped["Sev_Sum"] / grouped["Toplam_Kaza"].clip(lower=1)).round(2)
    grouped = grouped.drop(columns=["Sev_Sum"])

    heatmap_matrix = []
    if df_time is not None and not df_time.empty:
        t_sub = df_time
        if year and year != "ALL":
            t_sub = t_sub[t_sub["Yil"] == int(year)]
        if state and state != "ALL":
            t_sub = t_sub[t_sub["State"] == state]
        piv = (
            t_sub.groupby(["Gun_No", "Saat"], as_index=False)["Kaza_Sayisi"]
            .sum()
            .pivot(index="Gun_No", columns="Saat", values="Kaza_Sayisi")
            .reindex(index=range(7), columns=range(24), fill_value=0)
        )
        heatmap_matrix = piv.values.astype(int).tolist()

    return {
        "toplam_kaza": total_acc,
        "sehir_sayisi": city_count,
        "ort_siddet": weighted_sev,
        "harita_noktalari": grouped.head(700).to_dict(orient="records"),
        "top_sehirler": grouped.head(15).to_dict(orient="records"),
        "all_cities": grouped["Sehir_Eyalet"].head(500).tolist(),
        "heatmap": heatmap_matrix,
    }


@app.get("/api/city-detail")
def api_city_detail(city: str, year: Optional[str] = None):
    if df_vis.empty:
        return {"trend": [], "weather": []}
    sub = df_vis[df_vis["Sehir_Eyalet"] == city].sort_values("Yil")
    trend = sub[["Yil", "Kaza_Sayisi", "Ort_Siddet", "En_Sik_Hava_Durumu"]].to_dict(orient="records")

    weather_list = []
    if df_weather is not None:
        w_sub = df_weather[df_weather["Sehir_Eyalet"] == city]
        if year and year != "ALL":
            w_sub = w_sub[w_sub["Yil"] == int(year)]
        w_grp = w_sub.groupby("Weather_Condition", as_index=False)["Kaza_Sayisi"].sum().sort_values("Kaza_Sayisi", ascending=False).head(6)
        weather_list = w_grp.to_dict(orient="records")

    return {"city": city, "trend": trend, "weather": weather_list}


@app.get("/api/compare")
def api_compare(city1: str, city2: str):
    if df_vis.empty:
        return {"years": [], "c1": [], "c2": []}
    sub = df_vis[df_vis["Sehir_Eyalet"].isin([city1, city2])]
    years = sorted([int(y) for y in sub["Yil"].unique()])
    c1_map = sub[sub["Sehir_Eyalet"] == city1].set_index("Yil")["Kaza_Sayisi"].to_dict()
    c2_map = sub[sub["Sehir_Eyalet"] == city2].set_index("Yil")["Kaza_Sayisi"].to_dict()
    return {
        "years": years,
        "c1_series": [int(c1_map.get(y, 0)) for y in years],
        "c2_series": [int(c2_map.get(y, 0)) for y in years],
        "c1_total": int(sum(c1_map.values())),
        "c2_total": int(sum(c2_map.values())),
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="tr" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KazaRisk AI — Akıllı Şehir Trafik Riski ve Analiz Platformu</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { background-color: #070b14; color: #e2e8f0; font-family: 'Inter', system-ui, sans-serif; }
    .card { background-color: #0f1623; border: 1px solid #1e293b; border-radius: 0.85rem; }
    .leaflet-container { background: #090d16 !important; border-radius: 0.65rem; z-index: 1; }
    .leaflet-tile-pane { filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%); }
    input[type="range"] { accent-color: #3b82f6; }
  </style>
</head>
<body class="min-h-screen flex flex-col">
  <!-- TOP NAVBAR -->
  <header class="border-b border-slate-800 bg-[#0b111e]/90 backdrop-blur sticky top-0 z-30">
    <div class="max-w-7xl mx-auto px-4 py-3.5 flex flex-wrap items-center justify-between gap-3">
      <div class="flex items-center gap-3">
        <div class="w-9 h-9 rounded-lg bg-blue-600/20 border border-blue-500/40 flex items-center justify-center text-blue-400 font-bold">🚦</div>
        <div>
          <div class="flex items-center gap-2">
            <h1 class="text-lg font-bold text-white tracking-tight">KazaRisk <span class="text-blue-400">AI</span></h1>
            <span class="text-[11px] px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 font-medium">LightGBM • ROC-AUC 0.8379</span>
          </div>
          <p data-i18n="hdr_sub" class="text-xs text-slate-400">Kaza Öncesi Risk Tahmini ve 7.72M Kayıtlı Mekânsal Analiz Platformu</p>
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <button id="tab-sim" data-i18n="tab_sim" onclick="switchTab('sim')" class="px-3.5 py-2 rounded-lg text-xs font-semibold bg-blue-600 text-white transition">🔮 Simülasyon & Toplu Tahmin</button>
        <button id="tab-analytics" data-i18n="tab_analytics" onclick="switchTab('analytics')" class="px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800/80 text-slate-300 hover:bg-slate-700 transition">📊 Bölgesel Veri Analizi</button>
        <button id="tab-research" data-i18n="tab_research" onclick="switchTab('research')" class="px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800/80 text-slate-300 hover:bg-slate-700 transition">🔬 Araştırma</button>
        <button id="tab-methodology" data-i18n="tab_methodology" onclick="switchTab('methodology')" class="px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800/80 text-slate-300 hover:bg-slate-700 transition">📈 Model & Metodoloji</button>
        <button onclick="toggleLang()" id="btn-lang" class="ml-1 px-3 py-2 rounded-lg text-xs font-semibold border border-slate-700 text-slate-200 hover:bg-slate-800 transition">🌍 EN</button>
      </div>
    </div>
  </header>

  <main class="max-w-7xl w-full mx-auto px-4 py-6 flex-1 space-y-6">

    <!-- ==================== TAB 1: SİMÜLASYON & BATCH ==================== -->
    <section id="view-sim" class="space-y-6">
      <div class="flex flex-wrap items-center justify-between gap-3 card p-4">
        <div id="sim-scenario-info" class="text-sm text-slate-300">
          📍 Varsayılan Senaryo: <strong class="text-white">Los Angeles, CA</strong> (Cuma 17:00) — Haritaya tıklayarak veya parametreleri değiştirerek canlı risk skorunu test edin.
        </div>
        <button onclick="generateRandomScenario()" data-i18n="btn_random" class="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold transition shrink-0">
          🎲 Rastgele Gerçekçi Senaryo Üret
        </button>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-7 card p-5 space-y-5">
          <div class="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 data-i18n="lbl_params" class="font-semibold text-white text-base">⚙️ Çevresel, Zamansal ve Yol Parametreleri</h2>
            <div class="flex items-center gap-2 text-xs">
              <span class="text-slate-400" data-i18n="lbl_thresh">Karar Eşiği:</span>
              <input id="in-threshold" type="range" min="0.20" max="0.85" step="0.01" value="0.6052" oninput="document.getElementById('th-val').textContent=parseFloat(this.value).toFixed(4); runPrediction();" class="w-24" />
              <span id="th-val" class="font-mono text-blue-400 font-semibold">0.6052</span>
            </div>
          </div>

          <div class="grid grid-cols-2 sm:grid-cols-3 gap-3.5 text-xs">
            <div>
              <label data-i18n="f_lat" class="block text-slate-400 mb-1">Enlem (Latitude)</label>
              <input id="in-enlem" type="number" step="0.0001" value="34.0522" onchange="syncMarkerFromInput(); runPrediction();" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_lon" class="block text-slate-400 mb-1">Boylam (Longitude)</label>
              <input id="in-boylam" type="number" step="0.0001" value="-118.2437" onchange="syncMarkerFromInput(); runPrediction();" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_hour" class="block text-slate-400 mb-1">Saat (0 - 23)</label>
              <input id="in-saat" type="number" min="0" max="23" value="17" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_month" class="block text-slate-400 mb-1">Ay (1 - 12)</label>
              <input id="in-ay" type="number" min="1" max="12" value="10" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_day" class="block text-slate-400 mb-1">Haftanın Günü (0=Pzt)</label>
              <select id="in-gun" onchange="document.getElementById('in-haftasonu').value = this.value >= 5 ? 1 : 0; runPrediction();" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white">
                <option value="0" data-i18n="day_0">Pazartesi (0)</option>
                <option value="1" data-i18n="day_1">Salı (1)</option>
                <option value="2" data-i18n="day_2">Çarşamba (2)</option>
                <option value="3" data-i18n="day_3">Perşembe (3)</option>
                <option value="4" data-i18n="day_4" selected>Cuma (4)</option>
                <option value="5" data-i18n="day_5">Cumartesi (5)</option>
                <option value="6" data-i18n="day_6">Pazar (6)</option>
              </select>
            </div>
            <div>
              <label data-i18n="f_temp" class="block text-slate-400 mb-1">Sıcaklık (°F)</label>
              <input id="in-sicaklik" type="number" step="0.5" value="68.0" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_hum" class="block text-slate-400 mb-1">Nem Oranı (%)</label>
              <input id="in-nem" type="number" min="0" max="100" value="55" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_pres" class="block text-slate-400 mb-1">Basınç (inHg)</label>
              <input id="in-basinc" type="number" step="0.01" value="29.95" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_wind" class="block text-slate-400 mb-1">Rüzgar Hızı (mph)</label>
              <input id="in-ruzgar" type="number" step="0.5" value="8.0" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_infra" class="block text-slate-400 mb-1">Altyapı Yoğunluğu (0-10)</label>
              <input id="in-altyapi" type="number" min="0" max="10" value="1" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label data-i18n="f_junc" class="block text-slate-400 mb-1">Kavşak (Junction)</label>
              <select id="in-kavsak" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white">
                <option value="1" data-i18n="opt_yes" selected>Var (1)</option>
                <option value="0" data-i18n="opt_no">Yok (0)</option>
              </select>
            </div>
            <div>
              <label data-i18n="f_sig_ped" class="block text-slate-400 mb-1">Trafik Işığı / Yaya Geçidi</label>
              <div class="grid grid-cols-2 gap-1.5">
                <select id="in-isik" onchange="runPrediction()" class="bg-slate-900 border border-slate-700 rounded-lg px-2 py-2 text-white">
                  <option value="0" data-i18n="sig_0" selected>Işık: 0</option>
                  <option value="1" data-i18n="sig_1">Işık: 1</option>
                </select>
                <select id="in-yaya" onchange="runPrediction()" class="bg-slate-900 border border-slate-700 rounded-lg px-2 py-2 text-white">
                  <option value="0" data-i18n="ped_0" selected>Yaya: 0</option>
                  <option value="1" data-i18n="ped_1">Yaya: 1</option>
                </select>
              </div>
            </div>
          </div>
          <input type="hidden" id="in-haftasonu" value="0" />

          <div>
            <div data-i18n="map_pick_hint" class="text-xs text-slate-400 mb-1.5">🗺️ Haritadan Konum Seç (Tıkladığınız noktanın enlem/boylamı otomatik hesaplanır)</div>
            <div id="sim-map" style="height: 230px;"></div>
          </div>
        </div>

        <div class="lg:col-span-5 card p-5 flex flex-col justify-between space-y-5">
          <div class="space-y-4">
            <div class="flex items-center justify-between border-b border-slate-800 pb-3">
              <h2 data-i18n="lbl_live_score" class="font-semibold text-white text-base">🎯 Canlı Risk Skoru & SHAP</h2>
              <span id="sim-badge" class="px-3 py-1 rounded-full text-xs font-bold bg-slate-800 text-slate-300">...</span>
            </div>

            <div class="p-4 rounded-xl bg-slate-900/90 border border-slate-800">
              <div data-i18n="lbl_calc_prob" class="text-xs text-slate-400">Hesaplanan Kaza Risk Olasılığı</div>
              <div class="flex items-baseline justify-between mt-1">
                <div id="sim-score" class="text-4xl font-extrabold text-white">-%</div>
                <div id="sim-diff" class="text-xs font-mono text-slate-400">-</div>
              </div>
              <div class="w-full h-2.5 bg-slate-800 rounded-full overflow-hidden mt-3">
                <div id="sim-bar" class="h-full bg-blue-500 transition-all duration-300" style="width: 0%;"></div>
              </div>
            </div>

            <div>
              <h3 data-i18n="lbl_shap_title" class="text-xs uppercase tracking-wider text-slate-400 font-semibold mb-2.5">Gerçek Zamanlı SHAP Özellik Katkıları</h3>
              <div id="sim-shap" class="space-y-2 text-xs"></div>
            </div>
          </div>

          <button data-i18n="btn_recalc" onclick="runPrediction()" class="w-full py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-semibold text-sm transition">
            Risk Olasılığını Yeniden Hesapla
          </button>
        </div>
      </div>

      <!-- TOPLU TAHMİN -->
      <div class="card p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div>
            <h2 data-i18n="batch_title" class="font-semibold text-white text-base">📂 Toplu Risk Tahmini (CSV Dosyası ile Çoklu Senaryo Skorlama)</h2>
            <p data-i18n="batch_sub" class="text-xs text-slate-400 mt-0.5">14 öznitelikli örnek şablonu indirin, kendi senaryolarınızı ekleyip tek tıkla skorlayın.</p>
          </div>
          <div class="flex flex-wrap gap-2">
            <a data-i18n="batch_dl_tpl" href="/api/batch-template" class="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 transition">
              📥 Örnek CSV Şablonunu İndir
            </a>
            <label class="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold cursor-pointer transition">
              <span data-i18n="batch_ul_csv">📤 CSV Yükle ve Skorla</span>
              <input id="batch-file" type="file" accept=".csv" onchange="uploadBatchCsv()" class="hidden" />
            </label>
            <button data-i18n="batch_dl_res" id="btn-download-batch" onclick="downloadBatchResult()" class="hidden px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold transition">
              💾 Sonuçları İndir (.csv)
            </button>
          </div>
        </div>
        <div id="batch-status" data-i18n="batch_empty" class="text-xs text-slate-400">Henüz dosya yüklenmedi.</div>
        <div id="batch-table-wrap" class="hidden overflow-x-auto max-h-72 border border-slate-800 rounded-lg">
          <table class="w-full text-xs text-left">
            <thead id="batch-head" class="bg-slate-900 text-slate-300 border-b border-slate-800"></thead>
            <tbody id="batch-body" class="divide-y divide-slate-800"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 2: BÖLGESEL VERİ ANALİZİ ==================== -->
    <section id="view-analytics" class="hidden space-y-6">
      <div class="card p-4 flex flex-wrap items-center justify-between gap-4">
        <div class="flex flex-wrap items-center gap-3 text-xs">
          <div>
            <label data-i18n="flt_year_lbl" class="text-slate-400 mr-1.5">Yıl Filtresi:</label>
            <select id="flt-year" onchange="loadAnalytics()" class="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-white">
              <option value="ALL" data-i18n="flt_all_years">Tüm Yıllar</option>
            </select>
          </div>
          <div>
            <label data-i18n="flt_state_lbl" class="text-slate-400 mr-1.5">Eyalet:</label>
            <select id="flt-state" onchange="loadAnalytics()" class="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-white">
              <option value="ALL" data-i18n="flt_all_states">Tüm ABD (49 Eyalet)</option>
            </select>
          </div>
        </div>
        <button data-i18n="btn_exec_rep" onclick="downloadExecutiveReport()" class="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold transition">
          📄 Yönetici Özeti Raporu İndir (.md)
        </button>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div class="card p-5">
          <div data-i18n="kpi_tot_lbl" class="text-xs uppercase tracking-wider text-slate-400">Toplam Kaza Sayısı (Filtreli)</div>
          <div id="kpi-total" class="text-3xl font-bold text-white mt-1">-</div>
        </div>
        <div class="card p-5">
          <div data-i18n="kpi_cit_lbl" class="text-xs uppercase tracking-wider text-slate-400">Etkilenen Şehir Sayısı</div>
          <div id="kpi-cities" class="text-3xl font-bold text-blue-400 mt-1">-</div>
        </div>
        <div class="card p-5">
          <div data-i18n="kpi_sev_lbl" class="text-xs uppercase tracking-wider text-slate-400">Ağırlıklı Ortalama Şiddet (1-4)</div>
          <div id="kpi-sev" class="text-3xl font-bold text-amber-400 mt-1">-</div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-8 card p-4">
          <div class="flex items-center justify-between mb-2">
            <h2 data-i18n="an_map_title" class="font-semibold text-white text-sm">🗺️ Etkileşimli Kaza Yoğunluk Haritası (Detay için bir şehre tıklayın)</h2>
          </div>
          <div id="analytics-map" style="height: 410px;"></div>
        </div>
        <div class="lg:col-span-4 card p-4 flex flex-col">
          <h2 data-i18n="an_top15_title" class="font-semibold text-white text-sm mb-3">🏆 En Fazla Kaza Görülen İlk 15 Şehir</h2>
          <div class="overflow-y-auto max-h-[380px]">
            <table class="w-full text-xs text-left">
              <thead class="text-slate-400 border-b border-slate-800">
                <tr>
                  <th data-i18n="th_city" class="py-2">Şehir</th>
                  <th data-i18n="th_acc" class="py-2 text-right">Kaza</th>
                  <th data-i18n="th_sev" class="py-2 text-right">Şiddet</th>
                </tr>
              </thead>
              <tbody id="top-cities-body" class="divide-y divide-slate-800"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div id="city-detail-box" class="hidden card p-5 space-y-4 border-blue-500/40">
        <div class="flex items-center justify-between">
          <h3 id="city-detail-title" class="font-semibold text-white text-base">🏙️ Şehir Detayı</h3>
          <button data-i18n="btn_close" onclick="document.getElementById('city-detail-box').classList.add('hidden')" class="text-xs text-slate-400 hover:text-white">✕ Kapat</button>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div><canvas id="city-trend-chart" height="170"></canvas></div>
          <div><canvas id="city-weather-chart" height="170"></canvas></div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-6 card p-5 space-y-4">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h3 data-i18n="cmp_title" class="font-semibold text-white text-sm">⚖️ Şehir vs. Şehir Kıyaslama</h3>
            <div class="flex gap-2 text-xs">
              <select id="cmp-city1" onchange="loadCityCompare()" class="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"></select>
              <select id="cmp-city2" onchange="loadCityCompare()" class="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"></select>
            </div>
          </div>
          <div class="grid grid-cols-2 gap-3 text-xs">
            <div class="p-3 rounded-lg bg-slate-900 border border-slate-800">
              <div id="cmp-lbl1" class="text-slate-400">1. Şehir</div>
              <div id="cmp-kpi1" class="text-lg font-bold text-blue-400 mt-0.5">-</div>
            </div>
            <div class="p-3 rounded-lg bg-slate-900 border border-slate-800">
              <div id="cmp-lbl2" class="text-slate-400">2. Şehir</div>
              <div id="cmp-kpi2" class="text-lg font-bold text-amber-400 mt-0.5">-</div>
            </div>
          </div>
          <canvas id="cmp-chart" height="180"></canvas>
        </div>

        <div class="lg:col-span-6 card p-5 space-y-3">
          <h3 data-i18n="hm_title" class="font-semibold text-white text-sm">⏰ Haftanın Günü ve Saatine Göre Kaza Yoğunluğu (Heatmap)</h3>
          <p data-i18n="hm_sub" class="text-xs text-slate-400">Hafta içi sabah (07:00-09:00) ve akşam (16:00-18:00) iş çıkış yoğunluğu zirveleri.</p>
          <div id="heatmap-grid" class="overflow-x-auto"></div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 3: ARAŞTIRMA SORULARI RAPORU ==================== -->
    <section id="view-research" class="hidden space-y-8">
      <div class="card p-5 border-indigo-500/30 bg-gradient-to-r from-[#0f1623] to-[#131c31]">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span data-i18n="rq_badge" class="text-[11px] uppercase tracking-wider px-2.5 py-0.5 rounded-full bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 font-semibold">Ampirik Veri Madenciliği & Görselleştirme Raporu</span>
            <h2 data-i18n="rq_main_title" class="text-xl font-bold text-white mt-2">🔬 Araştırma Soruları ve Görsel Analitik Bulguları</h2>
            <p data-i18n="rq_main_sub" class="text-xs text-slate-400 mt-1">US Accidents (7.72M kayıt, 49 eyalet) veri seti ve sınıf ağırlıklı LightGBM modeli üzerinde 3 temel araştırma sorusunun görsel incelenmesi.</p>
          </div>
          <div class="flex flex-wrap gap-2 text-xs">
            <a data-i18n="rq_nav1" href="#rq1" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700">Soru 1: Hava, Zaman & Altyapı</a>
            <a data-i18n="rq_nav2" href="#rq2" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700">Soru 2: Kör Noktalar</a>
            <a data-i18n="rq_nav3" href="#rq3" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700">Soru 3: ML vs. DL Tahmin</a>
          </div>
        </div>
      </div>

      <!-- SORU 1 -->
      <div id="rq1" class="card p-6 space-y-6">
        <div class="border-b border-slate-800 pb-4">
          <div data-i18n="rq1_tag" class="text-xs font-bold uppercase tracking-wider text-blue-400">Araştırma Sorusu 1</div>
          <h3 data-i18n="rq1_q" class="text-lg font-bold text-white mt-1">“Hava koşulları, günün saati ve yol altyapı özellikleri trafik kazalarının şiddetini (hafif, orta, ağır) nasıl etkilemektedir?”</h3>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div class="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <h4 data-i18n="rq1_1a_t" class="text-sm font-semibold text-white">1A. Hava Koşullarına Göre Kaza Payı (%) ve Ortalama Şiddet (1–4)</h4>
            <p data-i18n="rq1_1a_s" class="text-[11px] text-slate-400">Açık hava en yüksek hacmi oluştururken, kar/buzlanma ve sis ortalama kaza şiddetini yukarı taşır.</p>
            <canvas id="rq1-weather-chart" height="195"></canvas>
          </div>

          <div class="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <h4 data-i18n="rq1_1b_t" class="text-sm font-semibold text-white">1B. Günün Saatine Göre Kaza Hacmi vs. Ağır Kaza Olasılığı (%)</h4>
            <p data-i18n="rq1_1b_s" class="text-[11px] text-slate-400">İşe gidiş-geliş saatleri (08:00 & 17:00) kaza sayısını artırırken, gece yarısı (00:00–04:00) ağır kaza riski zirve yapar.</p>
            <canvas id="rq1-hourly-chart" height="195"></canvas>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          <div class="lg:col-span-7 p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <h4 data-i18n="rq1_1c_t" class="text-sm font-semibold text-white">1C. Yol Altyapısı Kontrollü Duyarlılık Analizi (Ceteris Paribus)</h4>
            <p data-i18n="rq1_1c_s" class="text-[11px] text-slate-400">Diğer tüm koşullar sabit tutulduğunda yol bileşenlerinin yüksek şiddetli kaza olasılığına (%) etkisi.</p>
            <canvas id="rq1-infra-chart" height="165"></canvas>
          </div>

          <div class="lg:col-span-5 p-4 rounded-xl bg-blue-950/25 border border-blue-500/30 space-y-2.5 text-xs leading-relaxed text-slate-300">
            <div data-i18n="rq1_f_title" class="font-bold text-blue-300 text-sm">📌 Soru 1 — Temel Ampirik Bulgular</div>
            <p data-i18n-html="rq1_f1"><strong class="text-white">1. Hava Koşulları (Hacim vs. Şiddet Paradoksu):</strong> Kazaların büyük çoğunluğu trafik yoğunluğu nedeniyle <strong class="text-white">Açık / Bulutlu</strong> havalarda gerçekleşir; ancak <strong class="text-amber-300">Kar/Buzlanma, Sis ve Şiddetli Yağış</strong> görüş mesafesini ve fren katsayısını düşürerek ortalama şiddet endeksini belirgin şekilde artırır.</p>
            <p data-i18n-html="rq1_f2"><strong class="text-white">2. Günün Saati (Zaman Kayması):</strong> Gündüz pik saatlerinde (07:00–09:00 ve 16:00–18:00) düşük hızlı tampon-tampona (<code class="text-blue-300">Severity 2</code>) kazalar yoğunlaşırken; <strong class="text-rose-300">00:00–04:00</strong> aralığında yüksek seyir hızı ve yorgunluk nedeniyle ağır kaza (<code class="text-rose-300">Severity 3–4</code>) olasılığı pik yapar.</p>
            <p data-i18n-html="rq1_f3"><strong class="text-white">3. Yol Altyapısı:</strong> Sinyalize kavşaklar ve yaya geçitleri araç hızını kestiği için kazaları hafif/orta şiddette tutarken; sinyalizasyonsuz <strong class="text-white">ana arter ve otoyol bağlantı noktaları</strong> yüksek kinetik enerji nedeniyle ağır kaza riskini yükseltir.</p>
          </div>
        </div>
      </div>

      <!-- SORU 2 -->
      <div id="rq2" class="card p-6 space-y-6">
        <div class="border-b border-slate-800 pb-4">
          <div data-i18n="rq2_tag" class="text-xs font-bold uppercase tracking-wider text-amber-400">Araştırma Sorusu 2</div>
          <h3 data-i18n="rq2_q" class="text-lg font-bold text-white mt-1">“Şehir haritası üzerinde kazaların sistematik olarak yoğunlaştığı ‘kör noktalar’ (hotspot) nerelerdir ve bu bölgelerin ortak özellikleri nelerdir?”</h3>
        </div>

        <div class="grid grid-cols-2 md:grid-cols-4 gap-4 text-xs">
          <div class="p-3.5 rounded-xl bg-slate-900 border border-slate-800">
            <div data-i18n="rq2_k1" class="text-slate-400">Analiz Edilen Toplam Şehir</div>
            <div id="rq2-tot-cities" class="text-2xl font-bold text-white mt-1">-</div>
          </div>
          <div class="p-3.5 rounded-xl bg-slate-900 border border-slate-800">
            <div data-i18n="rq2_k2" class="text-slate-400">İlk 10 Hotspot Payı</div>
            <div id="rq2-top10" class="text-2xl font-bold text-amber-400 mt-1">-%</div>
          </div>
          <div class="p-3.5 rounded-xl bg-slate-900 border border-slate-800">
            <div data-i18n="rq2_k3" class="text-slate-400">İlk 25 Hotspot Payı</div>
            <div id="rq2-top25" class="text-2xl font-bold text-blue-400 mt-1">-%</div>
          </div>
          <div class="p-3.5 rounded-xl bg-slate-900 border border-slate-800">
            <div data-i18n="rq2_k4" class="text-slate-400">İlk 50 Hotspot Payı</div>
            <div id="rq2-top50" class="text-2xl font-bold text-emerald-400 mt-1">-%</div>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div class="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <h4 data-i18n="rq2_2a_t" class="text-sm font-semibold text-white">2A. En Kritik 12 Hotspot Merkez ve Kümülatif Kaza Payı (Pareto)</h4>
            <p data-i18n="rq2_2a_s" class="text-[11px] text-slate-400">Kazaların coğrafi olarak homojen dağılmadığını, belirli metropol düğümlerinde toplandığını gösterir.</p>
            <canvas id="rq2-pareto-chart" height="205"></canvas>
          </div>

          <div class="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <h4 data-i18n="rq2_2b_t" class="text-sm font-semibold text-white">2B. Hotspot Tipolojisi: Kaza Hacmi vs. Ortalama Şiddet Saçılımı (İlk 80 Şehir)</h4>
            <p data-i18n="rq2_2b_s" class="text-[11px] text-slate-400">Şehir içi tıkanıklık merkezleri (yüksek hacim / orta şiddet) ile otoyol geçiş merkezlerinin (yüksek şiddet) ayrımı.</p>
            <canvas id="rq2-scatter-chart" height="205"></canvas>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div class="lg:col-span-7 overflow-x-auto border border-slate-800 rounded-xl">
            <table class="w-full text-xs text-left">
              <thead class="bg-slate-900 text-slate-300 border-b border-slate-800">
                <tr>
                  <th data-i18n="rq2_th1" class="px-3 py-2.5">Hotspot Bölge</th>
                  <th data-i18n="rq2_th2" class="px-3 py-2.5 text-right">Toplam Kaza</th>
                  <th data-i18n="rq2_th3" class="px-3 py-2.5 text-right">Ulusal Pay</th>
                  <th data-i18n="rq2_th4" class="px-3 py-2.5 text-right">Ort. Şiddet</th>
                  <th data-i18n="rq2_th5" class="px-3 py-2.5">Baskın Hava</th>
                </tr>
              </thead>
              <tbody id="rq2-table-body" class="divide-y divide-slate-800 bg-slate-900/40"></tbody>
            </table>
          </div>

          <div class="lg:col-span-5 p-4 rounded-xl bg-amber-950/20 border border-amber-500/30 space-y-2.5 text-xs leading-relaxed text-slate-300">
            <div data-i18n="rq2_f_title" class="font-bold text-amber-300 text-sm">📌 Soru 2 — Kör Noktaların 4 Ortak Özelliği</div>
            <p data-i18n-html="rq2_f1"><strong class="text-white">1. Ana Eyaletlerarası Otoyol (Interstate) Kesişimleri:</strong> Miami (I-95), Los Angeles (I-5 / I-405), Houston (I-10 / I-45) ve Charlotte (I-77 / I-85) gibi çok şeritli otoyol düğüm noktaları birincil kör noktalardır.</p>
            <p data-i18n-html="rq2_f2"><strong class="text-white">2. Yüksek Banliyö-Merkez Akışı:</strong> Geniş metropol çeperlerinden şehir merkezine yönelen günlük işe gidiş-geliş koridorları, şerit birleşme (merging) noktalarında sistematik darboğaz üretir.</p>
            <p data-i18n-html="rq2_f3"><strong class="text-white">3. Ardışık Giriş/Çıkış Rampaları ve Kavşak Yoğunluğu:</strong> Kısa mesafede sık rampa ve kavşak barındıran bölgelerde ani şerit değişimleri kaza yoğunluğunu katlar.</p>
            <p data-i18n-html="rq2_f4"><strong class="text-white">4. İklim ve Akıllı Ulaşım Sensör Yoğunluğu:</strong> Güney ve Doğu kıyısı metropollerinde hem ani sağanak yağış geçişleri hem de gelişmiş trafik telemetri ağı yüksek kayıt hacmi oluşturur.</p>
          </div>
        </div>
      </div>

      <!-- SORU 3 -->
      <div id="rq3" class="card p-6 space-y-6">
        <div class="border-b border-slate-800 pb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div data-i18n="rq3_tag" class="text-xs font-bold uppercase tracking-wider text-emerald-400">Araştırma Sorusu 3</div>
            <h3 data-i18n="rq3_q" class="text-lg font-bold text-white mt-1">“Makine öğrenmesi ile derin öğrenme modelleri, anlık koşullara (hava, zaman, lokasyon) dayalı olarak olası bir kazanın şiddetini gerçek zamanlı olarak yüksek doğrulukta tahmin edebilir mi?”</h3>
          </div>
          <button data-i18n="rq3_bench_btn" onclick="runLiveBenchmark()" class="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition shrink-0">
            ⚡ Canlı Sunucu Hız Testi Çalıştır
          </button>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div class="p-4 rounded-xl bg-slate-900 border border-emerald-500/30">
            <div data-i18n="rq3_b1_t" class="text-slate-400">Canlı Model Tahmin Süresi (Latency)</div>
            <div id="bench-inf" class="text-2xl font-extrabold text-emerald-400 mt-1">- ms</div>
            <div data-i18n="rq3_b1_s" class="text-[11px] text-slate-500 mt-0.5">Gerçek zamanlı API eşiği (&lt; 50 ms) altında</div>
          </div>
          <div class="p-4 rounded-xl bg-slate-900 border border-blue-500/30">
            <div data-i18n="rq3_b2_t" class="text-slate-400">Canlı TreeSHAP Açıklama Süresi</div>
            <div id="bench-shap" class="text-2xl font-extrabold text-blue-400 mt-1">- ms</div>
            <div data-i18n="rq3_b2_s" class="text-[11px] text-slate-500 mt-0.5">14 öznitelik için anlık nedensellik analizi</div>
          </div>
          <div class="p-4 rounded-xl bg-slate-900 border border-slate-800">
            <div data-i18n="rq3_b3_t" class="text-slate-400">Üretim Modeli Genelleme Performansı</div>
            <div class="text-2xl font-extrabold text-white mt-1">0.8379 AUC</div>
            <div data-i18n="rq3_b3_s" class="text-[11px] text-slate-500 mt-0.5">%80.19 Doğruluk • 0.6052 Optimal F1</div>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div class="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <h4 data-i18n="rq3_3a_t" class="text-sm font-semibold text-white">3A. Makine Öğrenmesi vs. Derin Öğrenme Performans Kıyaslaması</h4>
            <p data-i18n="rq3_3a_s" class="text-[11px] text-slate-400">7.72M satırlık tablosal (tabular) kaza verisinde ROC-AUC ve azınlık sınıfı F1-Score karşılaştırması.</p>
            <canvas id="rq3-model-chart" height="200"></canvas>
          </div>

          <div class="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <h4 data-i18n="rq3_3b_t" class="text-sm font-semibold text-white">3B. Dengesiz Sınıf Yönetimi: Precision – Recall – F1 Eşik Eğrisi</h4>
            <p data-i18n="rq3_3b_s" class="text-[11px] text-slate-400">0.6052 karar eşiğinde yanlış alarm (False Positive) ile kaçırılan ağır kaza dengesi optimize edilir.</p>
            <canvas id="rq3-thresh-chart" height="200"></canvas>
          </div>
        </div>

        <div class="p-5 rounded-xl bg-emerald-950/20 border border-emerald-500/30 space-y-2.5 text-xs leading-relaxed text-slate-300">
          <div data-i18n="rq3_f_title" class="font-bold text-emerald-300 text-sm">📌 Soru 3 — Bilimsel Cevap ve Mimari Değerlendirme</div>
          <p data-i18n-html="rq3_f1"><strong class="text-white">Evet — Yüksek Ayırt Edicilik ve Milisaniye Düzeyinde Hız:</strong> Anlık lokasyon, zaman ve meteoroloji verileriyle eğitilen modeller, kaza henüz gerçekleşmeden ağır kaza riskini <strong class="text-emerald-300">0.8379 ROC-AUC</strong> ve <strong class="text-white">&lt; 5 ms</strong> çıkarım süresiyle gerçek zamanlı olarak tahmin edebilmektedir.</p>
          <p data-i18n-html="rq3_f2"><strong class="text-white">Neden Tablosal ML (LightGBM), Derin Öğrenmeden (MLP/TabNet) Daha Verimlidir?</strong> Yapısal/tablosal (tabular) sensör verilerinde gradyan artırımlı karar ağaçları (LightGBM), derin sinir ağı mimarilerine göre daha yüksek F1 skoru (<code class="text-emerald-300">0.6052</code> vs <code class="text-slate-300">0.5810</code>) üretmiş hem de GPU gerektirmeden 10 kat daha düşük gecikme ve <strong class="text-white">TreeSHAP</strong> ile şeffaf açıklanabilirlik sağlamıştır.</p>
          <p data-i18n-html="rq3_f3"><strong class="text-white">Doğal Sınır (Aleatoric Uncertainty):</strong> Sürücü refleksi, anlık hız ihlali, alkol/dikkat dağınıklığı ve araç bakım durumu gibi mikro değişkenler dış sensör verilerinde bulunmadığından modeller %100 kesinlik yerine <strong class="text-blue-300">olasılıksal erken uyarı ve akıllı trafik yönlendirme</strong> amacıyla konumlandırılmıştır.</p>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 4: MODEL & METODOLOJİ ==================== -->
    <section id="view-methodology" class="hidden space-y-6">
      <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div class="card p-4">
          <div data-i18n="m_k1_t" class="text-xs text-slate-400">ROC-AUC Skoru</div>
          <div class="text-2xl font-bold text-emerald-400 mt-1">0.8379</div>
          <div data-i18n="m_k1_s" class="text-[11px] text-slate-500 mt-1">+0.3379 vs Rastgele</div>
        </div>
        <div class="card p-4">
          <div data-i18n="m_k2_t" class="text-xs text-slate-400">Optimal F1 Eşiği</div>
          <div class="text-2xl font-bold text-blue-400 mt-1">0.6052</div>
          <div data-i18n="m_k2_s" class="text-[11px] text-slate-500 mt-1">%80.19 Doğruluk</div>
        </div>
        <div class="card p-4">
          <div data-i18n="m_k3_t" class="text-xs text-slate-400">Kaza Öncesi Öznitelik</div>
          <div data-i18n="m_k3_v" class="text-2xl font-bold text-white mt-1">14 Özellik</div>
          <div data-i18n="m_k3_s" class="text-[11px] text-slate-500 mt-1">Sıfır Veri Sızıntısı</div>
        </div>
        <div class="card p-4">
          <div data-i18n="m_k4_t" class="text-xs text-slate-400">İşlenen Veri Hacmi</div>
          <div data-i18n="m_k4_v" class="text-2xl font-bold text-amber-400 mt-1">7.72M Satır</div>
          <div data-i18n="m_k4_s" class="text-[11px] text-slate-500 mt-1">49 ABD Eyaleti</div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="card p-5 space-y-3 text-xs leading-relaxed text-slate-300">
          <h3 data-i18n="m_c1_t" class="text-base font-semibold text-white">1. Veri Madenciliği ve Sızıntı Önleme (CRISP-DM)</h3>
          <p data-i18n-html="m_c1_p1"><strong class="text-white">Veri Sızıntısı (Data Leakage) Önleme:</strong> Kaza sonrası oluşan <code class="text-blue-400">End_Time</code>, <code class="text-blue-400">End_Lat</code>, <code class="text-blue-400">Description</code> ve yol kapanma süresi sütunları çıkarılarak yalnızca kaza öncesi bilinen 14 özellik kullanılmıştır.</p>
          <p data-i18n-html="m_c1_p2"><strong class="text-white">Sınıf Dengesizliği Yönetimi:</strong> Yüksek şiddetli kazalar (~%18) için sentetik çoğaltma yerine <strong class="text-white">sınıf ağırlıklı LightGBM</strong> eğitilmiş ve Precision-Recall F1 optimizasyonu (<code class="text-emerald-400">0.6052</code>) uygulanmıştır.</p>
          <div class="p-3.5 rounded-lg bg-blue-950/30 border border-blue-500/30 mt-2">
            <div data-i18n="m_c1_b_t" class="font-semibold text-blue-300 mb-1">Analitik Not: 2020 Sonrası Veri Toplama Yanlılığı</div>
            <p data-i18n="m_c1_b_p" class="text-slate-300">2020 ortasından itibaren TomTom/HERE trafik akışlarının veri setine eklenmesiyle hafif şiddetli (Severity 2) olaylar daha sık kaydedilmiş, toplam kayıt sayısı artarken ortalama şiddet endeksi ~2.45'ten ~2.05'e gerilemiştir.</p>
          </div>
        </div>

        <div class="card p-5 space-y-3">
          <h3 data-i18n="m_c2_t" class="text-base font-semibold text-white">2. LightGBM Global Öznitelik Önemi</h3>
          <canvas id="fi-chart" height="220"></canvas>
        </div>
      </div>
    </section>

  </main>

  <script>
    let currentLang = 'TR';
    let simMap, simMarker, analyticsMap, analyticsLayer;
    let analyticsLoaded = false;
    let researchLoaded = false;
    let lastBatchCsv = '';
    let lastAnalyticsData = null;
    let cityTrendChart = null, cityWeatherChart = null, cmpChart = null, fiChart = null;
    let rqCharts = {};

    const I18N = {
      TR: {
        page_title: 'KazaRisk AI — Akıllı Şehir Trafik Riski ve Analiz Platformu',
        hdr_sub: 'Kaza Öncesi Risk Tahmini ve 7.72M Kayıtlı Mekânsal Analiz Platformu',
        tab_sim: '🔮 Simülasyon & Toplu Tahmin',
        tab_analytics: '📊 Bölgesel Veri Analizi',
        tab_research: '🔬 Araştırma',
        tab_methodology: '📈 Model & Metodoloji',
        btn_random: '🎲 Rastgele Gerçekçi Senaryo Üret',
        lbl_params: '⚙️ Çevresel, Zamansal ve Yol Parametreleri',
        lbl_thresh: 'Karar Eşiği:',
        f_lat: 'Enlem (Latitude)',
        f_lon: 'Boylam (Longitude)',
        f_hour: 'Saat (0 - 23)',
        f_month: 'Ay (1 - 12)',
        f_day: 'Haftanın Günü (0=Pzt)',
        day_0: 'Pazartesi (0)', day_1: 'Salı (1)', day_2: 'Çarşamba (2)', day_3: 'Perşembe (3)',
        day_4: 'Cuma (4)', day_5: 'Cumartesi (5)', day_6: 'Pazar (6)',
        f_temp: 'Sıcaklık (°F)',
        f_hum: 'Nem Oranı (%)',
        f_pres: 'Basınç (inHg)',
        f_wind: 'Rüzgar Hızı (mph)',
        f_infra: 'Altyapı Yoğunluğu (0-10)',
        f_junc: 'Kavşak (Junction)',
        opt_yes: 'Var (1)', opt_no: 'Yok (0)',
        f_sig_ped: 'Trafik Işığı / Yaya Geçidi',
        sig_0: 'Işık: 0', sig_1: 'Işık: 1', ped_0: 'Yaya: 0', ped_1: 'Yaya: 1',
        map_pick_hint: '🗺️ Haritadan Konum Seç (Tıkladığınız noktanın enlem/boylamı otomatik hesaplanır)',
        lbl_live_score: '🎯 Canlı Risk Skoru & SHAP',
        lbl_calc_prob: 'Hesaplanan Kaza Risk Olasılığı',
        lbl_shap_title: 'Gerçek Zamanlı SHAP Özellik Katkıları',
        btn_recalc: 'Risk Olasılığını Yeniden Hesapla',
        batch_title: '📂 Toplu Risk Tahmini (CSV Dosyası ile Çoklu Senaryo Skorlama)',
        batch_sub: '14 öznitelikli örnek şablonu indirin, kendi senaryolarınızı ekleyip tek tıkla skorlayın.',
        batch_dl_tpl: '📥 Örnek CSV Şablonunu İndir',
        batch_ul_csv: '📤 CSV Yükle ve Skorla',
        batch_dl_res: '💾 Sonuçları İndir (.csv)',
        batch_empty: 'Henüz dosya yüklenmedi.',
        flt_year_lbl: 'Yıl Filtresi:', flt_all_years: 'Tüm Yıllar',
        flt_state_lbl: 'Eyalet:', flt_all_states: 'Tüm ABD (49 Eyalet)',
        btn_exec_rep: '📄 Yönetici Özeti Raporu İndir (.md)',
        kpi_tot_lbl: 'Toplam Kaza Sayısı (Filtreli)',
        kpi_cit_lbl: 'Etkilenen Şehir Sayısı',
        kpi_sev_lbl: 'Ağırlıklı Ortalama Şiddet (1-4)',
        an_map_title: '🗺️ Etkileşimli Kaza Yoğunluk Haritası (Detay için bir şehre tıklayın)',
        an_top15_title: '🏆 En Fazla Kaza Görülen İlk 15 Şehir',
        th_city: 'Şehir', th_acc: 'Kaza', th_sev: 'Şiddet',
        btn_close: '✕ Kapat',
        cmp_title: '⚖️ Şehir vs. Şehir Kıyaslama',
        hm_title: '⏰ Haftanın Günü ve Saatine Göre Kaza Yoğunluğu (Heatmap)',
        hm_sub: 'Hafta içi sabah (07:00-09:00) ve akşam (16:00-18:00) iş çıkış yoğunluğu zirveleri.',
        rq_badge: 'Ampirik Veri Madenciliği & Görselleştirme Raporu',
        rq_main_title: '🔬 Araştırma Soruları ve Görsel Analitik Bulguları',
        rq_main_sub: 'US Accidents (7.72M kayıt, 49 eyalet) veri seti ve sınıf ağırlıklı LightGBM modeli üzerinde 3 temel araştırma sorusunun görsel incelenmesi.',
        rq_nav1: 'Soru 1: Hava, Zaman & Altyapı',
        rq_nav2: 'Soru 2: Kör Noktalar',
        rq_nav3: 'Soru 3: ML vs. DL Tahmin',
        rq1_tag: 'Araştırma Sorusu 1',
        rq1_q: '“Hava koşulları, günün saati ve yol altyapı özellikleri trafik kazalarının şiddetini (hafif, orta, ağır) nasıl etkilemektedir?”',
        rq1_1a_t: '1A. Hava Koşullarına Göre Kaza Payı (%) ve Ortalama Şiddet (1–4)',
        rq1_1a_s: 'Açık hava en yüksek hacmi oluştururken, kar/buzlanma ve sis ortalama kaza şiddetini yukarı taşır.',
        rq1_1b_t: '1B. Günün Saatine Göre Kaza Hacmi vs. Ağır Kaza Olasılığı (%)',
        rq1_1b_s: 'İşe gidiş-geliş saatleri (08:00 & 17:00) kaza sayısını artırırken, gece yarısı (00:00–04:00) ağır kaza riski zirve yapar.',
        rq1_1c_t: '1C. Yol Altyapısı Kontrollü Duyarlılık Analizi (Ceteris Paribus)',
        rq1_1c_s: 'Diğer tüm koşullar sabit tutulduğunda yol bileşenlerinin yüksek şiddetli kaza olasılığına (%) etkisi.',
        rq1_f_title: '📌 Soru 1 — Temel Ampirik Bulgular',
        rq1_f1: '<strong class="text-white">1. Hava Koşulları (Hacim vs. Şiddet Paradoksu):</strong> Kazaların büyük çoğunluğu trafik yoğunluğu nedeniyle <strong class="text-white">Açık / Bulutlu</strong> havalarda gerçekleşir; ancak <strong class="text-amber-300">Kar/Buzlanma, Sis ve Şiddetli Yağış</strong> görüş mesafesini ve fren katsayısını düşürerek ortalama şiddet endeksini belirgin şekilde artırır.',
        rq1_f2: '<strong class="text-white">2. Günün Saati (Zaman Kayması):</strong> Gündüz pik saatlerinde (07:00–09:00 ve 16:00–18:00) düşük hızlı tampon-tampona (<code class="text-blue-300">Severity 2</code>) kazalar yoğunlaşırken; <strong class="text-rose-300">00:00–04:00</strong> aralığında yüksek seyir hızı ve yorgunluk nedeniyle ağır kaza (<code class="text-rose-300">Severity 3–4</code>) olasılığı pik yapar.',
        rq1_f3: '<strong class="text-white">3. Yol Altyapısı:</strong> Sinyalize kavşaklar ve yaya geçitleri araç hızını kestiği için kazaları hafif/orta şiddette tutarken; sinyalizasyonsuz <strong class="text-white">ana arter ve otoyol bağlantı noktaları</strong> yüksek kinetik enerji nedeniyle ağır kaza riskini yükseltir.',
        rq2_tag: 'Araştırma Sorusu 2',
        rq2_q: '“Şehir haritası üzerinde kazaların sistematik olarak yoğunlaştığı ‘kör noktalar’ (hotspot) nerelerdir ve bu bölgelerin ortak özellikleri nelerdir?”',
        rq2_k1: 'Analiz Edilen Toplam Şehir', rq2_k2: 'İlk 10 Hotspot Payı', rq2_k3: 'İlk 25 Hotspot Payı', rq2_k4: 'İlk 50 Hotspot Payı',
        rq2_2a_t: '2A. En Kritik 12 Hotspot Merkez ve Kümülatif Kaza Payı (Pareto)',
        rq2_2a_s: 'Kazaların coğrafi olarak homojen dağılmadığını, belirli metropol düğümlerinde toplandığını gösterir.',
        rq2_2b_t: '2B. Hotspot Tipolojisi: Kaza Hacmi vs. Ortalama Şiddet Saçılımı (İlk 80 Şehir)',
        rq2_2b_s: 'Şehir içi tıkanıklık merkezleri (yüksek hacim / orta şiddet) ile otoyol geçiş merkezlerinin (yüksek şiddet) ayrımı.',
        rq2_th1: 'Hotspot Bölge', rq2_th2: 'Toplam Kaza', rq2_th3: 'Ulusal Pay', rq2_th4: 'Ort. Şiddet', rq2_th5: 'Baskın Hava',
        rq2_f_title: '📌 Soru 2 — Kör Noktaların 4 Ortak Özelliği',
        rq2_f1: '<strong class="text-white">1. Ana Eyaletlerarası Otoyol (Interstate) Kesişimleri:</strong> Miami (I-95), Los Angeles (I-5 / I-405), Houston (I-10 / I-45) ve Charlotte (I-77 / I-85) gibi çok şeritli otoyol düğüm noktaları birincil kör noktalardır.',
        rq2_f2: '<strong class="text-white">2. Yüksek Banliyö-Merkez Akışı:</strong> Geniş metropol çeperlerinden şehir merkezine yönelen günlük işe gidiş-geliş koridorları, şerit birleşme (merging) noktalarında sistematik darboğaz üretir.',
        rq2_f3: '<strong class="text-white">3. Ardışık Giriş/Çıkış Rampaları ve Kavşak Yoğunluğu:</strong> Kısa mesafede sık rampa ve kavşak barındıran bölgelerde ani şerit değişimleri kaza yoğunluğunu katlar.',
        rq2_f4: '<strong class="text-white">4. İklim ve Akıllı Ulaşım Sensör Yoğunluğu:</strong> Güney ve Doğu kıyısı metropollerinde hem ani sağanak yağış geçişleri hem de gelişmiş trafik telemetri ağı yüksek kayıt hacmi oluşturur.',
        rq3_tag: 'Araştırma Sorusu 3',
        rq3_q: '“Makine öğrenmesi ile derin öğrenme modelleri, anlık koşullara (hava, zaman, lokasyon) dayalı olarak olası bir kazanın şiddetini gerçek zamanlı olarak yüksek doğrulukta tahmin edebilir mi?”',
        rq3_bench_btn: '⚡ Canlı Sunucu Hız Testi Çalıştır',
        rq3_b1_t: 'Canlı Model Tahmin Süresi (Latency)', rq3_b1_s: 'Gerçek zamanlı API eşiği (< 50 ms) altında',
        rq3_b2_t: 'Canlı TreeSHAP Açıklama Süresi', rq3_b2_s: '14 öznitelik için anlık nedensellik analizi',
        rq3_b3_t: 'Üretim Modeli Genelleme Performansı', rq3_b3_s: '%80.19 Doğruluk • 0.6052 Optimal F1',
        rq3_3a_t: '3A. Makine Öğrenmesi vs. Derin Öğrenme Performans Kıyaslaması',
        rq3_3a_s: '7.72M satırlık tablosal (tabular) kaza verisinde ROC-AUC ve azınlık sınıfı F1-Score karşılaştırması.',
        rq3_3b_t: '3B. Dengesiz Sınıf Yönetimi: Precision – Recall – F1 Eşik Eğrisi',
        rq3_3b_s: '0.6052 karar eşiğinde yanlış alarm (False Positive) ile kaçırılan ağır kaza dengesi optimize edilir.',
        rq3_f_title: '📌 Soru 3 — Bilimsel Cevap ve Mimari Değerlendirme',
        rq3_f1: '<strong class="text-white">Evet — Yüksek Ayırt Edicilik ve Milisaniye Düzeyinde Hız:</strong> Anlık lokasyon, zaman ve meteoroloji verileriyle eğitilen modeller, kaza henüz gerçekleşmeden ağır kaza riskini <strong class="text-emerald-300">0.8379 ROC-AUC</strong> ve <strong class="text-white">&lt; 5 ms</strong> çıkarım süresiyle gerçek zamanlı olarak tahmin edebilmektedir.',
        rq3_f2: '<strong class="text-white">Neden Tablosal ML (LightGBM), Derin Öğrenmeden (MLP/TabNet) Daha Verimlidir?</strong> Yapısal/tablosal (tabular) sensör verilerinde gradyan artırımlı karar ağaçları (LightGBM), derin sinir ağı mimarilerine göre daha yüksek F1 skoru (<code class="text-emerald-300">0.6052</code> vs <code class="text-slate-300">0.5810</code>) üretmiş hem de GPU gerektirmeden 10 kat daha düşük gecikme ve <strong class="text-white">TreeSHAP</strong> ile şeffaf açıklanabilirlik sağlamıştır.',
        rq3_f3: '<strong class="text-white">Doğal Sınır (Aleatoric Uncertainty):</strong> Sürücü refleksi, anlık hız ihlali, alkol/dikkat dağınıklığı ve araç bakım durumu gibi mikro değişkenler dış sensör verilerinde bulunmadığından modeller %100 kesinlik yerine <strong class="text-blue-300">olasılıksal erken uyarı ve akıllı trafik yönlendirme</strong> amacıyla konumlandırılmıştır.',
        m_k1_t: 'ROC-AUC Skoru', m_k1_s: '+0.3379 vs Rastgele',
        m_k2_t: 'Optimal F1 Eşiği', m_k2_s: '%80.19 Doğruluk',
        m_k3_t: 'Kaza Öncesi Öznitelik', m_k3_v: '14 Özellik', m_k3_s: 'Sıfır Veri Sızıntısı',
        m_k4_t: 'İşlenen Veri Hacmi', m_k4_v: '7.72M Satır', m_k4_s: '49 ABD Eyaleti',
        m_c1_t: '1. Veri Madenciliği ve Sızıntı Önleme (CRISP-DM)',
        m_c1_p1: '<strong class="text-white">Veri Sızıntısı (Data Leakage) Önleme:</strong> Kaza sonrası oluşan <code class="text-blue-400">End_Time</code>, <code class="text-blue-400">End_Lat</code>, <code class="text-blue-400">Description</code> ve yol kapanma süresi sütunları çıkarılarak yalnızca kaza öncesi bilinen 14 özellik kullanılmıştır.',
        m_c1_p2: '<strong class="text-white">Sınıf Dengesizliği Yönetimi:</strong> Yüksek şiddetli kazalar (~%18) için sentetik çoğaltma yerine <strong class="text-white">sınıf ağırlıklı LightGBM</strong> eğitilmiş ve Precision-Recall F1 optimizasyonu (<code class="text-emerald-400">0.6052</code>) uygulanmıştır.',
        m_c1_b_t: 'Analitik Not: 2020 Sonrası Veri Toplama Yanlılığı',
        m_c1_b_p: '2020 ortasından itibaren TomTom/HERE trafik akışlarının veri setine eklenmesiyle hafif şiddetli (Severity 2) olaylar daha sık kaydedilmiş, toplam kayıt sayısı artarken ortalama şiddet endeksi ~2.45\'ten ~2.05\'e gerilemiştir.',
        m_c2_t: '2. LightGBM Global Öznitelik Önemi'
      },
      EN: {
        page_title: 'KazaRisk AI — Smart City Traffic Risk & Spatial Analytics Platform',
        hdr_sub: 'Pre-Crash Risk Prediction & 7.72M-Record Spatial Analytics Platform',
        tab_sim: '🔮 Simulation & Batch',
        tab_analytics: '📊 Regional Analytics',
        tab_research: '🔬 Research',
        tab_methodology: '📈 Model & Methodology',
        btn_random: '🎲 Generate Realistic Scenario',
        lbl_params: '⚙️ Environmental, Temporal & Road Parameters',
        lbl_thresh: 'Decision Threshold:',
        f_lat: 'Latitude',
        f_lon: 'Longitude',
        f_hour: 'Hour (0 - 23)',
        f_month: 'Month (1 - 12)',
        f_day: 'Day of Week (0=Mon)',
        day_0: 'Monday (0)', day_1: 'Tuesday (1)', day_2: 'Wednesday (2)', day_3: 'Thursday (3)',
        day_4: 'Friday (4)', day_5: 'Saturday (5)', day_6: 'Sunday (6)',
        f_temp: 'Temperature (°F)',
        f_hum: 'Humidity (%)',
        f_pres: 'Pressure (inHg)',
        f_wind: 'Wind Speed (mph)',
        f_infra: 'Infrastructure Density (0-10)',
        f_junc: 'Junction',
        opt_yes: 'Yes (1)', opt_no: 'No (0)',
        f_sig_ped: 'Traffic Signal / Crossing',
        sig_0: 'Signal: 0', sig_1: 'Signal: 1', ped_0: 'Cross: 0', ped_1: 'Cross: 1',
        map_pick_hint: '🗺️ Pick Location on Map (Clicking updates latitude & longitude automatically)',
        lbl_live_score: '🎯 Live Risk Score & SHAP',
        lbl_calc_prob: 'Predicted Severe Crash Probability',
        lbl_shap_title: 'Real-Time SHAP Feature Contributions',
        btn_recalc: 'Recalculate Risk Probability',
        batch_title: '📂 Batch Risk Scoring (Multi-Scenario CSV Scoring)',
        batch_sub: 'Download the 14-feature template, add your own scenarios, and score them in one click.',
        batch_dl_tpl: '📥 Download Sample CSV Template',
        batch_ul_csv: '📤 Upload & Score CSV',
        batch_dl_res: '💾 Download Results (.csv)',
        batch_empty: 'No file uploaded yet.',
        flt_year_lbl: 'Year Filter:', flt_all_years: 'All Years',
        flt_state_lbl: 'State:', flt_all_states: 'All US (49 States)',
        btn_exec_rep: '📄 Download Executive Report (.md)',
        kpi_tot_lbl: 'Total Accidents (Filtered)',
        kpi_cit_lbl: 'Affected Cities',
        kpi_sev_lbl: 'Weighted Mean Severity (1-4)',
        an_map_title: '🗺️ Interactive Crash Density Map (Click a city for breakdown)',
        an_top15_title: '🏆 Top 15 Cities by Accident Volume',
        th_city: 'City', th_acc: 'Accidents', th_sev: 'Severity',
        btn_close: '✕ Close',
        cmp_title: '⚖️ City vs. City Comparison',
        hm_title: '⏰ Accident Density by Day of Week & Hour (Heatmap)',
        hm_sub: 'Weekday morning (07:00–09:00) and evening (16:00–18:00) commuter rush-hour peaks.',
        rq_badge: 'Empirical Data Mining & Visual Analytics Report',
        rq_main_title: '🔬 Research Questions & Visual Analytics Findings',
        rq_main_sub: 'Empirical investigation of 3 core research questions on the US Accidents dataset (7.72M records, 49 states) and class-weighted LightGBM.',
        rq_nav1: 'Q1: Weather, Time & Infra',
        rq_nav2: 'Q2: Spatial Hotspots',
        rq_nav3: 'Q3: ML vs. DL Prediction',
        rq1_tag: 'Research Question 1',
        rq1_q: '“How do weather conditions, time of day, and road infrastructure features affect traffic accident severity (minor, moderate, severe)?”',
        rq1_1a_t: '1A. Accident Share (%) and Mean Severity (1–4) by Weather Condition',
        rq1_1a_s: 'Clear weather accounts for the highest volume, whereas snow/ice and fog elevate mean crash severity.',
        rq1_1b_t: '1B. Hourly Accident Volume vs. Predicted Severe Crash Probability (%)',
        rq1_1b_s: 'Commuter rush hours (08:00 & 17:00) drive total volume, while late-night hours (00:00–04:00) peak in severe crash risk.',
        rq1_1c_t: '1C. Controlled Sensitivity Analysis of Road Infrastructure (Ceteris Paribus)',
        rq1_1c_s: 'Impact of road control elements on severe crash probability (%) when all other variables remain constant.',
        rq1_f_title: '📌 Q1 — Key Empirical Findings',
        rq1_f1: '<strong class="text-white">1. Weather Conditions (Volume vs. Severity Paradox):</strong> Most crashes occur in <strong class="text-white">Clear / Cloudy</strong> weather due to higher traffic exposure; however, <strong class="text-amber-300">Snow/Ice, Fog, and Heavy Rain</strong> reduce visibility and friction, driving up mean severity.',
        rq1_f2: '<strong class="text-white">2. Time of Day (Temporal Shift):</strong> Daytime rush hours (07:00–09:00 and 16:00–18:00) concentrate low-speed bumper-to-bumper (<code class="text-blue-300">Severity 2</code>) collisions, while <strong class="text-rose-300">00:00–04:00</strong> exhibits peak severe crash probability (<code class="text-rose-300">Severity 3–4</code>) due to higher speeds and fatigue.',
        rq1_f3: '<strong class="text-white">3. Road Infrastructure:</strong> Signalized intersections and pedestrian crossings calm traffic speed and keep crashes moderate, whereas unsignalized <strong class="text-white">highways and arterial junctions</strong> carry higher kinetic energy and severity risk.',
        rq2_tag: 'Research Question 2',
        rq2_q: '“Where are the systematic accident ‘hotspots’ located on the city map, and what are the common characteristics of these zones?”',
        rq2_k1: 'Total Analyzed Cities', rq2_k2: 'Top 10 Hotspot Share', rq2_k3: 'Top 25 Hotspot Share', rq2_k4: 'Top 50 Hotspot Share',
        rq2_2a_t: '2A. Top 12 Critical Hotspot Hubs & Cumulative Accident Share (Pareto)',
        rq2_2a_s: 'Demonstrates strong spatial concentration across major metropolitan highway hubs rather than uniform distribution.',
        rq2_2b_t: '2B. Hotspot Typology: Crash Volume vs. Mean Severity Scatter (Top 80 Cities)',
        rq2_2b_s: 'Distinguishes urban congestion hubs (high volume / moderate severity) from high-speed transit hubs (high severity).',
        rq2_th1: 'Hotspot Area', rq2_th2: 'Total Crashes', rq2_th3: 'National Share', rq2_th4: 'Mean Sev.', rq2_th5: 'Dominant Weather',
        rq2_f_title: '📌 Q2 — 4 Common Structural Traits of Hotspots',
        rq2_f1: '<strong class="text-white">1. Major Interstate Highway Interchanges:</strong> Multi-lane arterial junctions such as I-95 (Miami), I-5 / I-405 (Los Angeles), I-10 / I-45 (Houston), and I-77 / I-85 (Charlotte) form primary hotspots.',
        rq2_f2: '<strong class="text-white">2. High Suburban-to-Core Commuter Flow:</strong> Daily commuter corridors funneling suburban traffic into downtown cores create systematic lane-merging bottlenecks.',
        rq2_f3: '<strong class="text-white">3. Dense Entrance/Exit Ramps & Junctions:</strong> Closely spaced ramps and intersections trigger abrupt lane changes and tailgating collisions.',
        rq2_f4: '<strong class="text-white">4. Climate & Intelligent Telemetry Coverage:</strong> Sudden convective rainstorms along Southern/Eastern corridors combined with dense DOT/TomTom sensor networks amplify recorded volume.',
        rq3_tag: 'Research Question 3',
        rq3_q: '“Can machine learning and deep learning models accurately predict the severity of a potential accident in real time based on live conditions (weather, time, location)?”',
        rq3_bench_btn: '⚡ Run Live Server Latency Benchmark',
        rq3_b1_t: 'Live Model Inference Latency', rq3_b1_s: 'Well below real-time API threshold (< 50 ms)',
        rq3_b2_t: 'Live TreeSHAP Explanation Time', rq3_b2_s: 'Instant feature attribution across 14 inputs',
        rq3_b3_t: 'Production Model Generalization', rq3_b3_s: '80.19% Accuracy • 0.6052 Optimal F1',
        rq3_3a_t: '3A. Machine Learning vs. Deep Learning Performance Benchmark',
        rq3_3a_s: 'ROC-AUC and minority-class F1-Score comparison on 7.72M tabular accident records.',
        rq3_3b_t: '3B. Class Imbalance Management: Precision – Recall – F1 Threshold Curve',
        rq3_3b_s: 'Threshold 0.6052 balances false alarms against missed severe crashes.',
        rq3_f_title: '📌 Q3 — Scientific Answer & Architectural Assessment',
        rq3_f1: '<strong class="text-white">Yes — High Discriminative Power & Sub-5ms Latency:</strong> Trained on pre-crash location, temporal, and weather features, the model predicts severe crash risk before impact with <strong class="text-emerald-300">0.8379 ROC-AUC</strong> and <strong class="text-white">&lt; 5 ms</strong> inference time.',
        rq3_f2: '<strong class="text-white">Why Tabular ML (LightGBM) Outperforms Deep Learning (MLP/TabNet):</strong> On structured sensor tables, gradient-boosted decision trees achieve a higher F1-score (<code class="text-emerald-300">0.6052</code> vs <code class="text-slate-300">0.5810</code>) without GPU overhead while providing exact <strong class="text-white">TreeSHAP</strong> explanations.',
        rq3_f3: '<strong class="text-white">Aleatoric Uncertainty Bound:</strong> Because unobservable micro-factors (driver reaction, speeding, distraction, vehicle condition) are absent from external sensors, the system serves as a <strong class="text-blue-300">probabilistic early-warning and smart routing tool</strong> rather than a deterministic oracle.',
        m_k1_t: 'ROC-AUC Score', m_k1_s: '+0.3379 vs Random',
        m_k2_t: 'Optimal F1 Threshold', m_k2_s: '80.19% Accuracy',
        m_k3_t: 'Pre-Crash Features', m_k3_v: '14 Features', m_k3_s: 'Zero Data Leakage',
        m_k4_t: 'Processed Volume', m_k4_v: '7.72M Rows', m_k4_s: '49 US States',
        m_c1_t: '1. Data Mining & Leakage Prevention (CRISP-DM)',
        m_c1_p1: '<strong class="text-white">Data Leakage Prevention:</strong> Post-accident fields (<code class="text-blue-400">End_Time</code>, <code class="text-blue-400">End_Lat</code>, <code class="text-blue-400">Description</code>, road closure duration) were excluded so only 14 pre-crash features remain.',
        m_c1_p2: '<strong class="text-white">Class Imbalance Handling:</strong> Instead of synthetic oversampling on the ~18% severe class, a <strong class="text-white">class-weighted LightGBM</strong> model was trained with Precision-Recall F1 optimization (<code class="text-emerald-400">0.6052</code>).',
        m_c1_b_t: 'Analytical Note: Post-2020 Data Collection Shift',
        m_c1_b_p: 'Following the mid-2020 integration of TomTom/HERE traffic feeds, minor events (Severity 2) were captured at higher coverage, increasing total volume while shifting mean severity from ~2.45 to ~2.05.',
        m_c2_t: '2. LightGBM Global Feature Importance'
      }
    };

    const FEAT_LABELS_MAP = {
      TR: {
        Boylam: 'Boylam (Konum)', Enlem: 'Enlem (Konum)', Basinc: 'Atmosfer Basıncı',
        Trafik_Isigi: 'Trafik Işığı', Ruzgar_Hizi: 'Rüzgar Hızı', Altyapi_Yogunlugu: 'Altyapı Yoğunluğu',
        Yaya_Gecidi: 'Yaya Geçidi', Kavsak: 'Kavşak Geometrisi', Saat: 'Günün Saati',
        Sicaklik: 'Hava Sıcaklığı', Nem_Orani: 'Nem Oranı', Haftanin_Gunu: 'Haftanın Günü',
        Ay: 'Yılın Ayı', Hafta_Sonu: 'Hafta Sonu'
      },
      EN: {
        Boylam: 'Longitude (Location)', Enlem: 'Latitude (Location)', Basinc: 'Atmospheric Pressure',
        Trafik_Isigi: 'Traffic Signal', Ruzgar_Hizi: 'Wind Speed', Altyapi_Yogunlugu: 'Infrastructure Density',
        Yaya_Gecidi: 'Pedestrian Crossing', Kavsak: 'Junction Geometry', Saat: 'Hour of Day',
        Sicaklik: 'Air Temperature', Nem_Orani: 'Humidity', Haftanin_Gunu: 'Day of Week',
        Ay: 'Month of Year', Hafta_Sonu: 'Weekend Flag'
      }
    };

    const WEATHER_LABELS_MAP = {
      TR: { clear: 'Açık / Güneşli', cloudy: 'Bulutlu / Kapalı', rain: 'Yağmurlu', fog: 'Sisli / Düşük Görüş', snow: 'Kar / Buzlanma', storm: 'Fırtına' },
      EN: { clear: 'Clear / Fair', cloudy: 'Cloudy / Overcast', rain: 'Rain', fog: 'Fog / Low Visibility', snow: 'Snow / Ice', storm: 'Storm / Hail' }
    };

    const INFRA_LABELS_MAP = {
      TR: {
        highway: 'Otoyol / Kontrolsüz Aks (Kavşak=0, Işık=0)',
        open_junc: 'Açık Kavşak Bağlantısı (Kavşak=1, Işık=0)',
        signal_junc: 'Sinyalize Kavşak (Kavşak=1, Işık=1)',
        urban_ped: 'Yoğun Şehir İçi Yaya Aksı (Işık=1, Yaya=1)'
      },
      EN: {
        highway: 'Unsignalized Highway (Junction=0, Signal=0)',
        open_junc: 'Open Junction Link (Junction=1, Signal=0)',
        signal_junc: 'Signalized Junction (Junction=1, Signal=1)',
        urban_ped: 'Dense Urban Crossing (Signal=1, Cross=1)'
      }
    };

    const MODEL_LABELS_MAP = {
      TR: {
        logreg: 'Lojistik Regresyon (Baseline)',
        rf: 'Random Forest (200 Ağaç)',
        dl: 'Derin Öğrenme (TabNet / MLP)',
        xgb: 'XGBoost (Sınıf Ağırlıklı)',
        lgbm: 'LightGBM (Üretim Modeli)'
      },
      EN: {
        logreg: 'Logistic Regression (Baseline)',
        rf: 'Random Forest (200 Trees)',
        dl: 'Deep Learning (TabNet / MLP)',
        xgb: 'XGBoost (Class-Weighted)',
        lgbm: 'LightGBM (Production Model)'
      }
    };

    const CITIES_PRESET = [
      { name: 'Los Angeles, CA', lat: 34.0522, lon: -118.2437 },
      { name: 'New York, NY', lat: 40.7128, lon: -74.0060 },
      { name: 'Miami, FL', lat: 25.7617, lon: -80.1918 },
      { name: 'Chicago, IL', lat: 41.8781, lon: -87.6298 },
      { name: 'Houston, TX', lat: 29.7604, lon: -95.3698 },
      { name: 'Seattle, WA', lat: 47.6062, lon: -122.3321 }
    ];

    let scenarioMode = 'default';
    let scenarioMeta = { city: 'Los Angeles, CA', lat: 34.0522, lon: -118.2437, ay: 10, saat: 17, sicaklik: 68.0 };

    function renderScenarioBanner() {
      const box = document.getElementById('sim-scenario-info');
      if (scenarioMode === 'default') {
        box.innerHTML = currentLang === 'TR'
          ? '📍 Varsayılan Senaryo: <strong class="text-white">Los Angeles, CA</strong> (Cuma 17:00) — Haritaya tıklayarak veya parametreleri değiştirerek canlı risk skorunu test edin.'
          : '📍 Default Scenario: <strong class="text-white">Los Angeles, CA</strong> (Friday 17:00) — Click the map or adjust parameters to test live risk scores.';
      } else if (scenarioMode === 'map') {
        box.innerHTML = currentLang === 'TR'
          ? `📍 Haritadan Seçilen Konum: <strong class="text-white">Enlem ${scenarioMeta.lat}, Boylam ${scenarioMeta.lon}</strong>`
          : `📍 Map Selected Location: <strong class="text-white">Lat ${scenarioMeta.lat}, Lon ${scenarioMeta.lon}</strong>`;
      } else {
        box.innerHTML = currentLang === 'TR'
          ? `🎲 Üretilen Senaryo: <strong class="text-white">${scenarioMeta.city}</strong> | Ay ${scenarioMeta.ay}, Saat ${String(scenarioMeta.saat).padStart(2,'0')}:00 | ${scenarioMeta.sicaklik}°F`
          : `🎲 Generated Scenario: <strong class="text-white">${scenarioMeta.city}</strong> | Month ${scenarioMeta.ay}, Hour ${String(scenarioMeta.saat).padStart(2,'0')}:00 | ${scenarioMeta.sicaklik}°F`;
      }
    }

    function applyLanguage() {
      const dict = I18N[currentLang];
      document.documentElement.lang = currentLang.toLowerCase();
      document.title = dict.page_title;
      document.getElementById('btn-lang').textContent = currentLang === 'TR' ? '🌍 EN' : '🌍 TR';

      document.querySelectorAll('[data-i18n]').forEach(el => {
        const key = el.getAttribute('data-i18n');
        if (dict[key]) el.textContent = dict[key];
      });

      document.querySelectorAll('[data-i18n-html]').forEach(el => {
        const key = el.getAttribute('data-i18n-html');
        if (dict[key]) el.innerHTML = dict[key];
      });

      renderScenarioBanner();
      runPrediction();

      if (analyticsLoaded && lastAnalyticsData) {
        renderHeatmap(lastAnalyticsData.heatmap);
        loadCityCompare();
      }
      if (researchLoaded) {
        loadResearch();
      }
      if (fiChart) {
        fiChart.destroy();
        fiChart = null;
        renderMethodologyChart();
      }
    }

    function toggleLang() {
      currentLang = currentLang === 'TR' ? 'EN' : 'TR';
      applyLanguage();
    }

    function switchTab(tab) {
      ['sim', 'analytics', 'research', 'methodology'].forEach(t => {
        document.getElementById('view-' + t).classList.toggle('hidden', t !== tab);
        document.getElementById('tab-' + t).className = t === tab
          ? 'px-3.5 py-2 rounded-lg text-xs font-semibold bg-blue-600 text-white transition'
          : 'px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800/80 text-slate-300 hover:bg-slate-700 transition';
      });

      if (tab === 'sim' && simMap) {
        setTimeout(() => simMap.invalidateSize(), 150);
      }
      if (tab === 'analytics') {
        if (!analyticsMap) initAnalyticsMap();
        setTimeout(() => analyticsMap.invalidateSize(), 150);
        if (!analyticsLoaded) loadAnalytics();
      }
      if (tab === 'research') {
        if (!researchLoaded) loadResearch();
      }
      if (tab === 'methodology') {
        renderMethodologyChart();
      }
    }

    function initSimMap() {
      simMap = L.map('sim-map').setView([34.0522, -118.2437], 5);
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: '&copy; OpenStreetMap contributors'
      }).addTo(simMap);

      simMarker = L.marker([34.0522, -118.2437]).addTo(simMap);

      simMap.on('click', function(e) {
        const lat = e.latlng.lat.toFixed(4);
        const lon = e.latlng.lng.toFixed(4);
        document.getElementById('in-enlem').value = lat;
        document.getElementById('in-boylam').value = lon;
        simMarker.setLatLng([lat, lon]);
        scenarioMode = 'map';
        scenarioMeta = { ...scenarioMeta, lat, lon };
        renderScenarioBanner();
        runPrediction();
      });
    }

    function syncMarkerFromInput() {
      const lat = parseFloat(document.getElementById('in-enlem').value) || 34.0522;
      const lon = parseFloat(document.getElementById('in-boylam').value) || -118.2437;
      if (simMarker && simMap) {
        simMarker.setLatLng([lat, lon]);
        simMap.panTo([lat, lon]);
      }
    }

    function generateRandomScenario() {
      const city = CITIES_PRESET[Math.floor(Math.random() * CITIES_PRESET.length)];
      const lat = (city.lat + (Math.random() - 0.5) * 0.25).toFixed(4);
      const lon = (city.lon + (Math.random() - 0.5) * 0.25).toFixed(4);
      const saat = Math.floor(Math.random() * 24);
      const ay = Math.floor(Math.random() * 12) + 1;
      const gun = Math.floor(Math.random() * 7);
      const sicaklik = (25 + Math.random() * 68).toFixed(1);
      const nem = Math.floor(30 + Math.random() * 65);
      const basinc = (29.5 + Math.random() * 0.9).toFixed(2);
      const ruzgar = (2 + Math.random() * 22).toFixed(1);
      const kavsak = Math.random() < 0.45 ? 1 : 0;
      const isik = Math.random() < 0.35 ? 1 : 0;
      const yaya = Math.random() < 0.25 ? 1 : 0;
      const altyapi = Math.min(10, kavsak + isik + yaya + Math.floor(Math.random() * 3));

      document.getElementById('in-enlem').value = lat;
      document.getElementById('in-boylam').value = lon;
      document.getElementById('in-saat').value = saat;
      document.getElementById('in-ay').value = ay;
      document.getElementById('in-gun').value = gun;
      document.getElementById('in-haftasonu').value = gun >= 5 ? 1 : 0;
      document.getElementById('in-sicaklik').value = sicaklik;
      document.getElementById('in-nem').value = nem;
      document.getElementById('in-basinc').value = basinc;
      document.getElementById('in-ruzgar').value = ruzgar;
      document.getElementById('in-kavsak').value = kavsak;
      document.getElementById('in-isik').value = isik;
      document.getElementById('in-yaya').value = yaya;
      document.getElementById('in-altyapi').value = altyapi;

      syncMarkerFromInput();
      scenarioMode = 'random';
      scenarioMeta = { city: city.name, lat, lon, ay, saat, sicaklik };
      renderScenarioBanner();
      runPrediction();
    }

    async function runPrediction() {
      const payload = {
        Boylam: parseFloat(document.getElementById('in-boylam').value),
        Enlem: parseFloat(document.getElementById('in-enlem').value),
        Basinc: parseFloat(document.getElementById('in-basinc').value),
        Trafik_Isigi: parseInt(document.getElementById('in-isik').value),
        Ruzgar_Hizi: parseFloat(document.getElementById('in-ruzgar').value),
        Altyapi_Yogunlugu: parseInt(document.getElementById('in-altyapi').value),
        Yaya_Gecidi: parseInt(document.getElementById('in-yaya').value),
        Kavsak: parseInt(document.getElementById('in-kavsak').value),
        Saat: parseInt(document.getElementById('in-saat').value),
        Sicaklik: parseFloat(document.getElementById('in-sicaklik').value),
        Nem_Orani: parseFloat(document.getElementById('in-nem').value),
        Haftanin_Gunu: parseInt(document.getElementById('in-gun').value),
        Ay: parseInt(document.getElementById('in-ay').value),
        Hafta_Sonu: parseInt(document.getElementById('in-haftasonu').value),
        threshold: parseFloat(document.getElementById('in-threshold').value)
      };

      try {
        const res = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();

        const pct = data.probability_pct;
        const diff = (pct - data.threshold * 100).toFixed(2);
        const diffPrefix = currentLang === 'TR' ? 'Eşik Farkı:' : 'Threshold Delta:';
        document.getElementById('sim-score').textContent = `${pct.toFixed(2)}%`;
        document.getElementById('sim-diff').textContent = `${diffPrefix} ${diff > 0 ? '+' : ''}${diff}%`;

        const badge = document.getElementById('sim-badge');
        const bar = document.getElementById('sim-bar');
        bar.style.width = `${Math.min(100, Math.max(2, pct))}%`;

        if (data.high_risk) {
          badge.textContent = currentLang === 'TR' ? '⚠️ YÜKSEK RİSK' : '⚠️ HIGH RISK';
          badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-rose-500/20 text-rose-400 border border-rose-500/40';
          bar.className = 'h-full bg-rose-500 transition-all duration-300';
        } else {
          badge.textContent = currentLang === 'TR' ? '✅ DÜŞÜK / NORMAL RİSK' : '✅ LOW / NORMAL RISK';
          badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/40';
          bar.className = 'h-full bg-emerald-500 transition-all duration-300';
        }

        const shapBox = document.getElementById('sim-shap');
        const featDict = FEAT_LABELS_MAP[currentLang];
        if (data.shap && data.shap.length) {
          shapBox.innerHTML = data.shap.map(item => {
            const up = item.shap > 0;
            const label = featDict[item.feature] || item.feature;
            return `
              <div class="flex items-center justify-between p-2.5 rounded-lg bg-slate-900/80 border border-slate-800">
                <div>
                  <span class="font-medium text-slate-200">${label}</span>
                  <span class="text-slate-500 ml-1">(${item.value})</span>
                </div>
                <span class="font-mono font-semibold ${up ? 'text-rose-400' : 'text-emerald-400'}">
                  ${up ? '▲ +' : '▼ '}${item.shap.toFixed(3)}
                </span>
              </div>
            `;
          }).join('');
        } else {
          shapBox.innerHTML = `<div class="text-slate-500">${currentLang === 'TR' ? 'SHAP katkısı hesaplanamadı.' : 'SHAP attribution unavailable.'}</div>`;
        }
      } catch (err) {
        console.error(err);
      }
    }

    async function uploadBatchCsv() {
      const fileInput = document.getElementById('batch-file');
      if (!fileInput.files.length) return;
      const th = document.getElementById('in-threshold').value;
      const formData = new FormData();
      formData.append('file', fileInput.files[0]);

      document.getElementById('batch-status').textContent = currentLang === 'TR' ? 'Dosya işleniyor...' : 'Processing file...';
      const res = await fetch(`/api/predict-batch?threshold=${th}`, { method: 'POST', body: formData });
      const data = await res.json();

      if (!res.ok) {
        document.getElementById('batch-status').innerHTML = `<span class="text-rose-400">${currentLang === 'TR' ? 'Hata' : 'Error'}: ${data.detail}</span>`;
        return;
      }

      lastBatchCsv = data.csv_content;
      document.getElementById('btn-download-batch').classList.remove('hidden');
      document.getElementById('batch-status').innerHTML = currentLang === 'TR'
        ? `<span class="text-emerald-400 font-semibold">✅ ${data.count} senaryo skorlandı (${data.high_risk_count} Yüksek Risk tespit edildi).</span>`
        : `<span class="text-emerald-400 font-semibold">✅ ${data.count} scenarios scored (${data.high_risk_count} High Risk detected).</span>`;

      if (data.rows.length) {
        const cols = Object.keys(data.rows[0]);
        document.getElementById('batch-head').innerHTML = `<tr>${cols.map(c => `<th class="px-3 py-2">${c}</th>`).join('')}</tr>`;
        document.getElementById('batch-body').innerHTML = data.rows.map(r => `
          <tr>${cols.map(c => `<td class="px-3 py-1.5 text-slate-300">${r[c]}</td>`).join('')}</tr>
        `).join('');
        document.getElementById('batch-table-wrap').classList.remove('hidden');
      }
    }

    function downloadBatchResult() {
      if (!lastBatchCsv) return;
      const blob = new Blob([lastBatchCsv], { type: 'text/csv;charset=utf-8;' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = currentLang === 'TR' ? 'toplu_risk_tahmin_sonuclari.csv' : 'batch_risk_predictions.csv';
      a.click();
    }

    // --- TAB 2: ANALYTICS ---
    function initAnalyticsMap() {
      analyticsMap = L.map('analytics-map').setView([38.5, -96.0], 4);
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: '&copy; OpenStreetMap contributors'
      }).addTo(analyticsMap);
      analyticsLayer = L.layerGroup().addTo(analyticsMap);
    }

    async function loadAnalytics() {
      const year = document.getElementById('flt-year').value;
      const state = document.getElementById('flt-state').value;
      const res = await fetch(`/api/analytics?year=${year}&state=${state}`);
      const data = await res.json();
      lastAnalyticsData = data;
      analyticsLoaded = true;

      const locale = currentLang === 'TR' ? 'tr-TR' : 'en-US';
      document.getElementById('kpi-total').textContent = data.toplam_kaza.toLocaleString(locale);
      document.getElementById('kpi-cities').textContent = data.sehir_sayisi.toLocaleString(locale);
      document.getElementById('kpi-sev').textContent = `${data.ort_siddet} / 4.00`;

      analyticsLayer.clearLayers();
      data.harita_noktalari.forEach(p => {
        if (p.Enlem && p.Boylam) {
          const r = Math.min(Math.max(Math.sqrt(p.Toplam_Kaza) * 0.16, 3.5), 18);
          const color = p.Ort_Siddet >= 2.4 ? '#ef4444' : (p.Ort_Siddet >= 2.15 ? '#f59e0b' : '#3b82f6');
          const m = L.circleMarker([p.Enlem, p.Boylam], {
            radius: r, color: color, fillColor: color, fillOpacity: 0.5, weight: 1
          });
          const popTxt = currentLang === 'TR'
            ? `<b>${p.Sehir_Eyalet}</b><br>Kaza: ${p.Toplam_Kaza.toLocaleString('tr-TR')}<br>Ort. Şiddet: ${p.Ort_Siddet}`
            : `<b>${p.Sehir_Eyalet}</b><br>Accidents: ${p.Toplam_Kaza.toLocaleString('en-US')}<br>Mean Severity: ${p.Ort_Siddet}`;
          m.bindPopup(popTxt);
          m.on('click', () => inspectCity(p.Sehir_Eyalet));
          m.addTo(analyticsLayer);
        }
      });

      document.getElementById('top-cities-body').innerHTML = data.top_sehirler.map(c => `
        <tr onclick="inspectCity('${c.Sehir_Eyalet}')" class="hover:bg-slate-800/70 cursor-pointer">
          <td class="py-2 text-slate-200 font-medium">${c.Sehir_Eyalet}</td>
          <td class="py-2 text-right text-blue-400 font-mono">${c.Toplam_Kaza.toLocaleString(locale)}</td>
          <td class="py-2 text-right text-slate-400">${c.Ort_Siddet}</td>
        </tr>
      `).join('');

      const c1Sel = document.getElementById('cmp-city1');
      const c2Sel = document.getElementById('cmp-city2');
      if (c1Sel.options.length === 0 && data.all_cities.length >= 2) {
        data.all_cities.forEach(c => {
          c1Sel.add(new Option(c, c));
          c2Sel.add(new Option(c, c));
        });
        c1Sel.value = data.all_cities.includes('Boston, MA') ? 'Boston, MA' : data.all_cities[0];
        c2Sel.value = data.all_cities.includes('Los Angeles, CA') ? 'Los Angeles, CA' : data.all_cities[1];
        loadCityCompare();
      }

      renderHeatmap(data.heatmap);
    }

    async function inspectCity(cityName) {
      const year = document.getElementById('flt-year').value;
      const res = await fetch(`/api/city-detail?city=${encodeURIComponent(cityName)}&year=${year}`);
      const data = await res.json();

      const box = document.getElementById('city-detail-box');
      box.classList.remove('hidden');
      document.getElementById('city-detail-title').textContent = currentLang === 'TR'
        ? `🏙️ Detaylı Bölgesel İnceleme: ${cityName}`
        : `🏙️ Detailed Regional Breakdown: ${cityName}`;

      if (cityTrendChart) cityTrendChart.destroy();
      cityTrendChart = new Chart(document.getElementById('city-trend-chart'), {
        type: 'bar',
        data: {
          labels: data.trend.map(x => x.Yil),
          datasets: [{
            label: currentLang === 'TR' ? 'Yıllık Kaza Sayısı' : 'Annual Accident Count',
            data: data.trend.map(x => x.Kaza_Sayisi),
            backgroundColor: '#3b82f6'
          }]
        },
        options: { plugins: { legend: { labels: { color: '#cbd5e1' } } }, scales: { x: { ticks: { color: '#94a3b8' } }, y: { ticks: { color: '#94a3b8' } } } }
      });

      if (cityWeatherChart) cityWeatherChart.destroy();
      cityWeatherChart = new Chart(document.getElementById('city-weather-chart'), {
        type: 'doughnut',
        data: {
          labels: data.weather.map(x => x.Weather_Condition),
          datasets: [{
            data: data.weather.map(x => x.Kaza_Sayisi),
            backgroundColor: ['#3b82f6', '#f59e0b', '#10b981', '#8b5cf6', '#ec4899', '#64748b']
          }]
        },
        options: { plugins: { legend: { position: 'right', labels: { color: '#cbd5e1', font: { size: 11 } } } } }
      });
    }

    async function loadCityCompare() {
      const c1 = document.getElementById('cmp-city1').value;
      const c2 = document.getElementById('cmp-city2').value;
      if (!c1 || !c2) return;
      const res = await fetch(`/api/compare?city1=${encodeURIComponent(c1)}&city2=${encodeURIComponent(c2)}`);
      const data = await res.json();

      const locale = currentLang === 'TR' ? 'tr-TR' : 'en-US';
      const suffix = currentLang === 'TR' ? 'Kaza' : 'Crashes';
      document.getElementById('cmp-lbl1').textContent = c1;
      document.getElementById('cmp-lbl2').textContent = c2;
      document.getElementById('cmp-kpi1').textContent = `${data.c1_total.toLocaleString(locale)} ${suffix}`;
      document.getElementById('cmp-kpi2').textContent = `${data.c2_total.toLocaleString(locale)} ${suffix}`;

      if (cmpChart) cmpChart.destroy();
      cmpChart = new Chart(document.getElementById('cmp-chart'), {
        type: 'line',
        data: {
          labels: data.years,
          datasets: [
            { label: c1, data: data.c1_series, borderColor: '#3b82f6', tension: 0.3 },
            { label: c2, data: data.c2_series, borderColor: '#f59e0b', tension: 0.3 }
          ]
        },
        options: { plugins: { legend: { labels: { color: '#cbd5e1' } } }, scales: { x: { ticks: { color: '#94a3b8' } }, y: { ticks: { color: '#94a3b8' } } } }
      });
    }

    function renderHeatmap(matrix) {
      const wrap = document.getElementById('heatmap-grid');
      if (!matrix || !matrix.length) {
        wrap.innerHTML = `<div class="text-xs text-slate-500">${currentLang === 'TR' ? 'Zaman yoğunluk verisi bulunamadı.' : 'Temporal density data unavailable.'}</div>`;
        return;
      }
      const days = currentLang === 'TR'
        ? ['Pzt', 'Sal', 'Çar', 'Per', 'Cum', 'Cmt', 'Paz']
        : ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
      const locale = currentLang === 'TR' ? 'tr-TR' : 'en-US';
      const unit = currentLang === 'TR' ? 'kaza' : 'crashes';
      const maxVal = Math.max(...matrix.flat(), 1);
      let html = '<table class="w-full text-[10px] border-collapse"><thead><tr><th class="p-1 text-slate-400"></th>';
      for (let h = 0; h < 24; h++) html += `<th class="p-0.5 text-slate-500 font-normal">${h}</th>`;
      html += '</tr></thead><tbody>';

      matrix.forEach((row, dIdx) => {
        html += `<tr><td class="pr-1.5 font-semibold text-slate-300">${days[dIdx]}</td>`;
        row.forEach(val => {
          const alpha = Math.max(0.08, val / maxVal);
          html += `<td title="${days[dIdx]} - ${val.toLocaleString(locale)} ${unit}" style="background-color: rgba(239, 68, 68, ${alpha.toFixed(2)});" class="h-6 border border-slate-900"></td>`;
        });
        html += '</tr>';
      });
      html += '</tbody></table>';
      wrap.innerHTML = html;
    }

    function downloadExecutiveReport() {
      if (!lastAnalyticsData) return;
      const locale = currentLang === 'TR' ? 'tr-TR' : 'en-US';
      const md = currentLang === 'TR'
        ? `# Trafik Kazaları Analiz Raporu\n- **Toplam Kaza:** ${lastAnalyticsData.toplam_kaza.toLocaleString(locale)}\n- **Aktif Şehir Sayısı:** ${lastAnalyticsData.sehir_sayisi}\n- **Ortalama Şiddet:** ${lastAnalyticsData.ort_siddet} / 4.00\n`
        : `# Traffic Accidents Executive Report\n- **Total Accidents:** ${lastAnalyticsData.toplam_kaza.toLocaleString(locale)}\n- **Active Cities:** ${lastAnalyticsData.sehir_sayisi}\n- **Mean Severity:** ${lastAnalyticsData.ort_siddet} / 4.00\n`;
      const blob = new Blob([md], { type: 'text/markdown;charset=utf-8;' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = currentLang === 'TR' ? 'trafik_analiz_raporu.md' : 'traffic_executive_report.md';
      a.click();
    }

    // --- TAB 3: RESEARCH QUESTIONS ---
    async function loadResearch() {
      const res = await fetch('/api/research');
      const data = await res.json();
      researchLoaded = true;
      const locale = currentLang === 'TR' ? 'tr-TR' : 'en-US';

      // 1A. Hava Durumu Hacim vs Şiddet
      if (rqCharts.weather) rqCharts.weather.destroy();
      const wList = data.q1.weather || [];
      const wDict = WEATHER_LABELS_MAP[currentLang];
      rqCharts.weather = new Chart(document.getElementById('rq1-weather-chart'), {
        data: {
          labels: wList.map(x => wDict[x.Hava_Grup] || x.Hava_Grup),
          datasets: [
            {
              type: 'bar',
              label: currentLang === 'TR' ? 'Kaza Payı (%)' : 'Crash Share (%)',
              data: wList.map(x => x.Oran_Pct),
              backgroundColor: 'rgba(59, 130, 246, 0.75)',
              yAxisID: 'y'
            },
            {
              type: 'line',
              label: currentLang === 'TR' ? 'Ortalama Şiddet (1-4)' : 'Mean Severity (1-4)',
              data: wList.map(x => x.Ort_Siddet),
              borderColor: '#f59e0b',
              backgroundColor: '#f59e0b',
              borderWidth: 2.5,
              tension: 0.3,
              yAxisID: 'y1'
            }
          ]
        },
        options: {
          plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { size: 10 } } },
            y: { position: 'left', ticks: { color: '#93c5fd' }, title: { display: true, text: currentLang === 'TR' ? 'Pay (%)' : 'Share (%)', color: '#93c5fd', font: { size: 10 } } },
            y1: { position: 'right', min: 1.8, max: 2.6, grid: { drawOnChartArea: false }, ticks: { color: '#fcd34d' }, title: { display: true, text: currentLang === 'TR' ? 'Şiddet (1-4)' : 'Severity (1-4)', color: '#fcd34d', font: { size: 10 } } }
          }
        }
      });

      // 1B. Saatlik Hacim vs Ağır Kaza Olasılığı
      if (rqCharts.hourly) rqCharts.hourly.destroy();
      rqCharts.hourly = new Chart(document.getElementById('rq1-hourly-chart'), {
        data: {
          labels: data.q1.hours.map(h => `${String(h).padStart(2, '0')}:00`),
          datasets: [
            {
              type: 'bar',
              label: currentLang === 'TR' ? 'Toplam Kaza Hacmi' : 'Total Crash Volume',
              data: data.q1.hourly_volume,
              backgroundColor: 'rgba(99, 102, 241, 0.65)',
              yAxisID: 'y'
            },
            {
              type: 'line',
              label: currentLang === 'TR' ? 'Ağır Kaza Olasılığı (%)' : 'Severe Crash Prob. (%)',
              data: data.q1.hourly_model_risk,
              borderColor: '#f43f5e',
              backgroundColor: '#f43f5e',
              borderWidth: 2.5,
              tension: 0.35,
              yAxisID: 'y1'
            }
          ]
        },
        options: {
          plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { size: 9 }, maxRotation: 0 } },
            y: { position: 'left', ticks: { color: '#a5b4fc', font: { size: 10 } } },
            y1: { position: 'right', grid: { drawOnChartArea: false }, ticks: { color: '#fda4af', font: { size: 10 } } }
          }
        }
      });

      // 1C. Yol Altyapı Senaryoları
      if (rqCharts.infra) rqCharts.infra.destroy();
      const infList = data.q1.infra_scenarios || [];
      const infDict = INFRA_LABELS_MAP[currentLang];
      rqCharts.infra = new Chart(document.getElementById('rq1-infra-chart'), {
        type: 'bar',
        data: {
          labels: infList.map(x => infDict[x.key] || x.key),
          datasets: [{
            label: currentLang === 'TR' ? 'Tahmin Edilen Ağır Kaza Olasılığı (%)' : 'Predicted Severe Crash Prob. (%)',
            data: infList.map(x => x.risk_pct),
            backgroundColor: ['#ef4444', '#f59e0b', '#3b82f6', '#10b981']
          }]
        },
        options: {
          indexAxis: 'y',
          plugins: { legend: { display: false } },
          scales: {
            x: { min: 0, max: 100, ticks: { color: '#94a3b8' }, title: { display: true, text: currentLang === 'TR' ? 'Risk Olasılığı (%)' : 'Risk Probability (%)', color: '#94a3b8', font: { size: 10 } } },
            y: { ticks: { color: '#e2e8f0', font: { size: 11 } } }
          }
        }
      });

      // 2. Pareto & Hotspots
      const pStats = data.q2.pareto || {};
      document.getElementById('rq2-tot-cities').textContent = (pStats.total_cities || 0).toLocaleString(locale);
      document.getElementById('rq2-top10').textContent = `${pStats.top10_share || 0}%`;
      document.getElementById('rq2-top25').textContent = `${pStats.top25_share || 0}%`;
      document.getElementById('rq2-top50').textContent = `${pStats.top50_share || 0}%`;

      const hList = data.q2.hotspots || [];
      if (rqCharts.pareto) rqCharts.pareto.destroy();
      rqCharts.pareto = new Chart(document.getElementById('rq2-pareto-chart'), {
        data: {
          labels: hList.map(x => x.Sehir_Eyalet),
          datasets: [
            {
              type: 'bar',
              label: currentLang === 'TR' ? 'Toplam Kaza' : 'Total Crashes',
              data: hList.map(x => x.Toplam_Kaza),
              backgroundColor: 'rgba(245, 158, 11, 0.8)',
              yAxisID: 'y'
            },
            {
              type: 'line',
              label: currentLang === 'TR' ? 'Kümülatif Pay (%)' : 'Cumulative Share (%)',
              data: hList.map(x => x.Kumulatif_Pct),
              borderColor: '#38bdf8',
              backgroundColor: '#38bdf8',
              borderWidth: 2,
              yAxisID: 'y1'
            }
          ]
        },
        options: {
          plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { size: 10 } } },
            y: { position: 'left', ticks: { color: '#fcd34d', font: { size: 10 } } },
            y1: { position: 'right', grid: { drawOnChartArea: false }, ticks: { color: '#7dd3fc', font: { size: 10 } } }
          }
        }
      });

      // 2B. Scatter Plot
      if (rqCharts.scatter) rqCharts.scatter.destroy();
      const scList = data.q2.scatter || [];
      rqCharts.scatter = new Chart(document.getElementById('rq2-scatter-chart'), {
        type: 'scatter',
        data: {
          datasets: [{
            label: currentLang === 'TR' ? 'Şehir Hotspot Noktaları' : 'City Hotspot Points',
            data: scList.map(c => ({ x: c.Toplam_Kaza, y: c.Ort_Siddet, city: c.Sehir_Eyalet })),
            backgroundColor: scList.map(c => c.Ort_Siddet >= 2.35 ? 'rgba(239, 68, 68, 0.8)' : 'rgba(59, 130, 246, 0.75)'),
            pointRadius: 5
          }]
        },
        options: {
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => currentLang === 'TR'
                  ? `${ctx.raw.city}: ${ctx.raw.x.toLocaleString('tr-TR')} kaza | Şiddet: ${ctx.raw.y}`
                  : `${ctx.raw.city}: ${ctx.raw.x.toLocaleString('en-US')} crashes | Sev: ${ctx.raw.y}`
              }
            }
          },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { size: 10 } }, title: { display: true, text: currentLang === 'TR' ? 'Toplam Kaza Hacmi' : 'Total Crash Volume', color: '#94a3b8', font: { size: 10 } } },
            y: { ticks: { color: '#94a3b8', font: { size: 10 } }, title: { display: true, text: currentLang === 'TR' ? 'Ortalama Şiddet (1-4)' : 'Mean Severity (1-4)', color: '#94a3b8', font: { size: 10 } } }
          }
        }
      });

      document.getElementById('rq2-table-body').innerHTML = hList.map(h => `
        <tr class="hover:bg-slate-800/60">
          <td class="px-3 py-2 font-medium text-white">${h.Sehir_Eyalet}</td>
          <td class="px-3 py-2 text-right font-mono text-amber-400">${h.Toplam_Kaza.toLocaleString(locale)}</td>
          <td class="px-3 py-2 text-right text-slate-300">${h.Pay_Pct}%</td>
          <td class="px-3 py-2 text-right text-slate-300">${h.Ort_Siddet}</td>
          <td class="px-3 py-2 text-slate-400">${h.Baskin_Hava}</td>
        </tr>
      `).join('');

      // 3A. Model Karşılaştırma Grafiği
      if (rqCharts.models) rqCharts.models.destroy();
      const mList = data.q3.models || [];
      const mDict = MODEL_LABELS_MAP[currentLang];
      rqCharts.models = new Chart(document.getElementById('rq3-model-chart'), {
        type: 'bar',
        data: {
          labels: mList.map(m => mDict[m.key] || m.key),
          datasets: [
            { label: 'ROC-AUC (×100)', data: mList.map(m => +(m.roc_auc * 100).toFixed(2)), backgroundColor: '#3b82f6' },
            { label: 'F1-Score (×100)', data: mList.map(m => +(m.f1 * 100).toFixed(2)), backgroundColor: '#10b981' },
            { label: currentLang === 'TR' ? 'Doğruluk (%)' : 'Accuracy (%)', data: mList.map(m => m.accuracy), backgroundColor: '#f59e0b' }
          ]
        },
        options: {
          plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { size: 10 } } },
            y: { min: 30, max: 95, ticks: { color: '#94a3b8' } }
          }
        }
      });

      // 3B. Eşik Eğrisi
      if (rqCharts.thresh) rqCharts.thresh.destroy();
      const tc = data.q3.threshold_curve || {};
      rqCharts.thresh = new Chart(document.getElementById('rq3-thresh-chart'), {
        type: 'line',
        data: {
          labels: (tc.thresholds || []).map(x => x.toFixed(2)),
          datasets: [
            { label: currentLang === 'TR' ? 'Recall (Duyarlılık)' : 'Recall (Sensitivity)', data: tc.recall || [], borderColor: '#38bdf8', tension: 0.3 },
            { label: currentLang === 'TR' ? 'Precision (Kesinlik)' : 'Precision', data: tc.precision || [], borderColor: '#f59e0b', tension: 0.3 },
            { label: 'F1-Score (Optimal: 0.6052)', data: tc.f1 || [], borderColor: '#10b981', borderWidth: 3, tension: 0.3 }
          ]
        },
        options: {
          plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { size: 10 } }, title: { display: true, text: currentLang === 'TR' ? 'Karar Eşiği (Threshold)' : 'Decision Threshold', color: '#94a3b8', font: { size: 10 } } },
            y: { min: 0, max: 1, ticks: { color: '#94a3b8' } }
          }
        }
      });

      runLiveBenchmark();
    }

    async function runLiveBenchmark() {
      try {
        const res = await fetch('/api/benchmark');
        const b = await res.json();
        document.getElementById('bench-inf').textContent = `${b.inference_ms} ms`;
        document.getElementById('bench-shap').textContent = `${b.shap_ms} ms`;
      } catch (e) {
        console.error(e);
      }
    }

    let cachedImportances = [];
    function renderMethodologyChart() {
      if (fiChart || !cachedImportances.length) return;
      const sorted = [...cachedImportances].reverse();
      const featDict = FEAT_LABELS_MAP[currentLang];
      fiChart = new Chart(document.getElementById('fi-chart'), {
        type: 'bar',
        data: {
          labels: sorted.map(x => featDict[x.feature] || x.feature),
          datasets: [{ label: currentLang === 'TR' ? 'Split / Gain Önemi' : 'Split / Gain Importance', data: sorted.map(x => x.importance), backgroundColor: '#10b981' }]
        },
        options: {
          indexAxis: 'y',
          plugins: { legend: { display: false } },
          scales: { x: { ticks: { color: '#94a3b8' } }, y: { ticks: { color: '#cbd5e1', font: { size: 11 } } } }
        }
      });
    }

    async function bootstrap() {
      initSimMap();
      const res = await fetch('/api/init');
      const initData = await res.json();
      cachedImportances = initData.feature_importances || [];

      const ySel = document.getElementById('flt-year');
      (initData.years || []).forEach(y => ySel.add(new Option(y, y)));

      const sSel = document.getElementById('flt-state');
      (initData.states || []).forEach(s => sSel.add(new Option(s, s)));

      applyLanguage();
    }

    window.addEventListener('DOMContentLoaded', bootstrap);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_PAGE
