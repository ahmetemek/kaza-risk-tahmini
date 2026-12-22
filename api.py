import io
import os
import random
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
        # LightGBM native TreeSHAP (harici ağır bağımlılık gerektirmez)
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
          <p id="hdr-sub" class="text-xs text-slate-400">Kaza Öncesi Risk Tahmini ve 7.72M Kayıtlı Mekânsal Analiz Platformu</p>
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <button id="tab-sim" onclick="switchTab('sim')" class="px-3.5 py-2 rounded-lg text-xs font-semibold bg-blue-600 text-white transition">🔮 Simülasyon & Toplu Tahmin</button>
        <button id="tab-analytics" onclick="switchTab('analytics')" class="px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800/80 text-slate-300 hover:bg-slate-700 transition">📊 Bölgesel Veri Analizi</button>
        <button id="tab-methodology" onclick="switchTab('methodology')" class="px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800/80 text-slate-300 hover:bg-slate-700 transition">📈 Model & Metodoloji</button>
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
        <button onclick="generateRandomScenario()" id="btn-random" class="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold transition shrink-0">
          🎲 Rastgele Gerçekçi Senaryo Üret
        </button>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <!-- SOL: PARAMETRELER -->
        <div class="lg:col-span-7 card p-5 space-y-5">
          <div class="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 id="lbl-params" class="font-semibold text-white text-base">⚙️ Çevresel, Zamansal ve Yol Parametreleri</h2>
            <div class="flex items-center gap-2 text-xs">
              <span class="text-slate-400" id="lbl-thresh">Karar Eşiği:</span>
              <input id="in-threshold" type="range" min="0.20" max="0.85" step="0.01" value="0.6052" oninput="document.getElementById('th-val').textContent=parseFloat(this.value).toFixed(4); runPrediction();" class="w-24" />
              <span id="th-val" class="font-mono text-blue-400 font-semibold">0.6052</span>
            </div>
          </div>

          <div class="grid grid-cols-2 sm:grid-cols-3 gap-3.5 text-xs">
            <div>
              <label class="block text-slate-400 mb-1">Enlem (Latitude)</label>
              <input id="in-enlem" type="number" step="0.0001" value="34.0522" onchange="syncMarkerFromInput(); runPrediction();" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Boylam (Longitude)</label>
              <input id="in-boylam" type="number" step="0.0001" value="-118.2437" onchange="syncMarkerFromInput(); runPrediction();" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Saat (0 - 23)</label>
              <input id="in-saat" type="number" min="0" max="23" value="17" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Ay (1 - 12)</label>
              <input id="in-ay" type="number" min="1" max="12" value="10" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Haftanın Günü (0=Pzt)</label>
              <select id="in-gun" onchange="document.getElementById('in-haftasonu').value = this.value >= 5 ? 1 : 0; runPrediction();" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white">
                <option value="0">Pazartesi (0)</option>
                <option value="1">Salı (1)</option>
                <option value="2">Çarşamba (2)</option>
                <option value="3">Perşembe (3)</option>
                <option value="4" selected>Cuma (4)</option>
                <option value="5">Cumartesi (5)</option>
                <option value="6">Pazar (6)</option>
              </select>
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Sıcaklık (°F)</label>
              <input id="in-sicaklik" type="number" step="0.5" value="68.0" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Nem Oranı (%)</label>
              <input id="in-nem" type="number" min="0" max="100" value="55" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Basınç (inHg)</label>
              <input id="in-basinc" type="number" step="0.01" value="29.95" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Rüzgar Hızı (mph)</label>
              <input id="in-ruzgar" type="number" step="0.5" value="8.0" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Altyapı Yoğunluğu (0-10)</label>
              <input id="in-altyapi" type="number" min="0" max="10" value="1" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Kavşak (Junction)</label>
              <select id="in-kavsak" onchange="runPrediction()" class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-white">
                <option value="1" selected>Var (1)</option>
                <option value="0">Yok (0)</option>
              </select>
            </div>
            <div>
              <label class="block text-slate-400 mb-1">Trafik Işığı / Yaya Geçidi</label>
              <div class="grid grid-cols-2 gap-1.5">
                <select id="in-isik" onchange="runPrediction()" title="Trafik Işığı" class="bg-slate-900 border border-slate-700 rounded-lg px-2 py-2 text-white">
                  <option value="0" selected>Işık: 0</option>
                  <option value="1">Işık: 1</option>
                </select>
                <select id="in-yaya" onchange="runPrediction()" title="Yaya Geçidi" class="bg-slate-900 border border-slate-700 rounded-lg px-2 py-2 text-white">
                  <option value="0" selected>Yaya: 0</option>
                  <option value="1">Yaya: 1</option>
                </select>
              </div>
            </div>
          </div>
          <input type="hidden" id="in-haftasonu" value="0" />

          <div>
            <div class="text-xs text-slate-400 mb-1.5">🗺️ Haritadan Konum Seç (Tıkladığınız noktanın enlem/boylamı otomatik hesaplanır)</div>
            <div id="sim-map" style="height: 230px;"></div>
          </div>
        </div>

        <!-- SAĞ: CANLI TAHMİN VE SHAP -->
        <div class="lg:col-span-5 card p-5 flex flex-col justify-between space-y-5">
          <div class="space-y-4">
            <div class="flex items-center justify-between border-b border-slate-800 pb-3">
              <h2 class="font-semibold text-white text-base">🎯 Canlı Risk Skoru & SHAP</h2>
              <span id="sim-badge" class="px-3 py-1 rounded-full text-xs font-bold bg-slate-800 text-slate-300">HESAPLANIYOR</span>
            </div>

            <div class="p-4 rounded-xl bg-slate-900/90 border border-slate-800">
              <div class="text-xs text-slate-400">Hesaplanan Kaza Risk Olasılığı</div>
              <div class="flex items-baseline justify-between mt-1">
                <div id="sim-score" class="text-4xl font-extrabold text-white">-%</div>
                <div id="sim-diff" class="text-xs font-mono text-slate-400">Eşik Farkı: -</div>
              </div>
              <div class="w-full h-2.5 bg-slate-800 rounded-full overflow-hidden mt-3">
                <div id="sim-bar" class="h-full bg-blue-500 transition-all duration-300" style="width: 0%;"></div>
              </div>
            </div>

            <div>
              <h3 class="text-xs uppercase tracking-wider text-slate-400 font-semibold mb-2.5">Gerçek Zamanlı SHAP Özellik Katkıları</h3>
              <div id="sim-shap" class="space-y-2 text-xs"></div>
            </div>
          </div>

          <button onclick="runPrediction()" class="w-full py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-semibold text-sm transition">
            Risk Olasılığını Yeniden Hesapla
          </button>
        </div>
      </div>

      <!-- TOPLU TAHMİN (BATCH CSV) -->
      <div class="card p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div>
            <h2 class="font-semibold text-white text-base">📂 Toplu Risk Tahmini (CSV Dosyası ile Çoklu Senaryo Skorlama)</h2>
            <p class="text-xs text-slate-400 mt-0.5">14 öznitelikli örnek şablonu indirin, kendi senaryolarınızı ekleyip tek tıkla skorlayın.</p>
          </div>
          <div class="flex flex-wrap gap-2">
            <a href="/api/batch-template" class="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 transition">
              📥 Örnek CSV Şablonunu İndir
            </a>
            <label class="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold cursor-pointer transition">
              📤 CSV Yükle ve Skorla
              <input id="batch-file" type="file" accept=".csv" onchange="uploadBatchCsv()" class="hidden" />
            </label>
            <button id="btn-download-batch" onclick="downloadBatchResult()" class="hidden px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold transition">
              💾 Sonuçları İndir (.csv)
            </button>
          </div>
        </div>
        <div id="batch-status" class="text-xs text-slate-400">Henüz dosya yüklenmedi.</div>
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
            <label class="text-slate-400 mr-1.5">Yıl Filtresi:</label>
            <select id="flt-year" onchange="loadAnalytics()" class="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-white">
              <option value="ALL">Tüm Yıllar</option>
            </select>
          </div>
          <div>
            <label class="text-slate-400 mr-1.5">Eyalet:</label>
            <select id="flt-state" onchange="loadAnalytics()" class="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-white">
              <option value="ALL">Tüm ABD (49 Eyalet)</option>
            </select>
          </div>
        </div>
        <button onclick="downloadExecutiveReport()" class="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold transition">
          📄 Yönetici Özeti Raporu İndir (.md)
        </button>
      </div>

      <!-- KPI KARTLARI -->
      <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div class="card p-5">
          <div class="text-xs uppercase tracking-wider text-slate-400">Toplam Kaza Sayısı (Filtreli)</div>
          <div id="kpi-total" class="text-3xl font-bold text-white mt-1">-</div>
        </div>
        <div class="card p-5">
          <div class="text-xs uppercase tracking-wider text-slate-400">Etkilenen Şehir Sayısı</div>
          <div id="kpi-cities" class="text-3xl font-bold text-blue-400 mt-1">-</div>
        </div>
        <div class="card p-5">
          <div class="text-xs uppercase tracking-wider text-slate-400">Ağırlıklı Ortalama Şiddet (1-4)</div>
          <div id="kpi-sev" class="text-3xl font-bold text-amber-400 mt-1">-</div>
        </div>
      </div>

      <!-- HARİTA VE TOP 15 -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-8 card p-4">
          <div class="flex items-center justify-between mb-2">
            <h2 class="font-semibold text-white text-sm">🗺️ Etkileşimli Kaza Yoğunluk Haritası (Detay için bir şehre tıklayın)</h2>
          </div>
          <div id="analytics-map" style="height: 410px;"></div>
        </div>
        <div class="lg:col-span-4 card p-4 flex flex-col">
          <h2 class="font-semibold text-white text-sm mb-3">🏆 En Fazla Kaza Görülen İlk 15 Şehir</h2>
          <div class="overflow-y-auto max-h-[380px]">
            <table class="w-full text-xs text-left">
              <thead class="text-slate-400 border-b border-slate-800">
                <tr>
                  <th class="py-2">Şehir</th>
                  <th class="py-2 text-right">Kaza</th>
                  <th class="py-2 text-right">Şiddet</th>
                </tr>
              </thead>
              <tbody id="top-cities-body" class="divide-y divide-slate-800"></tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- SEÇİLİ ŞEHİR DETAYI -->
      <div id="city-detail-box" class="hidden card p-5 space-y-4 border-blue-500/40">
        <div class="flex items-center justify-between">
          <h3 id="city-detail-title" class="font-semibold text-white text-base">🏙️ Şehir Detayı</h3>
          <button onclick="document.getElementById('city-detail-box').classList.add('hidden')" class="text-xs text-slate-400 hover:text-white">✕ Kapat</button>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div><canvas id="city-trend-chart" height="170"></canvas></div>
          <div><canvas id="city-weather-chart" height="170"></canvas></div>
        </div>
      </div>

      <!-- ŞEHİR KIYASLAMA & HEATMAP -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-6 card p-5 space-y-4">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h3 class="font-semibold text-white text-sm">⚖️ Şehir vs. Şehir Kıyaslama</h3>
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
          <h3 class="font-semibold text-white text-sm">⏰ Haftanın Günü ve Saatine Göre Kaza Yoğunluğu (Heatmap)</h3>
          <p class="text-xs text-slate-400">Hafta içi sabah (07:00-09:00) ve akşam (16:00-18:00) iş çıkış yoğunluğu zirveleri.</p>
          <div id="heatmap-grid" class="overflow-x-auto"></div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 3: MODEL & METODOLOJİ ==================== -->
    <section id="view-methodology" class="hidden space-y-6">
      <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div class="card p-4">
          <div class="text-xs text-slate-400">ROC-AUC Skoru</div>
          <div class="text-2xl font-bold text-emerald-400 mt-1">0.8379</div>
          <div class="text-[11px] text-slate-500 mt-1">+0.3379 vs Rastgele</div>
        </div>
        <div class="card p-4">
          <div class="text-xs text-slate-400">Optimal F1 Eşiği</div>
          <div class="text-2xl font-bold text-blue-400 mt-1">0.6052</div>
          <div class="text-[11px] text-slate-500 mt-1">%80.19 Doğruluk</div>
        </div>
        <div class="card p-4">
          <div class="text-xs text-slate-400">Kaza Öncesi Öznitelik</div>
          <div class="text-2xl font-bold text-white mt-1">14 Özellik</div>
          <div class="text-[11px] text-slate-500 mt-1">Sıfır Veri Sızıntısı</div>
        </div>
        <div class="card p-4">
          <div class="text-xs text-slate-400">İşlenen Veri Hacmi</div>
          <div class="text-2xl font-bold text-amber-400 mt-1">7.72M Satır</div>
          <div class="text-[11px] text-slate-500 mt-1">49 ABD Eyaleti</div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="card p-5 space-y-3 text-xs leading-relaxed text-slate-300">
          <h3 class="text-base font-semibold text-white">1. Veri Madenciliği ve Sızıntı Önleme (CRISP-DM)</h3>
          <p><strong class="text-white">Veri Sızıntısı (Data Leakage) Önleme:</strong> Kaza sonrası oluşan <code class="text-blue-400">End_Time</code>, <code class="text-blue-400">End_Lat</code>, <code class="text-blue-400">Description</code> ve yol kapanma süresi sütunları çıkarılarak yalnızca kaza öncesi bilinen 14 özellik kullanılmıştır.</p>
          <p><strong class="text-white">Sınıf Dengesizliği Yönetimi:</strong> Yüksek şiddetli kazalar (~%18) için sentetik çoğaltma yerine <strong class="text-white">sınıf ağırlıklı LightGBM</strong> eğitilmiş ve Precision-Recall F1 optimizasyonu (<code class="text-emerald-400">0.6052</code>) uygulanmıştır.</p>
          <div class="p-3.5 rounded-lg bg-blue-950/30 border border-blue-500/30 mt-2">
            <div class="font-semibold text-blue-300 mb-1">Analitik Not: 2020 Sonrası Veri Toplama Yanlılığı</div>
            <p class="text-slate-300">2020 ortasından itibaren TomTom/HERE trafik akışlarının veri setine eklenmesiyle hafif şiddetli (Severity 2) olaylar daha sık kaydedilmiş, toplam kayıt sayısı artarken ortalama şiddet endeksi ~2.45'ten ~2.05'e gerilemiştir.</p>
          </div>
        </div>

        <div class="card p-5 space-y-3">
          <h3 class="text-base font-semibold text-white">2. LightGBM Global Öznitelik Önemi</h3>
          <canvas id="fi-chart" height="220"></canvas>
        </div>
      </div>
    </section>

  </main>

  <script>
    let currentLang = 'TR';
    let simMap, simMarker, analyticsMap, analyticsLayer;
    let analyticsLoaded = false;
    let lastBatchCsv = '';
    let lastAnalyticsData = null;
    let cityTrendChart = null, cityWeatherChart = null, cmpChart = null, fiChart = null;

    const FEAT_LABELS = {
      Boylam: 'Boylam (Konum)', Enlem: 'Enlem (Konum)', Basinc: 'Atmosfer Basıncı',
      Trafik_Isigi: 'Trafik Işığı', Ruzgar_Hizi: 'Rüzgar Hızı', Altyapi_Yogunlugu: 'Altyapı Yoğunluğu',
      Yaya_Gecidi: 'Yaya Geçidi', Kavsak: 'Kavşak Geometrisi', Saat: 'Günün Saati',
      Sicaklik: 'Hava Sıcaklığı', Nem_Orani: 'Nem Oranı', Haftanin_Gunu: 'Haftanın Günü',
      Ay: 'Yılın Ayı', Hafta_Sonu: 'Hafta Sonu'
    };

    const CITIES_PRESET = [
      { name: 'Los Angeles, CA', lat: 34.0522, lon: -118.2437 },
      { name: 'New York, NY', lat: 40.7128, lon: -74.0060 },
      { name: 'Miami, FL', lat: 25.7617, lon: -80.1918 },
      { name: 'Chicago, IL', lat: 41.8781, lon: -87.6298 },
      { name: 'Houston, TX', lat: 29.7604, lon: -95.3698 },
      { name: 'Seattle, WA', lat: 47.6062, lon: -122.3321 }
    ];

    function toggleLang() {
      currentLang = currentLang === 'TR' ? 'EN' : 'TR';
      document.getElementById('btn-lang').textContent = currentLang === 'TR' ? '🌍 EN' : '🌍 TR';
      document.getElementById('hdr-sub').textContent = currentLang === 'TR'
        ? 'Kaza Öncesi Risk Tahmini ve 7.72M Kayıtlı Mekânsal Analiz Platformu'
        : 'Pre-Crash Risk Prediction & 7.72M-Record Spatial Analytics Platform';
      runPrediction();
    }

    function switchTab(tab) {
      ['sim', 'analytics', 'methodology'].forEach(t => {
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
        document.getElementById('sim-scenario-info').innerHTML =
          `📍 Haritadan Seçilen Konum: <strong class="text-white">Enlem ${lat}, Boylam ${lon}</strong>`;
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
      document.getElementById('sim-scenario-info').innerHTML =
        `🎲 Üretilen Senaryo: <strong class="text-white">${city.name}</strong> | Ay ${ay}, Saat ${String(saat).padStart(2,'0')}:00 | ${sicaklik}°F`;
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
        document.getElementById('sim-score').textContent = `${pct.toFixed(2)}%`;
        document.getElementById('sim-diff').textContent = `Eşik Farkı: ${diff > 0 ? '+' : ''}${diff}%`;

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
        if (data.shap && data.shap.length) {
          shapBox.innerHTML = data.shap.map(item => {
            const up = item.shap > 0;
            const label = FEAT_LABELS[item.feature] || item.feature;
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
          shapBox.innerHTML = '<div class="text-slate-500">SHAP katkısı hesaplanamadı.</div>';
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

      document.getElementById('batch-status').textContent = 'Dosya işleniyor...';
      const res = await fetch(`/api/predict-batch?threshold=${th}`, { method: 'POST', body: formData });
      const data = await res.json();

      if (!res.ok) {
        document.getElementById('batch-status').innerHTML = `<span class="text-rose-400">Hata: ${data.detail}</span>`;
        return;
      }

      lastBatchCsv = data.csv_content;
      document.getElementById('btn-download-batch').classList.remove('hidden');
      document.getElementById('batch-status').innerHTML =
        `<span class="text-emerald-400 font-semibold">✅ ${data.count} senaryo skorlandı (${data.high_risk_count} Yüksek Risk tespit edildi).</span>`;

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
      a.download = 'toplu_risk_tahmin_sonuclari.csv';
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

      document.getElementById('kpi-total').textContent = data.toplam_kaza.toLocaleString('tr-TR');
      document.getElementById('kpi-cities').textContent = data.sehir_sayisi.toLocaleString('tr-TR');
      document.getElementById('kpi-sev').textContent = `${data.ort_siddet} / 4.00`;

      analyticsLayer.clearLayers();
      data.harita_noktalari.forEach(p => {
        if (p.Enlem && p.Boylam) {
          const r = Math.min(Math.max(Math.sqrt(p.Toplam_Kaza) * 0.16, 3.5), 18);
          const color = p.Ort_Siddet >= 2.4 ? '#ef4444' : (p.Ort_Siddet >= 2.15 ? '#f59e0b' : '#3b82f6');
          const m = L.circleMarker([p.Enlem, p.Boylam], {
            radius: r, color: color, fillColor: color, fillOpacity: 0.5, weight: 1
          });
          m.bindPopup(`<b>${p.Sehir_Eyalet}</b><br>Kaza: ${p.Toplam_Kaza.toLocaleString('tr-TR')}<br>Ort. Şiddet: ${p.Ort_Siddet}`);
          m.on('click', () => inspectCity(p.Sehir_Eyalet));
          m.addTo(analyticsLayer);
        }
      });

      document.getElementById('top-cities-body').innerHTML = data.top_sehirler.map(c => `
        <tr onclick="inspectCity('${c.Sehir_Eyalet}')" class="hover:bg-slate-800/70 cursor-pointer">
          <td class="py-2 text-slate-200 font-medium">${c.Sehir_Eyalet}</td>
          <td class="py-2 text-right text-blue-400 font-mono">${c.Toplam_Kaza.toLocaleString('tr-TR')}</td>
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
      document.getElementById('city-detail-title').textContent = `🏙️ Detaylı Bölgesel İnceleme: ${cityName}`;

      if (cityTrendChart) cityTrendChart.destroy();
      cityTrendChart = new Chart(document.getElementById('city-trend-chart'), {
        type: 'bar',
        data: {
          labels: data.trend.map(x => x.Yil),
          datasets: [{ label: 'Yıllık Kaza Sayısı', data: data.trend.map(x => x.Kaza_Sayisi), backgroundColor: '#3b82f6' }]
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

      document.getElementById('cmp-lbl1').textContent = c1;
      document.getElementById('cmp-lbl2').textContent = c2;
      document.getElementById('cmp-kpi1').textContent = `${data.c1_total.toLocaleString('tr-TR')} Kaza`;
      document.getElementById('cmp-kpi2').textContent = `${data.c2_total.toLocaleString('tr-TR')} Kaza`;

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
        wrap.innerHTML = '<div class="text-xs text-slate-500">Zaman yoğunluk verisi bulunamadı.</div>';
        return;
      }
      const days = ['Pzt', 'Sal', 'Çar', 'Per', 'Cum', 'Cmt', 'Paz'];
      const maxVal = Math.max(...matrix.flat(), 1);
      let html = '<table class="w-full text-[10px] border-collapse"><thead><tr><th class="p-1 text-slate-400"></th>';
      for (let h = 0; h < 24; h++) html += `<th class="p-0.5 text-slate-500 font-normal">${h}</th>`;
      html += '</tr></thead><tbody>';

      matrix.forEach((row, dIdx) => {
        html += `<tr><td class="pr-1.5 font-semibold text-slate-300">${days[dIdx]}</td>`;
        row.forEach(val => {
          const alpha = Math.max(0.08, val / maxVal);
          html += `<td title="${days[dIdx]} - ${val.toLocaleString('tr-TR')} kaza" style="background-color: rgba(239, 68, 68, ${alpha.toFixed(2)});" class="h-6 border border-slate-900"></td>`;
        });
        html += '</tr>';
      });
      html += '</tbody></table>';
      wrap.innerHTML = html;
    }

    function downloadExecutiveReport() {
      if (!lastAnalyticsData) return;
      const md = `# Trafik Kazaları Analiz Raporu\n- **Toplam Kaza:** ${lastAnalyticsData.toplam_kaza.toLocaleString('tr-TR')}\n- **Aktif Şehir Sayısı:** ${lastAnalyticsData.sehir_sayisi}\n- **Ortalama Şiddet:** ${lastAnalyticsData.ort_siddet} / 4.00\n`;
      const blob = new Blob([md], { type: 'text/markdown;charset=utf-8;' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'trafik_analiz_raporu.md';
      a.click();
    }

    let cachedImportances = [];
    function renderMethodologyChart() {
      if (fiChart || !cachedImportances.length) return;
      const sorted = [...cachedImportances].reverse();
      fiChart = new Chart(document.getElementById('fi-chart'), {
        type: 'bar',
        data: {
          labels: sorted.map(x => FEAT_LABELS[x.feature] || x.feature),
          datasets: [{ label: 'Split / Gain Önemi', data: sorted.map(x => x.importance), backgroundColor: '#10b981' }]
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

      runPrediction();
    }

    window.addEventListener('DOMContentLoaded', bootstrap);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_PAGE
