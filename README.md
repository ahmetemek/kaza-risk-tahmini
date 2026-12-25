<div align="center">

# 🚦 KazaRisk AI — Akıllı Şehir Ulaşımı: Kaza Öncesi Risk Tahmini ve Tarihsel Trafik Analizi
### KazaRisk AI — Smart City Mobility: Pre-Crash Traffic Risk Prediction & Spatial Analytics

[![FastAPI Live Web App](https://img.shields.io/badge/🌐%20Canlı%20Web%20Sitesi-KazaRisk%20AI%20(Railway)-10B981?style=for-the-badge)](https://web-production-b3b2468c.up.railway.app/)
[![Streamlit Backup](https://img.shields.io/badge/Streamlit-Yedek%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://kaza-risk-tahmini-ajrghdxwg6dqjmmaitdygr.streamlit.app/)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-02569B?logo=microsoft&logoColor=white)](https://lightgbm.readthedocs.io/)
[![TreeSHAP](https://img.shields.io/badge/Explainable%20AI-TreeSHAP-FF4B4B)](https://shap.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

**[🌐 Canlı Web Uygulaması / Live Web App (FastAPI)](https://web-production-b3b2468c.up.railway.app/) • [🚀 Yedek Demo / Backup (Streamlit)](https://kaza-risk-tahmini-ajrghdxwg6dqjmmaitdygr.streamlit.app/) • [📊 Kaggle Dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)**

</div>

---

## 📌 Proje Özeti / Project Overview

- **🇹🇷 TR:** ABD genelinde 49 eyaleti kapsayan **~7.72 milyon trafik kazası kaydı** (2016–2023) üzerinde **CRISP-DM** metodolojisiyle geliştirilmiş uçtan uca bir **Veri Madenciliği ve Akıllı Şehir Karar Destek Platformudur**. Veri sızıntısından (data leakage) arındırılmış 14 kaza-öncesi öznitelikle eğitilen sınıf ağırlıklı **LightGBM** modelini, gerçek zamanlı **TreeSHAP (Açıklanabilir Yapay Zeka)** motorunu, **Leaflet.js / OpenStreetMap** etkileşimli haritalarını ve ampirik **Araştırma Soruları** raporunu **FastAPI + Docker** mimarisiyle tek web uygulamasında birleştirir.
- **🇬🇧 EN:** An end-to-end **Data Mining & Smart City Decision Support Platform** built on **~7.72 million traffic accident records** across 49 US states (2016–2023) following **CRISP-DM**. Combines a leak-free, class-weighted **LightGBM** pre-crash severity classifier (`0.8379 ROC-AUC`), real-time **TreeSHAP (Explainable AI)** attributions, interactive **Leaflet.js / OpenStreetMap** spatial views, and empirical **Research Questions** analytics served via **FastAPI + Docker**.

---

## 🏗️ Sistem Mimarisi / System Architecture

7.72M satırlık ham veri bulut performansı için ön-toplulaştırılmış katmanlara (`gorsellestirme_verisi.csv`, `sehir_hava_verisi.csv`, `zaman_yogunluk_verisi.csv`) dönüştürülmüş ve çift dilli (**TR / EN**) tam yığın (full-stack) web arayüzüyle canlıya alınmıştır:

| Katman / Modül | Dosya / Endpoint | Özellikler / Capabilities |
| :--- | :--- | :--- |
| **⚡ FastAPI & Web Arayüzü** | `api.py` (`Dockerfile`) | REST API uç noktaları (`/api/predict`, `/api/predict-batch`, `/api/analytics`, `/api/research`, `/api/benchmark`) ve tam çift dilli (**TR/EN**) karanlık tema arayüzü. / *REST API endpoints & bilingual (TR/EN) dark-mode web UI.* |
| **🔮 Simülasyon & Toplu Tahmin** | `#view-sim` | Haritadan tıklayarak koordinat seçimi, canlı **TreeSHAP** özellik katkıları, karar eşiği (`0.6052`) ayarı ve **CSV Toplu Tahmin** motoru. / *Interactive map coordinate picker, live TreeSHAP breakdown, threshold slider & CSV batch scoring.* |
| **📊 Bölgesel Veri Analizi** | `#view-analytics` | Yıl ve eyalet filtreli interaktif yoğunluk haritası, şehir bazlı yıllık trend/hava kırılımı, şehir vs. şehir kıyaslama, 7×24 ısı haritası ve `.md` rapor indirme. / *Interactive density map, city breakdown, city-vs-city comparison, 7×24 heatmap & `.md` export.* |
| **🔬 Araştırma Soruları Raporu** | `#view-research` | 3 temel araştırma sorusunun etkileşimli grafikleri (Hava/Saat/Altyapı etkisi, Pareto Hotspot analizi, ML vs. Derin Öğrenme kıyaslaması) ve canlı sunucu gecikme testi (`< 5 ms`). / *Interactive charts for 3 research questions & live server latency benchmark (`< 5 ms`).* |
| **📈 Model & Metodoloji** | `#view-methodology` | CRISP-DM akışı, veri sızıntısı önleme dokümantasyonu, global LightGBM öznitelik önemi ve 2020 sonrası sensör yanlılığı analizi. / *CRISP-DM workflow, data leakage prevention, global feature importance & post-2020 shift analysis.* |
| **🧩 Yedek Streamlit Sürümü** | `app.py`, `pages/*` | Çok sayfalı alternatif Streamlit Cloud arayüzü. / *Alternative multi-page Streamlit Cloud interface.* |

---

## 📊 Keşifsel Veri Analizi (EDA) / Exploratory Data Analysis

| Şiddet, Saat, Gün ve Hava Dağılımları<br>*Severity, Hour, Day & Weather Distributions* | Korelasyon Matrisi (~7.7M Kayıt)<br>*Correlation Matrix (~7.7M Records)* |
| :---: | :---: |
| ![EDA Distributions](assets/eda_dagilimlar.png) | ![Correlation Matrix](assets/correlation_matrix.png) |

| Tüm ABD Mekansal Yoğunluk Haritası<br>*US Spatial Accident Density (Log Scale)* | Kaza Şiddetine Göre Mekansal Kümeleme<br>*Spatial Clustering by Severity* |
| :---: | :---: |
| ![USA Spatial Density](assets/usa_spatial_density.jpg) | ![Severity Clustering](assets/severity_clustering.jpg) |

- **Zirve Saatler ve Gece Riski / Rush-Hour Volume vs. Night Severity:** Kazalar hafta içi sabah (`07:00–09:00`) ve akşam (`16:00–18:00`) hacim olarak zirve yaparken, gece yarısı (`00:00–04:00`) yüksek seyir hızı nedeniyle ağır kaza olasılığı en yüksek seviyesine çıkar. / *Accidents peak in volume during weekday commutes, while severe crash probability peaks between 00:00–04:00.*
- **Hava Durumu Paradoksu / Weather Paradox:** Kazaların %80+'ı yüksek trafik maruziyeti nedeniyle açık ve bulutlu havalarda yaşanırken kar/buzlanma, sis ve fırtına ortalama kaza şiddetini (`Severity 3–4`) belirgin şekilde artırır. / *Over 80% occur in clear/cloudy conditions due to volume, while snow/ice, fog, and storms elevate mean severity.*

---

## 🤖 Makine Öğrenmesi & TreeSHAP / ML Benchmarks & Explainability

Kaza sonrası oluşan değişkenler (`End_Time`, `End_Lat`, `End_Lng`, `Description`, `Etki_Mesafesi_Mil`) çıkarılarak yalnızca **14 kaza-öncesi öznitelik** kullanılmıştır. / *Post-crash columns were excluded to prevent data leakage, leaving 14 pre-crash features.*

| Gini Öznitelik Önemi<br>*Gini Feature Importance* | SHAP Özellik Etki Analizi<br>*SHAP Feature Impact Summary (XAI)* |
| :---: | :---: |
| ![Feature Selection](assets/feature_selection.png) | ![SHAP Summary](assets/shap_summary.png) |

| Model | ROC-AUC (~1.54M Test) | F1-Score | Değerlendirme / Notes |
| :--- | :---: | :---: | :--- |
| **Logistic Regression** | `0.6840` | `0.4120` | Doğrusal taban model / *Linear baseline model.* |
| **Random Forest** | `0.8020` | `0.5540` | Güçlü doğrusal olmayan uyum / *Strong non-linear capture.* |
| **Deep Learning (TabNet / MLP)** | `0.8210` | `0.5810` | Yüksek hesaplama maliyeti / *Higher inference latency on tabular data.* |
| **LightGBM (Canlı / Production)** | **`0.8379`** *(14-feat)* | **`0.6052`** | `< 5 ms` çıkarım hızı, F1 eşik optimizasyonu (`0.6052`) ve canlı TreeSHAP. / *Sub-5ms inference, F1 threshold tuning (`0.6052`) & live TreeSHAP.* |

| ROC Eğrisi Karşılaştırması<br>*ROC-AUC Comparison* | Karmaşıklık Matrisleri<br>*Confusion Matrices* | Optimal Karar Eşiği Analizi<br>*Threshold & F1 Optimization* |
| :---: | :---: | :---: |
| ![ROC Curve](assets/roc_curve.png) | ![Confusion Matrices](assets/confusion_matrices.png) | ![Threshold Optimization](assets/threshold_optimization.png) |

---

## ⚙️ Kurulum ve Çalıştırma / Installation & Local Run

```bash
git clone [https://github.com/ahmetemek/kaza-risk-tahmini.git](https://github.com/ahmetemek/kaza-risk-tahmini.git)
cd kaza-risk-tahmini
pip install -r requirements.txt

# FastAPI Canlı Web Uygulaması / FastAPI Web App:
uvicorn api:app --host 0.0.0.0 --port 8000

# Alternatif Streamlit Arayüzü / Alternative Streamlit App:
streamlit run app.py
```
👨‍💻 Geliştirici ve İletişim / Developer & Contact
Ad Soyad / Name: Ahmet Emek

GitHub: @ahmetemek

E-posta / Email: abdulemek07@gmail.com

Telefon / Phone: +90 530 127 58 07
