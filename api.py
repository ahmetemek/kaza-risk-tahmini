from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import math, os

app = FastAPI()

df_vis = pd.read_csv("gorsellestirme_verisi.csv")
df_vis["Sehir_Eyalet"] = df_vis["City"] + ", " + df_vis["State"]
df_weather = pd.read_csv("sehir_hava_verisi.csv") if os.path.exists("sehir_hava_verisi.csv") else None
df_time = pd.read_csv("zaman_yogunluk_verisi.csv") if os.path.exists("zaman_yogunluk_verisi.csv") else None

HTML_PAGE = """<!DOCTYPE html>
<html lang="tr" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kaza Risk Tahmini ve Analiz Platformu</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { background-color: #090d16; color: #e2e8f0; font-family: system-ui, -apple-system, sans-serif; }
    .card { background-color: #111827; border: 1px solid #1f2937; border-radius: 0.75rem; }
    #map { height: 420px; border-radius: 0.5rem; z-index: 1; }
  </style>
</head>
<body class="min-h-screen p-4 md:p-6">
  <div class="max-w-7xl mx-auto space-y-6">
    <div class="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-gray-800 pb-4">
      <div>
        <h1 class="text-2xl font-bold text-white tracking-tight">Kaza Risk Tahmini ve Analiz Platformu</h1>
        <p class="text-sm text-gray-400">Makine öğrenmesi destekli trafik yoğunluğu ve kaza olasılığı simülasyonu</p>
      </div>
      <div class="flex gap-2">
        <button id="tab-dashboard" onclick="switchTab('dashboard')" class="px-4 py-2 rounded-lg text-sm font-medium bg-blue-600 text-white transition">Genel Bakış & Harita</button>
        <button id="tab-simulator" onclick="switchTab('simulator')" class="px-4 py-2 rounded-lg text-sm font-medium bg-gray-800 text-gray-300 hover:bg-gray-700 transition">Risk Simülatörü</button>
      </div>
    </div>

    <div id="view-dashboard" class="space-y-6">
      <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div class="card p-5">
          <div class="text-xs uppercase tracking-wider text-gray-400">Toplam İncelenen Kaza</div>
          <div id="kpi-total" class="text-3xl font-bold text-white mt-1">-</div>
        </div>
        <div class="card p-5">
          <div class="text-xs uppercase tracking-wider text-gray-400">Kapsanan Şehir / Bölge</div>
          <div id="kpi-cities" class="text-3xl font-bold text-blue-400 mt-1">-</div>
        </div>
        <div class="card p-5">
          <div class="text-xs uppercase tracking-wider text-gray-400">Ortalama Kaza Şiddeti (1-4)</div>
          <div id="kpi-severity" class="text-3xl font-bold text-amber-400 mt-1">-</div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div class="card p-4 lg:col-span-2">
          <h2 class="text-base font-semibold text-white mb-3">Bölgesel Kaza Yoğunluk Haritası</h2>
          <div id="map"></div>
        </div>
        <div class="card p-4 flex flex-col">
          <h2 class="text-base font-semibold text-white mb-3">En Çok Kaza Görülen 10 Şehir</h2>
          <div class="overflow-y-auto flex-1">
            <table class="w-full text-sm text-left">
              <thead class="text-xs text-gray-400 border-b border-gray-800">
                <tr>
                  <th class="py-2">Şehir</th>
                  <th class="py-2 text-right">Kaza</th>
                  <th class="py-2 text-right">Şiddet</th>
                </tr>
              </thead>
              <tbody id="top-cities-body" class="divide-y divide-gray-800"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div class="card p-4">
          <h2 class="text-base font-semibold text-white mb-3">Saatlik Kaza Dağılımı</h2>
          <canvas id="hourlyChart" height="160"></canvas>
        </div>
        <div class="card p-4">
          <h2 class="text-base font-semibold text-white mb-3">Hava Durumuna Göre Kazalar</h2>
          <canvas id="weatherChart" height="160"></canvas>
        </div>
      </div>
    </div>

    <div id="view-simulator" class="hidden grid-cols-1 lg:grid-cols-3 gap-6">
      <div class="card p-5 lg:col-span-2 space-y-4">
        <h2 class="text-lg font-semibold text-white">Çevresel ve Yol Parametreleri</h2>
        <div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4 text-sm">
          <div>
            <label class="block text-gray-400 mb-1">Saat (0-23)</label>
            <input id="in-saat" type="number" min="0" max="23" value="17" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white" />
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Sıcaklık (°F)</label>
            <input id="in-sicaklik" type="number" step="0.1" value="65.0" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white" />
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Nem Oranı (%)</label>
            <input id="in-nem" type="number" min="0" max="100" value="60" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white" />
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Rüzgar Hızı (mph)</label>
            <input id="in-ruzgar" type="number" step="0.1" value="8.5" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white" />
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Basınç (inHg)</label>
            <input id="in-basinc" type="number" step="0.01" value="29.95" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white" />
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Altyapı Yoğunluğu (0-10)</label>
            <input id="in-altyapi" type="number" min="0" max="10" value="3" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white" />
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Trafik Işığı</label>
            <select id="in-isik" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white">
              <option value="1" selected>Var (1)</option>
              <option value="0">Yok (0)</option>
            </select>
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Kavşak</label>
            <select id="in-kavsak" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white">
              <option value="1" selected>Var (1)</option>
              <option value="0">Yok (0)</option>
            </select>
          </div>
          <div>
            <label class="block text-gray-400 mb-1">Hafta Sonu</label>
            <select id="in-haftasonu" class="w-full bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white">
              <option value="0" selected>Hafta İçi (0)</option>
              <option value="1">Hafta Sonu (1)</option>
            </select>
          </div>
        </div>
        <button onclick="runPrediction()" class="w-full md:w-auto px-6 py-2.5 bg-blue-600 hover:bg-blue-500 text-white font-semibold rounded-lg transition">
          Risk Olasılığını Hesapla
        </button>
      </div>

      <div class="card p-5 flex flex-col justify-between space-y-4">
        <div>
          <h2 class="text-lg font-semibold text-white mb-2">Tahmin Sonucu</h2>
          <div id="sim-badge" class="inline-block px-3 py-1 rounded-full text-xs font-semibold bg-gray-800 text-gray-300">Hesaplama Bekleniyor</div>
          <div id="sim-score" class="text-4xl font-extrabold text-white mt-3">-%</div>
          <p class="text-xs text-gray-400 mt-1">Eşik Değer: %60.52</p>
        </div>
        <div>
          <h3 class="text-xs uppercase tracking-wider text-gray-400 mb-2">Değişken Etki Katkıları</h3>
          <div id="sim-factors" class="space-y-2 text-sm"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let map;

    function switchTab(tab) {
      const dash = document.getElementById('view-dashboard');
      const sim = document.getElementById('view-simulator');
      const btnDash = document.getElementById('tab-dashboard');
      const btnSim = document.getElementById('tab-simulator');

      if (tab === 'dashboard') {
        dash.classList.remove('hidden');
        sim.classList.add('hidden');
        sim.classList.remove('grid');
        btnDash.className = 'px-4 py-2 rounded-lg text-sm font-medium bg-blue-600 text-white transition';
        btnSim.className = 'px-4 py-2 rounded-lg text-sm font-medium bg-gray-800 text-gray-300 hover:bg-gray-700 transition';
        if (map) setTimeout(() => map.invalidateSize(), 150);
      } else {
        dash.classList.add('hidden');
        sim.classList.remove('hidden');
        sim.classList.add('grid');
        btnSim.className = 'px-4 py-2 rounded-lg text-sm font-medium bg-blue-600 text-white transition';
        btnDash.className = 'px-4 py-2 rounded-lg text-sm font-medium bg-gray-800 text-gray-300 hover:bg-gray-700 transition';
      }
    }

    async function loadDashboard() {
      try {
        const res = await fetch('/api/ozet');
        const data = await res.json();

        document.getElementById('kpi-total').textContent = data.toplam_kaza.toLocaleString('tr-TR');
        document.getElementById('kpi-cities').textContent = data.sehir_sayisi.toLocaleString('tr-TR');
        document.getElementById('kpi-severity').textContent = data.ort_siddet;

        map = L.map('map').setView([39.5, -98.35], 4);
        L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
          attribution: '&copy; OpenStreetMap & CARTO'
        }).addTo(map);

        data.harita_noktalari.forEach(p => {
          if (p.Enlem && p.Boylam) {
            const radius = Math.min(Math.max(Math.sqrt(p.Toplam_Kaza) * 0.18, 3), 18);
            L.circleMarker([p.Enlem, p.Boylam], {
              radius: radius,
              color: '#3b82f6',
              fillColor: '#60a5fa',
              fillOpacity: 0.45,
              weight: 1
            }).bindPopup(`<b>${p.Sehir_Eyalet}</b><br>Toplam Kaza: ${p.Toplam_Kaza.toLocaleString('tr-TR')}<br>Ort. Şiddet: ${p.Ort_Siddet}`).addTo(map);
          }
        });

        const tbody = document.getElementById('top-cities-body');
        tbody.innerHTML = data.top_sehirler.map(c => `
          <tr>
            <td class="py-2 text-gray-200">${c.Sehir_Eyalet}</td>
            <td class="py-2 text-right font-medium text-blue-400">${c.Toplam_Kaza.toLocaleString('tr-TR')}</td>
            <td class="py-2 text-right text-gray-400">${c.Ort_Siddet}</td>
          </tr>
        `).join('');

        if (data.saatlik_trend && data.saatlik_trend.length) {
          new Chart(document.getElementById('hourlyChart'), {
            type: 'line',
            data: {
              labels: data.saatlik_trend.map(x => `${x.Saat}:00`),
              datasets: [{
                label: 'Kaza Sayısı',
                data: data.saatlik_trend.map(x => x.Kaza_Sayisi),
                borderColor: '#3b82f6',
                backgroundColor: 'rgba(59, 130, 246, 0.15)',
                fill: true,
                tension: 0.3
              }]
            },
            options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { color: '#9ca3af' } }, y: { ticks: { color: '#9ca3af' } } } }
          });
        }

        if (data.hava_dagilimi && data.hava_dagilimi.length) {
          new Chart(document.getElementById('weatherChart'), {
            type: 'bar',
            data: {
              labels: data.hava_dagilimi.map(x => x.Weather_Condition),
              datasets: [{
                label: 'Kaza Sayısı',
                data: data.hava_dagilimi.map(x => x.Kaza_Sayisi),
                backgroundColor: '#f59e0b'
              }]
            },
            options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { color: '#9ca3af' } }, y: { ticks: { color: '#9ca3af' } } } }
          });
        }
      } catch (err) {
        console.error('Veri yükleme hatası:', err);
      }
    }

    async function runPrediction() {
      const payload = {
        Boylam: -118.24,
        Enlem: 34.05,
        Basinc: parseFloat(document.getElementById('in-basinc').value),
        Trafik_Isigi: parseInt(document.getElementById('in-isik').value),
        Ruzgar_Hizi: parseFloat(document.getElementById('in-ruzgar').value),
        Altyapi_Yogunlugu: parseInt(document.getElementById('in-altyapi').value),
        Yaya_Gecidi: 0,
        Kavsak: parseInt(document.getElementById('in-kavsak').value),
        Saat: parseInt(document.getElementById('in-saat').value),
        Sicaklik: parseFloat(document.getElementById('in-sicaklik').value),
        Nem_Orani: parseFloat(document.getElementById('in-nem').value),
        Haftanin_Gunu: 2,
        Ay: 6,
        Hafta_Son
