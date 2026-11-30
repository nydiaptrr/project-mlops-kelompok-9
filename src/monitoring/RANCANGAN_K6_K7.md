# Dokumen Rancangan: Monitoring Data Drift & Retraining (K6 & K7)

**Mata Kuliah:** Machine Learning Operations (MLOps)  
**Kelompok:** 9  
**Penanggung Jawab:** Khazanatil Ilmi (NIM: 123450053)  
**Branch Git:** `123450053`  
**Dataset:** Hotel Booking Demand (`hotel_bookings.csv`)  
**Masalah:** Klasifikasi Biner Pembatalan Pemesanan Hotel (`is_canceled`)

---

## 1. Analisis Dataset dan Target Monitoring

### 1.1 Karakteristik Target
* **Target:** `is_canceled` (0 = Tidak Dibatalkan, 1 = Dibatalkan).
* **Konteks Bisnis:** Model digunakan oleh tim *Revenue Management* dan operasional hotel untuk memproyeksikan tingkat hunian kamar (*occupancy rate*), mengurangi kerugian kamar kosong (*overbooking management*), dan merancang strategi deposit.

### 1.2 Kerentanan Terhadap Pergeseran Waktu & Musiman (*Seasonality*)
Data reservasi hotel sangat dinamis dan dipengaruhi oleh faktor musiman (hari libur, musim panas/dingin) dan perubahan tren perilaku pelanggan:
1. **Fitur Numerik Utama yang Dipantau:**
   * `lead_time`: Jarak hari antara reservasi dan kedatangan. Lonjakan drastis biasanya terjadi pada musim liburan.
   * `adr` (*Average Daily Rate*): Tarif rata-rata sewa kamar harian. Sangat sensitif terhadap perubahan harga pasar dan inflasi.
   * `stays_in_week_nights` & `stays_in_weekend_nights`: Pola durasi menginap tamu.
   * `previous_cancellations`: Indikator risiko nasabah yang pernah membatalkan reservasi.
   * `total_of_special_requests`: Sinyal komitmen tamu.
2. **Fitur Kategorik Utama yang Dipantau:**
   * `market_segment` & `distribution_channel`: Komposisi kanal pemesanan (Online Travel Agent, Direct, Corporate).
   * `deposit_type`: Kebijakan deposit (No Deposit, Non Refund, Refundable).
   * `customer_type`: Kategori tamu (Transient, Contract, Group).

---

## 2. Rancangan Pemeriksaan Data Drift (Komponen K6)

Sistem pemantauan data drift dirancang menggunakan pendekatan berlapis (*layered monitoring architecture*):

```
                       [ Data Batch Baru / Inferensi ]
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
      [ Uji Drift Univariat ]               [ Multivariate Drift ]
    - Numerik : KS-Test 2-Sampel           - Domain Classifier (RF)
    - Kategori: Chi-Square Test            - Deteksi Pergeseran Gabungan
                 │                                       │
                 └───────────────────┬───────────────────┘
                                     ▼
                        [ Analisis & Klasifikasi ]
                 - NO_DRIFT          : Aman
                 - PIPELINE_ANOMALY  : Cacat Data (1 Fitur)
                 - POPULATION_DRIFT  : Covariate Shift Riil (>=2 Fitur)
```

### 2.1 Uji Univariat
* **Metode Numerik:** Uji **Kolmogorov-Smirnov (KS-test)** dua sampel ($\alpha = 0.05$).
* **Metode Kategorik:** Uji **Chi-Square Contingency** ($\alpha = 0.05$).
* **Koreksi Bonferroni:** Untuk mencegah *multiple testing problem* (alarm palsu), nilai $p$-value dikalikan dengan total jumlah fitur:
  $$p_{\text{terkoreksi}} = \min(1.0, p \times m)$$
  Fitur dinyatakan bergeser jika $p_{\text{terkoreksi}} < 0.05$ dan nilai statistik uji $\ge 0.08$.

### 2.2 Uji Multivariat (*Domain Classifier*)
* Melatih model *Random Forest* ringan untuk membedakan antara data referensi (label 0) dan data baru (label 1).
* **Kriteria:**
  * ROC-AUC $\approx 0.50$: Distribusi identik (tidak ada drift).
  * ROC-AUC $> 0.75$: Terjadi *covariate shift* multivariat yang signifikan.

---

## 3. Metrik dan Aturan Pemicu Retraining (Komponen K7)

Sistem membedakan antara gangguan teknis data (*pipeline glitch*) dan perubahan populasi riil:

| Kondisi Temuan | Status | Tindakan Sistem |
|---|---|---|
| Tidak ada fitur bergeser | `NO_DRIFT` | Tidak ada tindakan, model tetap beroperasi normal. |
| Hanya **1 fitur** bergeser signifikan | `PIPELINE_ANOMALY` | **Pemicu Retraining DITOLAK.** Kirim *alert data quality* karena pola ini konsisten dengan kesalahan *input/parsing*, bukan tren pasar. |
| **$\ge 2$ fitur** bergeser + Domain AUC $> 0.75$ | `POPULATION_DRIFT` | **Pemicu Retraining DIAKTIFKAN.** Jalankan pipeline pelatihan ulang dengan jendela data baru (*sliding window*). |
| Penurunan performa ROC-AUC $> 0.05$ pada label aktual | `PERF_DEGRADATION` | **Pemicu Retraining DIAKTIFKAN.** Model sudah usang (*model decay*). |

---

## 4. Rancangan Evaluasi Model Lama vs Baru (*Champion vs Challenger*)

Model hasil *retraining* tidak boleh langsung menimpa model yang aktif di API (K4). Model baru diperlakukan sebagai **Challenger** dan diuji terhadap model **Champion** melalui 3 gerbang mutu:

1. **Gerbang 1: Keunggulan Metrik Global**
   $$\text{AUC}_{\text{challenger}} - \text{AUC}_{\text{champion}} \ge 0.01$$
   Model baru wajib menunjukkan peningkatan performa minimal $+1\%$.
2. **Gerbang 2: Ketahanan Subsegmen Pasar**
   Tidak ada segmen pasar utama (`market_segment`) yang mengalami degradasi performa melewati batas toleransi:
   $$\Delta \text{AUC}_{\text{segmen}} \ge -0.02$$
3. **Gerbang 3: Stabilitas Distribusi Prediksi**
   Uji KS dua sampel terhadap probabilitas prediksi model lama vs model baru:
   $$\text{Statistik KS}_{\text{skor}} \le 0.10$$
   Menjamin perubahan perilaku model tidak drastis (*no wild behavioral swings*).

**Keputusan Promosi:**  
Jika lulus ketiga syarat di atas, model penantang dipromosikan ke tahap *Staging/Production* di Model Registry (K3). Jika gagal, sistem mempertahankan model lama dan mengirimkan notifikasi ke MLOps Engineer.

---

## 5. Struktur Berkas yang Telah Diimplementasikan

```
project-mlops-kelompok-9/
├── src/
│   └── monitoring/
│       ├── __init__.py
│       ├── drift_detector.py      # Kelas HotelDriftDetector (KS-Test, Chi2, Domain Classifier)
│       ├── retrain_policy.py      # Kelas RetrainPolicy (Aturan pemicu & evaluasi Champion-Challenger)
│       ├── run_monitoring.py      # CLI runner mandiri
│       └── RANCANGAN_K6_K7.md     # Dokumen rancangan komprehensif ini
└── tests/
    └── test_monitoring.py        # Unit tests otomatis (pytest)
```
