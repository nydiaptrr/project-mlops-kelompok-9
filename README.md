# Prediksi Pembatalan Reservasi Hotel (MLOps Kelompok 9)

[![CI](https://github.com/nydiaptrr/project-mlops-kelompok-9/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nydiaptrr/project-mlops-kelompok-9/actions/workflows/ci.yml)

Penerapan Machine Learning Operations (MLOps) untuk Prediksi Pembatalan Reservasi Hotel dengan Pemantauan Data Drift dan Retraining Model.

## Anggota

| Nama | NIM | Tanggung Jawab |
| --- | --- | --- |
| May Talitha Dahlia | 123450009 | K1 Data preprocessing dan validasi data |
| Devi Rahayu | 123450010 | K2 Experiment tracking dan K3 Model Registry |
| Nydia Manda Putri | 123450018 | K4 API dan model serving |
| Khazanatil Ilmi | 123450053 | K6 Monitoring data drift dan K7 Retraining |
| Qois Olifio | 123450067 | K5 Testing, CI/CD, dokumentasi, dan integrasi |

## Masalah

Klasifikasi biner untuk memprediksi apakah sebuah reservasi akan dibatalkan (`is_canceled`). Pengguna model adalah tim revenue management dan operasional hotel.

## Dataset

Hotel Booking Demand (Antonio, de Almeida, & Nunes, 2019), 119.390 baris dan 32 kolom. Sumber unduhan: [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). Artikel data berlisensi CC BY 4.0. Berkas data dilacak dengan DVC dan tidak disimpan di Git.

## Arsitektur Pipeline

```mermaid
flowchart LR
    DVC["Data & DVC (K1): Google Drive + validate & split"] --> Train["Eksperimen & Tuning (K2): Optuna + MLflow Tracking"]
    Train --> Registry["Model Registry (K3): @champion & @challenger"]
    Registry --> Serving["Serving API & Docker (K4): FastAPI /health & /predict"]
    Serving --> Monitor["Monitoring Drift (K6): KS/Chi2 & Domain Classifier"]
    Monitor -->|"Drift terdeteksi"| Retrain["Retraining & Evaluasi (K7): v1 vs v2 Promotion"]
    Retrain --> Registry
    CI["CI/CD GitHub Actions (K5): ruff + pytest + docker build"] -.-> Serving
```

Detail tujuan model, data latih, metrik evaluasi, keterbatasan, dan risiko bias terdokumentasi pada [MODEL_CARD.md](MODEL_CARD.md).

## Status Komponen

- [x] K1 Data dan versioning
- [x] K2 Experiment tracking
- [x] K3 Model registry
- [ ] K4 Serving dan Docker
- [x] K5 CI/CD
- [x] K6 Monitoring (Data Drift Univariat KS/Chi2 & Multivariat Domain Classifier)
- [x] K7 Retraining (Kebijakan Pemicu Retraining & Evaluasi Champion-Challenger)

## Cara Menjalankan Data dan Validasi (K1)

Client ID dan client secret diminta ke anggota K1 lewat chat pribadi, jangan ditulis di repo.

```bash
pip install -r requirements.txt
dvc remote modify --local storage gdrive_client_id <CLIENT_ID>
dvc remote modify --local storage gdrive_client_secret <CLIENT_SECRET>
dvc pull
dvc repro
```

Jika `dvc pull` gagal dengan error `module 'lib' has no attribute 'GEN_EMAIL'`, jalankan perintah berikut sebelum mengulangi `dvc pull`:

```bash
python -m pip install --upgrade pyopenssl cryptography
```

## Cara Menjalankan Pengujian, Lint, dan Docker (K4 & K5)

```bash
# 1. Menjalankan lint dan seluruh unit test
ruff check .
pytest -v

# 2. Menjalankan layanan API menggunakan Docker Compose (setelah git clone & dvc pull)
docker compose up --build
```

Setelah container berjalan, API dapat diakses di `http://localhost:8000/health` dan dokumentasi interaktif di `http://localhost:8000/docs`.

## Cara Menjalankan Monitoring & Retraining (K6 & K7)

```bash
# 1. Menjalankan pemantauan data drift
python src/monitoring/run_monitoring.py

# 2. Menjalankan pipeline pelatihan ulang otomatis (Champion vs Challenger)
python src/monitoring/retrain_pipeline.py

# 3. Menjalankan unit test otomatis
python -m pytest tests/test_monitoring.py -v
```

## Dokumentasi Perancangan K6 & K7

Rancangan lengkap deteksi pergeseran data, metrik pemicu retraining, dan evaluasi promosi model dapat dibaca pada dokumen:  
[src/monitoring/RANCANGAN_K6_K7.md](src/monitoring/RANCANGAN_K6_K7.md)

## Perbandingan Model v1 vs v2 (Evaluasi Holdout Agustus 2017)

| Model | F1 | ROC-AUC |
| --- | --- | --- |
| v1 (`@champion` awal) | 0.5395 | 0.7620 |
| v2 (`retrain_v2_k7`) | 0.5705 | 0.8219 |

Run MLflow `v2` tercatat pada experiment `hotel-cancellation` (`sqlite:///mlflow.db`) dengan `run_id`: `80d93792fa75410ea929a793dff6c9de` (lihat di MLflow UI: `http://127.0.0.1:5000/#/experiments/1/runs/80d93792fa75410ea929a793dff6c9de` setelah menjalankan `mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Sumber Bantuan

Sebagian konfigurasi dan dokumentasi awal disusun dengan bantuan asisten AI.

Kode validasi, pembagian data, test data, dan pipeline DVC (K1) juga disusun dengan bantuan Claude (asisten AI).
Kode K2 (experiment tracking) dan K3 (model registry) juga disusun dengan bantuan Claude (asisten AI).
Kode K6 (monitoring data drift) dan K7 (retraining dan evaluasi Champion–Challenger) disusun dengan bantuan Antigravity / Gemini (asisten AI).