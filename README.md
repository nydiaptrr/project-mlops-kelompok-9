# Prediksi Pembatalan Reservasi Hotel (MLOps Kelompok 9)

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

## Status Komponen

- [x] K1 Data dan versioning
- [x] K2 Experiment tracking
- [x] K3 Model registry
- [ ] K4 Serving dan Docker
- [ ] K5 CI/CD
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

## Sumber Bantuan

Sebagian konfigurasi dan dokumentasi awal disusun dengan bantuan asisten AI.

Kode validasi, pembagian data, test data, dan pipeline DVC (K1) juga disusun dengan bantuan Claude (asisten AI).
Kode K2 (experiment tracking) dan K3 (model registry) juga disusun dengan bantuan Claude (asisten AI).