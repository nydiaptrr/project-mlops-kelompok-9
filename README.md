# Prediksi Pembatalan Reservasi Hotel (MLOps Kelompok 9)

Penerapan Machine Learning Operations (MLOps) untuk Prediksi Pembatalan Reservasi Hotel dengan Pemantauan Data Drift dan Retraining Model.

## Anggota

| Nama | NIM |
| --- | --- |
| May Talitha Dahlia | 123450009 |
| Devi Rahayu | 123450010 |
| Nydia Manda Putri | 123450018 |
| Khazanatil Ilmi | 123450053 |
| Qois Olifio | 123450067 |

## Masalah

Klasifikasi biner untuk memprediksi apakah sebuah reservasi akan dibatalkan (`is_canceled`). Pengguna model adalah tim revenue management dan operasional hotel.

## Dataset

Hotel Booking Demand (Antonio, de Almeida, & Nunes, 2019), 119.390 baris dan 32 kolom. Sumber unduhan: [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). Artikel data berlisensi CC BY 4.0. Berkas data akan dilacak dengan DVC dan tidak disimpan di Git.

## Status

- [ ] K1 Data dan versioning
- [ ] K2 Experiment tracking
- [ ] K3 Model registry
- [ ] K4 Serving dan Docker
- [ ] K5 CI/CD
- [ ] K6 Monitoring
- [ ] K7 Retraining

## Cara menjalankan

Data dan validasi (K1). Client ID dan client secret diminta ke anggota K1 lewat chat pribadi, jangan ditulis di repo.

```bash
pip install -r requirements.txt
dvc remote modify --local storage gdrive_client_id <CLIENT_ID>
dvc remote modify --local storage gdrive_client_secret <CLIENT_SECRET>
dvc pull
python -m src.data.validate
python -m src.data.split
```

## Sumber bantuan

Sebagian konfigurasi dan dokumentasi awal disusun dengan bantuan Claude (AI assistant dari Anthropic).

Kode validasi, pembagian data, dan test data (K1) juga disusun dengan bantuan Claude.