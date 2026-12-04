# Penerapan Machine Learning Operations (MLOps) untuk Prediksi Pembatalan Reservasi Hotel dengan Pemantauan Data Drift dan Retraining Model

Milestone 1 (Proposal) · Machine Learning Operations · Sains Data ITERA, 2026

## 1. Kelompok 9 dan Anggota

| No | Nama | NIM |
| --- | --- | --- |
| 1 | May Talitha Dahlia | 123450009 |
| 2 | Devi Rahayu | 123450010 |
| 3 | Nydia Manda Putri | 123450018 |
| 4 | Khazanatil Ilmi | 123450053 |
| 5 | Qois Olifio | 123450067 |

## 2. Rumusan Masalah dan Pengguna Model

**Topik:** klasifikasi biner untuk memprediksi pembatalan reservasi hotel.

Pembatalan reservasi berpotensi mengurangi pendapatan dan mempersulit alokasi kamar serta staf. Pola pemesanan juga dapat berubah dari waktu ke waktu, sehingga performa model yang tidak dipantau bisa menurun. Rumusan masalahnya:

1. Bagaimana memprediksi probabilitas pembatalan dari informasi saat pemesanan?
2. Bagaimana membangun pipeline MLOps yang dapat direproduksi, teruji, dan dipantau?
3. Kapan model perlu dilatih ulang, dan apa syarat model baru boleh menggantikan model lama?

**Pengguna model** adalah tim *revenue management* dan operasional hotel. Probabilitas pembatalan dipakai untuk memprioritaskan konfirmasi ulang, merencanakan *overbooking*, dan menawarkan promo retensi. Model tidak dipakai untuk menolak reservasi secara otomatis.

## 3. Dataset dan Simulasi Data Baru

- **Sumber:** *Hotel Booking Demand* ([Antonio, de Almeida, & Nunes, 2019](https://repositorio.iscte-iul.pt/bitstream/10071/16929/1/Hotelbookingdemanddatasets.pdf)), diunduh dari [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) atau [TidyTuesday](https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv). Lisensi artikel data: CC BY 4.0.
- **Ukuran:** 119.390 baris, 32 kolom, sekitar 16 MB; target `is_canceled` (37,04% batal).
- **Validasi:** nilai hilang (`children`, `country`, `agent`, `company`), `adr` tidak wajar, dan reservasi tanpa tamu.
- **Referensi v1:** 2015–2016 (78.703 baris), train/validasi/test 70/15/15, *stratified*, `random_state=42`.
- **Batch baru:** Januari–Juli 2017 (35.762), untuk cek *drift* dan data latih tambahan v2.
- **Evaluasi akhir:** Agustus 2017 (4.925), pembanding v1 dan v2, tidak dipakai melatih.

Kolom `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `country`, `days_in_waiting_list`, dan `required_car_parking_spaces` dibuang untuk mencegah kebocoran data; `deposit_type` diperiksa dulu. *Drift* diamati dari data 2017 asli.

**Fitur utama** yang dipakai meliputi jenis hotel, `lead_time`, tanggal kedatangan, lama menginap, jumlah tamu, segmen pasar, riwayat pembatalan, tipe pelanggan, dan `adr` (tarif harian rata-rata).

## 4. Metrik Evaluasi dan Ambang Promosi

Metrik utama adalah **F1-score kelas batal**, karena kelas tidak seimbang dan F1 menimbang pembatalan yang terlewat serta peringatan yang keliru. Metrik pendukung: ROC-AUC, precision, dan recall. Model yang dibandingkan: Logistic Regression (*baseline*), Random Forest, dan XGBoost, dengan tuning Optuna dan minimal 10 run MLflow.

| Keputusan | Syarat |
| --- | --- |
| v1 jadi *champion* | F1 ≥ 0,75 dan ROC-AUC ≥ 0,85 (test 2015–2016) |
| Pemicu retraining | PSI > 0,2, *drift* > 30% fitur, atau F1 turun > 0,05 |
| v2 gantikan v1 | Agustus 2017: F1 naik ≥ 0,01, AUC tidak turun, lolos CI |

Sebagai acuan ambang, uji awal Random Forest tanpa tuning menghasilkan F1 0,81 dan ROC-AUC 0,93 pada test 2015–2016. Pada data 2017, F1 turun menjadi 0,64.

## 5. Rencana Arsitektur Pipeline

```mermaid
flowchart LR
    Data["Data<br/>DVC, validasi pandera"] --> Eksperimen["Eksperimen<br/>MLflow, Optuna"]
    Eksperimen --> Registry["Model registry<br/>champion, challenger"]
    Registry --> Serving["Serving<br/>FastAPI di Docker"]
    Serving -->|"log prediksi, batch baru"| Monitoring["Monitoring<br/>Evidently"]
    Monitoring -->|"drift atau kinerja turun"| Retraining["Retraining<br/>model v2"]
    Retraining --> Eksperimen
```

*Arsitektur pipeline MLOps*

Data diversikan dengan DVC dan divalidasi dengan pandera; run dicatat di MLflow beserta versi data dan git commit. API FastAPI (`/health`, `/predict`) memuat model `@champion`, berjalan di Docker Compose, dan mencatat prediksi. GitHub Actions menjalankan ruff, pytest, *model test*, *API test*, dan build Docker.
