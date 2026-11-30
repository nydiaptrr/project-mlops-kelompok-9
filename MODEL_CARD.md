# Model Card: Prediksi Pembatalan Reservasi Hotel

## Ringkasan Model
- **Nama di Registry:** `hotel-cancellation` (MLflow Model Registry)
- **Jenis Tugas:** Klasifikasi biner (`is_canceled`: `0` = tidak dibatalkan, `1` = dibatalkan)
- **Algoritma Kandidat (K2):** Logistic Regression, Random Forest, dan XGBoost dengan hyperparameter tuning menggunakan Optuna
- **Model Terbaik K2 (`@champion`):** `xgboost_trial_2` (versi data `7c2ae42a7353`, commit `b4723bc`)

## Tujuan & Batas Penggunaan
- **Tujuan Penggunaan:** Membantu tim *revenue management* dan operasional hotel memprediksi risiko pembatalan reservasi sehingga strategi okupansi dan pengelolaan kapasitas lebih terukur.
- **Pengguna Utama:** Tim *revenue management* dan operasional hotel.
- **Di Luar Cakupan (Out-of-Scope):**
  - Tidak digunakan untuk menolak atau membatalkan reservasi pelanggan secara otomatis tanpa tinjauan manusia.
  - Tidak diasumsikan berlaku langsung pada properti/periode di luar karakteristik *City Hotel* dan *Resort Hotel* (2015–2017) tanpa kalibrasi ulang dan pemantauan *data drift*.

## Data Latih & Pemrosesan
- **Sumber Dataset:** Hotel Booking Demand (Antonio, de Almeida, & Nunes, 2019), 119.390 baris dan 32 kolom, lisensi CC BY 4.0 ([Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)).
- **Validasi & Pembersihan (`src/data/validate.py`):**
  - Mengisi nilai kosong `children` dengan `0`, membuang baris dengan total tamu (`adults + children + babies`) $\le 0$, dan memastikan `adr` berada pada rentang `0–5000`.
  - Validasi skema Pandera untuk `hotel`, `is_canceled`, `lead_time`, `arrival_date_year`, `adults`, `children`, `babies`, dan `adr`.
- **Pembagian Data (`src/data/split.py`, `SEED = 42`):**
  - Data referensi (tahun 2015–2016) dibagi terstratifikasi menjadi `train` (`70%`), `val` (`15%`), dan `test` (`15%`).
  - Data tahun 2017 di luar bulan Agustus disimpan sebagai `new_batch`, dan bulan Agustus 2017 sebagai `holdout` untuk simulasi *monitoring* dan *retraining*.
- **Penghapusan Kebocoran Data (`src/features/preprocess.py`):**
  - Kolom pasca-pemesanan/kebocoran data dibuang sebelum pelatihan: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `country`, `days_in_waiting_list`, dan `required_car_parking_spaces` (serta `arrival_date_year` sebagai kolom pembagi).
  - Fitur numerik diimputasi dengan median dan diskalakan (`StandardScaler`); fitur kategorikal diimputasi dan di-encode dengan `OneHotEncoder(handle_unknown="ignore", min_frequency=20)`.

## Metrik Evaluasi
Ambang batas kelayakan v1 pada `src/models/train.py` adalah `test_f1 >= 0.75` dan `test_roc_auc >= 0.85`.

Hasil model terbaik pada eksperimen K2 (`reports/eksperimen_k2.md`, run `xgboost_trial_2`):

| Split | F1 Score | ROC-AUC | Precision | Recall |
| --- | --- | --- | --- | --- |
| Validasi | 0.8177 | 0.9285 | 0.8595 | 0.7798 |
| Test | 0.8076 | 0.9247 | - | - |

*(Tabel ini akan diperbarui setelah perbandingan champion v1 vs challenger v2 pada tahap K7 selesai dijalankan pada data produksi/batch baru.)*

## Keterbatasan & Risiko Bias
- **Pergeseran Data (*Data Drift*):** Pola pembatalan reservasi historis (2015–2017) sensitif terhadap musim, perubahan tarif (`adr`), kebijakan deposit (`deposit_type`), dan kondisi eksternal. Pemantauan drift dijalankan melalui komponen K6 (`src/monitoring/`).
- **Risiko Bias Fitur:** Fitur `country` telah dibuang untuk menghindari bias geografis langsung, namun fitur komersial seperti `market_segment`, `distribution_channel`, `agent`, `company`, dan `deposit_type` tetap dapat merefleksikan perbedaan karakteristik segmen pelanggan.
- **Status Integrasi Serving:** Saat dokumen ini disusun, `api/main.py` masih menggunakan placeholder `MODEL_VERSION = "not_loaded"` sampai integrasi akhir pemuatan model registry (`models:/hotel-cancellation@champion`) selesai pada tahap K4/K7.
