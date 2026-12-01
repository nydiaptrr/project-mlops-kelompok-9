# Data

## Sumber
Hotel Booking Demand (Antonio, de Almeida, & Nunes, 2019), 119.390 baris dan 32 kolom.
Unduhan: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
Lisensi artikel data: CC BY 4.0.

Berkas `hotel_bookings.csv` dilacak dengan DVC dan tidak disimpan di Git.

## Pembersihan
Nilai kosong `children` diisi 0. Baris tanpa tamu atau dengan `adr` di luar 0-5000 dibuang (182 baris), sehingga tersisa 119.208 baris.

## Pembagian (random_state = 42)

| Berkas | Periode | Baris |
| --- | --- | --- |
| train.csv | 2015-2016 (70%) | 55.012 |
| val.csv | 2015-2016 (15%) | 11.788 |
| test.csv | 2015-2016 (15%) | 11.789 |
| new_batch.csv | Januari-Juli 2017 | 35.696 |
| holdout.csv | Agustus 2017 | 4.923 |

Hasil pembagian ada di `data/processed/` setelah menjalankan `dvc repro`.

## Kolom yang dibuang (mencegah kebocoran data)
reservation_status, reservation_status_date, assigned_room_type, booking_changes, country, days_in_waiting_list, required_car_parking_spaces.