"""
drift_detector.py
Komponen K6: Pemantauan Data Drift (Univariate & Multivariate Domain Classifier)
untuk Dataset Reservasi Hotel (Hotel Booking Demand).

Disusun oleh: NIM 123450053 (Khazanatil Ilmi)
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import OrdinalEncoder

DEFAULT_NUMERIK = [
    "lead_time",
    "adr",
    "adults",
    "children",
    "babies",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "total_of_special_requests",
]

DEFAULT_KATEGORIK = [
    "hotel",
    "market_segment",
    "distribution_channel",
    "deposit_type",
    "customer_type",
    "reserved_room_type",
]


class HotelDriftDetector:
    """Detektor pergeseran data (data drift) univariat dan multivariat."""

    def __init__(
        self,
        kolom_numerik: list[str] | None = None,
        kolom_kategorik: list[str] | None = None,
        alpha: float = 0.05,
        threshold_ks: float = 0.08,
    ):
        self.kolom_numerik = kolom_numerik or DEFAULT_NUMERIK
        self.kolom_kategorik = kolom_kategorik or DEFAULT_KATEGORIK
        self.alpha = alpha
        self.threshold_ks = threshold_ks

    def detect_univariate_drift(
        self, ref_df: pd.DataFrame, curr_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Menghitung uji univariat KS-test (numerik) dan Chi-Square (kategorik)."""
        hasil = []
        kolom_tersedia = [
            c for c in (self.kolom_numerik + self.kolom_kategorik)
            if c in ref_df.columns and c in curr_df.columns
        ]

        if not kolom_tersedia:
            return pd.DataFrame()

        for k in kolom_tersedia:
            if k in self.kolom_kategorik:
                # Chi-Square Test of Independence
                ref_s = ref_df[k].dropna().astype(str)
                curr_s = curr_df[k].dropna().astype(str)
                if len(ref_s) == 0 or len(curr_s) == 0:
                    continue

                gabungan = pd.concat([ref_s, curr_s], ignore_index=True)
                kelompok = np.r_[["ref"] * len(ref_s), ["curr"] * len(curr_s)]
                tabel = pd.crosstab(gabungan, kelompok)

                if tabel.shape[0] > 1 and tabel.shape[1] > 1:
                    stat, p, _, _ = chi2_contingency(tabel)
                    uji = "chi2"
                else:
                    stat, p = 0.0, 1.0
                    uji = "chi2"
            else:
                # Kolmogorov-Smirnov Test
                a = ref_df[k].dropna().astype(float)
                b = curr_df[k].dropna().astype(float)
                if len(a) > 0 and len(b) > 0:
                    stat, p = ks_2samp(a, b)
                else:
                    stat, p = 0.0, 1.0
                uji = "ks"

            hasil.append({
                "fitur": k,
                "tipe": "kategorik" if k in self.kolom_kategorik else "numerik",
                "uji": uji,
                "statistik": float(stat),
                "p_value": float(p),
            })

        df_hasil = pd.DataFrame(hasil)
        if df_hasil.empty:
            return df_hasil

        # Koreksi Bonferroni untuk mencegah false positive
        df_hasil["p_terkoreksi"] = (df_hasil["p_value"] * len(df_hasil)).clip(upper=1.0)
        df_hasil["bergeser"] = (
            (df_hasil["p_terkoreksi"] < self.alpha)
            & (df_hasil["statistik"] >= self.threshold_ks)
        )
        return df_hasil.sort_values("statistik", ascending=False).reset_index(drop=True)

    def compute_domain_classifier_auc(
        self,
        ref_df: pd.DataFrame,
        curr_df: pd.DataFrame,
        seed: int = 42,
    ) -> tuple[float, pd.Series]:
        """Melatih Domain Classifier untuk membedakan data referensi vs data baru."""
        kolom = [
            c for c in (self.kolom_numerik + self.kolom_kategorik)
            if c in ref_df.columns and c in curr_df.columns
        ]

        if not kolom:
            return 0.5, pd.Series()

        Xr = ref_df[kolom].copy()
        Xc = curr_df[kolom].copy()

        # Simple imputation & encoding
        X = pd.concat([Xr, Xc], ignore_index=True)
        for c in kolom:
            if c in self.kolom_kategorik:
                X[c] = OrdinalEncoder().fit_transform(X[[c]].astype(str))
            else:
                X[c] = X[c].fillna(X[c].median())

        y = np.r_[np.zeros(len(Xr)), np.ones(len(Xc))]

        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            n_jobs=-1,
            random_state=seed,
        )

        cv_splits = min(4, len(Xr), len(Xc))
        if cv_splits >= 2:
            auc = float(cross_val_score(clf, X, y, cv=cv_splits, scoring="roc_auc").mean())
        else:
            auc = 0.5

        clf.fit(X, y)
        penting = pd.Series(clf.feature_importances_, index=kolom).sort_values(ascending=False)
        return auc, penting

    def analyze_drift(
        self,
        ref_df: pd.DataFrame,
        curr_df: pd.DataFrame,
        output_dir: str = "reports",
    ) -> dict:
        """Menjalankan evaluasi drift lengkap dan menyimpan laporan ke output_dir."""
        os.makedirs(output_dir, exist_ok=True)

        univariate_df = self.detect_univariate_drift(ref_df, curr_df)
        domain_auc, feature_imp = self.compute_domain_classifier_auc(ref_df, curr_df)

        fitur_bergeser = (
            univariate_df[univariate_df["bergeser"]]["fitur"].tolist()
            if not univariate_df.empty else []
        )

        # Logika klasifikasi drift
        if len(fitur_bergeser) == 0:
            status = "NO_DRIFT"
            rekomendasi = "Distribusi data stabil. Model tidak memerlukan pelatihan ulang."
        elif len(fitur_bergeser) == 1:
            status = "PIPELINE_ANOMALY"
            rekomendasi = (
                f"Hanya satu fitur bergeser ({fitur_bergeser[0]}). "
                "Pola ini mengindikasikan anomali/cacat pipeline input data, bukan perubahan populasi riil. "
                "Periksa integritas skema data sebelum melatih ulang."
            )
        else:
            status = "POPULATION_DRIFT"
            rekomendasi = (
                f"Terdeteksi {len(fitur_bergeser)} fitur bergeser bersamaan: {', '.join(fitur_bergeser)}. "
                f"Domain classifier AUC = {domain_auc:.4f}. "
                "Pola konsisten dengan pergeseran populasi nyata (covariate drift). Pemicu retraining disarankan."
            )

        summary = {
            "status": status,
            "domain_classifier_auc": float(round(domain_auc, 4)),
            "jumlah_fitur_diuji": len(univariate_df),
            "jumlah_fitur_bergeser": len(fitur_bergeser),
            "fitur_bergeser": fitur_bergeser,
            "rekomendasi": rekomendasi,
            "top_drift_factors": feature_imp.head(5).to_dict() if not feature_imp.empty else {},
        }

        # Simpan laporan
        csv_path = os.path.join(output_dir, "drift_univariate.csv")
        json_path = os.path.join(output_dir, "drift_summary.json")

        if not univariate_df.empty:
            univariate_df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return summary
