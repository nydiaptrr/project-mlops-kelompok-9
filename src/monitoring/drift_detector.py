"""
drift_detector.py
Komponen K6: Pemantauan Data Drift (KS-Test, Chi-Square, PSI, & Domain Classifier)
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
from sklearn.model_selection import StratifiedKFold, cross_val_score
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


def compute_psi(
    ref_series: pd.Series,
    curr_series: pd.Series,
    is_categorical: bool = False,
    n_bins: int = 10,
) -> float:
    """Menghitung Population Stability Index (PSI) antara distribusi referensi dan batch baru."""
    eps = 1e-6
    if is_categorical:
        ref_counts = ref_series.fillna("Unknown").astype(str).value_counts(normalize=True)
        curr_counts = curr_series.fillna("Unknown").astype(str).value_counts(normalize=True)
        kategori = ref_counts.index.union(curr_counts.index)
        p_ref = np.array([ref_counts.get(k, 0.0) for k in kategori], dtype=float)
        p_curr = np.array([curr_counts.get(k, 0.0) for k in kategori], dtype=float)
    else:
        ref_vals = ref_series.dropna().astype(float).to_numpy()
        curr_vals = curr_series.dropna().astype(float).to_numpy()
        if len(ref_vals) == 0 or len(curr_vals) == 0:
            return 0.0

        quantiles = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(ref_vals, quantiles))
        if len(edges) < 2:
            return 0.0

        edges[0] = -np.inf
        edges[-1] = np.inf
        p_ref = np.histogram(ref_vals, bins=edges)[0] / len(ref_vals)
        p_curr = np.histogram(curr_vals, bins=edges)[0] / len(curr_vals)

    p_ref = np.clip(p_ref, eps, None)
    p_curr = np.clip(p_curr, eps, None)
    p_ref = p_ref / p_ref.sum()
    p_curr = p_curr / p_curr.sum()
    return float(np.sum((p_curr - p_ref) * np.log(p_curr / p_ref)))


class HotelDriftDetector:
    """Detektor pergeseran data (data drift) univariat (KS/Chi2/PSI) dan multivariat."""

    def __init__(
        self,
        kolom_numerik: list[str] | None = None,
        kolom_kategorik: list[str] | None = None,
        alpha: float = 0.05,
        threshold_ks: float = 0.08,
        threshold_psi: float = 0.2,
    ):
        self.kolom_numerik = kolom_numerik or DEFAULT_NUMERIK
        self.kolom_kategorik = kolom_kategorik or DEFAULT_KATEGORIK
        self.alpha = alpha
        self.threshold_ks = threshold_ks
        self.threshold_psi = threshold_psi

    def detect_univariate_drift(
        self, ref_df: pd.DataFrame, curr_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Menghitung uji univariat KS-test/Chi-Square serta PSI per fitur."""
        hasil = []
        kolom_tersedia = [
            c for c in (self.kolom_numerik + self.kolom_kategorik)
            if c in ref_df.columns and c in curr_df.columns
        ]

        if not kolom_tersedia:
            return pd.DataFrame()

        for k in kolom_tersedia:
            is_kat = k in self.kolom_kategorik
            psi = compute_psi(ref_df[k], curr_df[k], is_categorical=is_kat)

            if is_kat:
                ref_s = ref_df[k].fillna("Unknown").astype(str)
                curr_s = curr_df[k].fillna("Unknown").astype(str)
                if len(ref_s) == 0 or len(curr_s) == 0:
                    continue

                gabungan = pd.concat([ref_s, curr_s], ignore_index=True)
                kelompok = np.r_[["ref"] * len(ref_s), ["curr"] * len(curr_s)]
                tabel = pd.crosstab(gabungan, kelompok)

                if tabel.shape[0] > 1 and tabel.shape[1] > 1:
                    chi2_val, p, _, _ = chi2_contingency(tabel)
                    n_total = tabel.to_numpy().sum()
                    min_dim = min(tabel.shape) - 1
                    stat = float(np.sqrt(chi2_val / (n_total * min_dim))) if min_dim > 0 else 0.0
                else:
                    stat, p = 0.0, 1.0
                uji = "cramers_v_chi2"
            else:
                a = ref_df[k].dropna().astype(float)
                b = curr_df[k].dropna().astype(float)
                if len(a) > 0 and len(b) > 0:
                    stat, p = ks_2samp(a, b)
                else:
                    stat, p = 0.0, 1.0
                uji = "ks"

            hasil.append({
                "fitur": k,
                "tipe": "kategorik" if is_kat else "numerik",
                "uji": uji,
                "statistik": float(stat),
                "psi": float(psi),
                "p_value": float(p),
            })

        df_hasil = pd.DataFrame(hasil)
        if df_hasil.empty:
            return df_hasil

        df_hasil["p_terkoreksi"] = (df_hasil["p_value"] * len(df_hasil)).clip(upper=1.0)
        df_hasil["bergeser"] = (
            (df_hasil["psi"] > self.threshold_psi)
            | ((df_hasil["p_terkoreksi"] < self.alpha) & (df_hasil["statistik"] >= self.threshold_ks))
        )
        return df_hasil.sort_values(["psi", "statistik"], ascending=False).reset_index(drop=True)

    def compute_domain_classifier_auc(
        self,
        ref_df: pd.DataFrame,
        curr_df: pd.DataFrame,
        seed: int = 42,
    ) -> tuple[float, pd.Series]:
        """Melatih Domain Classifier dengan StratifiedKFold teracak untuk membedakan data referensi vs baru."""
        kolom = [
            c for c in (self.kolom_numerik + self.kolom_kategorik)
            if c in ref_df.columns and c in curr_df.columns
        ]

        if not kolom:
            return 0.5, pd.Series()

        Xr = ref_df[kolom].copy()
        Xc = curr_df[kolom].copy()

        X = pd.concat([Xr, Xc], ignore_index=True)
        for c in kolom:
            if c in self.kolom_kategorik:
                X[c] = OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                ).fit_transform(X[[c]].fillna("Unknown").astype(str))
            else:
                X[c] = X[c].fillna(X[c].median())

        y = np.r_[np.zeros(len(Xr)), np.ones(len(Xc))]

        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            n_jobs=-1,
            random_state=seed,
        )

        cv_splits = min(4, len(Xr), len(Xc))
        if cv_splits >= 2:
            cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
            auc = float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean())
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
        n_fitur = len(univariate_df)
        persentase_drift = (len(fitur_bergeser) / n_fitur) if n_fitur > 0 else 0.0
        max_psi = float(univariate_df["psi"].max()) if not univariate_df.empty else 0.0
        mean_psi = float(univariate_df["psi"].mean()) if not univariate_df.empty else 0.0

        if len(fitur_bergeser) == 0 and max_psi <= self.threshold_psi:
            status = "NO_DRIFT"
            rekomendasi = "Distribusi data stabil. Model tidak memerlukan pelatihan ulang."
        elif len(fitur_bergeser) == 1 and max_psi <= self.threshold_psi:
            status = "PIPELINE_ANOMALY"
            rekomendasi = (
                f"Hanya satu fitur bergeser ({fitur_bergeser[0]}) dengan PSI <= {self.threshold_psi}. "
                "Periksa integritas skema data sebelum melatih ulang."
            )
        else:
            status = "POPULATION_DRIFT"
            rekomendasi = (
                f"Terdeteksi {len(fitur_bergeser)}/{n_fitur} fitur ({persentase_drift:.1%}) bergeser "
                f"(max PSI = {max_psi:.4f}, Domain classifier AUC = {domain_auc:.4f}). "
                "Pemicu retraining disarankan."
            )

        summary = {
            "status": status,
            "domain_classifier_auc": float(round(domain_auc, 4)),
            "max_psi": float(round(max_psi, 4)),
            "mean_psi": float(round(mean_psi, 4)),
            "jumlah_fitur_diuji": n_fitur,
            "jumlah_fitur_bergeser": len(fitur_bergeser),
            "persentase_fitur_bergeser": float(round(persentase_drift, 4)),
            "fitur_bergeser": fitur_bergeser,
            "rekomendasi": rekomendasi,
            "top_drift_factors": {k: round(float(v), 4) for k, v in feature_imp.head(5).items()}
            if not feature_imp.empty else {},
        }

        csv_path = os.path.join(output_dir, "drift_univariate.csv")
        json_path = os.path.join(output_dir, "drift_summary.json")

        if not univariate_df.empty:
            univariate_df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return summary
