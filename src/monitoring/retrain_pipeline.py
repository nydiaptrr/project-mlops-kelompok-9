"""
retrain_pipeline.py
Pipeline Otomatis Pelatihan Ulang Model (Automated Retraining Pipeline)
untuk Prediksi Pembatalan Reservasi Hotel.

Disusun oleh: NIM 123450053 (Khazanatil Ilmi)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.monitoring.drift_detector import (
    DEFAULT_KATEGORIK,
    DEFAULT_NUMERIK,
    HotelDriftDetector,
)
from src.monitoring.retrain_policy import RetrainPolicy
from src.monitoring.run_monitoring import create_mock_data


class AutomatedRetrainPipeline:
    """Mengotomatisasi siklus pemantauan drift, pelatihan ulang, dan promosi model."""

    def __init__(self, models_dir: str = "models", reports_dir: str = "reports"):
        self.models_dir = models_dir
        self.reports_dir = reports_dir
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(reports_dir, exist_ok=True)
        self.detector = HotelDriftDetector()
        self.policy = RetrainPolicy()
        self.features = DEFAULT_NUMERIK + DEFAULT_KATEGORIK

    def preprocess_data(
        self, df: pd.DataFrame, encoder: OrdinalEncoder | None = None
    ) -> tuple[pd.DataFrame, OrdinalEncoder]:
        """Preproses fitur numerik dan kategorik."""
        X = df[[col for col in self.features if col in df.columns]].copy()
        kat_cols = [c for c in DEFAULT_KATEGORIK if c in X.columns]
        num_cols = [c for c in DEFAULT_NUMERIK if c in X.columns]

        # Imputasi numerik
        for c in num_cols:
            X[c] = X[c].fillna(X[c].median())

        # Encoding kategorik
        if encoder is None:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            X[kat_cols] = encoder.fit_transform(X[kat_cols].astype(str))
        else:
            X[kat_cols] = encoder.transform(X[kat_cols].astype(str))

        return X, encoder

    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series, seed: int = 42) -> RandomForestClassifier:
        """Melatih model klasifikasi pembatalan hotel."""
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        return clf

    def run(
        self,
        ref_df: pd.DataFrame,
        new_df: pd.DataFrame,
        target_col: str = "is_canceled",
    ) -> dict:
        """Menjalankan alur lengkap monitoring dan retraining."""
        # 1. Cek drift
        drift_summary = self.detector.analyze_drift(ref_df, new_df, output_dir=self.reports_dir)
        should_retrain, reason = self.policy.should_trigger_retraining(drift_summary)

        hasil_alur = {
            "drift_summary": drift_summary,
            "pemicu_retraining": should_retrain,
            "alasan": reason,
            "promosi": None,
        }

        if not should_retrain:
            print(f"[INFO] Retraining tidak dipicu: {reason}")
            return hasil_alur

        print(f"[INFO] Retraining dipicu: {reason}")

        # Pastikan kolom target ada
        if target_col not in ref_df.columns:
            # Bangkitkan target sintetis untuk pengujian simulasi
            ref_df[target_col] = (ref_df["lead_time"] > 80).astype(int)
        if target_col not in new_df.columns:
            new_df[target_col] = (new_df["lead_time"] > 90).astype(int)

        # 2. Latih Model Champion (Baseline)
        X_ref, enc = self.preprocess_data(ref_df)
        y_ref = ref_df[target_col]
        X_tr, _, y_tr, _ = train_test_split(X_ref, y_ref, test_size=0.25, random_state=42)
        champion_model = self.train_model(X_tr, y_tr, seed=42)

        # 3. Latih Model Challenger (dengan data baru)
        combined_df = pd.concat([ref_df, new_df], ignore_index=True)
        X_comb, _ = self.preprocess_data(combined_df, encoder=enc)
        y_comb = combined_df[target_col]
        X_c_tr, _, y_c_tr, _ = train_test_split(X_comb, y_comb, test_size=0.25, random_state=99)
        challenger_model = self.train_model(X_c_tr, y_c_tr, seed=99)

        # 4. Evaluasi Performa pada Data Validasi Terbaru
        X_test_new, _ = self.preprocess_data(new_df, encoder=enc)
        y_test_new = new_df[target_col]

        p_champ = champion_model.predict_proba(X_test_new)[:, 1]
        p_chall = challenger_model.predict_proba(X_test_new)[:, 1]

        auc_champ = float(roc_auc_score(y_test_new, p_champ))
        auc_chall = float(roc_auc_score(y_test_new, p_chall))

        champ_metrics = {"auc": auc_champ, "segment_auc": {}}
        chall_metrics = {"auc": auc_chall, "segment_auc": {}}

        # Evaluasi per segmen pasar jika tersedia
        if "market_segment" in new_df.columns:
            for seg in new_df["market_segment"].unique():
                idx = new_df["market_segment"] == seg
                if y_test_new[idx].nunique() > 1:
                    champ_metrics["segment_auc"][str(seg)] = float(roc_auc_score(y_test_new[idx], p_champ[idx]))
                    chall_metrics["segment_auc"][str(seg)] = float(roc_auc_score(y_test_new[idx], p_chall[idx]))

        # 5. Keputusan Gerbang Promosi (Champion vs Challenger)
        promosi = self.policy.evaluate_promotion(
            champ_metrics,
            chall_metrics,
            p_champ,
            p_chall,
            output_dir=self.reports_dir,
        )

        hasil_alur["promosi"] = promosi
        hasil_alur["champion_auc"] = auc_champ
        hasil_alur["challenger_auc"] = auc_chall

        # 6. Simpan Model jika Layak Promosi
        if promosi["layak_promosi"]:
            champ_path = os.path.join(self.models_dir, "model_champion.joblib")
            joblib.dump(challenger_model, champ_path)
            receipt = {
                "status": "PROMOTED",
                "model_path": champ_path,
                "auc_sebelum": auc_champ,
                "auc_sesudah": auc_chall,
            }
            with open(os.path.join(self.reports_dir, "deployment_receipt.json"), "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2)
            print(f"[SUCCESS] Model Challenger dipromosikan menjadi Champion baru di {champ_path}")
        else:
            print("[INFO] Model Champion lama dipertahankan.")

        return hasil_alur


def main():
    parser = argparse.ArgumentParser(description="Automated Retrain Pipeline (K7)")
    parser.add_argument("--ref", default=None, help="Path ke data referensi CSV")
    parser.add_argument("--curr", default=None, help="Path ke data batch baru CSV")
    args = parser.parse_args()

    print("======================================================================")
    print("        MLOps Kelompok 9 - Automated Retraining Pipeline (K7)         ")
    print("======================================================================")

    if args.ref and os.path.exists(args.ref) and args.curr and os.path.exists(args.curr):
        ref_df = pd.read_csv(args.ref)
        curr_df = pd.read_csv(args.curr)
    else:
        print("[*] Menggunakan data simulasi hotel untuk demonstrasi pipeline.")
        ref_df = create_mock_data(n_samples=2000, drift=False, seed=42)
        curr_df = create_mock_data(n_samples=2000, drift=True, seed=99)

    pipeline = AutomatedRetrainPipeline()
    hasil = pipeline.run(ref_df, curr_df)
    print("\n[+] Hasil Eksekusi Pipeline:")
    print(f"    - Drift Terdeteksi : {hasil['drift_summary']['status']}")
    print(f"    - Retrain Dipicu   : {hasil['pemicu_retraining']}")
    if hasil["promosi"]:
        print(f"    - Rekomendasi      : {hasil['promosi']['rekomendasi']}")
    print("======================================================================")


if __name__ == "__main__":
    main()
