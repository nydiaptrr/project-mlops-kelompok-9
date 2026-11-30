"""
run_monitoring.py
Skrip eksekusi mandiri untuk pemantauan data drift dan kebijakan retraining.

Cara penggunaan:
    python src/monitoring/run_monitoring.py
    python src/monitoring/run_monitoring.py --ref data/reference.csv --curr data/current.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.monitoring.drift_detector import HotelDriftDetector
from src.monitoring.retrain_policy import RetrainPolicy


def create_mock_data(n_samples: int = 1000, drift: bool = False, seed: int = 42) -> pd.DataFrame:
    """Membangkitkan data mock reservasi hotel untuk pengujian pipeline monitoring."""
    np.random.seed(seed)
    lead_time_mean = 120 if drift else 80
    adr_mean = 145.0 if drift else 105.0

    df = pd.DataFrame({
        "lead_time": np.random.exponential(scale=lead_time_mean, size=n_samples).astype(int),
        "adr": np.random.normal(loc=adr_mean, scale=35.0, size=n_samples).clip(min=20),
        "adults": np.random.choice([1, 2, 3], size=n_samples, p=[0.2, 0.75, 0.05]),
        "children": np.random.choice([0, 1, 2], size=n_samples, p=[0.9, 0.08, 0.02]),
        "stays_in_week_nights": np.random.poisson(lam=2.5, size=n_samples),
        "stays_in_weekend_nights": np.random.poisson(lam=1.0, size=n_samples),
        "previous_cancellations": np.random.choice([0, 1, 2], size=n_samples, p=[0.95, 0.04, 0.01]),
        "total_of_special_requests": np.random.choice([0, 1, 2], size=n_samples, p=[0.6, 0.3, 0.1]),
        "hotel": np.random.choice(["City Hotel", "Resort Hotel"], size=n_samples, p=[0.65, 0.35]),
        "market_segment": np.random.choice(
            ["Online TA", "Offline TA", "Direct", "Corporate"],
            size=n_samples,
            p=[0.55, 0.25, 0.12, 0.08] if not drift else [0.75, 0.15, 0.05, 0.05],
        ),
        "deposit_type": np.random.choice(
            ["No Deposit", "Non Refund", "Refundable"],
            size=n_samples,
            p=[0.85, 0.14, 0.01],
        ),
        "customer_type": np.random.choice(
            ["Transient", "Contract", "Group"],
            size=n_samples,
            p=[0.75, 0.20, 0.05],
        ),
    })
    return df


def main():
    parser = argparse.ArgumentParser(description="Pipeline Monitoring Data Drift & Retraining")
    parser.add_argument("--ref", default=None, help="Path ke data referensi CSV")
    parser.add_argument("--curr", default=None, help="Path ke data inferensi terbaru CSV")
    parser.add_argument("--output", default="reports", help="Folder output laporan")
    args = parser.parse_args()

    print("======================================================================")
    print("   MLOps Kelompok 9 - Monitoring Data Drift & Retraining (K6 & K7)    ")
    print("   Penanggung Jawab: Khazanatil Ilmi (NIM: 123450053)                 ")
    print("======================================================================\n")

    if args.ref and os.path.exists(args.ref) and args.curr and os.path.exists(args.curr):
        print(f"[*] Memuat data referensi dari: {args.ref}")
        ref_df = pd.read_csv(args.ref)
        print(f"[*] Memuat data batch baru dari: {args.curr}")
        curr_df = pd.read_csv(args.curr)
    else:
        print("[*] Data CSV eksternal belum diisi. Menggunakan dataset simulasi hotel.")
        ref_df = create_mock_data(n_samples=1500, drift=False, seed=42)
        curr_df = create_mock_data(n_samples=1500, drift=True, seed=99)

    print(f"[*] Jumlah sampel referensi: {len(ref_df)}")
    print(f"[*] Jumlah sampel batch baru: {len(curr_df)}")

    # 1. Eksekusi Monitoring K6
    print("\n[1/2] Menjalankan Deteksi Data Drift (Univariate KS/Chi2 + Domain Classifier)...")
    detector = HotelDriftDetector()
    summary = detector.analyze_drift(ref_df, curr_df, output_dir=args.output)

    print(f"      - Status Drift       : {summary['status']}")
    print(f"      - Domain Classifier  : AUC = {summary['domain_classifier_auc']:.4f}")
    print(f"      - Fitur Bergeser     : {summary['jumlah_fitur_bergeser']} dari {summary['jumlah_fitur_diuji']} fitur")
    if summary["fitur_bergeser"]:
        print(f"      - Daftar Fitur Drift : {', '.join(summary['fitur_bergeser'])}")
    print(f"      - Rekomendasi        : {summary['rekomendasi']}")

    # 2. Eksekusi Kebijakan Retraining K7
    print("\n[2/2] Mengevaluasi Aturan Pemicu Retraining & Gerbang Promosi...")
    policy = RetrainPolicy()
    should_retrain, retrain_reason = policy.should_trigger_retraining(summary)
    print(f"      - Pemicu Retraining  : {'YA' if should_retrain else 'TIDAK'}")
    print(f"      - Keterangan Evaluasi: {retrain_reason}")

    # Simulasi Evaluasi Champion vs Challenger
    mock_champ = {"auc": 0.8120, "segment_auc": {"Online TA": 0.82, "Direct": 0.80}}
    mock_chall = {"auc": 0.8315, "segment_auc": {"Online TA": 0.84, "Direct": 0.81}}
    mock_champ_scores = np.random.beta(2, 5, size=1000)
    mock_chall_scores = np.random.beta(2.2, 5, size=1000)

    keputusan = policy.evaluate_promotion(
        mock_champ,
        mock_chall,
        mock_champ_scores,
        mock_chall_scores,
        output_dir=args.output,
    )
    print(f"      - Evaluasi Promosi   : {keputusan['rekomendasi']}")

    print(f"\n[+] Seluruh artefak laporan berhasil disimpan di: {os.path.abspath(args.output)}/")
    print("    - reports/drift_univariate.csv")
    print("    - reports/drift_summary.json")
    print("    - reports/promosi_champion_challenger.json")
    print("======================================================================")


if __name__ == "__main__":
    main()
