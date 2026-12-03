"""
run_monitoring.py
Skrip eksekusi mandiri untuk pemantauan data drift & kinerja model (K6).

Cara penggunaan:
    python src/monitoring/run_monitoring.py
    python src/monitoring/run_monitoring.py --ref data/processed/train.csv --curr data/processed/new_batch.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.features.preprocess import TARGET, siapkan_fitur
from src.monitoring.drift_detector import HotelDriftDetector
from src.monitoring.retrain_policy import RetrainPolicy


def create_mock_data(n_samples: int = 1000, drift: bool = False, seed: int = 42) -> pd.DataFrame:
    """Membangkitkan data mock reservasi hotel untuk pengujian unit test monitoring."""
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


def _hitung_metrik_model(model, df: pd.DataFrame) -> dict:
    """Menghitung metrik F1, ROC-AUC, precision, dan recall pada DataFrame."""
    x = siapkan_fitur(df)
    y = df[TARGET].astype(int)
    prob = model.predict_proba(x)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "n_samples": len(y),
    }


def evaluate_champion_performance(
    ref_eval_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    tracking_uri: str = "sqlite:///mlflow.db",
    model_uri: str = "models:/hotel-cancellation@champion",
) -> dict:
    """Memuat model @champion dari MLflow dan mengevaluasi kinerjanya pada data baru."""
    if TARGET not in ref_eval_df.columns or TARGET not in curr_df.columns:
        return {"status": "target_not_found"}

    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.exceptions import MlflowException

        mlflow.set_tracking_uri(tracking_uri)
        model = mlflow.sklearn.load_model(model_uri)
    except (MlflowException, OSError, ValueError, RuntimeError) as exc:
        return {"status": "model_not_found", "detail": str(exc)}

    ref_metrics = _hitung_metrik_model(model, ref_eval_df)
    curr_metrics = _hitung_metrik_model(model, curr_df)
    f1_drop = round(ref_metrics["f1"] - curr_metrics["f1"], 4)

    return {
        "status": "ok",
        "model_uri": model_uri,
        "referensi": ref_metrics,
        "batch_baru": curr_metrics,
        "f1_drop": f1_drop,
    }


def main():
    parser = argparse.ArgumentParser(description="Pipeline Monitoring Data Drift & Kinerja Model (K6)")
    parser.add_argument("--ref", default="data/processed/train.csv", help="Path ke data referensi CSV")
    parser.add_argument("--curr", default="data/processed/new_batch.csv", help="Path ke data batch baru CSV")
    parser.add_argument("--ref-eval", default="data/processed/test.csv", help="Path ke data uji referensi CSV")
    parser.add_argument("--output", default="reports", help="Folder output laporan")
    args = parser.parse_args()

    print("======================================================================")
    print("   MLOps Kelompok 9 - Monitoring Data Drift & Kinerja Model (K6)     ")
    print("   Penanggung Jawab: Khazanatil Ilmi (NIM: 123450053)                 ")
    print("======================================================================\n")

    if not os.path.exists(args.ref) or not os.path.exists(args.curr):
        raise SystemExit(
            f"Data tidak ditemukan ({args.ref} / {args.curr}). Jalankan 'dvc pull' terlebih dahulu."
        )

    print(f"[*] Memuat data referensi dari: {args.ref}")
    ref_df = pd.read_csv(args.ref)
    print(f"[*] Memuat data batch baru dari: {args.curr}")
    curr_df = pd.read_csv(args.curr)
    ref_eval_df = pd.read_csv(args.ref_eval) if args.ref_eval and os.path.exists(args.ref_eval) else ref_df

    print(f"[*] Jumlah sampel referensi: {len(ref_df)}")
    print(f"[*] Jumlah sampel batch baru: {len(curr_df)}")

    # 1. Eksekusi Monitoring Drift K6 (KS/Chi2/PSI + Domain Classifier)
    print("\n[1/3] Menjalankan Deteksi Data Drift (KS/Chi2/PSI + Domain Classifier)...")
    detector = HotelDriftDetector()
    summary = detector.analyze_drift(ref_df, curr_df, output_dir=args.output)

    print(f"      - Status Drift       : {summary['status']}")
    print(f"      - Max PSI / Mean PSI : {summary['max_psi']:.4f} / {summary['mean_psi']:.4f}")
    print(f"      - Domain Classifier  : AUC = {summary['domain_classifier_auc']:.4f}")
    print(
        f"      - Fitur Bergeser     : {summary['jumlah_fitur_bergeser']} dari "
        f"{summary['jumlah_fitur_diuji']} fitur ({summary['persentase_fitur_bergeser']:.1%})"
    )
    if summary["fitur_bergeser"]:
        print(f"      - Daftar Fitur Drift : {', '.join(summary['fitur_bergeser'])}")

    # 2. Evaluasi Kinerja Model @champion di Data Baru
    print("\n[2/3] Mengevaluasi Kinerja Model @champion pada Batch Baru...")
    perf = evaluate_champion_performance(ref_eval_df, curr_df)
    summary["model_performance"] = perf

    if perf.get("status") == "ok":
        print(
            f"      - Referensi ({args.ref_eval}): "
            f"F1 = {perf['referensi']['f1']:.4f}, ROC-AUC = {perf['referensi']['roc_auc']:.4f}"
        )
        print(
            f"      - Batch Baru ({args.curr}): "
            f"F1 = {perf['batch_baru']['f1']:.4f}, ROC-AUC = {perf['batch_baru']['roc_auc']:.4f}"
        )
        print(f"      - Penurunan F1       : {perf['f1_drop']:+.4f}")
        baseline_f1 = perf["referensi"]["f1"]
        curr_f1 = perf["batch_baru"]["f1"]
    else:
        print(f"      - Kinerja model dilewati ({perf.get('status')}): jalankan train & register terlebih dahulu.")
        baseline_f1, curr_f1 = None, None

    summary_path = os.path.join(args.output, "drift_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 3. Evaluasi Aturan Pemicu Retraining
    print("\n[3/3] Mengevaluasi Aturan Pemicu Retraining...")
    policy = RetrainPolicy()
    should_retrain, retrain_reason = policy.should_trigger_retraining(
        summary, current_perf=curr_f1, baseline_perf=baseline_f1
    )
    print(f"      - Pemicu Retraining  : {'YA' if should_retrain else 'TIDAK'}")
    print(f"      - Keterangan Evaluasi: {retrain_reason}")

    print(f"\n[+] Seluruh artefak laporan K6 berhasil disimpan di: {os.path.abspath(args.output)}/")
    print("    - reports/drift_univariate.csv")
    print("    - reports/drift_summary.json")
    print("======================================================================")


if __name__ == "__main__":
    main()
