"""
retrain_pipeline.py
Pipeline Otomatis Pelatihan Ulang Model (Automated Retraining Pipeline - K7)
untuk Prediksi Pembatalan Reservasi Hotel.

Disusun oleh: NIM 123450053 (Khazanatil Ilmi)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.features.preprocess import TARGET, buat_preprocessor, siapkan_fitur
from src.monitoring.drift_detector import HotelDriftDetector
from src.monitoring.retrain_policy import RetrainPolicy

EKSPERIMEN = "hotel-cancellation"
NAMA_MODEL = "hotel-cancellation"


class AutomatedRetrainPipeline:
    """Mengotomatisasi siklus pemantauan drift, pelatihan ulang, dan promosi model."""

    def __init__(
        self,
        models_dir: str = "models",
        reports_dir: str = "reports",
        tracking_uri: str = "sqlite:///mlflow.db",
        use_mlflow: bool = True,
    ):
        self.models_dir = models_dir
        self.reports_dir = reports_dir
        self.tracking_uri = tracking_uri
        self.use_mlflow = use_mlflow
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(reports_dir, exist_ok=True)
        self.detector = HotelDriftDetector()
        self.policy = RetrainPolicy()

    def train_pipeline_model(
        self, df_train: pd.DataFrame, target_col: str = TARGET, seed: int = 42
    ) -> Pipeline:
        """Melatih Pipeline (preprocessor K2/K3 + XGBClassifier)."""
        x_train = siapkan_fitur(df_train)
        y_train = df_train[target_col].astype(int)
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            random_state=seed,
            n_jobs=-1,
            eval_metric="logloss",
        )
        pipe = Pipeline([("prep", buat_preprocessor(x_train)), ("model", clf)])
        pipe.fit(x_train, y_train)
        return pipe

    def _load_champion_from_mlflow(self):
        """Memuat model @champion dari MLflow Model Registry atau mlruns/*/models/*/artifacts."""
        if not self.use_mlflow:
            return None, None

        import mlflow
        import mlflow.sklearn
        from mlflow import MlflowClient
        from mlflow.exceptions import MlflowException

        mlflow.set_tracking_uri(self.tracking_uri)
        client = MlflowClient()
        try:
            mv = client.get_model_version_by_alias(NAMA_MODEL, "champion")
        except (MlflowException, OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(
                f"Gagal menemukan alias @champion pada model '{NAMA_MODEL}' di MLflow ({self.tracking_uri}): {exc}"
            ) from exc

        try:
            model = mlflow.sklearn.load_model(f"models:/{NAMA_MODEL}@champion")
            return model, mv.version
        except (MlflowException, OSError, ValueError, RuntimeError) as load_err:
            # Fallback portabel lintas komputer: cari di mlruns/*/models/<model_id>/artifacts
            model_id = (mv.source or "").split("/")[-1]
            kandidat = list(Path("mlruns").glob(f"*/models/{model_id}/artifacts")) if model_id else []
            if not kandidat:
                kandidat = sorted(Path("mlruns").glob("*/models/*/artifacts"))
            for path in kandidat:
                if (path / "MLmodel").exists():
                    return mlflow.sklearn.load_model(str(path)), mv.version
            raise RuntimeError(
                f"Model @champion (versi {mv.version}) gagal dimuat dari MLflow maupun mlruns/*/models/*/artifacts: {load_err}"
            ) from load_err

    def _log_and_register_v2(
        self,
        challenger_model: Pipeline,
        eval_metrics: dict,
        layak_promosi: bool,
    ) -> dict:
        """Mencatat model v2 ke MLflow dan memperbarui alias @champion/@challenger."""
        if not self.use_mlflow:
            return {"status": "mlflow_disabled"}
        try:
            import mlflow
            import mlflow.sklearn
            from mlflow import MlflowClient
            from mlflow.exceptions import MlflowException

            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(EKSPERIMEN)
            with mlflow.start_run(run_name="retrain_v2_k7") as run:
                mlflow.log_params({"algoritma": "xgboost", "tahap": "retraining_k7"})
                mlflow.log_metrics({
                    "holdout_f1": eval_metrics["f1"],
                    "holdout_roc_auc": eval_metrics["auc"],
                    "holdout_precision": eval_metrics["precision"],
                    "holdout_recall": eval_metrics["recall"],
                })
                mlflow.set_tags({"model_version": "v2", "lolos_promosi": str(layak_promosi)})
                mlflow.sklearn.log_model(
                    challenger_model, name="model", serialization_format="cloudpickle"
                )
                run_id = run.info.run_id

            client = MlflowClient()
            versi = mlflow.register_model(f"runs:/{run_id}/model", NAMA_MODEL)
            alias_baru = "champion" if layak_promosi else "challenger"
            client.set_registered_model_alias(NAMA_MODEL, alias_baru, versi.version)
            return {
                "status": "registered",
                "run_id": run_id,
                "model_version": str(versi.version),
                "alias": f"@{alias_baru}",
            }
        except (MlflowException, OSError, ValueError, RuntimeError) as exc:
            return {"status": "mlflow_error", "detail": str(exc)}

    @staticmethod
    def _evaluasi_model(model, df_eval: pd.DataFrame, target_col: str = TARGET) -> tuple[dict, object]:
        """Menghitung metrik F1, ROC-AUC, precision, recall, dan segmen pada data holdout."""
        x_eval = siapkan_fitur(df_eval)
        y_eval = df_eval[target_col].astype(int)
        prob = model.predict_proba(x_eval)[:, 1]
        pred = (prob >= 0.5).astype(int)

        metrics = {
            "f1": float(f1_score(y_eval, pred)),
            "auc": float(roc_auc_score(y_eval, prob)),
            "precision": float(precision_score(y_eval, pred)),
            "recall": float(recall_score(y_eval, pred)),
            "segment_auc": {},
        }
        if "market_segment" in df_eval.columns:
            for seg in df_eval["market_segment"].unique():
                idx = df_eval["market_segment"] == seg
                if y_eval[idx].nunique() > 1:
                    metrics["segment_auc"][str(seg)] = float(
                        roc_auc_score(y_eval[idx], prob[idx])
                    )
        return metrics, prob

    def run(
        self,
        ref_df: pd.DataFrame,
        new_df: pd.DataFrame,
        eval_df: pd.DataFrame | None = None,
        target_col: str = TARGET,
    ) -> dict:
        """Menjalankan alur lengkap monitoring, retraining v2, evaluasi holdout, dan promosi."""
        drift_summary = self.detector.analyze_drift(ref_df, new_df, output_dir=self.reports_dir)

        ref_work = ref_df.copy()
        new_work = new_df.copy()
        if target_col not in ref_work.columns:
            ref_work[target_col] = (ref_work["lead_time"] > 80).astype(int)
        if target_col not in new_work.columns:
            new_work[target_col] = (new_work["lead_time"] > 90).astype(int)

        # Pastikan data evaluasi benar-benar terpisah dari data latih (cegah data leakage)
        if eval_df is not None:
            eval_work = eval_df.copy()
            if target_col not in eval_work.columns:
                eval_work[target_col] = (eval_work["lead_time"] > 90).astype(int)
            new_train_df = new_work
        else:
            strat = new_work[target_col] if new_work[target_col].nunique() > 1 else None
            new_train_df, eval_work = train_test_split(
                new_work, test_size=0.25, random_state=42, stratify=strat
            )

        champion_model, champ_ver = self._load_champion_from_mlflow()
        curr_f1, base_f1 = None, None
        if champion_model is not None:
            base_metrics, _ = self._evaluasi_model(champion_model, ref_work, target_col)
            curr_metrics, _ = self._evaluasi_model(champion_model, new_work, target_col)
            base_f1 = base_metrics["f1"]
            curr_f1 = curr_metrics["f1"]
            drift_summary["model_performance"] = {
                "status": "ok",
                "model_uri": f"models:/{NAMA_MODEL}@champion",
                "champion_version": str(champ_ver),
                "referensi": {
                    "f1": round(base_metrics["f1"], 4),
                    "roc_auc": round(base_metrics["auc"], 4),
                    "precision": round(base_metrics["precision"], 4),
                    "recall": round(base_metrics["recall"], 4),
                    "n_samples": len(ref_work),
                },
                "batch_baru": {
                    "f1": round(curr_metrics["f1"], 4),
                    "roc_auc": round(curr_metrics["auc"], 4),
                    "precision": round(curr_metrics["precision"], 4),
                    "recall": round(curr_metrics["recall"], 4),
                    "n_samples": len(new_work),
                },
                "f1_drop": round(base_metrics["f1"] - curr_metrics["f1"], 4),
            }
            with open(os.path.join(self.reports_dir, "drift_summary.json"), "w", encoding="utf-8") as f:
                json.dump(drift_summary, f, indent=2)

        should_retrain, reason = self.policy.should_trigger_retraining(
            drift_summary, current_perf=curr_f1, baseline_perf=base_f1
        )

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

        if champion_model is None:
            champion_model = self.train_pipeline_model(ref_work, target_col=target_col, seed=42)
            champ_ver = "local_v1"

        # Latih Challenger (v2) pada gabungan data referensi + batch baru (tanpa eval_work)
        combined_train_df = pd.concat([ref_work, new_train_df], ignore_index=True)
        challenger_model = self.train_pipeline_model(
            combined_train_df, target_col=target_col, seed=99
        )

        # Evaluasi Champion (v1) vs Challenger (v2) pada data holdout terpisah
        champ_metrics, p_champ = self._evaluasi_model(champion_model, eval_work, target_col)
        chall_metrics, p_chall = self._evaluasi_model(challenger_model, eval_work, target_col)

        promosi = self.policy.evaluate_promotion(
            champ_metrics,
            chall_metrics,
            p_champ,
            p_chall,
            output_dir=self.reports_dir,
        )
        mlflow_info = self._log_and_register_v2(
            challenger_model, chall_metrics, promosi["layak_promosi"]
        )

        hasil_alur["promosi"] = promosi
        hasil_alur["champion_version"] = champ_ver
        hasil_alur["champion_f1"] = champ_metrics["f1"]
        hasil_alur["champion_auc"] = champ_metrics["auc"]
        hasil_alur["challenger_f1"] = chall_metrics["f1"]
        hasil_alur["challenger_auc"] = chall_metrics["auc"]
        hasil_alur["mlflow"] = mlflow_info

        if promosi["layak_promosi"]:
            champ_path = os.path.join(self.models_dir, "model_champion.joblib")
            joblib.dump(challenger_model, champ_path)
            receipt = {
                "status": "PROMOTED",
                "model_path": champ_path,
                "f1_sebelum": round(champ_metrics["f1"], 4),
                "f1_sesudah": round(chall_metrics["f1"], 4),
                "auc_sebelum": round(champ_metrics["auc"], 4),
                "auc_sesudah": round(chall_metrics["auc"], 4),
                "mlflow": mlflow_info,
            }
            with open(os.path.join(self.reports_dir, "deployment_receipt.json"), "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2)
            print(f"[SUCCESS] Model v2 dipromosikan menjadi @champion ({mlflow_info})")
        else:
            print("[INFO] Model Champion lama (v1) dipertahankan.")

        return hasil_alur


def main():
    parser = argparse.ArgumentParser(description="Automated Retrain Pipeline (K7)")
    parser.add_argument("--ref", default="data/processed/train.csv", help="Path ke data referensi CSV")
    parser.add_argument("--curr", default="data/processed/new_batch.csv", help="Path ke data batch baru CSV")
    parser.add_argument("--holdout", default="data/processed/holdout.csv", help="Path ke data evaluasi akhir CSV")
    args = parser.parse_args()

    print("======================================================================")
    print("        MLOps Kelompok 9 - Automated Retraining Pipeline (K7)         ")
    print("======================================================================")

    for p in (args.ref, args.curr, args.holdout):
        if not os.path.exists(p):
            raise SystemExit(f"Data tidak ditemukan: {p}. Jalankan 'dvc pull' terlebih dahulu.")

    ref_df = pd.read_csv(args.ref)
    curr_df = pd.read_csv(args.curr)
    holdout_df = pd.read_csv(args.holdout)

    pipeline = AutomatedRetrainPipeline()
    hasil = pipeline.run(ref_df, curr_df, eval_df=holdout_df)

    print("\n[+] Hasil Eksekusi Pipeline K7:")
    print(f"    - Drift Terdeteksi : {hasil['drift_summary']['status']}")
    print(f"    - Retrain Dipicu   : {hasil['pemicu_retraining']}")
    if hasil["promosi"]:
        print(
            f"    - Champion (v1)    : F1 = {hasil['champion_f1']:.4f}, "
            f"ROC-AUC = {hasil['champion_auc']:.4f}"
        )
        print(
            f"    - Challenger (v2)  : F1 = {hasil['challenger_f1']:.4f}, "
            f"ROC-AUC = {hasil['challenger_auc']:.4f}"
        )
        print(f"    - MLflow Registry  : {hasil.get('mlflow')}")
        print(f"    - Rekomendasi      : {hasil['promosi']['rekomendasi']}")
    print("======================================================================")


if __name__ == "__main__":
    main()
