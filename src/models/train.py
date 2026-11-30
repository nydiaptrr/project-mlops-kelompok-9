"""K2: eksperimen dan pelacakan model dengan MLflow dan Optuna.

Jalankan dari root repo:  python -m src.models.train
"""
import argparse
import hashlib
import subprocess

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import (
    TARGET,
    buat_preprocessor,
    siapkan_fitur,
)

SEED = 42
EKSPERIMEN = "hotel-cancellation"


def bagi_data(df):
    """Referensi 2015-2016 dibagi 70/15/15. Ganti dengan fungsi K1 bila sudah ada."""
    ref = df[df["arrival_date_year"] <= 2016]
    train, sisa = train_test_split(
        ref, test_size=0.30, stratify=ref[TARGET], random_state=SEED)
    val, test = train_test_split(
        sisa, test_size=0.50, stratify=sisa[TARGET], random_state=SEED)
    return train, val, test


def info_versi(path):
    with open(path, "rb") as f:
        data_hash = hashlib.sha256(f.read()).hexdigest()[:12]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {"data_version": data_hash, "git_commit": commit}


def buat_model(nama, params):
    if nama == "logreg":
        return LogisticRegression(max_iter=3000, **params)
    if nama == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    return XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss", **params)


def ruang_cari(nama, trial):
    if nama == "logreg":
        return {"C": trial.suggest_float("C", 0.01, 10, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    if nama == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 250, step=50),
                "max_depth": trial.suggest_int("max_depth", 12, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    return {"n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 2.0)}


def hitung_metrik(model, x, y, awalan):
    prob = model.predict_proba(x)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {f"{awalan}_f1": f1_score(y, pred),
            f"{awalan}_roc_auc": roc_auc_score(y, prob),
            f"{awalan}_precision": precision_score(y, pred),
            f"{awalan}_recall": recall_score(y, pred)}


def jalankan_run(run_name, nama, params, split, versi, buang=(), nested=False):
    train, val, _ = split
    x_train, x_val = siapkan_fitur(train, buang), siapkan_fitur(val, buang)
    model = Pipeline([("prep", buat_preprocessor(x_train)),
                      ("model", buat_model(nama, params))])
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        model.fit(x_train, train[TARGET])
        metrik = {**hitung_metrik(model, x_train, train[TARGET], "train"),
                  **hitung_metrik(model, x_val, val[TARGET], "val")}
        mlflow.log_params({"algoritma": nama, "dibuang": ",".join(buang) or "-",
                           "seed": SEED, **params})
        mlflow.log_metrics(metrik)
        mlflow.set_tags(versi)
        gambar = ConfusionMatrixDisplay.from_estimator(model, x_val, val[TARGET])
        mlflow.log_figure(gambar.figure_, "confusion_matrix_val.png")
        plt.close(gambar.figure_)
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
    print(f"{run_name:28s} val_f1={metrik['val_f1']:.4f} auc={metrik['val_roc_auc']:.4f}",
          flush=True)
    return {"run_id": run.info.run_id, "nama": run_name, "model": model,
            "buang": buang, **metrik}


def tulis_laporan(hasil, terbaik, metrik_test, versi):
    baris = ["# Hasil eksperimen K2", "",
             f"Versi data: {versi['data_version']}, commit: {versi['git_commit']}", "",
             "| Run | F1 val | ROC-AUC val | Precision val | Recall val |",
             "| --- | --- | --- | --- | --- |"]
    for h in sorted(hasil, key=lambda h: h["val_f1"], reverse=True):
        baris.append(f"| {h['nama']} | {h['val_f1']:.4f} | {h['val_roc_auc']:.4f} "
                     f"| {h['val_precision']:.4f} | {h['val_recall']:.4f} |")
    ringkas = (f"Terbaik (berdasarkan F1 validasi): {terbaik['nama']}. "
               f"Test: F1 {metrik_test['test_f1']:.4f}, "
               f"ROC-AUC {metrik_test['test_roc_auc']:.4f}.")
    baris += ["", ringkas]
    with open("reports/eksperimen_k2.md", "w", encoding="utf-8") as f:
        f.write("\n".join(baris) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/hotel_bookings.csv")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()

    split = bagi_data(pd.read_csv(args.data))
    versi = info_versi(args.data)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EKSPERIMEN)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    awal = {"logreg": {}, "random_forest": {"n_estimators": 150, "min_samples_leaf": 2},
            "xgboost": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1}}
    hasil = [jalankan_run(f"baseline_{n}", n, p, split, versi) for n, p in awal.items()]
    # Pemeriksaan pengaruh deposit_type (diminta di proposal)
    hasil.append(jalankan_run("rf_tanpa_deposit_type", "random_forest",
                              awal["random_forest"], split, versi, buang=("deposit_type",)))

    for nama in awal:
        with mlflow.start_run(run_name=f"tuning_{nama}"):
            mlflow.set_tags(versi)

            def objective(trial, nama=nama):
                h = jalankan_run(f"{nama}_trial_{trial.number}", nama,
                                 ruang_cari(nama, trial), split, versi, nested=True)
                hasil.append(h)
                return h["val_f1"]

            studi = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
            studi.optimize(objective, n_trials=args.trials)
            mlflow.log_params(studi.best_params)
            mlflow.log_metric("best_val_f1", studi.best_value)

    # Model terbaik dipilih dari validasi; test hanya dipakai sekali
    kandidat = [h for h in hasil if not h["buang"]]
    terbaik = max(kandidat, key=lambda h: h["val_f1"])
    _, _, test = split
    metrik_test = hitung_metrik(
        terbaik["model"], siapkan_fitur(test), test[TARGET], "test")
    lolos = metrik_test["test_f1"] >= 0.75 and metrik_test["test_roc_auc"] >= 0.85
    with mlflow.start_run(run_id=terbaik["run_id"]):
        mlflow.log_metrics(metrik_test)
        mlflow.set_tags({"terbaik": "ya", "lolos_ambang_v1": str(lolos)})

    tulis_laporan(hasil, terbaik, metrik_test, versi)
    print("\nTerbaik:", terbaik["nama"], "run_id:", terbaik["run_id"])
    print({k: round(v, 4) for k, v in metrik_test.items()}, "lolos ambang v1:", lolos)


if __name__ == "__main__":
    main()
