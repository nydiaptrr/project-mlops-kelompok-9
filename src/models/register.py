"""K3: daftarkan model ke MLflow Model Registry dengan alias champion dan challenger.

Jalankan setelah training:  python -m src.models.register
"""
import mlflow
from mlflow import MlflowClient

from src.models.train import EKSPERIMEN

NAMA_MODEL = "hotel-cancellation"


def cari_run(filter_string, urutan):
    return mlflow.search_runs(
        experiment_names=[EKSPERIMEN], filter_string=filter_string,
        order_by=[urutan], output_format="list")


def daftarkan(run, alias):
    versi = mlflow.register_model(f"runs:/{run.info.run_id}/model", NAMA_MODEL)
    MlflowClient().set_registered_model_alias(NAMA_MODEL, alias, versi.version)
    print(f"@{alias}: versi {versi.version} ({run.info.run_name}), "
          f"val_f1={run.data.metrics['val_f1']:.4f}")


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    # Champion: model terbaik dari training terakhir yang lolos ambang v1
    lolos = cari_run("tags.terbaik = 'ya' and tags.lolos_ambang_v1 = 'True'",
                     "attributes.start_time DESC")
    if not lolos:
        raise SystemExit("Belum ada model yang lolos ambang v1. Jalankan training dulu.")
    champion = lolos[0]
    # Challenger: model terbaik dari algoritma lain dengan data yang sama
    lain = cari_run(
        f"params.algoritma != '{champion.data.params['algoritma']}' "
        f"and params.dibuang = '-' "
        f"and tags.data_version = '{champion.data.tags['data_version']}'",
        "metrics.val_f1 DESC")
    daftarkan(champion, "champion")
    if lain:
        daftarkan(lain[0], "challenger")


if __name__ == "__main__":
    main()
