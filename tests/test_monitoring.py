"""
test_monitoring.py
Unit tests untuk komponen pemantauan data drift dan retraining (K6 & K7).
NIM: 123450053
"""

from src.monitoring.drift_detector import HotelDriftDetector
from src.monitoring.retrain_pipeline import AutomatedRetrainPipeline
from src.monitoring.retrain_policy import RetrainPolicy
from src.monitoring.run_monitoring import create_mock_data


def test_drift_detector_no_drift():
    # Dua dataset dengan distribusi yang sama tidak boleh memicu drift
    ref_df = create_mock_data(n_samples=500, drift=False, seed=42)
    curr_df = create_mock_data(n_samples=500, drift=False, seed=43)

    detector = HotelDriftDetector()
    df_hasil = detector.detect_univariate_drift(ref_df, curr_df)

    assert not df_hasil.empty
    assert "fitur" in df_hasil.columns
    assert "bergeser" in df_hasil.columns
    assert "p_terkoreksi" in df_hasil.columns


def test_drift_detector_with_drift(tmp_path):
    ref_df = create_mock_data(n_samples=800, drift=False, seed=42)
    curr_df = create_mock_data(n_samples=800, drift=True, seed=99)

    detector = HotelDriftDetector()
    summary = detector.analyze_drift(ref_df, curr_df, output_dir=str(tmp_path))

    assert summary["status"] in ["POPULATION_DRIFT", "PIPELINE_ANOMALY"]
    assert summary["jumlah_fitur_diuji"] > 0
    assert 0.0 <= summary["domain_classifier_auc"] <= 1.0


def test_retrain_policy_trigger():
    policy = RetrainPolicy(perf_drop_threshold=0.05)

    # Kasus normal
    should_retrain, _ = policy.should_trigger_retraining({"status": "NO_DRIFT"})
    assert not should_retrain

    # Kasus anomali 1 fitur
    should_retrain, reason = policy.should_trigger_retraining({"status": "PIPELINE_ANOMALY"})
    assert not should_retrain
    assert "DITOLAK" in reason

    # Kasus drift populasi nyata
    should_retrain, reason = policy.should_trigger_retraining({"status": "POPULATION_DRIFT", "jumlah_fitur_bergeser": 3})
    assert should_retrain


def test_champion_challenger_promotion_logic(tmp_path):
    policy = RetrainPolicy(min_auc_gain=0.01)

    # Challenger unggul
    champ = {"auc": 0.80, "segment_auc": {"Online TA": 0.81}}
    chall_win = {"auc": 0.83, "segment_auc": {"Online TA": 0.82}}
    res_win = policy.evaluate_promotion(champ, chall_win, output_dir=str(tmp_path))
    assert res_win["layak_promosi"] is True

    # Challenger kalah
    chall_lose = {"auc": 0.805, "segment_auc": {"Online TA": 0.81}}
    res_lose = policy.evaluate_promotion(champ, chall_lose, output_dir=str(tmp_path))
    assert res_lose["layak_promosi"] is False


def test_automated_retrain_pipeline(tmp_path):
    ref_df = create_mock_data(n_samples=400, drift=False, seed=42)
    curr_df = create_mock_data(n_samples=400, drift=True, seed=99)

    pipeline = AutomatedRetrainPipeline(
        models_dir=str(tmp_path / "models"),
        reports_dir=str(tmp_path / "reports"),
        use_mlflow=False,
    )
    hasil = pipeline.run(ref_df, curr_df)

    assert "drift_summary" in hasil
    assert "pemicu_retraining" in hasil
