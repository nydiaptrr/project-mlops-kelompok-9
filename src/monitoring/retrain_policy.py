"""
retrain_policy.py
Komponen K7: Kebijakan Pemicu Retraining dan Gerbang Promosi Champion vs Challenger.

Disusun oleh: NIM 123450053 (Khazanatil Ilmi)
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import ks_2samp


class RetrainPolicy:
    """Mengelola aturan pemicu retraining dan gerbang promosi champion vs challenger."""

    def __init__(
        self,
        min_auc_gain: float = 0.01,
        max_segment_auc_drop: float = 0.02,
        max_ks_score_dist: float = 0.10,
        perf_drop_threshold: float = 0.05,
    ):
        self.min_auc_gain = min_auc_gain
        self.max_segment_auc_drop = max_segment_auc_drop
        self.max_ks_score_dist = max_ks_score_dist
        self.perf_drop_threshold = perf_drop_threshold

    def should_trigger_retraining(
        self,
        drift_summary: dict,
        current_perf: float | None = None,
        baseline_perf: float | None = None,
    ) -> tuple[bool, str]:
        """Menentukan apakah kondisi saat ini memenuhi syarat memicu retraining."""
        status = drift_summary.get("status", "NO_DRIFT")

        # Kasus 1: Cacat pipeline
        if status == "PIPELINE_ANOMALY":
            return (
                False,
                ("Retraining DITOLAK: Terdeteksi anomali pipeline pada 1 fitur. "
                "Perbaiki skema/data ingestion terlebih dahulu.")
            )

        # Kasus 2: Degradasi performa model di data aktual
        if current_perf is not None and baseline_perf is not None:
            selisih = baseline_perf - current_perf
            if selisih >= self.perf_drop_threshold:
                return (
                    True,
                    f"Retraining DIPICU: Terjadi degradasi performa ({selisih:.4f} >= ambang {self.perf_drop_threshold})."
                )

        # Kasus 3: Pergeseran populasi nyata (Covariate Drift)
        if status == "POPULATION_DRIFT":
            return (
                True,
                (f"Retraining DIPICU: Terdeteksi pergeseran populasi pada {drift_summary.get('jumlah_fitur_bergeser')} fitur "
                f"dengan Domain Classifier AUC = {drift_summary.get('domain_classifier_auc', 0.5):.4f}.")
            )

        return (False, "Kondisi stabil. Tidak memerlukan retraining.")

    def evaluate_promotion(
        self,
        champion_metrics: dict,
        challenger_metrics: dict,
        champion_scores: np.ndarray | list[float] | None = None,
        challenger_scores: np.ndarray | list[float] | None = None,
        output_dir: str = "reports",
    ) -> dict:
        """Mengevaluasi apakah model challenger layak menggantikan model champion."""
        os.makedirs(output_dir, exist_ok=True)

        champ_auc = champion_metrics.get("auc", 0.0)
        chall_auc = challenger_metrics.get("auc", 0.0)
        selisih_auc = chall_auc - champ_auc

        syarat = []

        # Syarat 1: Keunggulan metrik
        lulus_auc = selisih_auc >= self.min_auc_gain
        syarat.append({
            "kriteria": "Peningkatan AUC di atas margin minimal",
            "ambang": f">={self.min_auc_gain:+.4f}",
            "aktual": f"{selisih_auc:+.4f}",
            "lulus": bool(lulus_auc),
        })

        # Syarat 2: Evaluasi penurunan performa antarsegmen
        seg_champ = champion_metrics.get("segment_auc", {})
        seg_chall = challenger_metrics.get("segment_auc", {})
        seg_turun = []
        for seg, c_auc in seg_champ.items():
            if seg in seg_chall:
                diff = seg_chall[seg] - c_auc
                if diff < -self.max_segment_auc_drop:
                    seg_turun.append(f"{seg} ({diff:+.4f})")

        lulus_segmen = len(seg_turun) == 0
        syarat.append({
            "kriteria": "Tidak ada degradasi segmen melewati batas toleransi",
            "ambang": f"penurunan < {self.max_segment_auc_drop}",
            "aktual": "Aman" if lulus_segmen else f"Memburuk: {', '.join(seg_turun)}",
            "lulus": bool(lulus_segmen),
        })

        # Syarat 3: Stabilitas distribusi skor prediksi
        if champion_scores is not None and challenger_scores is not None:
            stat_ks, _ = ks_2samp(champion_scores, challenger_scores)
            lulus_ks = stat_ks <= self.max_ks_score_dist
            syarat.append({
                "kriteria": "Perubahan perilaku distribusi skor wajar (KS Test)",
                "ambang": f"<={self.max_ks_score_dist}",
                "aktual": f"{stat_ks:.4f}",
                "lulus": bool(lulus_ks),
            })
        else:
            syarat.append({
                "kriteria": "Perubahan perilaku distribusi skor wajar (KS Test)",
                "ambang": f"<={self.max_ks_score_dist}",
                "aktual": "Lewat (skor mentah tidak disediakan)",
                "lulus": True,
            })

        layak_promosi = all(s["lulus"] for s in syarat)

        keputusan = {
            "layak_promosi": bool(layak_promosi),
            "rekomendasi": (
                "PROMOSIKAN_CHALLENGER: Model penantang memenuhi seluruh gerbang tata kelola mutu."
                if layak_promosi else
                "PERTAHANKAN_CHAMPION: Model penantang gagal memenuhi gerbang tata kelola mutu."
            ),
            "detail_syarat": syarat,
            "champion_auc": champ_auc,
            "challenger_auc": chall_auc,
        }

        output_path = os.path.join(output_dir, "promosi_champion_challenger.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(keputusan, f, indent=2)

        return keputusan
