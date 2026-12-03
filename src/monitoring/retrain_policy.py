"""
retrain_policy.py
Komponen K7: Kebijakan Pemicu Retraining dan Gerbang Promosi Champion vs Challenger.

Aturan sesuai PROPOSAL_M1_Kelompok9.md:
- Pemicu retraining: PSI > 0.2, drift > 30% fitur, atau F1 turun > 0.05
- Promosi v2 (Agustus 2017): F1 naik >= 0.01, ROC-AUC tidak turun, lolos gerbang mutu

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
        min_f1_gain: float = 0.01,
        min_auc_gain: float = 0.01,
        max_segment_auc_drop: float = 0.02,
        max_ks_score_dist: float = 0.10,
        perf_drop_threshold: float = 0.05,
        psi_threshold: float = 0.2,
        drift_ratio_threshold: float = 0.30,
    ):
        self.min_f1_gain = min_f1_gain
        self.min_auc_gain = min_auc_gain
        self.max_segment_auc_drop = max_segment_auc_drop
        self.max_ks_score_dist = max_ks_score_dist
        self.perf_drop_threshold = perf_drop_threshold
        self.psi_threshold = psi_threshold
        self.drift_ratio_threshold = drift_ratio_threshold

    def should_trigger_retraining(
        self,
        drift_summary: dict,
        current_perf: float | None = None,
        baseline_perf: float | None = None,
    ) -> tuple[bool, str]:
        """Menentukan apakah kondisi saat ini memenuhi syarat memicu retraining."""
        status = drift_summary.get("status", "NO_DRIFT")

        if status == "PIPELINE_ANOMALY":
            return (
                False,
                (
                    "Retraining DITOLAK: Terdeteksi anomali pipeline pada 1 fitur. "
                    "Perbaiki skema/data ingestion terlebih dahulu."
                ),
            )

        alasan_pemicu = []

        if current_perf is not None and baseline_perf is not None:
            selisih = baseline_perf - current_perf
            if selisih > self.perf_drop_threshold:
                alasan_pemicu.append(
                    f"F1 turun {selisih:.4f} (> ambang {self.perf_drop_threshold})"
                )

        max_psi = float(drift_summary.get("max_psi", 0.0))
        if max_psi > self.psi_threshold:
            alasan_pemicu.append(f"max PSI = {max_psi:.4f} (> {self.psi_threshold})")

        ratio = drift_summary.get("persentase_fitur_bergeser")
        if ratio is None:
            total = drift_summary.get("jumlah_fitur_diuji", 0) or 0
            bergeser = drift_summary.get("jumlah_fitur_bergeser", 0) or 0
            ratio = (bergeser / total) if total > 0 else 0.0
        if float(ratio) > self.drift_ratio_threshold:
            alasan_pemicu.append(
                f"drift {float(ratio):.1%} fitur (> {self.drift_ratio_threshold:.0%})"
            )

        if alasan_pemicu:
            return (
                True,
                "Retraining DIPICU: " + "; ".join(alasan_pemicu) + ".",
            )

        if status == "POPULATION_DRIFT":
            return (
                True,
                (
                    f"Retraining DIPICU: Terdeteksi pergeseran populasi pada "
                    f"{drift_summary.get('jumlah_fitur_bergeser')} fitur "
                    f"(Domain Classifier AUC = {drift_summary.get('domain_classifier_auc', 0.5):.4f})."
                ),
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
        """Mengevaluasi apakah model challenger (v2) layak menggantikan champion (v1)."""
        os.makedirs(output_dir, exist_ok=True)

        champ_auc = float(champion_metrics.get("auc", 0.0))
        chall_auc = float(challenger_metrics.get("auc", 0.0))
        selisih_auc = chall_auc - champ_auc

        has_f1 = "f1" in champion_metrics and "f1" in challenger_metrics
        syarat = []

        if has_f1:
            champ_f1 = float(champion_metrics["f1"])
            chall_f1 = float(challenger_metrics["f1"])
            selisih_f1 = chall_f1 - champ_f1
            syarat.append({
                "kriteria": "Peningkatan F1-score pada evaluasi holdout (proposal: >= +0.01)",
                "ambang": f">={self.min_f1_gain:+.4f}",
                "aktual": f"{selisih_f1:+.4f}",
                "lulus": bool(selisih_f1 >= self.min_f1_gain),
            })
            syarat.append({
                "kriteria": "ROC-AUC tidak turun pada evaluasi holdout (proposal: >= 0.00)",
                "ambang": ">=+0.0000",
                "aktual": f"{selisih_auc:+.4f}",
                "lulus": bool(selisih_auc >= 0.0),
            })
        else:
            syarat.append({
                "kriteria": "Peningkatan AUC di atas margin minimal",
                "ambang": f">={self.min_auc_gain:+.4f}",
                "aktual": f"{selisih_auc:+.4f}",
                "lulus": bool(selisih_auc >= self.min_auc_gain),
            })

        seg_champ = champion_metrics.get("segment_auc", {})
        seg_chall = challenger_metrics.get("segment_auc", {})
        seg_turun = []
        for seg, c_auc in seg_champ.items():
            if seg in seg_chall:
                diff = seg_chall[seg] - c_auc
                if diff < -self.max_segment_auc_drop:
                    seg_turun.append(f"{seg} ({diff:+.4f})")

        lulus_segmen = len(seg_turun) == 0
        if has_f1:
            syarat.append({
                "kriteria": "Evaluasi segmen pasar (catatan, bukan gerbang)",
                "ambang": f"penurunan < {self.max_segment_auc_drop}",
                "aktual": "Aman" if lulus_segmen else f"Memburuk: {', '.join(seg_turun)}",
                "lulus": bool(lulus_segmen),
                "info": True,
            })
        else:
            syarat.append({
                "kriteria": "Tidak ada degradasi segmen melewati batas toleransi",
                "ambang": f"penurunan < {self.max_segment_auc_drop}",
                "aktual": "Aman" if lulus_segmen else f"Memburuk: {', '.join(seg_turun)}",
                "lulus": bool(lulus_segmen),
            })

        if champion_scores is not None and challenger_scores is not None:
            stat_ks, _ = ks_2samp(champion_scores, challenger_scores)
            lulus_ks = stat_ks <= self.max_ks_score_dist
            if has_f1:
                syarat.append({
                    "kriteria": "Perubahan perilaku distribusi skor wajar (KS Test, catatan)",
                    "ambang": f"<={self.max_ks_score_dist}",
                    "aktual": f"{stat_ks:.4f}",
                    "lulus": bool(lulus_ks),
                    "info": True,
                })
            else:
                syarat.append({
                    "kriteria": "Perubahan perilaku distribusi skor wajar (KS Test)",
                    "ambang": f"<={self.max_ks_score_dist}",
                    "aktual": f"{stat_ks:.4f}",
                    "lulus": bool(lulus_ks),
                })

        layak_promosi = all(s["lulus"] for s in syarat if not s.get("info"))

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
        if has_f1:
            keputusan["champion_f1"] = float(champion_metrics["f1"])
            keputusan["challenger_f1"] = float(challenger_metrics["f1"])

        output_path = os.path.join(output_dir, "promosi_champion_challenger.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(keputusan, f, indent=2)

        return keputusan
