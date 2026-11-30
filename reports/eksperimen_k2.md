# Hasil eksperimen K2

Versi data: 5bf588c5a949443e021fb7c847d31b27, commit: bb0fe7b

| Run | F1 val | ROC-AUC val | Precision val | Recall val |
| --- | --- | --- | --- | --- |
| xgboost_trial_2 | 0.8177 | 0.9285 | 0.8595 | 0.7798 |
| xgboost_trial_0 | 0.8168 | 0.9282 | 0.8629 | 0.7754 |
| rf_tanpa_deposit_type | 0.8000 | 0.9253 | 0.9096 | 0.7140 |
| baseline_random_forest | 0.7993 | 0.9265 | 0.9143 | 0.7100 |
| xgboost_trial_1 | 0.7865 | 0.9094 | 0.8186 | 0.7569 |
| xgboost_trial_3 | 0.7858 | 0.9109 | 0.8689 | 0.7173 |
| xgboost_trial_4 | 0.7808 | 0.9053 | 0.8580 | 0.7163 |
| baseline_xgboost | 0.7761 | 0.9098 | 0.8870 | 0.6899 |
| random_forest_trial_0 | 0.7749 | 0.9170 | 0.9149 | 0.6721 |
| random_forest_trial_4 | 0.7746 | 0.9051 | 0.8754 | 0.6945 |
| random_forest_trial_2 | 0.7717 | 0.9138 | 0.9116 | 0.6690 |
| random_forest_trial_1 | 0.7661 | 0.8971 | 0.8770 | 0.6800 |
| random_forest_trial_3 | 0.7512 | 0.9088 | 0.9103 | 0.6395 |
| logreg_trial_3 | 0.7457 | 0.8721 | 0.7478 | 0.7437 |
| logreg_trial_4 | 0.7358 | 0.8719 | 0.8636 | 0.6409 |
| baseline_logreg | 0.7358 | 0.8719 | 0.8649 | 0.6402 |
| logreg_trial_1 | 0.7325 | 0.8719 | 0.8648 | 0.6353 |
| logreg_trial_0 | 0.7281 | 0.8705 | 0.8766 | 0.6226 |
| logreg_trial_2 | 0.7177 | 0.8622 | 0.8904 | 0.6011 |

Terbaik (berdasarkan F1 validasi): xgboost_trial_2. Test: F1 0.8076, ROC-AUC 0.9247.

Model dipilih berdasarkan F1 kelas batal pada data validasi, karena data tidak seimbang (sekitar 37% batal) sehingga akurasi saja bisa menyesatkan. F1 menyeimbangkan precision dan recall. ROC-AUC, precision, dan recall dicatat sebagai pendukung.